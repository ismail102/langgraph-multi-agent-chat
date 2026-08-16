"""
Central configuration for the LangGraph-orchestrated agentic chat system.

All read/write paths (uploads, generated images, SQLite state, LangGraph
checkpoints, Chroma) are anchored to this package's directory (BASE_DIR),
not the process's current working directory. Every path and model choice
can be overridden with an env var -- see .env.example.

This machine allocates specific GPUs per user (see scripts/start_vllm.sh's
VLLM_GPU_DEVICES) -- by default this project REUSES the sibling
vllm-multi-agent-chat project's already-running vLLM server (:8002,
tensor-parallel across the allocated GPUs) rather than starting a
dedicated instance, since there's usually no free GPU capacity for a
second full copy of the same model. Point VLLM_BASE_URL at a dedicated
instance instead once/if you have GPU headroom for one.
"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("CHAT_DATA_DIR", str(BASE_DIR / "data")))
DATA_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------
# vLLM serving (OpenAI-compatible endpoint) -- LangGraph nodes talk to it
# through langchain-openai's ChatOpenAI, not the raw client, so LangSmith
# can trace every call automatically (see app/tracing.py).
# ----------------------------------------------------------------------
# One-line model swap: change LLM_MODEL and the `vllm serve` command in
# scripts/start_vllm.sh, nothing else in the app needs to change.
LLM_MODEL = os.environ.get("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")
VLLM_BASE_URL = os.environ.get("VLLM_BASE_URL", "http://localhost:8002/v1")
# Deliberately NOT named VLLM_API_KEY: vLLM's own server reads that exact
# env var name as ITS required bearer token (vllm/envs.py) -- if this app
# used the same name and both processes source the same .env, vLLM would
# start requiring auth by accident. This is the client's outgoing key only.
VLLM_CLIENT_API_KEY = os.environ.get("VLLM_CLIENT_API_KEY", "not-needed")

# A second vLLM instance (e.g. a quantized model) could be pointed at by
# FAST_LLM_BASE_URL/FAST_LLM_MODEL. Left unset, "fast" reuses the main
# server. Adding a THIRD profile (e.g. "vision") is a one-line addition to
# MODEL_PROFILES below plus a matching entry in PROVIDER_OVERRIDES if it
# needs a different provider (see app/model/router.py) -- that's the
# "change the LLM later" extension point the project was asked to keep.
FAST_LLM_BASE_URL = os.environ.get("FAST_LLM_BASE_URL", VLLM_BASE_URL)
FAST_LLM_MODEL = os.environ.get("FAST_LLM_MODEL", LLM_MODEL)

MODEL_PROFILES = {
    "fast": {
        "provider": "vllm",
        "base_url": FAST_LLM_BASE_URL,
        "api_key": VLLM_CLIENT_API_KEY,
        "model": FAST_LLM_MODEL,
        "temperature": 0.1,
        "max_tokens": int(os.environ.get("FAST_MAX_TOKENS", "512")),
    },
    "reasoning": {
        "provider": "vllm",
        "base_url": VLLM_BASE_URL,
        "api_key": VLLM_CLIENT_API_KEY,
        "model": LLM_MODEL,
        "temperature": 0.4,
        "max_tokens": int(os.environ.get("REASONING_MAX_TOKENS", "2048")),
    },
}

# ----------------------------------------------------------------------
# Vision: vLLM only accepts image inputs for a multimodal model. The
# default LLM_MODEL (Qwen2.5-7B-Instruct) is text-only, so vision_analyze
# degrades to a clear error unless LLM_MODEL is swapped for a VL variant
# (e.g. Qwen/Qwen2.5-VL-7B-Instruct) -- see README "Swapping in vision".
# ----------------------------------------------------------------------
VISION_CAPABLE = os.environ.get("VISION_CAPABLE", "0") == "1"

# ----------------------------------------------------------------------
# Image generation: FLUX.1-dev via diffusers, on GPU. Orthogonal to the
# chat LLM (a diffusion pipeline, not a chat-completions call) and to
# LangGraph -- ported unchanged from the vLLM/Ollama versions.
# ----------------------------------------------------------------------
FLUX_MODEL = os.environ.get("FLUX_MODEL", "black-forest-labs/FLUX.1-dev")
# Same allocated GPUs as vLLM (2/3) -- these are often already saturated by
# the shared vLLM instance above, so image generation may need
# FLUX_CPU_OFFLOAD=1 or a different FLUX_DEVICE depending on what's free at
# the time (`nvidia-smi`). generate_image's error handling already reports
# an actionable message on OOM -- see app/tools/write/generate_image.py.
FLUX_DEVICE = os.environ.get("FLUX_DEVICE", "cuda:2")
FLUX_CPU_OFFLOAD = os.environ.get("FLUX_CPU_OFFLOAD", "0") == "1"
FLUX_STEPS = int(os.environ.get("FLUX_STEPS", "50"))
FLUX_GUIDANCE = float(os.environ.get("FLUX_GUIDANCE", "3.5"))
FLUX_SIZE = int(os.environ.get("FLUX_SIZE", "512"))
FLUX_IMG2IMG_STRENGTH = float(os.environ.get("FLUX_IMG2IMG_STRENGTH", "0.75"))

EXEC_TIMEOUT = int(os.environ.get("CODE_EXEC_TIMEOUT", "15"))
MAX_FIX_ATTEMPTS = int(os.environ.get("CODE_MAX_FIX_ATTEMPTS", "2"))
IMAGE_EXTENSIONS = r"\.(png|jpe?g|webp|gif|bmp)"
IMAGE_OUT_DIR = Path(os.environ.get("IMAGE_OUT_DIR", str(DATA_DIR / "generated_images")))
IMAGE_OUT_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------
# Embeddings: local sentence-transformers model (fully local, independent
# of whichever chat model vLLM is serving).
# ----------------------------------------------------------------------
EMBED_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
EMBED_DEVICE = os.environ.get("EMBED_DEVICE", "cpu")
RAG_EMBED_BATCH_SIZE = int(os.environ.get("RAG_EMBED_BATCH_SIZE", "32"))
RAG_DOC_EXTENSIONS = {".pdf", ".docx", ".md", ".markdown", ".txt"}
UPLOAD_DIR = Path(os.environ.get("UPLOAD_DIR", str(DATA_DIR / "uploads")))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
ALLOWED_UPLOAD_EXT = RAG_DOC_EXTENSIONS | {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}

CHROMA_DIR = Path(os.environ.get("CHROMA_DIR", str(DATA_DIR / "chroma")))
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

# The classic 10-step RAG pipeline this demo implements end-to-end,
# reported to the UI as it runs (see app/agents/rag.py).
RAG_STEPS = [
    (1, "Offline", "Document collection"),
    (2, "Offline", "Preprocessing"),
    (3, "Offline", "Chunking"),
    (4, "Offline", "Embedding generation"),
    (5, "Offline", "Vector indexing"),
    (6, "Online", "User query"),
    (7, "Online", "Query embedding"),
    (8, "Online", "Retrieve relevant chunks"),
    (9, "Online", "Prompt augmentation"),
    (10, "Online", "LLM generates the final answer"),
]

# ----------------------------------------------------------------------
# Web search (Tavily). Optional -- unset TAVILY_API_KEY and the web_search
# tool reports that cleanly instead of erroring.
# ----------------------------------------------------------------------
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY", "")
WEB_SEARCH_TOP_K = int(os.environ.get("WEB_SEARCH_TOP_K", "5"))

# ----------------------------------------------------------------------
# Workflow state (SQLite) + conversation memory tuning
# ----------------------------------------------------------------------
STATE_DB_PATH = os.environ.get("STATE_DB_PATH", str(DATA_DIR / "state.db"))
RECENT_TURNS = int(os.environ.get("CHAT_RECENT_TURNS", "10"))
LONG_TERM_TOP_K = int(os.environ.get("CHAT_LONG_TERM_TOPK", "5"))
DOC_TOP_K = int(os.environ.get("CHAT_DOC_TOPK", "8"))
NOTES_TOP_K = int(os.environ.get("CHAT_NOTES_TOPK", "5"))

# ----------------------------------------------------------------------
# LangGraph checkpointing: durable state for every turn's graph run, keyed
# by thread_id=turn_id. This is what makes interrupt()/Command(resume=...)
# (the approval gate, see app/graph/nodes.py) survive a process restart --
# something the sibling project's in-memory-only approvals registry can't
# do. app/memory/state_store.py's `turns` table still exists alongside it
# as the queryable UI projection (current node, tool calls, status); the
# checkpointer is the resume mechanism, state_store is what GET /turns/{id}
# reads -- same split of responsibility as the sibling project's
# checkpointer-less approvals.py vs state_store.py.
# ----------------------------------------------------------------------
CHECKPOINT_DB_PATH = os.environ.get("CHECKPOINT_DB_PATH", str(DATA_DIR / "checkpoints.db"))

# ----------------------------------------------------------------------
# Tracing / evaluation
# ----------------------------------------------------------------------
TRACE_LOG_PATH = Path(os.environ.get("TRACE_LOG_PATH", str(DATA_DIR / "trace.jsonl")))

# LangSmith: off by default. Setting LANGSMITH_API_KEY (and optionally
# LANGSMITH_PROJECT) is enough to turn tracing on -- see app/tracing.py,
# which is imported once at process start (app/main.py) and does nothing
# if no key is present. No code changes needed either way.
LANGSMITH_API_KEY = os.environ.get("LANGSMITH_API_KEY", "")
LANGSMITH_PROJECT = os.environ.get("LANGSMITH_PROJECT", "langgraph-multi-agent-chat")
LANGSMITH_ENDPOINT = os.environ.get("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")

# ----------------------------------------------------------------------
# Approval gate
# ----------------------------------------------------------------------
# How long (seconds) an SSE turn will wait for a pending write action to be
# confirmed/denied via POST /approvals/{turn_id} before the turn times out.
APPROVAL_TIMEOUT_S = int(os.environ.get("APPROVAL_TIMEOUT_S", "600"))
