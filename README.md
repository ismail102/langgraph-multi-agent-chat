# LangGraph Multi-Agent Chat

The same functionality as [`vllm-multi-agent-chat`](../vllm-multi-agent-chat)
(a planner routing to code/language/vision/image-generation/RAG/web-search
agents, conversation memory, document Q&A, a real human-in-the-loop approval
gate for write actions), rebuilt on **LangGraph** for orchestration and
**LangSmith** for tracing instead of a hand-rolled `asyncio` state machine.
Same local vLLM-served model, same tool contracts, same memory/state split —
what changed is *how the turn is driven*, not *what it does*.

100% local by default. No cloud LLM API calls, no external API keys required
to run the core system. `web_search` (Tavily) and `LANGSMITH_API_KEY`
(tracing) are the two opt-in exceptions — both degrade cleanly, unset.

## Quickstart

```bash
# 0. This project's own .venv uses --system-site-packages against the base
#    conda env for the heavy ML stack (torch/diffusers/chromadb/
#    sentence-transformers) that's already installed there, so it doesn't
#    re-download gigabytes of the same wheels the sibling project already
#    has. It only pip-installs what's actually new: LangGraph/LangSmith/
#    langchain-openai, python-docx, etc.
python3 -m venv --system-site-packages .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # edit if you want to change the model/ports/paths

# 1. Start vLLM. Defaults to :8001 / GPU 1 so it can run alongside the
#    sibling project's server (:8000) on the same machine. scripts/start_vllm.sh
#    reuses the sibling project's own vllm venv by default (see the script
#    for why) -- point VLLM_BIN at your own install if you'd rather not.
set -a; source .env; set +a
VLLM_BACKGROUND=1 scripts/start_vllm.sh
tail -f logs/vllm.log        # watch it come up (~1-2 min first time)
# scripts/stop_vllm.sh       # stop it later

# 2. Start the app.
set -a; source .env; set +a
uvicorn app.main:app --port 8090
# -> open http://localhost:8090
```

`pytest tests/` works without vLLM running at all — see [Tests](#tests).

## Why LangGraph here, concretely

- **Approval gate = `interrupt()`.** The sibling project suspends a turn on
  a hand-written `asyncio.Event` (`orchestrator/approvals.py`). Here,
  `approval_gate` (`app/graph/nodes.py`) is a one-line node that calls
  `interrupt(payload)`; `graph.ainvoke()` returns immediately with the
  payload in `result["__interrupt__"]`, and `Command(resume=approved)`
  (`app/graph/run.py`) continues execution from exactly that point.
- **Checkpointed, not just in-memory.** `AsyncSqliteSaver`
  (`app/graph/build.py`, `data/checkpoints.db`) persists every turn's graph
  state, keyed by `thread_id=turn_id`. A pending approval survives a process
  restart — the sibling project's in-memory-only registry can't do that.
  `app/memory/state_store.py`'s `turns` table still exists alongside it as
  the queryable UI projection (current node, tool calls, status); the
  checkpointer is the resume mechanism, state_store is what `GET
  /turns/{id}` reads.
- **Tracing is free.** Every model call goes through `langchain-openai`'s
  `ChatOpenAI` (`app/model/router.py`). Set `LANGSMITH_API_KEY` and every
  call/node/graph run is traced at smith.langchain.com — no instrumentation
  code anywhere else, see `app/tracing.py`.
- **Extension points stay one-line changes**, same spirit as the sibling
  project: a new model profile is an entry in `config.MODEL_PROFILES`; a new
  agent/route is a new node in `app/graph/nodes.py` + one entry in
  `ROUTE_TO_NODE` (`app/graph/nodes.py`) + one edge in `app/graph/build.py`.

## Model & serving

Default model: `Qwen/Qwen2.5-7B-Instruct` — one line to swap (`LLM_MODEL` in
`.env`). The app never talks to vLLM's raw HTTP API directly; it goes through
`langchain-openai`'s `ChatOpenAI` pointed at vLLM's OpenAI-compatible
endpoint (`app/model/router.py`), which is what makes LangSmith tracing
automatic.

`--tool-call-parser` is model-family-specific (see `scripts/start_vllm.sh`
for the lookup table) — re-check it if you swap `LLM_MODEL`.

### Changing the LLM later

Three ways, smallest to largest:

1. **Same profile shape, different model/GPU** — edit `LLM_MODEL` /
   `VLLM_BASE_URL` in `.env`. Nothing else changes.
2. **A second, smaller model for the `fast` profile** — set
   `FAST_LLM_BASE_URL`/`FAST_LLM_MODEL` in `.env` to point at a second vLLM
   instance. `config.MODEL_PROFILES` already supports this.
3. **A different provider entirely** for one profile (a hosted API, a
   non-OpenAI-compatible backend) — swap the `ChatOpenAI(...)` construction
   in `app/model/router.py`'s `_build_chat_model` for that provider's
   LangChain chat model. Every agent and node is written against
   `ModelCallResult`, not against `ChatOpenAI` directly, so nothing upstream
   of that one function needs to change.

### Vision / web search / embeddings

Identical to the sibling project — `VISION_CAPABLE=1` + a VL model,
`TAVILY_API_KEY` for web search, local `sentence-transformers` for
embeddings (`EMBED_DEVICE`/`EMBED_NUM_THREADS`). See its README for the full
rationale; nothing about these changed here.

## Adding a new agent

1. Write the agent function in `app/agents/` (or reuse an existing one).
2. Add a node in `app/graph/nodes.py` that calls it and returns
   `{"answer": ...}` (read-only) or, for a write action, a `prepare_*` node
   that sets `pending_tool`/`pending_args`/`pending_description` and routes
   to the existing shared `approval_gate`.
3. Register the node + wire its edges in `app/graph/build.py`.
4. If it's a new route the planner should be able to pick, add it to the
   `Route` literal and `PLANNER_SYSTEM` prompt in `app/agents/planner.py`,
   and add the route → node mapping in `nodes.ROUTE_TO_NODE`.

No orchestrator rewrite required — this is the concrete version of "add more
agents when needed" from the design brief.

## Architecture

```
app/
├── main.py                  FastAPI app, SSE endpoint, approval endpoints, LangGraph lifespan
├── config.py                All settings, env-var driven
├── tracing.py                Optional LangSmith wiring (no-op without an API key)
├── model/
│   ├── router.py                ModelRouter over langchain-openai's ChatOpenAI ("fast"/"reasoning")
│   └── parsing.py               extract_json/extract_code helpers (unchanged from the sibling project)
├── tools/                   Pydantic-contracted tool registry + approval gate (unchanged)
│   ├── registry.py
│   ├── read/                    get_current_time, search_notes, analyze_image, web_search
│   └── write/                   save_note, generate_image, execute_code
├── memory/                  Unchanged from the sibling project
│   ├── state_store.py           SQLite: per-turn workflow state (queryable UI projection)
│   ├── vector_store.py          Chroma: doc_chunks / notes / conv_memory collections
│   ├── embeddings.py, context.py, documents.py
├── agents/                  Agent-level logic (unchanged: still calls default_router.call_system_user)
│   ├── planner.py, checker.py, language.py, code.py, tester.py, image_gen.py, rag.py, web_search.py
└── graph/                   ORCHESTRATION — this is what LangGraph replaced
    ├── state.py                  TurnState TypedDict: what actually flows between nodes
    ├── nodes.py                  Every node function + the route/approval dispatch tables
    ├── build.py                  StateGraph construction, edges, AsyncSqliteSaver checkpointer
    ├── run.py                    run_turn(): SSE-driving loop, interrupt/Command(resume) handling
    └── approvals.py               asyncio.Event registry (same mechanism as the sibling project)
frontend/index.html          ChatGPT-style chat UI: streaming, approval cards, live agent trace panel
tests/                       Approval-gate + tool-contract tests (graph-level, not orchestrator-level)
```

### The graph

```
classify_intent ─┬─ prepare_code ────────┐
                  ├─ prepare_image_gen ───┼─ approval_gate ─┬─ execute_code_route ──────┐
                  ├─ prepare_save_note ───┘  (interrupt())  ├─ execute_image_gen_route ─┤
                  │                                          ├─ execute_save_note_route ─┤
                  ├─ run_vision ─────────────────────────────┤                           │
                  ├─ run_time ───────────────────────────────┤                           │
                  ├─ run_search_notes ───────────────────────┤                           ├─ respond ─ log ─ END
                  ├─ run_web_search ─────────────────────────┤                           │
                  ├─ run_language ───────────────────────────┤                           │
                  └─ run_rag ────────────────────────────────┴───────────────────────────┘
                                                               └─ approval_denied ─────────┘
```

Each per-route branch in the sibling project's `orchestrator/graph.py` (a
Python helper function like `_run_code`) is a small chain of LangGraph nodes
here instead. Read-only routes (vision/time/search_notes/web_search/
language/rag) skip the approval gate entirely, same as before.

## Chat interface

Single-page vanilla HTML/JS (`frontend/index.html`, no build step, no CDN
dependencies) — sidebar with conversation history, streaming SSE message
bubbles, a collapsible live agent-trace panel (current node, model calls,
tool calls, RAG step tracker), and inline approval cards with Approve/Deny
buttons for gated write actions. Consumes the exact same SSE event contract
as the sibling project (`GET /stream`), so both projects' UIs behave
identically even though one drives a hand-rolled state machine and the
other drives a LangGraph graph.

## Tests

```bash
pytest tests/
```

No vLLM or GPU required — model calls and embeddings are mocked (see
`tests/conftest.py`, which also compiles the graph with an in-memory
`MemorySaver` checkpointer instead of `AsyncSqliteSaver`). Same coverage as
the sibling project: every tool's Pydantic contract, the read/write split,
and the approval gate end-to-end (confirm executes and is observable
afterward; deny means the tool never ran; a free-text "yes" in the query
never substitutes for a real `POST /approvals/{turn_id}`) — just exercised
through `interrupt()`/`Command(resume=...)` instead of a bare `asyncio.Event`.

## Known gaps vs. the sibling project

- The `evals/` harness (scenario runner + adversarial tool-injection test)
  wasn't ported in this pass — `tests/` covers the same approval-gate and
  tool-contract properties, just not the broader scenario suite.

## Project structure

```
langgraph-multi-agent-chat/
├── app/                # see Architecture above
├── frontend/
├── scripts/start_vllm.sh, stop_vllm.sh
├── tests/
├── .env.example
├── requirements.txt
└── README.md
```
