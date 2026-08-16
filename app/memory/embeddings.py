"""
Local embedding backend (sentence-transformers): fully local, and
independent of whichever chat model vLLM is currently serving, so
swapping LLM_MODEL never invalidates the vector store. See config.py for
why this isn't routed through vLLM itself (a second vLLM instance in
--task embed mode is a documented, swappable alternative -- see README).
"""

import os
import threading

from app.config import EMBED_DEVICE, EMBED_MODEL

_model = None
_lock = threading.Lock()

# On CPU, PyTorch defaults to one thread per core. On a many-core box that
# causes thread-scheduling overhead that dwarfs the actual matmul work for
# a small encoder model -- a single embed call can go from <1s to 8s+.
# Capping this is what makes EMBED_DEVICE=cpu practical; irrelevant when
# EMBED_DEVICE is a cuda device.
_CPU_THREADS = int(os.environ.get("EMBED_NUM_THREADS", str(min(8, os.cpu_count() or 4))))


def _get_model():
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                import torch
                from sentence_transformers import SentenceTransformer

                if EMBED_DEVICE == "cpu":
                    torch.set_num_threads(_CPU_THREADS)
                _model = SentenceTransformer(EMBED_MODEL, device=EMBED_DEVICE)
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    model = _get_model()
    vectors = model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
    return vectors.tolist()
