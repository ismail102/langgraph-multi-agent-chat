"""
Optional LangSmith tracing. Imported once at process start (app/main.py),
before any LangChain/LangGraph object is constructed -- LangSmith tracing
is switched on by environment variables that the SDK reads at call time,
so they must be set before the first chat model / graph invocation.

Off by default: with no LANGSMITH_API_KEY set, this module sets nothing
and every ChatOpenAI/graph call behaves exactly as if LangSmith didn't
exist. Set LANGSMITH_API_KEY (and optionally LANGSMITH_PROJECT) in .env
to start seeing traces at https://smith.langchain.com -- no other code
change required anywhere in the app.
"""

import os

from app.config import LANGSMITH_API_KEY, LANGSMITH_ENDPOINT, LANGSMITH_PROJECT


def init_tracing() -> bool:
    if not LANGSMITH_API_KEY:
        return False
    os.environ.setdefault("LANGSMITH_TRACING", "true")
    os.environ.setdefault("LANGSMITH_API_KEY", LANGSMITH_API_KEY)
    os.environ.setdefault("LANGSMITH_PROJECT", LANGSMITH_PROJECT)
    os.environ.setdefault("LANGSMITH_ENDPOINT", LANGSMITH_ENDPOINT)
    # Legacy env var names some langchain-core versions still check.
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    os.environ.setdefault("LANGCHAIN_API_KEY", LANGSMITH_API_KEY)
    os.environ.setdefault("LANGCHAIN_PROJECT", LANGSMITH_PROJECT)
    return True
