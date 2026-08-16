"""
TurnState: the data that actually flows between graph nodes for one turn.

Deliberately thin -- things a node can recompute locally (e.g. a
MemoryContext built fresh inside run_language/run_rag) never go in here.
Runtime-only objects that can't be checkpointed (the SSE event queue, log
callbacks) never go in state either -- they're passed per-invocation via
`config["configurable"]`, LangGraph's documented way to inject
non-serializable dependencies into nodes without persisting them (see
app/graph/build.py's `node_config`).
"""

from __future__ import annotations

from typing import TypedDict


class TurnState(TypedDict, total=False):
    # Set once at the start of the turn.
    query: str
    conversation_id: str
    file_path: str | None
    turn_id: str

    # Set by classify_intent.
    route: str
    needs_web_search: bool
    reference_image_path: str | None  # image_gen from an attached reference photo
    image_path: str | None            # vision on an attached/referenced image
    rag_file_path: str | None         # rag on an attached document

    # Set by a prepare_* node, consumed by approval_gate.
    pending_tool: str
    pending_args: dict
    pending_description: str

    # Set by approval_gate.
    approved: bool

    # Set by whichever route/execute node produces the answer.
    answer: str
