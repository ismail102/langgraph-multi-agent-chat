"""
In-memory registry of pending write-action approvals. The graph pauses at
`interrupt()` inside the approval_gate node (see app/graph/nodes.py);
run_turn (app/graph/run.py) observes that pause, registers a
PendingApproval here, and awaits its asyncio.Event. POST /approvals/{turn_id}
(app/main.py) resolves it from a separate request, which is what lets one
HTTP connection (the confirm/deny click) resume a coroutine suspended on
another (the in-flight SSE turn) -- same mechanism as the sibling
vllm-multi-agent-chat project.

This registry is just the wake-up mechanism, not the source of truth for
whether/what is pending: LangGraph's checkpointer (see app/graph/build.py)
durably records the interrupt itself, so even if this process restarted
mid-approval, `graph.aget_state(config)` would still show the pending
interrupt -- this module only has to survive for the lifetime of the
asyncio task awaiting it.
"""

import asyncio


class PendingApproval:
    def __init__(self) -> None:
        self.event = asyncio.Event()
        self.approved: bool | None = None


_pending: dict[str, PendingApproval] = {}


def register(turn_id: str) -> PendingApproval:
    pending = PendingApproval()
    _pending[turn_id] = pending
    return pending


def resolve(turn_id: str, approved: bool) -> bool:
    pending = _pending.get(turn_id)
    if pending is None:
        return False
    pending.approved = approved
    pending.event.set()
    return True


def discard(turn_id: str) -> None:
    _pending.pop(turn_id, None)


def has_pending(turn_id: str) -> bool:
    return turn_id in _pending
