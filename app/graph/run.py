"""
run_turn: drives one turn's graph run end to end, pushing UI events onto
`events` as it goes -- same signature and event contract as the sibling
project's orchestrator/graph.py `run_turn`, so app/main.py needed almost
no changes to adopt it. Never raises: any failure becomes a `final` event
so the SSE stream always terminates cleanly.

The interrupt/resume loop here is the graph-level equivalent of the
sibling project's `_request_approval`: `graph.ainvoke` returns as soon as
a node calls `interrupt()` (see app/graph/nodes.py's approval_gate), with
the interrupt payload in `result["__interrupt__"]`. This function informs
the UI, awaits the same asyncio.Event-based approvals registry the
sibling project uses (app/graph/approvals.py), then resumes the graph
with `Command(resume=approved)` -- LangGraph reconstructs the paused node
from its checkpoint and continues.
"""

from __future__ import annotations

import asyncio
import uuid

from langgraph.types import Command

from app.config import APPROVAL_TIMEOUT_S
from app.graph import approvals
from app.logging.trace import log_event
from app.memory import state_store

_graph = None  # set once at app startup by set_graph(), see app/main.py


def set_graph(graph) -> None:
    global _graph
    _graph = graph


async def run_turn(
    query: str, conversation_id: str, file_path: str | None, events: asyncio.Queue,
) -> None:
    try:
        turn_id = state_store.create_turn(conversation_id, query)
    except Exception as e:
        turn_id = uuid.uuid4().hex
        events.put_nowait({"type": "turn", "turn_id": turn_id})
        events.put_nowait({"type": "final", "turn_id": turn_id,
                           "answer": f"System error: could not start turn ({e})"})
        return
    events.put_nowait({"type": "turn", "turn_id": turn_id})

    def log(agent: str, message: str, step: int | None = None) -> None:
        payload = {"type": "log", "agent": agent, "message": message}
        if step is not None:
            payload["step"] = step
        events.put_nowait(payload)

    def step_cb(n: int, phase: str, description: str, status: str) -> None:
        events.put_nowait({"type": "rag_step", "step": n, "phase": phase,
                           "description": description, "status": status})

    def set_node(node: str) -> None:
        state_store.set_turn_node(turn_id, node)
        events.put_nowait({"type": "node", "turn_id": turn_id, "node": node})

    log_event(turn_id, "receive", type="turn_start", conversation_id=conversation_id,
              query=query, has_file=bool(file_path))

    config = {"configurable": {"thread_id": turn_id, "log": log, "set_node": set_node, "step_cb": step_cb}}
    initial_state = {
        "query": query, "conversation_id": conversation_id or "",
        "file_path": file_path, "turn_id": turn_id,
    }

    final = ""
    try:
        result = await _graph.ainvoke(initial_state, config=config)
        while "__interrupt__" in result:
            approved = await _request_approval(turn_id, result["__interrupt__"][0].value, log, events)
            result = await _graph.ainvoke(Command(resume=approved), config=config)
        final = result.get("answer", "")
    except Exception as e:
        final = f"System error: {e}"
        state_store.finish_turn(turn_id, "error", final)
        log_event(turn_id, "log", type="turn_error", error=str(e))

    set_node("log")
    events.put_nowait({"type": "final", "turn_id": turn_id, "answer": final})


async def _request_approval(turn_id: str, payload: dict, log, events: asyncio.Queue) -> bool:
    tool, args, description = payload["tool"], payload["args"], payload["description"]
    state_store.set_pending_approval(turn_id, tool, args)
    pending = approvals.register(turn_id)
    events.put_nowait({
        "type": "action_proposal", "turn_id": turn_id, "tool": tool,
        "args": args, "description": description,
    })
    log("approval_gate", f"Waiting for confirmation: {description}")
    log_event(turn_id, "approval_gate", type="approval_requested", tool=tool, args=args)

    approved = False
    try:
        await asyncio.wait_for(pending.event.wait(), timeout=APPROVAL_TIMEOUT_S)
        approved = bool(pending.approved)
    except asyncio.TimeoutError:
        log("approval_gate", "Approval timed out — treating as denied")
    finally:
        state_store.resolve_approval(turn_id, approved)
        approvals.discard(turn_id)

    log("approval_gate", "Confirmed ✓" if approved else "Denied ✗")
    log_event(turn_id, "approval_gate", type="approval_resolved", tool=tool, approved=approved)
    return approved
