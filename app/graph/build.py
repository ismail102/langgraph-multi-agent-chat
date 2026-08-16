"""
Compiles the TurnState graph. The graph shape mirrors the sibling
project's per-route helper functions in orchestrator/graph.py, just
expressed as nodes + conditional edges instead of nested `if`s:

    classify_intent --route_selector-->  prepare_code / prepare_image_gen
                                          / prepare_save_note  --> approval_gate
                                          --approval_selector--> execute_* or approval_denied
                     `-->  run_vision / run_time / run_search_notes
                           / run_web_search / run_language / run_rag  (no gate)

    (everything) --> respond --> log --> END

A checkpointer is required to compile with `interrupt()`-using nodes at
all -- it's what makes Command(resume=...) able to find its way back into
approval_gate's paused state. AsyncSqliteSaver persists that to
CHECKPOINT_DB_PATH, so an in-flight approval survives a process restart
(the sibling project's in-memory-only approvals registry can't do that).
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph

from app.config import CHECKPOINT_DB_PATH
from app.graph import nodes
from app.graph.state import TurnState

_APPROVAL_TARGETS = {name: name for name in set(nodes.EXECUTE_NODE_FOR_TOOL.values()) | {"approval_denied"}}
_ROUTE_TARGETS = {name: name for name in nodes.ROUTE_TO_NODE.values()}

_CONVERGE_TO_RESPOND = [
    "execute_code_route", "execute_image_gen_route", "execute_save_note_route", "approval_denied",
    "run_vision", "run_time", "run_search_notes", "run_web_search", "run_language", "run_rag",
]


def _build_state_graph() -> StateGraph:
    g = StateGraph(TurnState)

    g.add_node("classify_intent", nodes.classify_intent)
    g.add_node("prepare_code", nodes.prepare_code)
    g.add_node("prepare_image_gen", nodes.prepare_image_gen)
    g.add_node("prepare_save_note", nodes.prepare_save_note)
    g.add_node("approval_gate", nodes.approval_gate)
    g.add_node("approval_denied", nodes.approval_denied)
    g.add_node("execute_code_route", nodes.execute_code_route)
    g.add_node("execute_image_gen_route", nodes.execute_image_gen_route)
    g.add_node("execute_save_note_route", nodes.execute_save_note_route)
    g.add_node("run_vision", nodes.run_vision)
    g.add_node("run_time", nodes.run_time)
    g.add_node("run_search_notes", nodes.run_search_notes)
    g.add_node("run_web_search", nodes.run_web_search)
    g.add_node("run_language", nodes.run_language)
    g.add_node("run_rag", nodes.run_rag)
    g.add_node("respond", nodes.respond)
    g.add_node("log", nodes.log_node)

    g.add_edge(START, "classify_intent")
    g.add_conditional_edges("classify_intent", nodes.route_selector, _ROUTE_TARGETS)

    for prep in ("prepare_code", "prepare_image_gen", "prepare_save_note"):
        g.add_edge(prep, "approval_gate")
    g.add_conditional_edges("approval_gate", nodes.approval_selector, _APPROVAL_TARGETS)

    for n in _CONVERGE_TO_RESPOND:
        g.add_edge(n, "respond")

    g.add_edge("respond", "log")
    g.add_edge("log", END)
    return g


@asynccontextmanager
async def compiled_graph():
    """Async context manager yielding a compiled graph backed by a live
    AsyncSqliteSaver connection -- open once for the app's lifetime (see
    app/main.py's lifespan), not per-request."""
    async with AsyncSqliteSaver.from_conn_string(CHECKPOINT_DB_PATH) as checkpointer:
        yield _build_state_graph().compile(checkpointer=checkpointer)
