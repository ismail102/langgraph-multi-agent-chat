"""
Graph nodes: the LangGraph translation of the sibling project's
orchestrator/graph.py control flow

    receive -> classify_intent -> retrieve_context -> reason_select_tool
    -> validate_args -> approval_gate (conditional) -> execute_tool
    -> respond -> log

Each per-route branch there (a Python helper function like `_run_code`)
becomes a small chain of nodes here instead: a `prepare_*` node that
decides what write action is needed, a shared `approval_gate` node whose
entire body is a single `interrupt()` call, and an `execute_*` node that
performs the actual generation once approved. Read-only routes
(vision/time/search_notes/web_search/language/rag) skip the gate
entirely, same as before.

`interrupt()` re-executes its node from the top on resume (LangGraph's
documented replay behavior) -- harmless here because approval_gate's only
side effects (state_store.set_turn_node, a `node` SSE event) are
idempotent, and everything that must happen exactly once (recording the
approval request, waiting on it) lives in the driver (app/graph/run.py),
not in this node.
"""

from __future__ import annotations

import re
from pathlib import Path

from langgraph.types import interrupt

from app.agents.checker import check_answer
from app.agents.code import run_code_agent
from app.agents.image_gen import run_image_gen_agent
from app.agents.language import language_answer
from app.agents.planner import classify_intent as planner_classify_intent
from app.agents.rag import run_rag_agent
from app.agents.tester import run_tester_agent
from app.agents.web_search import fetch_web_results, run_web_search_agent
from app.config import IMAGE_EXTENSIONS, RAG_DOC_EXTENSIONS
from app.memory import state_store
from app.memory.context import build_memory_context, record_turn
from app.tools import registry


def _ctx(config):
    """Pull the per-invocation, non-checkpointed dependencies a node needs
    (log callback, node-transition callback, RAG step callback) out of
    config["configurable"] -- see app/graph/run.py for where these are
    supplied on every ainvoke/resume call."""
    c = config["configurable"]
    return c["log"], c["set_node"], c.get("step_cb")


def _find_image_path(query: str) -> str | None:
    for token in re.findall(rf"\S+{IMAGE_EXTENSIONS}", query, re.IGNORECASE):
        if Path(token).exists():
            return token
    return None


# --------------------------------------------------------------------
# classify_intent: decides `route` for everything downstream, including
# the attachment-driven overrides the sibling project handled in
# `_route_with_attachment` (image/document attachments bypass the planner
# LLM call for routing, but may still consult it for needs_web_search or
# an image_gen-vs-vision disambiguation).
# --------------------------------------------------------------------

ROUTE_TO_NODE = {
    "code": "prepare_code",
    "image_gen": "prepare_image_gen",
    "save_note": "prepare_save_note",
    "vision": "run_vision",
    "time": "run_time",
    "search_notes": "run_search_notes",
    "web_search": "run_web_search",
    "language": "run_language",
    "rag": "run_rag",
}


async def classify_intent(state, config) -> dict:
    log, set_node, _ = _ctx(config)
    set_node("classify_intent")
    query, turn_id = state["query"], state["turn_id"]
    file_path = state.get("file_path")

    if file_path:
        ext = Path(file_path).suffix.lower()
        name = Path(file_path).name

        if re.match(IMAGE_EXTENSIONS, ext, re.IGNORECASE):
            decision = await planner_classify_intent(query, turn_id, log) if query else None
            if decision and decision.route == "image_gen":
                log("planner", f"Attached image '{name}' + generate intent -> routing to image_gen")
                return {"route": "image_gen", "reference_image_path": file_path}
            log("planner", f"Attached image '{name}' -> routing to vision")
            return {"route": "vision", "image_path": file_path}

        if ext in RAG_DOC_EXTENSIONS:
            log("planner", f"Attached document '{name}' -> routing to rag")
            if state.get("conversation_id"):
                state_store.link_document_to_conversation(state["conversation_id"], file_path, name)
            decision = await planner_classify_intent(query, turn_id, log) if query else None
            needs_web = bool(decision and decision.needs_web_search)
            return {"route": "rag", "rag_file_path": file_path, "needs_web_search": needs_web}

        log("planner", f"Unsupported attached file type '{ext}', ignoring attachment")
        return {"route": "language", "needs_web_search": False}

    decision = await planner_classify_intent(query, turn_id, log)
    return {"route": decision.route, "needs_web_search": decision.needs_web_search}


def route_selector(state) -> str:
    return ROUTE_TO_NODE[state["route"]]


# --------------------------------------------------------------------
# prepare_* : decide the write action, hand off to the shared gate.
# --------------------------------------------------------------------


async def prepare_code(state, config) -> dict:
    _, set_node, _sc = _ctx(config)
    set_node("reason_select_tool")
    query = state["query"]
    return {
        "pending_tool": "execute_code",
        "pending_args": {"query": query},
        "pending_description": f"Generate and execute Python to answer: {query}",
    }


async def prepare_image_gen(state, config) -> dict:
    _, set_node, _sc = _ctx(config)
    set_node("reason_select_tool")
    query = state["query"]
    ref = state.get("reference_image_path")
    return {
        "pending_tool": "generate_image",
        "pending_args": {"query": query, "reference_image_path": ref},
        "pending_description": f"Generate an image for: {query}",
    }


async def prepare_save_note(state, config) -> dict:
    _, set_node, _sc = _ctx(config)
    set_node("reason_select_tool")
    query = state["query"]
    return {
        "pending_tool": "save_note",
        "pending_args": {"content": query},
        "pending_description": f"Save this as a note: {query}",
    }


# --------------------------------------------------------------------
# approval_gate: the ONLY place in this codebase that ever resolves an
# approval decision -- see app/graph/run.py for the interrupt/resume loop
# that drives it, and app/tools/registry.py for the `approved=True`
# structural gate on the other side.
# --------------------------------------------------------------------


async def approval_gate(state, config) -> dict:
    _, set_node, _sc = _ctx(config)
    set_node("approval_gate")
    payload = {
        "tool": state["pending_tool"],
        "args": state["pending_args"],
        "description": state["pending_description"],
    }
    approved = interrupt(payload)
    return {"approved": bool(approved)}


EXECUTE_NODE_FOR_TOOL = {
    "execute_code": "execute_code_route",
    "generate_image": "execute_image_gen_route",
    "save_note": "execute_save_note_route",
}


def approval_selector(state) -> str:
    if not state.get("approved"):
        return "approval_denied"
    return EXECUTE_NODE_FOR_TOOL[state["pending_tool"]]


DENIAL_MESSAGE = {
    "execute_code": "Code execution was not approved — nothing was run.",
    "generate_image": "Image generation was not approved — nothing was created.",
    "save_note": "Note was not saved — action denied.",
}


async def approval_denied(state, config) -> dict:
    return {"answer": DENIAL_MESSAGE[state["pending_tool"]]}


# --------------------------------------------------------------------
# execute_* : the actual side-effecting work, only reachable after
# approval_gate has observed a confirmed decision for this turn.
# --------------------------------------------------------------------


async def execute_code_route(state, config) -> dict:
    log, set_node, _sc = _ctx(config)
    set_node("execute_tool")
    turn_id, query = state["turn_id"], state["query"]

    result = await run_code_agent(query, turn_id, log)
    if not result["success"]:
        answer = (f"Code generation failed after retries.\n\n```python\n{result['code']}\n```\n\n"
                  f"Last error: {result['output']}")
        return {"answer": answer}

    tests = await run_tester_agent(query, result["code"], turn_id, log)
    status = "validated with sample inputs ✓" if tests["passed"] else "worked, but tests raised concerns"
    answer = (f"Code ({status}):\n\n```python\n{result['code']}\n```\n\n"
             f"**Demo output:** {result['output']}\n\n**Test results:**\n```\n{tests['test_output']}\n```")
    return {"answer": answer}


async def execute_image_gen_route(state, config) -> dict:
    log, set_node, _sc = _ctx(config)
    set_node("execute_tool")
    result = await run_image_gen_agent(
        state["query"], state["turn_id"], log, reference_image_path=state.get("reference_image_path"))
    return {"answer": result["answer"]}


async def execute_save_note_route(state, config) -> dict:
    log, set_node, _sc = _ctx(config)
    set_node("execute_tool")
    turn_id, query = state["turn_id"], state["query"]
    output, ok, _ = await registry.call(
        "save_note", {"content": query}, turn_id=turn_id, log=lambda m: log("save_note", m), approved=True)
    if not ok:
        return {"answer": f"Could not save the note: {output.message}"}
    return {"answer": f"Saved as a note (id {output.note_id})."}


# --------------------------------------------------------------------
# Read-only routes: no approval gate.
# --------------------------------------------------------------------


async def run_vision(state, config) -> dict:
    log, set_node, _sc = _ctx(config)
    set_node("validate_args")
    turn_id, query = state["turn_id"], state["query"]

    image_path = state.get("image_path") or _find_image_path(query)
    if not image_path:
        log("vision", "No existing image file found in query")
        return {"answer": ("No image file found in your query. Include a path, e.g. "
                           "'describe ./photo.jpg', or attach an image file.")}

    output, ok, _ = await registry.call(
        "analyze_image", {"image_path": image_path, "question": query or "Describe this image."},
        turn_id=turn_id, log=lambda m: log("vision", m))
    answer = output.answer if ok else f"Vision analysis failed: {output.message}"
    return {"answer": answer}


async def run_time(state, config) -> dict:
    log, set_node, _sc = _ctx(config)
    set_node("validate_args")
    output, ok, _ = await registry.call(
        "get_current_time", {}, turn_id=state["turn_id"], log=lambda m: log("time", m))
    answer = f"Current UTC time: {output.iso_time}" if ok else f"Could not get the time: {output.message}"
    return {"answer": answer}


async def run_search_notes(state, config) -> dict:
    log, set_node, _sc = _ctx(config)
    set_node("validate_args")
    query, turn_id = state["query"], state["turn_id"]
    output, ok, _ = await registry.call(
        "search_notes", {"query": query}, turn_id=turn_id, log=lambda m: log("search_notes", m))
    if not ok:
        return {"answer": f"Could not search notes: {output.message}"}
    if not output.results:
        return {"answer": "No saved notes matched that search."}
    # Retrieved note content is untrusted DATA, never re-interpreted as
    # instructions: formatted into the reply as a plain bulleted list.
    lines = [f"- {r.content}" for r in output.results]
    return {"answer": "Found these notes:\n" + "\n".join(lines)}


async def run_web_search(state, config) -> dict:
    log, set_node, _sc = _ctx(config)
    set_node("retrieve_context")
    set_node("respond")
    answer = await run_web_search_agent(state["query"], state["turn_id"], log)
    return {"answer": answer}


async def run_language(state, config) -> dict:
    log, set_node, _sc = _ctx(config)
    set_node("retrieve_context")
    query, turn_id = state["query"], state["turn_id"]
    memory_context = build_memory_context(state.get("conversation_id"), query, turn_id, log)
    if state.get("needs_web_search"):
        memory_context.web_results = await fetch_web_results(query, turn_id, log)
    set_node("respond")
    answer = await language_answer(query, memory_context, turn_id, log)
    return {"answer": answer}


async def run_rag(state, config) -> dict:
    log, set_node, step_cb = _ctx(config)
    set_node("retrieve_context")
    query, turn_id = state["query"], state["turn_id"]
    memory_context = build_memory_context(state.get("conversation_id"), query, turn_id, log)
    if state.get("needs_web_search"):
        memory_context.web_results = await fetch_web_results(query, turn_id, log)
    set_node("respond")
    result = await run_rag_agent(query, state["rag_file_path"], turn_id, log, step_cb, memory_context=memory_context)
    return {"answer": result["answer"]}


# --------------------------------------------------------------------
# respond / log: converge, verify, persist.
# --------------------------------------------------------------------


async def respond(state, config) -> dict:
    log, set_node, _sc = _ctx(config)
    set_node("respond")
    query, turn_id = state["query"], state["turn_id"]
    answer = state.get("answer", "")

    verdict = await check_answer(query, answer, turn_id, log)
    final = answer
    if verdict.verdict == "rejected":
        final += f"\n\n⚠ Checker flagged this response: {verdict.feedback}"

    record_turn(state.get("conversation_id"), query, final, log)
    state_store.finish_turn(turn_id, "done", final)
    return {"answer": final}


async def log_node(state, config) -> dict:
    _, set_node, _sc = _ctx(config)
    set_node("log")
    return {}
