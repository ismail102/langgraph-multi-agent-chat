"""
FastAPI app: chat UI backend with SSE streaming, a live trace panel feed,
and the approval-gate confirm/deny endpoints -- functionally the same
contract as the sibling vllm-multi-agent-chat project's app/main.py, just
driving a LangGraph graph (app/graph/) instead of a hand-rolled asyncio
state machine.

Run (vLLM already occupies :8000 for the sibling project, so this one
defaults to :8001; the app itself defaults to :8090):
    scripts/start_vllm.sh &                          # vLLM on :8001
    uvicorn app.main:app --port 8090                 # this app on :8090
    # then open http://localhost:8090
"""

import asyncio
import json
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

# Must run before any ChatOpenAI/graph object is constructed -- see
# app/tracing.py. A no-op unless LANGSMITH_API_KEY is set.
from app.tracing import init_tracing

init_tracing()

from app.config import ALLOWED_UPLOAD_EXT, BASE_DIR, IMAGE_OUT_DIR, UPLOAD_DIR
from app.graph import run_turn, set_graph
from app.graph import approvals
from app.graph.build import compiled_graph
from app.logging.trace import get_turn_trace
from app.memory.state_store import (delete_conversation, ensure_conversation,
                                    get_all_conversations, get_conversation_messages,
                                    get_turn, init_db)
from app.memory.vector_store import delete_conv_memory

# Importing app.tools registers every tool (read + write) into the shared
# registry -- must happen before any request is served.
import app.tools  # noqa: F401

init_db()

FRONTEND_PATH = BASE_DIR / "frontend" / "index.html"
CONV_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")

# turn_id -> the asyncio.Task running that turn's run_turn(), so a separate
# POST /stream/{turn_id}/stop request (the UI's Stop button) can cancel
# generation immediately instead of waiting for the SSE connection to be
# noticed as dropped. Populated once the turn's "turn" event is seen, and
# always removed in stream()'s finally block.
STREAM_TASKS: dict[str, asyncio.Task] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # The AsyncSqliteSaver connection (and therefore the compiled graph)
    # lives for the whole process, not per-request -- opened once here,
    # closed on shutdown.
    async with compiled_graph() as graph:
        set_graph(graph)
        yield


app = FastAPI(title="Agentic Chat (LangGraph + vLLM)", lifespan=lifespan)


def _resolve_upload_path(file_param: str | None) -> Path | None:
    """Map a client-supplied 'file' query param to a real path inside
    UPLOAD_DIR only (no path traversal: only the basename is used)."""
    if not file_param:
        return None
    candidate = (UPLOAD_DIR / Path(file_param).name).resolve()
    if UPLOAD_DIR.resolve() not in candidate.parents or not candidate.is_file():
        return None
    return candidate


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return FRONTEND_PATH.read_text(encoding="utf-8")


@app.post("/upload")
async def upload(file: UploadFile):
    if not file.filename:
        return JSONResponse({"error": "No file provided"}, status_code=400)
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXT:
        return JSONResponse({"error": f"Unsupported file type: {ext}"}, status_code=400)
    safe_name = f"{uuid.uuid4().hex}{ext}"
    dest = UPLOAD_DIR / safe_name
    dest.write_bytes(await file.read())
    return {"path": str(dest), "name": file.filename}


@app.get("/stream")
async def stream(request: Request, q: str = "", file: str = "", conv: str = ""):
    query = q.strip()
    uploaded_path = _resolve_upload_path(file.strip())

    conversation_id = conv.strip()
    if not CONV_ID_RE.match(conversation_id or ""):
        conversation_id = uuid.uuid4().hex
    ensure_conversation(conversation_id)

    async def generate():
        events: asyncio.Queue = asyncio.Queue()
        yield f"data: {json.dumps({'type': 'conversation', 'id': conversation_id})}\n\n"

        task = asyncio.create_task(run_turn(
            query, conversation_id, str(uploaded_path) if uploaded_path else None, events))

        turn_id = None
        traced = 0  # how many of this turn's trace_log events have already been forwarded

        def new_trace_events():
            nonlocal traced
            if not turn_id:
                return []
            all_events = get_turn_trace(turn_id)
            fresh, traced = all_events[traced:], len(all_events)
            return fresh

        def render(event):
            # Model-call / tool-call / routing / memory-recall detail lives
            # in the structured trace log (app/logging/trace.py), not the
            # coarser UI event queue -- surface it here so the trace panel
            # shows model profile and tool args/results live, not just node
            # transitions. Forwarded as-is: each trace event's own `type`
            # (model_call, tool_call, routing_decision, ...) is what the
            # frontend dispatches on.
            nonlocal turn_id
            if event["type"] == "turn":
                turn_id = event["turn_id"]
                STREAM_TASKS[turn_id] = task
            for trace_ev in new_trace_events():
                yield f"data: {json.dumps(trace_ev)}\n\n"
            yield f"data: {json.dumps(event)}\n\n"

        try:
            while True:
                if await request.is_disconnected():
                    task.cancel()
                    break

                get_event = asyncio.ensure_future(events.get())
                done, _ = await asyncio.wait(
                    {get_event, task}, timeout=15, return_when=asyncio.FIRST_COMPLETED)

                if get_event in done:
                    event = get_event.result()
                    for chunk in render(event):
                        yield chunk
                    if event["type"] == "final":
                        break
                    continue

                get_event.cancel()
                if not task.done():
                    yield ": keep-alive\n\n"
                    continue

                # The turn's task finished (normally, cancelled via the Stop
                # button, or errored) without its "final" event having been
                # observed yet -- drain whatever is already queued before
                # deciding this is an unannounced stop.
                stopped_by_task = True
                while not events.empty():
                    event = events.get_nowait()
                    for chunk in render(event):
                        yield chunk
                    if event["type"] == "final":
                        stopped_by_task = False
                        break
                if stopped_by_task:
                    reason = "Generation stopped." if task.cancelled() else f"System error: {task.exception()}"
                    yield f"data: {json.dumps({'type': 'final', 'turn_id': turn_id, 'answer': reason})}\n\n"
                break
        finally:
            if turn_id:
                STREAM_TASKS.pop(turn_id, None)
            if not task.done():
                task.cancel()

    return StreamingResponse(generate(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/stream/{turn_id}/stop")
async def stop_stream(turn_id: str):
    """Cancel an in-flight turn's generation -- the UI's Stop button. Looks
    the task up in STREAM_TASKS (populated by stream() from the turn's
    'turn' event) rather than relying on the client disconnecting, so
    generation stops immediately even though the SSE connection stays open
    to deliver the resulting 'Generation stopped.' final event."""
    task = STREAM_TASKS.get(turn_id)
    if task is None or task.done():
        return JSONResponse({"error": "No active generation for this turn"}, status_code=404)
    task.cancel()
    return {"ok": True, "turn_id": turn_id, "stopped": True}


@app.post("/approvals/{turn_id}")
async def resolve_approval(turn_id: str, request: Request):
    body = await request.json()
    approved = bool(body.get("approved"))
    ok = approvals.resolve(turn_id, approved)
    if not ok:
        return JSONResponse({"error": "No pending approval for this turn (already resolved or expired)"},
                            status_code=404)
    return {"ok": True, "turn_id": turn_id, "approved": approved}


@app.get("/turns/{turn_id}")
async def turn_state(turn_id: str):
    """Queryable workflow state for an in-flight or completed turn -- the
    current node, tool calls made, and confirmation status. Backs the
    trace panel's ability to show where a turn is right now."""
    turn = get_turn(turn_id)
    if turn is None:
        return JSONResponse({"error": "Unknown turn_id"}, status_code=404)
    return turn


@app.get("/turns/{turn_id}/trace")
async def turn_trace(turn_id: str):
    return {"turn_id": turn_id, "events": get_turn_trace(turn_id)}


@app.get("/conversations")
async def list_conversations():
    return {"conversations": get_all_conversations()}


@app.get("/conversations/{conversation_id}/messages")
async def conversation_messages(conversation_id: str):
    if not CONV_ID_RE.match(conversation_id):
        return JSONResponse({"error": "invalid conversation id"}, status_code=400)
    return {"messages": get_conversation_messages(conversation_id)}


@app.delete("/conversations/{conversation_id}")
async def remove_conversation(conversation_id: str):
    if not CONV_ID_RE.match(conversation_id):
        return JSONResponse({"error": "invalid conversation id"}, status_code=400)
    existed = delete_conversation(conversation_id)
    if not existed:
        return JSONResponse({"error": "Unknown conversation"}, status_code=404)
    delete_conv_memory(conversation_id)
    return {"ok": True, "id": conversation_id}


@app.get("/images/{filename}")
async def serve_image(filename: str):
    file_path = (IMAGE_OUT_DIR / Path(filename).name).resolve()
    if IMAGE_OUT_DIR.resolve() not in file_path.parents or not file_path.is_file():
        return JSONResponse({"error": "Not found"}, status_code=404)
    return FileResponse(file_path)
