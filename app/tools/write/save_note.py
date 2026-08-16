"""save_note -- WRITE tool: persists a note into the long-term vector
store. Goes through the approval gate before it ever executes (see
app/tools/registry.py's `is_write` enforcement and
app/orchestrator/graph.py's approval_gate node)."""

import time
import uuid

from pydantic import BaseModel, Field

from app.memory.vector_store import save_note as store_note
from app.tools.registry import ToolContext, ToolSpec, registry


class SaveNoteInput(BaseModel):
    content: str = Field(..., min_length=1, description="The note text to save.")
    tags: list[str] = Field(default_factory=list)


class SaveNoteOutput(BaseModel):
    note_id: str
    saved_at: float


async def _handler(args: SaveNoteInput, ctx: ToolContext) -> SaveNoteOutput:
    note_id = uuid.uuid4().hex
    now = time.time()
    store_note(note_id, args.content, args.tags, now)
    ctx.log(f"Saved note {note_id} ({len(args.content)} chars, tags={args.tags})")
    return SaveNoteOutput(note_id=note_id, saved_at=now)


registry.register(ToolSpec(
    name="save_note",
    description="Save a note to long-term memory so it can be found later via search_notes.",
    input_model=SaveNoteInput,
    output_model=SaveNoteOutput,
    handler=_handler,
    is_write=True,
))
