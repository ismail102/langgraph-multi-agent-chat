"""search_notes -- read-only, queries the local Chroma vector store for
notes previously saved via the save_note write tool (RAG over your own
saved notes)."""

from pydantic import BaseModel, Field

from app.config import NOTES_TOP_K
from app.memory.vector_store import query_notes
from app.tools.registry import ToolContext, ToolSpec, registry


class SearchNotesInput(BaseModel):
    query: str = Field(..., min_length=1, description="What to search for in saved notes.")
    top_k: int = Field(default=NOTES_TOP_K, ge=1, le=20)


class NoteResult(BaseModel):
    note_id: str
    content: str
    tags: list[str]
    score: float | None = None


class SearchNotesOutput(BaseModel):
    results: list[NoteResult]


async def _handler(args: SearchNotesInput, ctx: ToolContext) -> SearchNotesOutput:
    chunks = query_notes(args.query, args.top_k)
    results = [
        NoteResult(
            note_id=c.id, content=c.text,
            tags=[t for t in c.metadata.get("tags", "").split(",") if t],
            score=c.score,
        )
        for c in chunks
    ]
    ctx.log(f"Found {len(results)} matching note(s) for query {args.query!r}")
    return SearchNotesOutput(results=results)


registry.register(ToolSpec(
    name="search_notes",
    description="Search previously saved notes for content semantically relevant to a query.",
    input_model=SearchNotesInput,
    output_model=SearchNotesOutput,
    handler=_handler,
    is_write=False,
))
