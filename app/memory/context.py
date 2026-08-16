"""
Conversation memory context: recent turns (verbatim, from SQLite) + a
handful of semantically-relevant older messages and uploaded-document
chunks (from the Chroma vector store). Composed into the `system` half of
a model call; only built by orchestrator nodes that actually need it
(retrieve_context), never unconditionally on every turn.
"""

import time

from pydantic import BaseModel

from app.config import DOC_TOP_K, LONG_TERM_TOP_K, RECENT_TURNS
from app.logging.trace import log_event
from app.memory import state_store
from app.memory.vector_store import RetrievedChunk, index_turn, query_conv_memory, query_doc_chunks


class WebResult(BaseModel):
    title: str
    url: str
    snippet: str


class MemoryContext(BaseModel):
    recent: list[dict] = []
    long_term: list[RetrievedChunk] = []
    doc_chunks: list[RetrievedChunk] = []
    web_results: list[WebResult] = []

    def is_empty(self) -> bool:
        return not (self.recent or self.long_term or self.doc_chunks or self.web_results)


def build_memory_context(conversation_id: str | None, query: str, turn_id: str, log) -> MemoryContext:
    if not conversation_id:
        return MemoryContext()

    recent_rows = state_store.get_recent_messages(conversation_id, RECENT_TURNS)
    recent = [{"role": r["role"], "content": r["content"]} for r in recent_rows]
    log("memory", f"Loaded {len(recent)} recent message(s) (last {RECENT_TURNS} turns)")

    exclude_ids = {f"{conversation_id}:{r['id']}" for r in recent_rows}
    long_term = query_conv_memory(conversation_id, query, LONG_TERM_TOP_K, exclude_ids=exclude_ids)
    log("memory", f"Retrieved {len(long_term)} relevant past message(s) from long-term memory")

    doc_chunks: list[RetrievedChunk] = []
    docs = state_store.get_conversation_documents(conversation_id)
    if docs:
        file_paths = [file_path for file_path, _ in docs]
        doc_chunks = query_doc_chunks(file_paths, query, DOC_TOP_K)
        log("memory", f"Retrieved {len(doc_chunks)} document chunk(s) from {len(docs)} uploaded file(s)")

    log_event(turn_id, "retrieve_context", type="memory_recall", recent_count=len(recent),
              long_term_count=len(long_term), doc_chunk_count=len(doc_chunks))
    return MemoryContext(recent=recent, long_term=long_term, doc_chunks=doc_chunks)


def format_memory_context(context: MemoryContext) -> str:
    parts = []
    if context.recent:
        lines = [f"{r['role']}: {r['content']}" for r in context.recent]
        parts.append("Recent conversation turns:\n" + "\n".join(lines))
    if context.long_term:
        lines = [f"- ({c.metadata.get('role', '?')}) {c.text}" for c in context.long_term]
        parts.append("Other relevant messages from earlier in this conversation:\n" + "\n".join(lines))
    if context.doc_chunks:
        lines = [f"[{c.metadata.get('file_path', '?')}] {c.text}" for c in context.doc_chunks]
        parts.append("Relevant excerpts from documents uploaded in this conversation:\n\n"
                     + "\n\n".join(lines))
    if context.web_results:
        lines = [f"[{i + 1}] {r.title} ({r.url})\n{r.snippet}" for i, r in enumerate(context.web_results)]
        parts.append("Live web search results (may be more current than your training data):\n\n"
                     + "\n\n".join(lines))
    return "\n\n".join(parts)


def record_turn(conversation_id: str, query: str, answer: str, log) -> None:
    """Persist this turn (SQLite row + vector-store embedding) so future
    turns in the same conversation can recall it via build_memory_context.
    Never lets a storage/embedding failure break the visible chat response."""
    try:
        now = time.time()
        user_id = state_store.save_message(conversation_id, "user", query)
        assistant_id = state_store.save_message(conversation_id, "assistant", answer)
        if query:
            index_turn(f"{conversation_id}:{user_id}", conversation_id, "user", query, now)
        if answer:
            index_turn(f"{conversation_id}:{assistant_id}", conversation_id, "assistant", answer, now)
        log("memory", "Saved this turn to conversation history")
    except Exception as e:
        log("memory", f"Could not save this turn to conversation history: {e}")
