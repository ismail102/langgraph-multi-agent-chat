"""
Persistent Chroma vector store: the system's long-term memory. Three
logical collections keep concerns separate even though they share one
Chroma client:

  doc_chunks   -- chunks of documents uploaded for RAG (app/agents/rag.py)
  notes        -- notes saved via the save_note write tool
  conv_memory  -- embedded past turns, for long-term semantic recall

Only queried when a step actually needs semantic recall (the
retrieve_context orchestrator node), never dumped wholesale into every
prompt. Workflow state (current node, tool calls, confirmation status)
lives separately in SQLite -- see app/memory/state_store.py.
"""

import threading

import chromadb
from chromadb.config import Settings
from pydantic import BaseModel

from app.config import CHROMA_DIR
from app.memory.embeddings import embed_texts

# anonymized_telemetry=False avoids a noisy posthog/chromadb version-mismatch
# log line this environment's installed chromadb otherwise emits every call.
_client = chromadb.PersistentClient(path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False))
_lock = threading.Lock()

_doc_chunks = _client.get_or_create_collection("doc_chunks", metadata={"hnsw:space": "cosine"})
_notes = _client.get_or_create_collection("notes", metadata={"hnsw:space": "cosine"})
_conv_memory = _client.get_or_create_collection("conv_memory", metadata={"hnsw:space": "cosine"})


class RetrievedChunk(BaseModel):
    id: str
    text: str
    metadata: dict
    score: float | None = None


def _to_chunks(result) -> list[RetrievedChunk]:
    ids = result["ids"][0]
    docs = result["documents"][0]
    metas = result["metadatas"][0]
    dists = result.get("distances") or [[None] * len(ids)]
    return [
        RetrievedChunk(id=i, text=d, metadata=m, score=(1 - dist) if dist is not None else None)
        for i, d, m, dist in zip(ids, docs, metas, dists[0])
    ]


# --- doc_chunks: RAG document indexing ---------------------------------


def get_doc_index_meta(file_path: str) -> dict | None:
    with _lock:
        result = _doc_chunks.get(where={"file_path": file_path}, include=["metadatas"])
    if not result["ids"]:
        return None
    return {"mtime": result["metadatas"][0]["mtime"], "chunk_count": len(result["ids"])}


def index_document(file_path: str, mtime: float, chunks: list[str]) -> None:
    embeddings = embed_texts(chunks)
    with _lock:
        _doc_chunks.delete(where={"file_path": file_path})
        _doc_chunks.add(
            ids=[f"{file_path}::{i}" for i in range(len(chunks))],
            embeddings=embeddings,
            documents=chunks,
            metadatas=[{"file_path": file_path, "mtime": mtime, "chunk_index": i} for i in range(len(chunks))],
        )


def query_doc_chunks(file_paths: list[str], query: str, top_k: int) -> list[RetrievedChunk]:
    if not file_paths:
        return []
    where = {"file_path": file_paths[0]} if len(file_paths) == 1 else {"file_path": {"$in": file_paths}}
    query_emb = embed_texts([query])[0]
    with _lock:
        available = len(_doc_chunks.get(where=where, include=[])["ids"])
        if available == 0:
            return []
        result = _doc_chunks.query(
            query_embeddings=[query_emb], n_results=min(top_k, available),
            where=where, include=["documents", "metadatas", "distances"],
        )
    return _to_chunks(result)


# --- notes: save_note (write) / search_notes (read) ---------------------


def save_note(note_id: str, content: str, tags: list[str], created_at: float) -> None:
    embedding = embed_texts([content])[0]
    with _lock:
        _notes.add(
            ids=[note_id], embeddings=[embedding], documents=[content],
            metadatas=[{"tags": ",".join(tags), "created_at": created_at}],
        )


def query_notes(query: str, top_k: int) -> list[RetrievedChunk]:
    with _lock:
        count = _notes.count()
        if count == 0:
            return []
        query_emb = embed_texts([query])[0]
        result = _notes.query(
            query_embeddings=[query_emb], n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"],
        )
    return _to_chunks(result)


# --- conv_memory: long-term semantic recall of past turns ---------------


def index_turn(turn_key: str, conversation_id: str, role: str, content: str, created_at: float) -> None:
    if not content:
        return
    embedding = embed_texts([content])[0]
    with _lock:
        _conv_memory.add(
            ids=[turn_key], embeddings=[embedding], documents=[content],
            metadatas=[{"conversation_id": conversation_id, "role": role, "created_at": created_at}],
        )


def delete_conv_memory(conversation_id: str) -> None:
    with _lock:
        _conv_memory.delete(where={"conversation_id": conversation_id})


def query_conv_memory(
    conversation_id: str, query: str, top_k: int, exclude_ids: set[str] | None = None
) -> list[RetrievedChunk]:
    where = {"conversation_id": conversation_id}
    exclude_ids = exclude_ids or set()
    with _lock:
        available = len(_conv_memory.get(where=where, include=[])["ids"])
        if available == 0:
            return []
        query_emb = embed_texts([query])[0]
        result = _conv_memory.query(
            query_embeddings=[query_emb], n_results=min(top_k + len(exclude_ids), available),
            where=where, include=["documents", "metadatas", "distances"],
        )
    chunks = [c for c in _to_chunks(result) if c.id not in exclude_ids]
    return chunks[:top_k]
