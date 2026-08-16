"""RAG agent: the classic 10-step retrieval-augmented-generation pipeline
(config.RAG_STEPS), reporting each step via step_cb so the UI can render a
live progress tracker. Offline steps 1-5 are cached per file in the Chroma
doc_chunks collection; online steps 6-10 always run fresh for the new
query."""

import re
from pathlib import Path

from app.config import RAG_STEPS
from app.memory.context import MemoryContext, format_memory_context
from app.memory.documents import chunk_text, extract_text_from_file
from app.memory.vector_store import get_doc_index_meta, index_document, query_doc_chunks
from app.model.router import default_router

RAG_SYSTEM_PREFIX = ("You are a document Q&A assistant. Answer the user's question using ONLY "
                     "the context below, extracted from their uploaded file. If the answer isn't "
                     "in the context, say you don't know.\n\nContext:\n")


async def run_rag_agent(
    query: str, file_path: str, turn_id: str, log, step_cb,
    memory_context: MemoryContext | None = None,
) -> dict:
    def begin(n):
        num, phase, desc = RAG_STEPS[n - 1]
        step_cb(num, phase, desc, "active")

    def mark(n):
        num, phase, desc = RAG_STEPS[n - 1]
        step_cb(num, phase, desc, "done")

    def slog(n, msg):
        log("rag", msg, step=n)

    name = Path(file_path).name
    log("rag", f"Starting RAG pipeline for '{name}'")

    try:
        mtime = Path(file_path).stat().st_mtime
        cached = get_doc_index_meta(file_path)

        if cached and cached["mtime"] == mtime:
            log("rag", "Reusing cached index (offline steps already computed for this file)")
            for n in range(1, 6):
                begin(n)
                slog(n, "Cached from a previous upload of this file — reused as-is")
                mark(n)
            chunk_count = cached["chunk_count"]
        else:
            begin(1)
            slog(1, f"Collecting document '{name}'...")
            raw_text = extract_text_from_file(file_path)
            slog(1, f"Collected {len(raw_text)} characters of raw text")
            mark(1)

            begin(2)
            slog(2, "Normalizing whitespace and stripping the text...")
            clean_text = re.sub(r"\s+", " ", raw_text).strip()
            if not clean_text:
                raise RuntimeError("Document appears to be empty or unreadable")
            slog(2, f"Preprocessed down to {len(clean_text)} characters")
            mark(2)

            begin(3)
            slog(3, "Splitting document into overlapping chunks...")
            chunks = chunk_text(clean_text)
            slog(3, f"Created {len(chunks)} chunks")
            mark(3)

            begin(4)
            begin(5)  # indexing happens as part of the same embed-and-store call
            slog(4, f"Generating embeddings for {len(chunks)} chunks...")
            index_document(file_path, mtime, chunks)
            chunk_count = len(chunks)
            slog(4, f"All {len(chunks)} chunks embedded")
            mark(4)
            slog(5, f"Vector index built: {chunk_count} vectors indexed")
            mark(5)

        begin(6)
        slog(6, f"User query received: {query}")
        mark(6)

        begin(7)
        slog(7, "Embedding the query...")
        mark(7)  # actual embedding happens inside query_doc_chunks (step 8)

        begin(8)
        slog(8, "Scoring chunks by cosine similarity to the query...")
        top_chunks = query_doc_chunks([file_path], query, top_k=4)
        slog(8, f"Retrieved top {len(top_chunks)} of {chunk_count} chunks")
        mark(8)

        begin(9)
        slog(9, "Augmenting prompt with retrieved context...")
        context = "\n\n---\n\n".join(c.text for c in top_chunks)
        system = RAG_SYSTEM_PREFIX + context
        if memory_context and (memory_context.recent or memory_context.long_term or memory_context.web_results):
            conv_only = MemoryContext(recent=memory_context.recent, long_term=memory_context.long_term,
                                      web_results=memory_context.web_results)
            system += "\n\n" + format_memory_context(conv_only)
            extra = "conversation history" + (" and live web results" if memory_context.web_results else "")
            slog(9, f"Folded in {extra} alongside the document context")
        slog(9, f"Prompt augmented with {len(context)} characters of context")
        mark(9)

        begin(10)
        slog(10, "Generating final answer with the LLM...")
        result = await default_router.call_system_user("reasoning", system, query, turn_id=turn_id, node="respond")
        slog(10, "Answer generated")
        mark(10)

        log("rag", "RAG pipeline complete")
        answer = f"[Answer based on '{name}']\n\n{result.content}"
        if memory_context and memory_context.web_results:
            sources = "\n".join(f"[{i + 1}] {r.url}" for i, r in enumerate(memory_context.web_results))
            answer += f"\n\nSources:\n{sources}"
        return {"answer": answer}

    except Exception as e:
        err = str(e)
        log("rag", f"RAG pipeline failed: {err[:300]}")
        return {"answer": f"Could not answer from '{name}': {err[:300]}"}
