"""language agent: summary / paraphrase / explanation / Q&A -- the default
path for anything without a dedicated tool. Uses the "reasoning" profile:
final response synthesis is one of the two steps the spec calls out as
genuinely needing the larger token budget."""

from app.memory.context import MemoryContext, format_memory_context
from app.model.router import default_router

LANGUAGE_SYSTEM = """You are a language specialist. Determine what the user wants
(summary, paraphrase, explanation, or answer to a question) and do it directly.
Be accurate and concise. If you don't know an answer, say so."""


async def language_answer(query: str, memory_context: MemoryContext | None, turn_id: str, log) -> str:
    log("language", "Answering...")
    system = LANGUAGE_SYSTEM
    if memory_context and not memory_context.is_empty():
        system += ("\n\nUse the conversation history and document excerpts below for context "
                  "if relevant to the current question; ignore them if they aren't.\n\n"
                  + format_memory_context(memory_context))
    result = await default_router.call_system_user("reasoning", system, query, turn_id=turn_id, node="respond")
    log("language", "Response ready")
    answer = result.content
    if memory_context and memory_context.web_results:
        sources = "\n".join(f"[{i + 1}] {r.url}" for i, r in enumerate(memory_context.web_results))
        answer += f"\n\nSources:\n{sources}"
    return answer
