"""web_search agent: runs the web_search tool and synthesizes a grounded,
cited answer from the results. Also exposed as `fetch_web_results`, the
piece other answer-synthesis agents (language, rag) reuse to fold live web
context in alongside their own retrieval when the planner's
`needs_web_search` flag is set -- see app/agents/planner.py and
orchestrator/graph.py."""

from app.config import WEB_SEARCH_TOP_K
from app.memory.context import WebResult
from app.model.router import default_router
from app.tools import registry

WEB_SEARCH_SYSTEM_PREFIX = (
    "You are a research assistant. Answer the user's question using the web search "
    "results below, which may be more current than your training data. Cite sources "
    "inline as [n] matching the numbered list. If the results don't answer the "
    "question, say so plainly instead of guessing.\n\nWeb search results:\n"
)

NO_RESULTS_SYSTEM = (
    "You are a helpful assistant. Web search was unavailable or returned nothing; "
    "answer from your own knowledge and note that the information may not be current."
)


async def fetch_web_results(query: str, turn_id: str, log, top_k: int = WEB_SEARCH_TOP_K) -> list[WebResult]:
    """Runs the web_search tool and returns typed results. Never raises --
    a failed or unconfigured search just yields an empty list, so callers
    can fold it into a MemoryContext unconditionally."""
    output, ok, _ = await registry.call(
        "web_search", {"query": query, "top_k": top_k}, turn_id=turn_id,
        log=lambda m: log("web_search", m),
    )
    if not ok:
        log("web_search", f"Web search failed: {output.message}")
        return []
    if output.note:
        log("web_search", output.note)
    return [WebResult(title=r.title, url=r.url, snippet=r.snippet) for r in output.results]


def _format_results(results: list[WebResult]) -> str:
    lines = [f"[{i + 1}] {r.title} ({r.url})\n{r.snippet}" for i, r in enumerate(results)]
    return "\n\n".join(lines)


async def run_web_search_agent(query: str, turn_id: str, log) -> str:
    """Standalone path: the entire request is 'search the web and tell me',
    with no other specialist involved (planner route == 'web_search')."""
    log("web_search", "Searching the web...")
    results = await fetch_web_results(query, turn_id, log)
    if not results:
        log("web_search", "No web results -- falling back to the model's own knowledge")
        result = await default_router.call_system_user(
            "reasoning", NO_RESULTS_SYSTEM, query, turn_id=turn_id, node="respond")
        return result.content

    system = WEB_SEARCH_SYSTEM_PREFIX + _format_results(results)
    result = await default_router.call_system_user("reasoning", system, query, turn_id=turn_id, node="respond")
    log("web_search", "Answer synthesized from web results")
    sources = "\n".join(f"[{i + 1}] {r.url}" for i, r in enumerate(results))
    return f"{result.content}\n\nSources:\n{sources}"
