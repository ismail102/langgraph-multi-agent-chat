"""web_search -- read-only, queries the Tavily search API for information
more current than the served model's training data. Optional: without
TAVILY_API_KEY configured, reports that cleanly instead of erroring (same
degrade-gracefully pattern as analyze_image/VISION_CAPABLE)."""

import httpx
from pydantic import BaseModel, Field

from app.config import TAVILY_API_KEY, WEB_SEARCH_TOP_K
from app.tools.registry import ToolContext, ToolSpec, registry

TAVILY_URL = "https://api.tavily.com/search"


class WebSearchInput(BaseModel):
    query: str = Field(..., min_length=1, description="What to search the web for.")
    top_k: int = Field(default=WEB_SEARCH_TOP_K, ge=1, le=10)


class WebSearchResult(BaseModel):
    title: str
    url: str
    snippet: str


class WebSearchOutput(BaseModel):
    results: list[WebSearchResult]
    note: str | None = None  # set when search was skipped/degraded, e.g. no API key


async def _handler(args: WebSearchInput, ctx: ToolContext) -> WebSearchOutput:
    if not TAVILY_API_KEY:
        ctx.log("No TAVILY_API_KEY configured, skipping web search")
        return WebSearchOutput(
            results=[],
            note="Web search isn't configured on this server (no TAVILY_API_KEY set) -- "
                 "set one in .env (see README) to enable it.",
        )

    ctx.log(f"Searching the web for {args.query!r}...")
    async with httpx.AsyncClient(timeout=20) as client:
        response = await client.post(TAVILY_URL, json={
            "api_key": TAVILY_API_KEY,
            "query": args.query,
            "max_results": args.top_k,
            "search_depth": "basic",
        })
        response.raise_for_status()
        data = response.json()

    results = [
        WebSearchResult(title=r.get("title", ""), url=r.get("url", ""), snippet=r.get("content", ""))
        for r in data.get("results", [])
    ]
    ctx.log(f"Found {len(results)} web result(s)")
    return WebSearchOutput(results=results)


registry.register(ToolSpec(
    name="web_search",
    description="Search the public web for information more current than the model's training data.",
    input_model=WebSearchInput,
    output_model=WebSearchOutput,
    handler=_handler,
    is_write=False,
))
