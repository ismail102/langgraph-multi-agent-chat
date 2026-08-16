"""classify_intent node: routes a query to one of the specialist paths.
Uses the "fast" model profile -- intent classification is exactly the
low-token-budget, low-temperature call that profile exists for."""

from typing import Literal

from pydantic import BaseModel

from app.logging.trace import log_event
from app.model.parsing import extract_json
from app.model.router import default_router

Route = Literal["code", "language", "vision", "image_gen", "save_note", "search_notes", "time", "web_search"]

PLANNER_SYSTEM = """You are a routing agent. Classify the user query into exactly one category:
- "code": user wants a program, script, function, or algorithm written and executed
- "language": user wants a summary, paraphrase, explanation, or question answered -- the default for anything else, including chit-chat and requests you have no tool for
- "vision": user wants an EXISTING image file ANALYZED, described, or asked about (query mentions an image path or one is attached)
- "image_gen": user wants a NEW image CREATED, generated, or drawn -- including "using this photo, generate/make/show them doing X"
- "save_note": user explicitly asks you to remember/save/note something for later
- "search_notes": user asks you to recall/find/look up something they previously asked you to remember
- "time": user asks what the current date/time is
- "web_search": the ENTIRE request is to look something up on the internet (news, prices, scores, "what's happening with X right now") and no other category fits better

Also decide "needs_web_search": true if answering well requires information that may
have changed since the model's training data -- recent events, current
prices/scores/weather, "latest"/"today"/"this week", a fast-moving topic -- even when
the route is "language" or another category, so that route's answer can be grounded in
live results too. False for anything answerable from general/stable knowledge, saved
notes, code, or an image.

Respond ONLY with JSON: {"route": "<category>", "needs_web_search": <bool>, "reason": "<one short sentence>"}"""


class RouteDecision(BaseModel):
    route: Route
    needs_web_search: bool = False
    reason: str


async def classify_intent(query: str, turn_id: str, log) -> RouteDecision:
    log("planner", "Classifying query...")
    result = await default_router.call_system_user(
        "fast", PLANNER_SYSTEM, query, turn_id=turn_id, node="classify_intent",
    )
    try:
        decision = RouteDecision.model_validate(extract_json(result.content))
    except Exception as e:
        log("planner", f"Routing failed ({e}), defaulting to language")
        decision = RouteDecision(route="language", reason=f"parse error: {e}")
        log_event(turn_id, "classify_intent", type="routing_decision", route=decision.route,
                  reason=decision.reason, schema_valid=False)
        return decision
    log("planner", f"Route: {decision.route} — {decision.reason}")
    log_event(turn_id, "classify_intent", type="routing_decision", route=decision.route,
              reason=decision.reason, schema_valid=True)
    return decision
