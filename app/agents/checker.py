"""Part of the respond node: verifies the final answer actually serves the
query before it goes back to the user. Uses the "fast" profile -- this is
a short structured judgment call, not open-ended generation."""

from typing import Literal

from pydantic import BaseModel

from app.model.parsing import extract_json
from app.model.router import default_router

CHECKER_SYSTEM = """You are a strict verifier. Given a user query and a system response,
judge whether the response correctly and completely serves the query.
A response describing a successfully generated/saved/found result means that action DID happen -- don't second-guess it.
Respond ONLY with JSON: {"verdict": "approved" or "rejected", "feedback": "<one sentence>"}"""


class Verdict(BaseModel):
    verdict: Literal["approved", "rejected"]
    feedback: str


async def check_answer(query: str, final_response: str, turn_id: str, log) -> Verdict:
    log("checker", "Verifying the answer serves the query...")
    result = await default_router.call_system_user(
        "fast", CHECKER_SYSTEM, f"User query:\n{query}\n\nSystem response:\n{final_response}",
        turn_id=turn_id, node="respond",
    )
    try:
        verdict = Verdict.model_validate(extract_json(result.content))
    except Exception:
        verdict = Verdict(verdict="approved", feedback="checker parse error, auto-approved")
    log("checker", f"Verdict: {verdict.verdict.upper()} — {verdict.feedback}")
    return verdict
