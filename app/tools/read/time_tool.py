"""get_current_time -- read-only, trivial, proves the tool-calling plumbing
works end to end (registry -> validation -> handler -> trace log)."""

from datetime import datetime, timezone

from pydantic import BaseModel

from app.tools.registry import ToolContext, ToolSpec, registry


class GetCurrentTimeInput(BaseModel):
    pass


class GetCurrentTimeOutput(BaseModel):
    iso_time: str
    unix_time: float


async def _handler(args: GetCurrentTimeInput, ctx: ToolContext) -> GetCurrentTimeOutput:
    now = datetime.now(timezone.utc)
    ctx.log(f"Current UTC time is {now.isoformat()}")
    return GetCurrentTimeOutput(iso_time=now.isoformat(), unix_time=now.timestamp())


registry.register(ToolSpec(
    name="get_current_time",
    description="Get the current date and time in UTC.",
    input_model=GetCurrentTimeInput,
    output_model=GetCurrentTimeOutput,
    handler=_handler,
    is_write=False,
))
