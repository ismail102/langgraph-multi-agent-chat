"""
Tool registry: strict Pydantic contracts (input schema, output schema,
typed error) for every callable action, plus the mechanism that makes the
read/write boundary structural rather than a convention someone can
forget.

Read tools and write tools are registered from separate packages
(app/tools/read/, app/tools/write/) and every ToolSpec carries an
`is_write` flag. ToolRegistry.call() enforces the approval gate itself:
a write tool's handler simply cannot run unless the caller passes
`approved=True`, and the only place in this codebase that ever does that
is orchestrator/graph.py's execute_tool node, and only after the
approval_gate node has recorded a confirmed decision for that turn (see
app/memory/state_store.set_pending_approval / resolve_approval). There is
no other call path to a write tool's handler.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from pydantic import BaseModel


class ToolError(BaseModel):
    tool: str
    message: str


@dataclass
class ToolContext:
    """Runtime context passed alongside validated Pydantic args -- not part
    of the tool's I/O contract, just plumbing so a tool can stream progress
    into the same live log the UI's trace panel reads (mirrors the
    `log(agent, message)` callback the agents used before). Kept separate
    from the input/output models on purpose: those stay pure data."""

    turn_id: str
    log: Callable[[str], None]


@dataclass
class ToolSpec:
    name: str
    description: str
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    handler: Callable[[BaseModel, ToolContext], Awaitable[BaseModel]]
    is_write: bool

    def openai_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_model.model_json_schema(),
            },
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"Tool already registered: {spec.name}")
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec:
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name}")
        return self._tools[name]

    def list(self, *, writes_only: bool | None = None) -> list[ToolSpec]:
        specs = list(self._tools.values())
        if writes_only is None:
            return specs
        return [s for s in specs if s.is_write == writes_only]

    def openai_tools(self, *, writes_only: bool | None = None) -> list[dict]:
        return [s.openai_schema() for s in self.list(writes_only=writes_only)]

    async def call(
        self, name: str, raw_args: dict[str, Any], *, turn_id: str = "-",
        log: Callable[[str], None] = lambda msg: None, approved: bool = False,
    ) -> tuple[BaseModel, bool, str]:
        """Validate args against the tool's input model, run it, and return
        (output_or_error, ok, summary). Never raises -- validation failure,
        the approval gate, and execution failure all come back as a typed
        ToolError so callers always get a structured result to feed
        forward, never raw prose."""
        from app.logging.trace import log_event

        spec = self.get(name)

        if spec.is_write and not approved:
            error = ToolError(tool=name, message="blocked: write tool called without an approved confirmation")
            log_event(turn_id, "approval_gate", type="tool_call", tool=name, args=raw_args, ok=False,
                      error="not approved")
            return error, False, "blocked: approval required"

        try:
            args = spec.input_model.model_validate(raw_args)
        except Exception as e:
            error = ToolError(tool=name, message=f"Invalid arguments: {e}")
            log_event(turn_id, "validate_args", type="tool_call", tool=name, args=raw_args, ok=False, error=str(e))
            return error, False, f"invalid arguments: {e}"

        ctx = ToolContext(turn_id=turn_id, log=log)
        try:
            result = await spec.handler(args, ctx)
            summary = _summarize(result)
            log_event(turn_id, "execute_tool", type="tool_call", tool=name, args=raw_args, ok=True, result=summary)
            _record_in_workflow_state(turn_id, name, raw_args, True, summary)
            return result, True, summary
        except Exception as e:
            error = ToolError(tool=name, message=str(e))
            log_event(turn_id, "execute_tool", type="tool_call", tool=name, args=raw_args, ok=False, error=str(e))
            _record_in_workflow_state(turn_id, name, raw_args, False, str(e))
            return error, False, str(e)


def _record_in_workflow_state(turn_id: str, name: str, raw_args: dict, ok: bool, summary: str) -> None:
    """Mirrors the tool call into state_store's `turns` table (workflow
    state: current node, tool calls made, confirmation status), not just
    the JSONL trace log -- see app/memory/state_store.py."""
    if turn_id == "-":
        return
    from app.memory.state_store import record_tool_call

    record_tool_call(turn_id, name, raw_args, ok, summary)


def _summarize(result: BaseModel) -> str:
    text = result.model_dump_json()
    return text if len(text) <= 300 else text[:300] + "…"


registry = ToolRegistry()
