"""
ModelRouter: named inference profiles ("fast", "reasoning") over one or
more vLLM-served models, built on langchain-openai's ChatOpenAI pointed at
vLLM's OpenAI-compatible endpoint.

This keeps the exact same public surface as the call sites expect
(`default_router.call_system_user(profile, system, user, ...)` ->
`ModelCallResult`) so every agent in app/agents/ ports over unchanged from
a non-LangChain implementation -- the only thing that moved is what's
*underneath* the call. The payoff: every call now goes through a LangChain
Runnable, so LangSmith traces it automatically once tracing is turned on
(see app/tracing.py) -- no extra instrumentation code anywhere else.

Swapping in a second, smaller model for "fast" (e.g. a quantized 1.5B
model on another port) is a config change in config.MODEL_PROFILES, not a
rewrite of any call site. Adding a THIRD profile, or pointing one at a
different OpenAI-compatible backend entirely (a hosted API, a different
local server), is the same one-line config change -- see
config.MODEL_PROFILES and _build_chat_model below.
"""

from __future__ import annotations

import time

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from app.config import MODEL_PROFILES
from app.logging.trace import log_event


class ToolCallRequest(BaseModel):
    id: str
    name: str
    arguments: str  # raw JSON string, matching the OpenAI function-call shape


class ModelCallResult(BaseModel):
    profile: str
    model: str
    content: str
    tool_calls: list[ToolCallRequest] = []
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    finish_reason: str | None = None


def _build_chat_model(cfg: dict, *, temperature: float, max_tokens: int) -> ChatOpenAI:
    # All current profiles are vLLM's OpenAI-compatible endpoint, so this
    # is just ChatOpenAI with a custom base_url. A profile pointing at a
    # genuinely different provider (Anthropic, a hosted OpenAI account,
    # etc.) would swap this for that provider's LangChain chat model --
    # everything else in this file (and every agent) stays the same,
    # since they only ever see the ModelCallResult contract below.
    return ChatOpenAI(
        base_url=cfg["base_url"],
        api_key=cfg["api_key"],
        model=cfg["model"],
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=120,
    )


class ModelRouter:
    def __init__(self, profiles: dict[str, dict] | None = None):
        self._profiles = profiles or MODEL_PROFILES

    def _model_for(self, profile: str, temperature: float | None, max_tokens: int | None) -> ChatOpenAI:
        if profile not in self._profiles:
            raise KeyError(f"Unknown model profile: {profile!r} (known: {list(self._profiles)})")
        cfg = self._profiles[profile]
        return _build_chat_model(
            cfg,
            temperature=cfg["temperature"] if temperature is None else temperature,
            max_tokens=cfg["max_tokens"] if max_tokens is None else max_tokens,
        )

    async def call(
        self,
        profile: str,
        messages: list[dict],
        *,
        turn_id: str = "-",
        node: str = "model_call",
        temperature: float | None = None,
        max_tokens: int | None = None,
        tools: list[dict] | None = None,
        tool_choice: str | dict | None = None,
    ) -> ModelCallResult:
        cfg = self._profiles[profile]
        chat = self._model_for(profile, temperature, max_tokens)
        if tools:
            chat = chat.bind_tools(tools, tool_choice=tool_choice or "auto")

        lc_messages = [_to_lc_message(m) for m in messages]

        start = time.monotonic()
        response: AIMessage = await chat.ainvoke(lc_messages)
        latency_ms = (time.monotonic() - start) * 1000

        usage = response.usage_metadata or {}
        prompt_tokens = usage.get("input_tokens", 0)
        completion_tokens = usage.get("output_tokens", 0)
        finish_reason = (response.response_metadata or {}).get("finish_reason")
        model_name = (response.response_metadata or {}).get("model_name", cfg["model"])

        tool_calls = [
            ToolCallRequest(
                id=tc.get("id") or "",
                name=tc.get("name", ""),
                arguments=_args_to_json(tc.get("args", {})),
            )
            for tc in (response.tool_calls or [])
        ]

        log_event(
            turn_id, node, type="model_call", profile=profile, model=model_name,
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
            latency_ms=round(latency_ms, 1), finish_reason=finish_reason,
            tool_calls=[tc.name for tc in tool_calls],
        )

        return ModelCallResult(
            profile=profile, model=model_name, content=response.text or "",
            tool_calls=tool_calls, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
            latency_ms=latency_ms, finish_reason=finish_reason,
        )

    async def call_system_user(
        self,
        profile: str,
        system: str,
        user: str,
        *,
        images: list[str] | None = None,
        **kwargs,
    ) -> ModelCallResult:
        """Convenience wrapper for the common single-turn system+user call
        most graph nodes make. `images` is a list of data: URIs or
        http(s) URLs, added as image_url content parts (requires a
        vision-capable model, see config.VISION_CAPABLE)."""
        content: str | list[dict] = user
        if images:
            content = [{"type": "text", "text": user}]
            content += [{"type": "image_url", "image_url": {"url": img}} for img in images]
        messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
        return await self.call(profile, messages, **kwargs)


def _to_lc_message(m: dict):
    role, content = m["role"], m["content"]
    if role == "system":
        return SystemMessage(content=content)
    return HumanMessage(content=content)


def _args_to_json(args: dict) -> str:
    import json

    return json.dumps(args)


# Shared default instance -- constructing a ChatOpenAI doesn't touch the
# network (langchain builds the client lazily), so a module-level
# singleton is safe.
default_router = ModelRouter()
