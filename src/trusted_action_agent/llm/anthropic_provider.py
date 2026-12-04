"""Anthropic provider (SDK anthropic==2.2.0).

Call shape - verified against the installed SDK (anthropic/types/message_create_params.py
and resources/messages/messages.py); 2.2.0 has no temperature/top_p/top_k parameters at all:
  client = AsyncAnthropic(api_key=..., timeout=<max chain timeout>, max_retries=settings.sdk_max_retries)
  await client.with_options(timeout=req.timeout_s, max_retries=settings.sdk_max_retries).messages.create(
      model=model, max_tokens=req.max_tokens,
      system=[{"type":"text","text":req.system,"cache_control":{"type":"ephemeral","ttl":settings.anthropic_cache_ttl}}]
             if req.cache_system else req.system,           # omitted when req.system is empty
      messages=<converted>,
      tools=[{"name","description","input_schema","strict"}, ...],   # only if req.tools (ToolSpec.strict, default True)
      output_config={"effort": req.effort, **({"format": {"type":"json_schema","schema": req.json_schema}} if req.json_schema else {})},
  )
  tool_choice={"type": "none"} only when req.tools_disabled (forced final answer, tools still declared).
  NEVER send: temperature/top_p/top_k, any other tool_choice (auto is the default), assistant prefill.
  ``thinking`` is omitted by default: it stays adaptive and effort is the lever (Sonnet 5.5 / Haiku 5.5 /
  Opus 5.5 run adaptive thinking when it is omitted). Only req.thinking == "off" (chain ``+nothink``) sends
  interfaces.thinking_off_request(model, effort), and nothing else in ``thinking``:
    claude-sonnet-5-5 -> thinking={"type":"between_tools"}   ({"type":"disabled"} is a 400 on Sonnet 5.5)
    claude-haiku-5-5  -> thinking={"type":"disabled"}
  both only at effort <= high. Any other model with "off" -> LLMError(BAD_REQUEST) without a call (config
  validation rejects it first).
  Prompt caching (req.cache_system), at most MAX_CACHE_BREAKPOINTS (4) breakpoints per request:
    1. the system text block carries cache_control (ttl = ANTHROPIC_CACHE_TTL) -> caches tools + system;
    2. with tools (the main tool loop, up to max_llm_steps + 1 calls per turn) also the TOP-LEVEL
       cache_control={"type":"ephemeral","ttl": same ttl} - automatic caching puts the marker on the last
       cacheable block, so step 2..n read the growing messages prefix (assistant thinking/tool_use + tool
       results) instead of paying it as fresh input. Added only while fewer than 4 explicit breakpoints are
       present. Requests without tools (guard classifier, eval grader) keep the system breakpoint only.
    Both breakpoints use the same TTL, so the "1h before 5m" ordering rule always holds.
  Optional (settings.anthropic_server_fallbacks, off by default): client.beta.messages.create(...,
  betas=["server-side-fallback-2026-07-01"], fallbacks="default"). Never for Haiku models (Haiku 5.5 has
  no server-side fallback); "fallback" marker blocks are not echoed back.
Message conversion:
  user -> {"role":"user","content": text}   (empty text -> a short placeholder; leading non-user turns dropped)
    Current image_urls add image blocks before text, using downloaded image bytes.
  assistant with provider_blocks(provider=="anthropic" and model==model) -> {"role":"assistant","content": blocks}
    (thinking + text + tool_use blocks verbatim, dumped like the SDK does: exclude_unset, by_alias;
    REQUIRED for the tool loop within a turn)
  assistant without matching blocks -> text block (+ tool_use blocks rebuilt from tool_calls); empty -> dropped
  tool -> {"role":"user","content":[{"type":"tool_result","tool_use_id":..,"content":..,"is_error":..}, ...]}
  History is text-only across turns, so there are no replayed thinking blocks between turns
  (preserved-thinking history-edit check cannot fire).
Response: text = join of text blocks; tool_calls from tool_use blocks (input already a dict);
  stop_reason mapping: end_turn->end_turn, tool_use->tool_use, max_tokens->max_tokens, refusal->refusal
  (refusal_category = response.stop_details.category if present), else other. On refusal the partial
  output is discarded (text "", no tool calls); on max_tokens tool calls are dropped (input may be cut).
  usage: input_tokens, output_tokens (incl. thinking), cache_read_input_tokens, cache_creation_input_tokens,
  output_tokens_details.thinking_tokens -> Usage.reasoning_tokens (informational part of output_tokens).
Errors: anthropic.APIStatusError -> kind_from_status(status_code, "<error type> <message>") with
  retry-after (429) and request-id; APITimeoutError -> TIMEOUT; APIConnectionError -> NETWORK; anything
  else -> transport_error_kind or UNKNOWN. Never raises raw SDK exceptions.
"""
from __future__ import annotations

import time
from typing import Any

import anthropic

from trusted_action_agent.interfaces import (
    JSON,
    LLMError,
    LLMErrorKind,
    LLMMessage,
    LLMRequest,
    LLMResponse,
    LLMSettings,
    ProviderBlocks,
    StopReason,
    ToolCall,
    Usage,
    thinking_off_request,
)
from trusted_action_agent.llm.errors import kind_from_status, retry_after_seconds, short_message, transport_error_kind

__all__ = ["AnthropicProvider", "SERVER_FALLBACK_BETA", "MAX_CACHE_BREAKPOINTS", "count_cache_breakpoints"]

SERVER_FALLBACK_BETA = "server-side-fallback-2026-07-01"
#: API limit on cache_control breakpoints per request (explicit blocks + the top-level automatic one).
MAX_CACHE_BREAKPOINTS = 4
EMPTY_USER_TEXT = "(빈 메시지)"
_STOP_REASONS: dict[str, StopReason] = {
    "end_turn": "end_turn", "tool_use": "tool_use", "max_tokens": "max_tokens", "refusal": "refusal",
}


def max_chain_timeout(settings: LLMSettings) -> float:
    """Client-level default timeout: the largest per-call timeout in any chain (per call it is clamped)."""
    return max((spec.timeout_s for spec in (*settings.main_chain, *settings.guard_chain)), default=45.0)


def _field(block: Any, name: str) -> Any:
    return block.get(name) if isinstance(block, dict) else getattr(block, name, None)


def _block_type(block: Any) -> str | None:
    return _field(block, "type")


def _dump_block(block: Any) -> JSON:
    """Plain-dict copy of a response content block, exactly as the SDK would serialise it in a request."""
    if isinstance(block, dict):
        return dict(block)
    dump = getattr(block, "model_dump", None)
    if callable(dump):
        return dump(mode="json", exclude_unset=True, by_alias=True, exclude=getattr(block, "__api_exclude__", None))
    return {k: v for k, v in vars(block).items() if not k.startswith("_")}


def _usage(raw: Any) -> Usage:
    if raw is None:
        return Usage()
    return Usage(
        input_tokens=getattr(raw, "input_tokens", 0) or 0,
        output_tokens=getattr(raw, "output_tokens", 0) or 0,
        cache_read_tokens=getattr(raw, "cache_read_input_tokens", 0) or 0,
        cache_write_tokens=getattr(raw, "cache_creation_input_tokens", 0) or 0,
        reasoning_tokens=getattr(getattr(raw, "output_tokens_details", None), "thinking_tokens", 0) or 0,
    )


def count_cache_breakpoints(kwargs: JSON) -> int:
    """cache_control markers in a messages.create kwargs dict: system blocks, tools, message content blocks
    and the top-level (automatic) one."""
    count = 1 if kwargs.get("cache_control") else 0
    system = kwargs.get("system")
    blocks: list[Any] = list(system) if isinstance(system, list) else []
    blocks += list(kwargs.get("tools") or [])
    for message in kwargs.get("messages") or []:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):
            blocks += content
    return count + sum(1 for b in blocks if _field(b, "cache_control"))


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, api_key: str | None, settings: LLMSettings, *, client: Any | None = None) -> None:
        """``client`` lets tests inject a fake AsyncAnthropic-like object (tests never hit the network)."""
        self.settings = settings
        self._client = client
        self._api_key = api_key

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = anthropic.AsyncAnthropic(
                api_key=self._api_key,
                timeout=max_chain_timeout(self.settings),
                max_retries=self.settings.sdk_max_retries,
            )
        return self._client

    async def complete(self, request: LLMRequest, *, model: str) -> LLMResponse:
        try:
            return await self._complete(request, model=model)
        except Exception as exc:
            if not any(msg.image_urls for msg in request.messages):
                raise
            # SDK/response parsing errors may echo attachment URLs or bytes into router logs.
            error = exc if isinstance(exc, LLMError) else self._to_llm_error(exc, model)
            raise LLMError(error.kind, self.name, model, "image request failed",
                           status=error.status, retry_after_s=error.retry_after_s,
                           request_id=error.request_id) from None

    async def _complete(self, request: LLMRequest, *, model: str) -> LLMResponse:
        if self._client is None and not self._api_key:
            raise LLMError(LLMErrorKind.AUTH, self.name, model, "ANTHROPIC_API_KEY is not set")
        kwargs = self._build_kwargs(request, model)
        started = time.monotonic()
        try:
            client = self._get_client().with_options(
                timeout=request.timeout_s, max_retries=self.settings.sdk_max_retries
            )
            if self._use_server_fallbacks(model):
                message = await client.beta.messages.create(
                    **kwargs, betas=[SERVER_FALLBACK_BETA], fallbacks="default"
                )
            else:
                message = await client.messages.create(**kwargs)
        except LLMError:
            raise
        except Exception as exc:  # noqa: BLE001 - every SDK failure becomes an LLMError
            raise self._to_llm_error(exc, model) from exc
        return self._parse(message, model, (time.monotonic() - started) * 1000.0)

    # -- request ---------------------------------------------------------------------------------

    def _use_server_fallbacks(self, model: str) -> bool:
        return self.settings.anthropic_server_fallbacks and "haiku" not in model

    def _build_kwargs(self, request: LLMRequest, model: str) -> JSON:
        output_config: JSON = {"effort": request.effort}
        if request.json_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": request.json_schema}
        kwargs: JSON = {
            "model": model,
            "max_tokens": request.max_tokens,
            "messages": self._messages(request.messages, model),
            "output_config": output_config,
        }
        if getattr(request, "thinking", "auto") == "off":
            thinking = thinking_off_request(model, request.effort)
            if thinking is None:
                raise LLMError(LLMErrorKind.BAD_REQUEST, self.name, model,
                               f"thinking off is not supported for {model} at effort {request.effort}")
            kwargs["thinking"] = thinking
        if request.system:
            if request.cache_system:
                kwargs["system"] = [{
                    "type": "text",
                    "text": request.system,
                    "cache_control": {"type": "ephemeral", "ttl": self.settings.anthropic_cache_ttl},
                }]
            else:
                kwargs["system"] = request.system
        if request.tools:
            kwargs["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.input_schema, "strict": t.strict}
                for t in request.tools
            ]
            if request.tools_disabled:
                # forced final answer: tools stay declared (the history holds tool_use blocks, which need
                # tool definitions) but the model may not call one. "none" is not a forced choice and
                # works with adaptive thinking; "any"/"tool" would 400 on Sonnet 5.5.
                kwargs["tool_choice"] = {"type": "none"}
        if (request.cache_system and request.tools and kwargs["messages"]
                and count_cache_breakpoints(kwargs) < MAX_CACHE_BREAKPOINTS):
            # tool loop: cache the growing messages prefix too (automatic breakpoint on the last block)
            kwargs["cache_control"] = {"type": "ephemeral", "ttl": self.settings.anthropic_cache_ttl}
        return kwargs

    def _messages(self, messages: list[LLMMessage], model: str) -> list[JSON]:
        out: list[JSON] = []
        current_user = max((i for i, msg in enumerate(messages) if msg.role == "user" and msg.image_urls), default=-1)
        for i, msg in enumerate(messages):
            if msg.role == "user":
                urls = [url for url in msg.image_urls if url in msg.image_data] if i == current_user else []
                content: Any = msg.content or EMPTY_USER_TEXT
                if urls:
                    images = []
                    for url in urls:
                        header, data = msg.image_data[url].split(",", 1)
                        source = {"type": "base64", "media_type": header.removeprefix("data:").removesuffix(";base64"),
                                  "data": data}
                        images.append({"type": "image", "source": source})
                    content = [*images, {"type": "text", "text": content}]
                out.append({"role": "user", "content": content})
            elif msg.role == "assistant":
                content = self._assistant_content(msg, model)
                if content:
                    out.append({"role": "assistant", "content": content})
            elif msg.role == "tool" and msg.tool_results:
                out.append({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": r.tool_call_id, "content": r.content, "is_error": r.is_error}
                    for r in msg.tool_results
                ]})
        while out and out[0]["role"] != "user":  # the API requires the first turn to be the user's
            out.pop(0)
        return out

    def _assistant_content(self, msg: LLMMessage, model: str) -> list[Any]:
        blocks = msg.provider_blocks
        if blocks is not None and blocks.provider == self.name and blocks.model == model and blocks.blocks:
            return [b for b in blocks.blocks if _block_type(b) != "fallback"]
        content: list[Any] = []
        if msg.content:
            content.append({"type": "text", "text": msg.content})
        for call in msg.tool_calls:
            content.append({"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments})
        return content

    # -- response --------------------------------------------------------------------------------

    def _parse(self, message: Any, model: str, latency_ms: float) -> LLMResponse:
        blocks = [b for b in (getattr(message, "content", None) or []) if _block_type(b) != "fallback"]
        texts: list[str] = []
        calls: list[ToolCall] = []
        for block in blocks:
            kind = _block_type(block)
            if kind == "text":
                texts.append(_field(block, "text") or "")
            elif kind == "tool_use":
                calls.append(ToolCall(id=str(_field(block, "id")), name=str(_field(block, "name")),
                                      arguments=dict(_field(block, "input") or {})))
        stop: StopReason = _STOP_REASONS.get(getattr(message, "stop_reason", None) or "", "other")
        refusal_category: str | None = None
        text = "".join(texts).strip()
        if stop == "refusal":
            refusal_category = getattr(getattr(message, "stop_details", None), "category", None)
            text, calls = "", []
        elif stop == "max_tokens":
            calls = []
        elif calls:
            stop = "tool_use"
        elif stop == "tool_use":
            stop = "other"
        assistant = LLMMessage(
            role="assistant",
            content=text,
            tool_calls=list(calls),
            provider_blocks=ProviderBlocks(self.name, model, [_dump_block(b) for b in blocks]),
        )
        return LLMResponse(
            text=text,
            tool_calls=calls,
            stop_reason=stop,
            provider=self.name,
            model=model,
            usage=_usage(getattr(message, "usage", None)),
            latency_ms=latency_ms,
            assistant_message=assistant,
            refusal_category=refusal_category,
            request_id=getattr(message, "_request_id", None),
        )

    # -- errors ----------------------------------------------------------------------------------

    def _to_llm_error(self, exc: BaseException, model: str) -> LLMError:
        if isinstance(exc, anthropic.APIStatusError):
            status = exc.status_code
            detail = short_message(f"{exc.type or ''} {exc.message}")
            retry_after = retry_after_seconds(exc.response.headers) if status == 429 else None
            return LLMError(kind_from_status(status, detail), self.name, model, detail, status=status,
                            retry_after_s=retry_after, request_id=exc.request_id)
        if isinstance(exc, anthropic.APITimeoutError):
            return LLMError(LLMErrorKind.TIMEOUT, self.name, model, "request timed out")
        if isinstance(exc, anthropic.APIConnectionError):
            return LLMError(LLMErrorKind.NETWORK, self.name, model, short_message(exc.message))
        kind = transport_error_kind(exc) or LLMErrorKind.UNKNOWN
        return LLMError(kind, self.name, model, f"{type(exc).__name__}: {short_message(exc)}")
