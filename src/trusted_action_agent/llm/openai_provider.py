"""OpenAI provider via the Responses API (SDK openai==3.37.0).

Call shape - verified against the installed SDK (openai/types/responses/response_create_params.py
and resources/responses/responses.py):
  client = AsyncOpenAI(api_key=..., timeout=<max chain timeout>, max_retries=settings.sdk_max_retries)
  await client.with_options(timeout=req.timeout_s, max_retries=settings.sdk_max_retries).responses.create(
      model=model, instructions=req.system, input=<items>,
      reasoning={"effort": req.effort},            # "low" is the minimum for gpt-6.1-sol
      max_output_tokens=req.max_tokens,
      tools=[{"type":"function","name":..,"description":..,"parameters":<schema>,"strict":<ToolSpec.strict>}, ...],
      text={"format":{"type":"json_schema","name":"output","schema":req.json_schema,"strict":True}}  # only if json_schema
      store=False,
      include=["reasoning.encrypted_content"],     # store=False: reasoning items must carry their content to be echoed
  )
  tool_choice="none" only when req.tools_disabled (forced final answer, tools still declared).
  Never send temperature/top_p or any other tool_choice (auto is the default).
Items: user -> {"role":"user","content":text}; assistant with provider_blocks(provider=="openai" and
  model==model) -> extend with the raw ``response.output`` items (reasoning + message + function_call items
  verbatim, dumped like the SDK does); assistant without -> {"role":"assistant","content":text} plus
  {"type":"function_call","call_id","name","arguments":<JSON string>} per tool call;
  tool -> {"type":"function_call_output","call_id":..,"output":..} ("ERROR: " prefix when is_error).
  Current user images precede text as input_image/image_url (prepared data URI, otherwise URL), detail=low.
Response: text = output_text parts joined; tool_calls from output items of type "function_call"
  (json.loads(arguments), call_id as ToolCall.id); stop_reason: refusal content part or
  incomplete(content_filter) -> refusal (text discarded); incomplete(max_output_tokens) -> max_tokens (tool
  calls dropped); function_call present -> tool_use; completed -> end_turn; else other. status "failed"
  -> LLMError(SERVER). usage: input_tokens minus cached/cache-write tokens (Usage counts them separately).
Errors: openai.APIStatusError -> kind_from_status(status, "<code> <type> <message>") (429
  insufficient_quota -> BILLING); APITimeoutError -> TIMEOUT; APIConnectionError -> NETWORK; anything else
  -> transport_error_kind or UNKNOWN. Never raises raw SDK exceptions.
"""
from __future__ import annotations

import json
import time
from typing import Any

import openai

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
)
from trusted_action_agent.llm.errors import kind_from_status, retry_after_seconds, short_message, transport_error_kind

__all__ = ["OpenAIProvider"]

EMPTY_USER_TEXT = "(빈 메시지)"


def _field(item: Any, name: str) -> Any:
    return item.get(name) if isinstance(item, dict) else getattr(item, name, None)


def _dump_item(item: Any) -> JSON:
    """Plain-dict copy of a response output item, exactly as the SDK would serialise it in a request."""
    if isinstance(item, dict):
        return dict(item)
    dump = getattr(item, "model_dump", None)
    if callable(dump):
        return dump(mode="json", exclude_unset=True, by_alias=True, exclude=getattr(item, "__api_exclude__", None))
    return {k: v for k, v in vars(item).items() if not k.startswith("_")}


def _arguments(raw: Any) -> JSON:
    if isinstance(raw, dict):
        return dict(raw)
    try:
        parsed = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}  # invalid JSON -> schema validation in the tools layer reports the missing fields
    return parsed if isinstance(parsed, dict) else {}


def _usage(raw: Any) -> Usage:
    if raw is None:
        return Usage()
    details = getattr(raw, "input_tokens_details", None)
    cached = getattr(details, "cached_tokens", 0) or 0
    written = getattr(details, "cache_write_tokens", 0) or 0
    total_in = getattr(raw, "input_tokens", 0) or 0
    return Usage(
        input_tokens=max(0, total_in - cached - written),
        output_tokens=getattr(raw, "output_tokens", 0) or 0,  # includes reasoning tokens (billed as output)
        cache_read_tokens=cached,
        cache_write_tokens=written,
        reasoning_tokens=getattr(getattr(raw, "output_tokens_details", None), "reasoning_tokens", 0) or 0,
    )


class OpenAIProvider:
    name = "openai"

    def __init__(self, api_key: str | None, settings: LLMSettings, *, client: Any | None = None) -> None:
        self.settings = settings
        self._client = client
        self._api_key = api_key

    def _get_client(self) -> Any:
        if self._client is None:
            timeout = max((s.timeout_s for s in (*self.settings.main_chain, *self.settings.guard_chain)), default=45.0)
            self._client = openai.AsyncOpenAI(
                api_key=self._api_key, timeout=timeout, max_retries=self.settings.sdk_max_retries
            )
        return self._client

    async def complete(self, request: LLMRequest, *, model: str) -> LLMResponse:
        try:
            return await self._complete(request, model=model)
        except Exception as exc:
            if not any(msg.image_urls for msg in request.messages):
                raise
            # Includes HTTP-200 responses whose failed status/error is discovered by _parse.
            error = exc if isinstance(exc, LLMError) else self._to_llm_error(exc, model)
            raise LLMError(error.kind, self.name, model, "image request failed",
                           status=error.status, retry_after_s=error.retry_after_s,
                           request_id=error.request_id) from None

    async def _complete(self, request: LLMRequest, *, model: str) -> LLMResponse:
        if self._client is None and not self._api_key:
            raise LLMError(LLMErrorKind.AUTH, self.name, model, "OPENAI_API_KEY is not set")
        kwargs = self._build_kwargs(request, model)
        started = time.monotonic()
        try:
            client = self._get_client().with_options(
                timeout=request.timeout_s, max_retries=self.settings.sdk_max_retries
            )
            response = await client.responses.create(**kwargs)
        except LLMError:
            raise
        except Exception as exc:  # noqa: BLE001 - every SDK failure becomes an LLMError
            raise self._to_llm_error(exc, model) from exc
        return self._parse(response, model, (time.monotonic() - started) * 1000.0)

    # -- request ---------------------------------------------------------------------------------

    def _build_kwargs(self, request: LLMRequest, model: str) -> JSON:
        if getattr(request, "thinking", "auto") == "off":  # gpt-6.1-sol: lowest reasoning effort is "low"
            raise LLMError(LLMErrorKind.BAD_REQUEST, self.name, model, "reasoning cannot be turned off; use effort low")
        kwargs: JSON = {
            "model": model,
            "input": self._items(request.messages, model),
            "reasoning": {"effort": request.effort},
            "max_output_tokens": request.max_tokens,
            "store": False,
            "include": ["reasoning.encrypted_content"],
        }
        if request.system:
            kwargs["instructions"] = request.system
        if request.tools:
            kwargs["tools"] = [
                {"type": "function", "name": t.name, "description": t.description,
                 "parameters": t.input_schema, "strict": t.strict}
                for t in request.tools
            ]
            if request.tools_disabled:
                kwargs["tool_choice"] = "none"  # forced final answer: function_call items stay valid
        if request.json_schema is not None:
            kwargs["text"] = {"format": {"type": "json_schema", "name": "output",
                                         "schema": request.json_schema, "strict": True}}
        return kwargs

    def _items(self, messages: list[LLMMessage], model: str) -> list[JSON]:
        items: list[JSON] = []
        current_user = max((i for i, msg in enumerate(messages) if msg.role == "user" and msg.image_urls), default=-1)
        for i, msg in enumerate(messages):
            if msg.role == "user":
                urls = [url for url in msg.image_urls if url in msg.image_data] if i == current_user else []
                content: Any = msg.content or EMPTY_USER_TEXT
                if urls:
                    # Responses API uses input_image with image_url (Chat Completions uses image_url).
                    content = [*[
                        {"type": "input_image", "image_url": msg.image_data[url], "detail": "low"}
                        for url in urls
                    ], {"type": "input_text", "text": content}]
                items.append({"role": "user", "content": content})
            elif msg.role == "assistant":
                blocks = msg.provider_blocks
                if blocks is not None and blocks.provider == self.name and blocks.model == model and blocks.blocks:
                    items.extend(blocks.blocks)
                    continue
                if msg.content:
                    items.append({"role": "assistant", "content": msg.content})
                for call in msg.tool_calls:
                    items.append({"type": "function_call", "call_id": call.id, "name": call.name,
                                  "arguments": json.dumps(call.arguments, ensure_ascii=False)})
            elif msg.role == "tool":
                for result in msg.tool_results:
                    output = f"ERROR: {result.content}" if result.is_error else result.content
                    items.append({"type": "function_call_output", "call_id": result.tool_call_id, "output": output})
        return items

    # -- response --------------------------------------------------------------------------------

    def _parse(self, response: Any, model: str, latency_ms: float) -> LLMResponse:
        status = getattr(response, "status", None)
        if status == "failed":
            error = getattr(response, "error", None)
            detail = short_message(f"{_field(error, 'code') or ''} {_field(error, 'message') or ''}")
            raise LLMError(LLMErrorKind.SERVER, self.name, model, f"response failed: {detail}")
        output = list(getattr(response, "output", None) or [])
        texts: list[str] = []
        calls: list[ToolCall] = []
        refused = False
        for item in output:
            kind = _field(item, "type")
            if kind == "message":
                for part in _field(item, "content") or []:
                    part_kind = _field(part, "type")
                    if part_kind == "output_text":
                        texts.append(_field(part, "text") or "")
                    elif part_kind == "refusal":
                        refused = True
            elif kind == "function_call":
                calls.append(ToolCall(id=str(_field(item, "call_id")), name=str(_field(item, "name")),
                                      arguments=_arguments(_field(item, "arguments"))))
        incomplete = _field(getattr(response, "incomplete_details", None), "reason")
        text = "".join(texts).strip()
        refusal_category: str | None = None
        stop: StopReason
        if refused or (status == "incomplete" and incomplete == "content_filter"):
            stop, text, calls = "refusal", "", []
            refusal_category = "content_filter" if not refused else None
        elif status == "incomplete":
            stop = "max_tokens" if incomplete == "max_output_tokens" else "other"
            calls = []
        elif calls:
            stop = "tool_use"
        elif status in (None, "completed"):
            stop = "end_turn"
        else:
            stop = "other"
        assistant = LLMMessage(
            role="assistant",
            content=text,
            tool_calls=list(calls),
            provider_blocks=ProviderBlocks(self.name, model, [_dump_item(i) for i in output]),
        )
        return LLMResponse(
            text=text,
            tool_calls=calls,
            stop_reason=stop,
            provider=self.name,
            model=model,
            usage=_usage(getattr(response, "usage", None)),
            latency_ms=latency_ms,
            assistant_message=assistant,
            refusal_category=refusal_category,
            request_id=getattr(response, "_request_id", None),
        )

    # -- errors ----------------------------------------------------------------------------------

    def _to_llm_error(self, exc: BaseException, model: str) -> LLMError:
        if isinstance(exc, openai.APIStatusError):
            status = exc.status_code
            detail = short_message(" ".join(str(x) for x in (exc.code, exc.type, exc.message) if x))
            retry_after = retry_after_seconds(exc.response.headers) if status == 429 else None
            return LLMError(kind_from_status(status, detail), self.name, model, detail, status=status,
                            retry_after_s=retry_after, request_id=exc.request_id)
        if isinstance(exc, openai.APITimeoutError):
            return LLMError(LLMErrorKind.TIMEOUT, self.name, model, "request timed out")
        if isinstance(exc, openai.APIConnectionError):
            return LLMError(LLMErrorKind.NETWORK, self.name, model, short_message(exc.message))
        kind = transport_error_kind(exc) or LLMErrorKind.UNKNOWN
        return LLMError(kind, self.name, model, f"{type(exc).__name__}: {short_message(exc)}")
