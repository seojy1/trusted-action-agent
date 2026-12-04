"""Optional Gemini provider (SDK google-genai==2.33.0).

Call shape - verified against the installed SDK (google/genai/types.py and models.py):
  client = genai.Client(api_key=..., http_options=types.HttpOptions(timeout=<max chain timeout, ms>,
                        retry_options=types.HttpRetryOptions(attempts=1 + settings.sdk_max_retries)))
  await client.aio.models.generate_content(
      model=model, contents=<contents>,
      config=types.GenerateContentConfig(
          system_instruction=req.system,
          tools=[types.Tool(function_declarations=[FunctionDeclaration(name, description,
                 parameters_json_schema=<schema>)])] if req.tools else None,
          thinking_config=types.ThinkingConfig(thinking_level=LOW/MEDIUM/HIGH from req.effort),
          max_output_tokens=req.max_tokens,
          http_options=types.HttpOptions(timeout=req.timeout_s in ms),   # per-request, merged by the SDK
          automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
          response_mime_type="application/json", response_json_schema=<schema>  # only if json_schema
      ))
  ``response_json_schema`` / ``parameters_json_schema`` take plain JSON Schema (``response_schema`` /
  ``parameters`` want the OpenAPI ``Schema`` subset). Gemini rejects some JSON-schema keywords ->
  "additionalProperties" and "$schema" are stripped for this provider only (``gemini_schema``).
  No temperature/top_p/top_k; tool_config only when req.tools_disabled (forced final answer):
  ToolConfig(function_calling_config=FunctionCallingConfig(mode=NONE)), otherwise none (auto).
  A user text that directly follows a user turn (e.g. the final-answer note after function responses) is
  merged into that turn, so the contents keep alternating user/model.
Contents: user -> Content(role="user", parts=[Part(text)]) - text only, user images are never sent
  (``accepts_images = False``, so the router keeps image turns away from this provider); assistant with
  provider_blocks(provider=="gemini" and model==model) -> the raw candidate.content (keeps thought signatures); assistant without -> Content(
  role="model", parts=[text, function_call...]); tool -> Content(role="user", parts=[Part(function_response=
  FunctionResponse(id, name, {"result"|"error": content}))]) - the name comes from the matching tool call.
Response: text = non-thought text parts; tool_calls from function_call parts (ids generated with the
  "gemini-gen-" prefix when the API gives none; such ids are not echoed back); prompt_feedback.block_reason
  or a safety-type finish_reason -> refusal (category = reason, lower-case); MAX_TOKENS -> max_tokens;
  function calls -> tool_use; STOP -> end_turn; else other.
  usage: prompt - cached -> input, candidates + thoughts -> output, cached -> cache_read.
Errors: google.genai.errors.APIError (ClientError 4xx / ServerError 5xx) -> kind_from_status(e.code,
  "<status> <message>"); httpx/aiohttp/asyncio timeouts -> TIMEOUT; connection errors -> NETWORK.
"""
from __future__ import annotations

import itertools
import time
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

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

__all__ = ["GeminiProvider", "gemini_schema"]

GENERATED_ID_PREFIX = "gemini-gen-"
EMPTY_USER_TEXT = "(빈 메시지)"
_THINKING_LEVEL = {
    "low": genai_types.ThinkingLevel.LOW,
    "medium": genai_types.ThinkingLevel.MEDIUM,
    "high": genai_types.ThinkingLevel.HIGH,
}
_REFUSAL_FINISH = frozenset({
    "SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION", "IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT",
})
_DROP_KEYS = frozenset({"additionalProperties", "$schema"})
_NAME_MAPS = frozenset({"properties", "patternProperties", "$defs", "definitions"})


def gemini_schema(schema: Any) -> Any:
    """Copy of a JSON schema without the keywords Gemini rejects (property *names* are kept)."""
    if isinstance(schema, list):
        return [gemini_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    out: JSON = {}
    for key, value in schema.items():
        if key in _DROP_KEYS:
            continue
        if key in _NAME_MAPS and isinstance(value, dict):
            out[key] = {name: gemini_schema(sub) for name, sub in value.items()}
        else:
            out[key] = gemini_schema(value)
    return out


def _enum_name(value: Any) -> str | None:
    if value is None:
        return None
    return str(getattr(value, "value", value))


def _usage(raw: Any) -> Usage:
    if raw is None:
        return Usage()
    prompt = getattr(raw, "prompt_token_count", 0) or 0
    cached = getattr(raw, "cached_content_token_count", 0) or 0
    thoughts = getattr(raw, "thoughts_token_count", 0) or 0
    output = (getattr(raw, "candidates_token_count", 0) or 0) + thoughts  # thinking is billed as output
    return Usage(input_tokens=max(0, prompt - cached), output_tokens=output, cache_read_tokens=cached,
                 reasoning_tokens=thoughts)


def _api_id(call_id: str) -> str | None:
    return None if call_id.startswith(GENERATED_ID_PREFIX) else call_id


class GeminiProvider:
    name = "gemini"
    # User images are not sent; the router skips this provider on turns that carry one.
    accepts_images = False

    def __init__(self, api_key: str | None, settings: LLMSettings, *, client: Any | None = None) -> None:
        self.settings = settings
        self._client = client
        self._api_key = api_key
        self._ids = itertools.count(1)

    def _get_client(self) -> Any:
        if self._client is None:
            timeout_s = max((s.timeout_s for s in (*self.settings.main_chain, *self.settings.guard_chain)), default=45.0)
            self._client = genai.Client(
                api_key=self._api_key,
                http_options=genai_types.HttpOptions(
                    timeout=int(timeout_s * 1000),
                    retry_options=genai_types.HttpRetryOptions(attempts=1 + self.settings.sdk_max_retries),
                ),
            )
        return self._client

    async def complete(self, request: LLMRequest, *, model: str) -> LLMResponse:
        if self._client is None and not self._api_key:
            raise LLMError(LLMErrorKind.AUTH, self.name, model, "GEMINI_API_KEY is not set")
        if getattr(request, "thinking", "auto") == "off":  # gemini-3.8-flash: no documented off switch
            raise LLMError(LLMErrorKind.BAD_REQUEST, self.name, model, "thinking cannot be turned off; use effort low")
        contents = self._contents(request.messages, model)
        config = self._config(request)
        started = time.monotonic()
        try:
            response = await self._get_client().aio.models.generate_content(
                model=model, contents=contents, config=config
            )
        except LLMError:
            raise
        except Exception as exc:  # noqa: BLE001 - every SDK failure becomes an LLMError
            raise self._to_llm_error(exc, model) from exc
        return self._parse(response, model, (time.monotonic() - started) * 1000.0)

    # -- request ---------------------------------------------------------------------------------

    def _config(self, request: LLMRequest) -> Any:
        config: JSON = {
            "max_output_tokens": request.max_tokens,
            "thinking_config": genai_types.ThinkingConfig(
                thinking_level=_THINKING_LEVEL.get(request.effort, genai_types.ThinkingLevel.LOW)
            ),
            "http_options": genai_types.HttpOptions(timeout=max(1, int(request.timeout_s * 1000))),
            "automatic_function_calling": genai_types.AutomaticFunctionCallingConfig(disable=True),
        }
        if request.system:
            config["system_instruction"] = request.system
        if request.tools:
            config["tools"] = [genai_types.Tool(function_declarations=[
                genai_types.FunctionDeclaration(
                    name=t.name, description=t.description, parameters_json_schema=gemini_schema(t.input_schema)
                )
                for t in request.tools
            ])]
            if request.tools_disabled:  # forced final answer: declarations stay, calls are not allowed
                config["tool_config"] = genai_types.ToolConfig(
                    function_calling_config=genai_types.FunctionCallingConfig(
                        mode=genai_types.FunctionCallingConfigMode.NONE))
        if request.json_schema is not None:
            config["response_mime_type"] = "application/json"
            config["response_json_schema"] = gemini_schema(request.json_schema)
        return genai_types.GenerateContentConfig(**config)

    def _contents(self, messages: list[LLMMessage], model: str) -> list[Any]:
        contents: list[Any] = []
        call_names: dict[str, str] = {}
        for msg in messages:
            for call in msg.tool_calls:
                call_names[call.id] = call.name
            if msg.role == "user":
                part = genai_types.Part(text=msg.content or EMPTY_USER_TEXT)
                last = contents[-1] if contents else None
                if isinstance(last, genai_types.Content) and last.role == "user" and last.parts is not None:
                    last.parts.append(part)  # keep user/model alternation (note after function responses)
                else:
                    contents.append(genai_types.Content(role="user", parts=[part]))
            elif msg.role == "assistant":
                blocks = msg.provider_blocks
                if blocks is not None and blocks.provider == self.name and blocks.model == model and blocks.blocks:
                    contents.append(blocks.blocks)
                    continue
                parts = [genai_types.Part(text=msg.content)] if msg.content else []
                parts += [
                    genai_types.Part(function_call=genai_types.FunctionCall(id=_api_id(c.id), name=c.name, args=c.arguments))
                    for c in msg.tool_calls
                ]
                if parts:
                    contents.append(genai_types.Content(role="model", parts=parts))
            elif msg.role == "tool" and msg.tool_results:
                parts = [
                    genai_types.Part(function_response=genai_types.FunctionResponse(
                        id=_api_id(r.tool_call_id),
                        name=call_names.get(r.tool_call_id, "tool"),
                        response={"error" if r.is_error else "result": r.content},
                    ))
                    for r in msg.tool_results
                ]
                contents.append(genai_types.Content(role="user", parts=parts))
        return contents

    # -- response --------------------------------------------------------------------------------

    def _parse(self, response: Any, model: str, latency_ms: float) -> LLMResponse:
        block_reason = _enum_name(getattr(getattr(response, "prompt_feedback", None), "block_reason", None))
        candidates = getattr(response, "candidates", None) or []
        candidate = candidates[0] if candidates else None
        content = getattr(candidate, "content", None)
        texts: list[str] = []
        calls: list[ToolCall] = []
        for part in getattr(content, "parts", None) or []:
            call = getattr(part, "function_call", None)
            if call is not None and getattr(call, "name", None):
                call_id = getattr(call, "id", None) or f"{GENERATED_ID_PREFIX}{next(self._ids)}"
                calls.append(ToolCall(id=call_id, name=call.name, arguments=dict(getattr(call, "args", None) or {})))
            elif getattr(part, "text", None) and not getattr(part, "thought", False):
                texts.append(part.text)
        finish = _enum_name(getattr(candidate, "finish_reason", None))
        text = "".join(texts).strip()
        refusal_category: str | None = None
        stop: StopReason
        if block_reason is not None or finish in _REFUSAL_FINISH:
            stop, text, calls = "refusal", "", []
            refusal_category = (block_reason or finish or "").lower() or None
        elif finish == "MAX_TOKENS":
            stop, calls = "max_tokens", []
        elif calls:
            stop = "tool_use"
        elif candidate is not None and finish in (None, "STOP"):
            stop = "end_turn"
        else:
            stop = "other"
        assistant = LLMMessage(
            role="assistant",
            content=text,
            tool_calls=list(calls),
            provider_blocks=ProviderBlocks(self.name, model, content) if content is not None else None,
        )
        return LLMResponse(
            text=text,
            tool_calls=calls,
            stop_reason=stop,
            provider=self.name,
            model=model,
            usage=_usage(getattr(response, "usage_metadata", None)),
            latency_ms=latency_ms,
            assistant_message=assistant,
            refusal_category=refusal_category,
            request_id=getattr(response, "response_id", None),
        )

    # -- errors ----------------------------------------------------------------------------------

    def _to_llm_error(self, exc: BaseException, model: str) -> LLMError:
        if isinstance(exc, genai_errors.APIError):
            status = exc.code if isinstance(exc.code, int) else None
            detail = short_message(f"{exc.status or ''} {exc.message or ''}")
            kind = kind_from_status(status, detail) if status is not None else LLMErrorKind.UNKNOWN
            headers = getattr(getattr(exc, "response", None), "headers", None)
            retry_after = retry_after_seconds(headers) if status == 429 else None
            return LLMError(kind, self.name, model, detail, status=status, retry_after_s=retry_after)
        kind = transport_error_kind(exc) or LLMErrorKind.UNKNOWN
        return LLMError(kind, self.name, model, f"{type(exc).__name__}: {short_message(exc)}")
