"""Provider adapter tests: the real provider classes with injected clients, never the network.

Two layers per provider:
- a duck-typed fake client that records kwargs and returns canned SDK objects (exact request/response
  mapping, forbidden parameters, SDK exceptions built from httpx2 responses);
- the REAL installed SDK client over an in-memory mock transport (proves the SDK accepts the call shape,
  serialises it as expected, and that its own parsing / exception classes map correctly).
"""
from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx
import httpx2
import openai
import pytest
from anthropic.types import Message as AnthropicMessage
from anthropic.types.beta import BetaMessage
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as gtypes
from openai.types.responses import Response as OpenAIResponse

from trusted_action_agent.interfaces import (
    FakeRule,
    FakeScript,
    LLMError,
    LLMErrorKind,
    LLMMessage,
    LLMRequest,
    LLMSettings,
    ProviderBlocks,
    ToolCall,
    ToolResult,
    ToolSpec,
)
from trusted_action_agent.llm import build_providers
from trusted_action_agent.llm.anthropic_provider import SERVER_FALLBACK_BETA, AnthropicProvider
from trusted_action_agent.llm.fake_provider import FakeLLMProvider
from trusted_action_agent.llm.gemini_provider import GeminiProvider, gemini_schema
from trusted_action_agent.llm.openai_provider import OpenAIProvider

K = LLMErrorKind
FORBIDDEN = ("temperature", "top_p", "top_k", "tool_choice", "stop_sequences")
TOOL_SCHEMA = {
    "type": "object",
    "properties": {"branch": {"type": "string", "enum": ["main", "annex"]}},
    "required": ["branch"],
    "additionalProperties": False,
}
TOOL = ToolSpec(name="listProducts", description="상품 목록 조회", input_schema=TOOL_SCHEMA)
GUARD_SCHEMA = {
    "$schema": "https://example.com/schema",
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["allow", "block"]},
        "detail": {"type": "object", "properties": {"additionalProperties": {"type": "string"}},
                   "additionalProperties": False},
    },
    "required": ["verdict", "detail"],
    "additionalProperties": False,
}


def user(text: str) -> LLMMessage:
    return LLMMessage(role="user", content=text)


def request(*messages: LLMMessage, **kwargs: Any) -> LLMRequest:
    kwargs.setdefault("timeout_s", 33.0)
    return LLMRequest(system="SYS", messages=list(messages) or [user("안녕")], **kwargs)


class Recorder:
    """Stands in for ``<client>.messages`` / ``.responses``: records kwargs, returns or raises ``result``."""

    def __init__(self, result: Any = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.result = result

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


class FakeClient:
    """Duck-typed AsyncAnthropic / AsyncOpenAI: ``with_options`` records and returns the same client."""

    def __init__(self, result: Any = None) -> None:
        self.messages = Recorder(result)
        self.responses = self.messages
        self.beta = SimpleNamespace(messages=Recorder(result))
        self.option_calls: list[dict[str, Any]] = []

    def with_options(self, **kwargs: Any) -> "FakeClient":
        self.option_calls.append(kwargs)
        return self


def http2_response(status: int, url: str, headers: dict[str, str] | None = None) -> httpx2.Response:
    return httpx2.Response(status, request=httpx2.Request("POST", url), headers=headers or {})


# =============================================================================================
# Anthropic
# =============================================================================================

ANTHROPIC_URL = "https://llm.example.com/v1/messages"


def anthropic_message(content: list[dict], stop_reason: str = "end_turn", stop_details: dict | None = None,
                      usage: dict | None = None) -> AnthropicMessage:
    return AnthropicMessage.model_validate({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-5-5",
        "content": content, "stop_reason": stop_reason, "stop_details": stop_details,
        "usage": usage or {"input_tokens": 12, "output_tokens": 7, "cache_read_input_tokens": 300,
                           "cache_creation_input_tokens": 50},
    })


TOOL_USE_CONTENT = [
    {"type": "thinking", "thinking": "", "signature": "c2lnbmF0dXJl"},
    {"type": "text", "text": "확인해 볼게요."},
    {"type": "tool_use", "id": "toolu_01", "name": "listProducts", "input": {"branch": "main"}},
]


async def test_anthropic_request_shape_never_sends_forbidden_params():
    client = FakeClient(anthropic_message([{"type": "text", "text": "안녕하세요"}]))
    provider = AnthropicProvider(None, LLMSettings(), client=client)
    await provider.complete(request(tools=[TOOL]), model="claude-sonnet-5-5")

    kwargs = client.messages.calls[0]
    for name in (*FORBIDDEN, "thinking"):
        assert name not in kwargs
    assert kwargs["model"] == "claude-sonnet-5-5" and kwargs["max_tokens"] == 1500
    assert kwargs["output_config"] == {"effort": "low"}
    assert kwargs["system"] == [{"type": "text", "text": "SYS",
                                 "cache_control": {"type": "ephemeral", "ttl": "1h"}}]
    assert kwargs["tools"] == [{"name": "listProducts", "description": "상품 목록 조회",
                                "input_schema": TOOL_SCHEMA, "strict": True}]
    assert kwargs["messages"] == [{"role": "user", "content": "안녕"}]
    assert client.option_calls == [{"timeout": 33.0, "max_retries": 0}]  # per-call clamp, no SDK retries
    assert client.beta.messages.calls == []


async def test_anthropic_plain_system_json_schema_and_5m_cache():
    client = FakeClient(anthropic_message([{"type": "text", "text": "{}"}]))
    provider = AnthropicProvider(None, LLMSettings(anthropic_cache_ttl="5m"), client=client)
    await provider.complete(request(json_schema=GUARD_SCHEMA, cache_system=False, effort="medium"), model="m")
    kwargs = client.messages.calls[0]
    assert kwargs["system"] == "SYS" and "tools" not in kwargs
    assert kwargs["output_config"] == {"effort": "medium", "format": {"type": "json_schema", "schema": GUARD_SCHEMA}}

    await provider.complete(LLMRequest(system="S2", messages=[user("x")]), model="m")
    assert client.messages.calls[1]["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "5m"}
    await provider.complete(LLMRequest(system="", messages=[user("x")]), model="m")
    assert "system" not in client.messages.calls[2]


async def test_anthropic_message_conversion_rebuilds_foreign_turns():
    client = FakeClient(anthropic_message([{"type": "text", "text": "ok"}]))
    provider = AnthropicProvider(None, LLMSettings(), client=client)
    call = ToolCall("call_9", "listProducts", {"branch": "main"})
    messages = [
        LLMMessage(role="assistant", content="지난 답변"),  # leading assistant turn is dropped
        user("복사용지 있어요?"),
        LLMMessage(role="assistant", content="네, 있어요."),
        user(""),
        LLMMessage(role="assistant", content="확인할게요.", tool_calls=[call],
                   provider_blocks=ProviderBlocks("openai", "gpt-6.1-sol", [{"type": "reasoning"}])),
        LLMMessage(role="tool", tool_results=[ToolResult("call_9", "DATA"), ToolResult("call_9", "bad args", True)]),
    ]
    await provider.complete(request(*messages), model="claude-sonnet-5-5")
    assert client.messages.calls[0]["messages"] == [
        {"role": "user", "content": "복사용지 있어요?"},
        {"role": "assistant", "content": [{"type": "text", "text": "네, 있어요."}]},
        {"role": "user", "content": "(빈 메시지)"},
        {"role": "assistant", "content": [
            {"type": "text", "text": "확인할게요."},
            {"type": "tool_use", "id": "call_9", "name": "listProducts", "input": {"branch": "main"}},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "call_9", "content": "DATA", "is_error": False},
            {"type": "tool_result", "tool_use_id": "call_9", "content": "bad args", "is_error": True},
        ]},
    ]


async def test_anthropic_tool_use_response_and_verbatim_echo_within_the_turn():
    client = FakeClient(anthropic_message(TOOL_USE_CONTENT, stop_reason="tool_use"))
    provider = AnthropicProvider(None, LLMSettings(), client=client)
    first = await provider.complete(request(user("복사용지 있어요?"), tools=[TOOL]), model="claude-sonnet-5-5")

    assert first.stop_reason == "tool_use" and first.text == "확인해 볼게요."
    assert first.tool_calls == [ToolCall("toolu_01", "listProducts", {"branch": "main"})]
    assert (first.provider, first.model, first.refusal_category) == ("anthropic", "claude-sonnet-5-5", None)
    u = first.usage
    assert (u.input_tokens, u.output_tokens, u.cache_read_tokens, u.cache_write_tokens) == (12, 7, 300, 50)
    blocks = first.assistant_message.provider_blocks
    assert blocks is not None and (blocks.provider, blocks.model) == ("anthropic", "claude-sonnet-5-5")
    assert blocks.blocks == TOOL_USE_CONTENT  # thinking signature kept byte-for-byte
    assert first.assistant_message.tool_calls == first.tool_calls

    client.messages.result = anthropic_message([{"type": "text", "text": "복사용지 있어요."}])
    tool_turn = LLMMessage(role="tool", tool_results=[ToolResult("toolu_01", "<data/>")])
    history = [user("복사용지 있어요?"), first.assistant_message, tool_turn]
    await provider.complete(request(*history, tools=[TOOL]), model="claude-sonnet-5-5")
    assert client.messages.calls[1]["messages"][1] == {"role": "assistant", "content": TOOL_USE_CONTENT}

    await provider.complete(request(*history, tools=[TOOL]), model="claude-haiku-5-5")  # other model: rebuilt
    rebuilt = client.messages.calls[2]["messages"][1]["content"]
    assert [b["type"] for b in rebuilt] == ["text", "tool_use"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("end_turn", "end_turn"), ("max_tokens", "max_tokens"), ("stop_sequence", "other"), ("pause_turn", "other"),
     ("model_context_window_exceeded", "other")],
)
async def test_anthropic_stop_reason_mapping(raw, expected):
    client = FakeClient(anthropic_message([{"type": "text", "text": "a"}], stop_reason=raw))
    resp = await AnthropicProvider(None, LLMSettings(), client=client).complete(request(), model="m")
    assert resp.stop_reason == expected


async def test_anthropic_refusal_and_truncated_tool_use():
    refusal = anthropic_message([{"type": "text", "text": "부분 출력"}], stop_reason="refusal",
                                stop_details={"type": "refusal", "category": "cyber", "explanation": "x"})
    resp = await AnthropicProvider(None, LLMSettings(), client=FakeClient(refusal)).complete(request(), model="m")
    assert (resp.stop_reason, resp.refusal_category, resp.text, resp.tool_calls) == ("refusal", "cyber", "", [])

    cut = anthropic_message(TOOL_USE_CONTENT, stop_reason="max_tokens")
    resp = await AnthropicProvider(None, LLMSettings(), client=FakeClient(cut)).complete(request(), model="m")
    assert resp.stop_reason == "max_tokens" and resp.tool_calls == []  # possibly cut input: never executed


def _anthropic_status_error(cls: type, status: int, body: dict, headers: dict[str, str] | None = None) -> Exception:
    return cls(f"Error code: {status} - {body}", response=http2_response(status, ANTHROPIC_URL, headers), body=body)


def _anthropic_body(kind: str, message: str) -> dict:
    return {"type": "error", "error": {"type": kind, "message": message}}


@pytest.mark.parametrize(
    ("exc", "kind", "status"),
    [
        (_anthropic_status_error(anthropic.BadRequestError, 400, _anthropic_body(
            "invalid_request_error", "messages: roles must alternate")), K.BAD_REQUEST, 400),
        (_anthropic_status_error(anthropic.BadRequestError, 400, _anthropic_body(
            "invalid_request_error", "Your credit balance is too low to access the Anthropic API.")), K.BILLING, 400),
        (_anthropic_status_error(anthropic.AuthenticationError, 401, _anthropic_body(
            "authentication_error", "invalid x-api-key")), K.AUTH, 401),
        (_anthropic_status_error(anthropic.PermissionDeniedError, 403, _anthropic_body(
            "permission_error", "no access")), K.AUTH, 403),
        (_anthropic_status_error(anthropic.APIStatusError, 402, _anthropic_body(
            "billing_error", "payment required")), K.BILLING, 402),
        (_anthropic_status_error(anthropic.NotFoundError, 404, _anthropic_body(
            "not_found_error", "model: claude-x")), K.BAD_REQUEST, 404),
        (_anthropic_status_error(anthropic.InternalServerError, 500, _anthropic_body("api_error", "boom")), K.SERVER, 500),
        (_anthropic_status_error(anthropic.OverloadedError, 529, _anthropic_body("overloaded_error", "busy")), K.SERVER, 529),
        (anthropic.APITimeoutError(request=httpx2.Request("POST", ANTHROPIC_URL)), K.TIMEOUT, None),
        (anthropic.APIConnectionError(request=httpx2.Request("POST", ANTHROPIC_URL)), K.NETWORK, None),
        (RuntimeError("weird"), K.UNKNOWN, None),
    ],
)
async def test_anthropic_sdk_exceptions_become_llm_errors(exc, kind, status):
    provider = AnthropicProvider(None, LLMSettings(), client=FakeClient(exc))
    with pytest.raises(LLMError) as info:
        await provider.complete(request(), model="claude-sonnet-5-5")
    assert (info.value.kind, info.value.status, info.value.provider, info.value.model) == (
        kind, status, "anthropic", "claude-sonnet-5-5")


async def test_anthropic_rate_limit_keeps_retry_after_and_request_id():
    exc = _anthropic_status_error(anthropic.RateLimitError, 429, _anthropic_body("rate_limit_error", "slow down"),
                                  {"retry-after": "7", "request-id": "req_42"})
    with pytest.raises(LLMError) as info:
        await AnthropicProvider(None, LLMSettings(), client=FakeClient(exc)).complete(request(), model="m")
    assert (info.value.kind, info.value.retry_after_s, info.value.request_id) == (K.RATE_LIMIT, 7.0, "req_42")


async def test_anthropic_server_side_fallbacks_are_opt_in_and_never_for_haiku():
    beta = BetaMessage.model_validate({
        "id": "msg_b", "type": "message", "role": "assistant", "model": "claude-sonnet-5",
        "content": [
            {"type": "fallback", "from": {"model": "claude-sonnet-5-5"}, "to": {"model": "claude-sonnet-5"},
             "trigger": {"type": "refusal", "category": "cyber"}},
            {"type": "text", "text": "답변"},
        ],
        "stop_reason": "end_turn", "usage": {"input_tokens": 1, "output_tokens": 1},
    })
    client = FakeClient(beta)
    provider = AnthropicProvider(None, LLMSettings(anthropic_server_fallbacks=True), client=client)
    resp = await provider.complete(request(), model="claude-sonnet-5-5")
    kwargs = client.beta.messages.calls[0]
    assert kwargs["betas"] == [SERVER_FALLBACK_BETA] and kwargs["fallbacks"] == "default"
    assert resp.text == "답변"
    assert [b["type"] for b in resp.assistant_message.provider_blocks.blocks] == ["text"]  # marker not echoed

    await provider.complete(request(), model="claude-haiku-5-5")
    assert len(client.messages.calls) == 1 and "fallbacks" not in client.messages.calls[0]


@pytest.mark.parametrize("cls", [AnthropicProvider, OpenAIProvider, GeminiProvider])
async def test_provider_without_key_or_client_is_an_auth_error(cls):
    with pytest.raises(LLMError) as info:
        await cls("", LLMSettings()).complete(request(), model="some-model")
    assert (info.value.kind, info.value.provider, info.value.model) == (K.AUTH, cls.name, "some-model")


# --- Anthropic: real SDK over a mock transport -----------------------------------------------------


def _real_anthropic(handler) -> tuple[AnthropicProvider, httpx2.AsyncClient]:
    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    client = anthropic.AsyncAnthropic(api_key="fixture-16090", base_url="https://llm.example.com", max_retries=0,
                                      http_client=http)
    return AnthropicProvider(None, LLMSettings(), client=client), http


async def test_anthropic_real_sdk_accepts_the_call_shape():
    seen: dict[str, Any] = {}

    def handler(req: httpx2.Request) -> httpx2.Response:
        seen["body"] = json.loads(req.content)
        seen["timeout"] = req.extensions.get("timeout")
        seen["url"] = str(req.url)
        return httpx2.Response(200, headers={"request-id": "req_abc"}, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-5-5",
            "content": TOOL_USE_CONTENT, "stop_reason": "tool_use", "stop_details": None,
            "usage": {"input_tokens": 3, "output_tokens": 2, "cache_read_input_tokens": 5,
                      "cache_creation_input_tokens": 0},
        })

    provider, http = _real_anthropic(handler)
    try:
        resp = await provider.complete(request(tools=[TOOL]), model="claude-sonnet-5-5")
    finally:
        await http.aclose()
    body = seen["body"]
    assert seen["url"] == ANTHROPIC_URL
    assert set(body) == {"model", "max_tokens", "messages", "system", "tools", "output_config", "cache_control"}
    assert body["tools"][0]["strict"] is True and body["output_config"] == {"effort": "low"}
    assert body["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert body["cache_control"] == {"type": "ephemeral", "ttl": "1h"}  # top-level: tool-loop messages prefix
    assert seen["timeout"]["read"] == 33.0  # per-call clamp reached the transport
    assert resp.tool_calls == [ToolCall("toolu_01", "listProducts", {"branch": "main"})]
    assert resp.request_id == "req_abc" and resp.usage.cache_read_tokens == 5


@pytest.mark.parametrize(
    ("status", "error", "headers", "kind"),
    [
        (429, ("rate_limit_error", "rate limited"), {"retry-after": "3"}, K.RATE_LIMIT),
        (400, ("invalid_request_error", "Your credit balance is too low"), {}, K.BILLING),
        (400, ("invalid_request_error", "tools.0: bad schema"), {}, K.BAD_REQUEST),
        (401, ("authentication_error", "invalid x-api-key"), {}, K.AUTH),
        (529, ("overloaded_error", "Overloaded"), {}, K.SERVER),
        (500, ("api_error", "Internal"), {}, K.SERVER),
    ],
)
async def test_anthropic_real_sdk_http_errors(status, error, headers, kind):
    def handler(req: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(status, headers=headers, json=_anthropic_body(*error))

    provider, http = _real_anthropic(handler)
    try:
        with pytest.raises(LLMError) as info:
            await provider.complete(request(), model="claude-sonnet-5-5")
    finally:
        await http.aclose()
    assert info.value.kind is kind and info.value.status == status
    if status == 429:
        assert info.value.retry_after_s == 3.0


@pytest.mark.parametrize(("exc", "kind"), [(httpx2.ReadTimeout("slow"), K.TIMEOUT), (httpx2.ConnectError("down"), K.NETWORK)])
async def test_anthropic_real_sdk_transport_failures(exc, kind):
    def handler(req: httpx2.Request) -> httpx2.Response:
        raise exc

    provider, http = _real_anthropic(handler)
    try:
        with pytest.raises(LLMError) as info:
            await provider.complete(request(), model="claude-sonnet-5-5")
    finally:
        await http.aclose()
    assert info.value.kind is kind


# =============================================================================================
# OpenAI (Responses API)
# =============================================================================================

OPENAI_URL = "https://llm.example.com/v1/responses"
OPENAI_OUTPUT = [
    {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "gAAAA"},
    {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "listProducts",
     "arguments": "{\"branch\": \"main\"}", "status": "completed"},
]


def openai_response(output: list[dict], status: str = "completed", incomplete: str | None = None,
                    usage: dict | None = None, error: dict | None = None) -> OpenAIResponse:
    return OpenAIResponse.model_validate({
        "id": "resp_1", "object": "response", "created_at": 1.0, "model": "gpt-6.1-sol", "status": status,
        "parallel_tool_calls": True, "tool_choice": "auto", "tools": [], "output": output, "error": error,
        "incomplete_details": {"reason": incomplete} if incomplete else None,
        "usage": usage or {"input_tokens": 100, "input_tokens_details": {"cached_tokens": 60, "cache_write_tokens": 10},
                           "output_tokens": 20, "output_tokens_details": {"reasoning_tokens": 5}, "total_tokens": 120},
    })


def text_message(text: str) -> dict:
    return {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}]}


async def test_openai_request_shape_never_sends_forbidden_params():
    client = FakeClient(openai_response([text_message("안녕하세요")]))
    provider = OpenAIProvider(None, LLMSettings(), client=client)
    await provider.complete(request(tools=[TOOL]), model="gpt-6.1-sol")
    kwargs = client.responses.calls[0]
    for name in FORBIDDEN:
        assert name not in kwargs
    assert kwargs["model"] == "gpt-6.1-sol" and kwargs["instructions"] == "SYS"
    assert kwargs["input"] == [{"role": "user", "content": "안녕"}]
    assert kwargs["reasoning"] == {"effort": "low"} and kwargs["max_output_tokens"] == 1500
    assert kwargs["store"] is False and kwargs["include"] == ["reasoning.encrypted_content"]
    assert kwargs["tools"] == [{"type": "function", "name": "listProducts", "description": "상품 목록 조회",
                                "parameters": TOOL_SCHEMA, "strict": True}]
    assert "text" not in kwargs
    assert client.option_calls == [{"timeout": 33.0, "max_retries": 0}]


async def test_openai_json_schema_uses_text_format():
    client = FakeClient(openai_response([text_message('{"verdict":"allow"}')]))
    await OpenAIProvider(None, LLMSettings(), client=client).complete(request(json_schema=GUARD_SCHEMA), model="m")
    assert client.responses.calls[0]["text"] == {
        "format": {"type": "json_schema", "name": "output", "schema": GUARD_SCHEMA, "strict": True}}


async def test_openai_items_conversion_and_echo():
    client = FakeClient(openai_response([text_message("ok")]))
    provider = OpenAIProvider(None, LLMSettings(), client=client)
    call = ToolCall("toolu_7", "listProducts", {"branch": "annex"})
    messages = [
        user("케이블 있어요?"),
        LLMMessage(role="assistant", content="확인할게요.", tool_calls=[call],
                   provider_blocks=ProviderBlocks("anthropic", "claude-sonnet-5-5", [{"type": "thinking"}])),
        LLMMessage(role="tool", tool_results=[ToolResult("toolu_7", "DATA"), ToolResult("toolu_7", "no", True)]),
    ]
    await provider.complete(request(*messages), model="gpt-6.1-sol")
    assert client.responses.calls[0]["input"] == [
        {"role": "user", "content": "케이블 있어요?"},
        {"role": "assistant", "content": "확인할게요."},
        {"type": "function_call", "call_id": "toolu_7", "name": "listProducts", "arguments": '{"branch": "annex"}'},
        {"type": "function_call_output", "call_id": "toolu_7", "output": "DATA"},
        {"type": "function_call_output", "call_id": "toolu_7", "output": "ERROR: no"},
    ]

    client.responses.result = openai_response(OPENAI_OUTPUT)
    first = await provider.complete(request(user("복사용지?"), tools=[TOOL]), model="gpt-6.1-sol")
    tool_turn = LLMMessage(role="tool", tool_results=[ToolResult("call_1", "DATA")])
    await provider.complete(request(user("복사용지?"), first.assistant_message, tool_turn), model="gpt-6.1-sol")
    assert client.responses.calls[2]["input"] == [
        {"role": "user", "content": "복사용지?"}, *OPENAI_OUTPUT,
        {"type": "function_call_output", "call_id": "call_1", "output": "DATA"},
    ]


async def test_openai_response_mapping():
    client = FakeClient(openai_response([*OPENAI_OUTPUT, text_message("잠시만요.")]))
    resp = await OpenAIProvider(None, LLMSettings(), client=client).complete(request(), model="gpt-6.1-sol")
    assert resp.stop_reason == "tool_use" and resp.text == "잠시만요."
    assert resp.tool_calls == [ToolCall("call_1", "listProducts", {"branch": "main"})]
    u = resp.usage
    assert (u.input_tokens, u.output_tokens, u.cache_read_tokens, u.cache_write_tokens) == (30, 20, 60, 10)
    assert resp.assistant_message.provider_blocks.blocks[:2] == OPENAI_OUTPUT

    plain = await OpenAIProvider(None, LLMSettings(), client=FakeClient(openai_response([text_message("네")]))).complete(
        request(), model="m")
    assert (plain.stop_reason, plain.text, plain.tool_calls) == ("end_turn", "네", [])


async def test_openai_refusal_incomplete_and_failed_responses():
    refusal = openai_response([{"type": "message", "id": "m", "role": "assistant", "status": "completed",
                                "content": [{"type": "refusal", "refusal": "I can't help with that."}]}])
    resp = await OpenAIProvider(None, LLMSettings(), client=FakeClient(refusal)).complete(request(), model="m")
    assert (resp.stop_reason, resp.text) == ("refusal", "")

    filtered = openai_response([text_message("부분")], status="incomplete", incomplete="content_filter")
    resp = await OpenAIProvider(None, LLMSettings(), client=FakeClient(filtered)).complete(request(), model="m")
    assert (resp.stop_reason, resp.refusal_category, resp.text) == ("refusal", "content_filter", "")

    cut = openai_response([*OPENAI_OUTPUT, text_message("잘린")], status="incomplete", incomplete="max_output_tokens")
    resp = await OpenAIProvider(None, LLMSettings(), client=FakeClient(cut)).complete(request(), model="m")
    assert (resp.stop_reason, resp.tool_calls, resp.text) == ("max_tokens", [], "잘린")

    failed = openai_response([], status="failed", error={"code": "server_error", "message": "boom"})
    with pytest.raises(LLMError) as info:
        await OpenAIProvider(None, LLMSettings(), client=FakeClient(failed)).complete(request(), model="m")
    assert info.value.kind is K.SERVER


async def test_openai_invalid_tool_arguments_become_empty_dict():
    bad = openai_response([{"type": "function_call", "call_id": "c1", "name": "listProducts", "arguments": "{oops"}])
    resp = await OpenAIProvider(None, LLMSettings(), client=FakeClient(bad)).complete(request(), model="m")
    assert resp.tool_calls == [ToolCall("c1", "listProducts", {})]


def _openai_status_error(cls: type, status: int, body: dict, headers: dict[str, str] | None = None) -> Exception:
    return cls(f"Error code: {status} - {{'error': {body}}}", response=http2_response(status, OPENAI_URL, headers),
               body=body)


@pytest.mark.parametrize(
    ("exc", "kind", "status"),
    [
        (_openai_status_error(openai.RateLimitError, 429, {
            "message": "You exceeded your current quota, please check your plan and billing details.",
            "type": "insufficient_quota", "code": "insufficient_quota"}), K.BILLING, 429),
        (_openai_status_error(openai.RateLimitError, 429, {
            "message": "Rate limit reached for requests", "type": "requests", "code": "rate_limit_exceeded"}),
         K.RATE_LIMIT, 429),
        (_openai_status_error(openai.AuthenticationError, 401, {"message": "Incorrect API key"}), K.AUTH, 401),
        (_openai_status_error(openai.BadRequestError, 400, {"message": "Invalid schema"}), K.BAD_REQUEST, 400),
        (_openai_status_error(openai.InternalServerError, 503, {"message": "overloaded"}), K.SERVER, 503),
        (openai.APITimeoutError(request=httpx2.Request("POST", OPENAI_URL)), K.TIMEOUT, None),
        (openai.APIConnectionError(request=httpx2.Request("POST", OPENAI_URL)), K.NETWORK, None),
    ],
)
async def test_openai_sdk_exceptions_become_llm_errors(exc, kind, status):
    with pytest.raises(LLMError) as info:
        await OpenAIProvider(None, LLMSettings(), client=FakeClient(exc)).complete(request(), model="gpt-6.1-sol")
    assert (info.value.kind, info.value.status, info.value.provider) == (kind, status, "openai")


async def test_openai_real_sdk_accepts_the_call_shape_and_maps_errors():
    seen: dict[str, Any] = {}
    replies = [
        httpx2.Response(200, headers={"x-request-id": "req_o"}, json=openai_response(OPENAI_OUTPUT).model_dump(mode="json")),
        httpx2.Response(429, headers={"retry-after-ms": "250"},
                        json={"error": {"message": "Rate limit reached", "type": "requests", "code": "rate_limit_exceeded"}}),
    ]

    def handler(req: httpx2.Request) -> httpx2.Response:
        seen["body"] = json.loads(req.content)
        seen["timeout"] = req.extensions.get("timeout")
        return replies.pop(0)

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    client = openai.AsyncOpenAI(api_key="fixture-29062", base_url="https://llm.example.com/v1", max_retries=0, http_client=http)
    provider = OpenAIProvider(None, LLMSettings(), client=client)
    try:
        resp = await provider.complete(request(tools=[TOOL]), model="gpt-6.1-sol")
        with pytest.raises(LLMError) as info:
            await provider.complete(request(), model="gpt-6.1-sol")
    finally:
        await http.aclose()
    assert resp.tool_calls == [ToolCall("call_1", "listProducts", {"branch": "main"})]
    assert resp.request_id == "req_o"
    body = seen["body"]
    assert set(body) == {"model", "input", "instructions", "reasoning", "max_output_tokens", "store", "include"}
    assert seen["timeout"]["read"] == 33.0
    assert (info.value.kind, info.value.retry_after_s) == (K.RATE_LIMIT, 0.25)


# =============================================================================================
# Gemini
# =============================================================================================


def gemini_response(parts: list[dict] | None, finish: str | None = "STOP", block_reason: str | None = None,
                    usage: dict | None = None) -> gtypes.GenerateContentResponse:
    data: dict[str, Any] = {
        "usage_metadata": usage or {"prompt_token_count": 50, "candidates_token_count": 10,
                                    "cached_content_token_count": 20, "thoughts_token_count": 7},
        "response_id": "gr_1",
    }
    if parts is not None:
        data["candidates"] = [{"content": {"role": "model", "parts": parts}, "finish_reason": finish}]
    if block_reason:
        data["prompt_feedback"] = {"block_reason": block_reason}
    return gtypes.GenerateContentResponse.model_validate(data)


class FakeGenaiClient:
    def __init__(self, result: Any) -> None:
        self.recorder = Recorder(result)
        self.aio = SimpleNamespace(models=SimpleNamespace(generate_content=self.recorder.create))


async def test_gemini_request_shape():
    client = FakeGenaiClient(gemini_response([{"text": "안녕하세요"}]))
    await GeminiProvider(None, LLMSettings(), client=client).complete(request(tools=[TOOL]), model="gemini-3.8-flash")
    kwargs = client.recorder.calls[0]
    assert kwargs["model"] == "gemini-3.8-flash"
    config: gtypes.GenerateContentConfig = kwargs["config"]
    assert config.system_instruction == "SYS" and config.max_output_tokens == 1500
    assert config.thinking_config.thinking_level == gtypes.ThinkingLevel.LOW
    assert config.http_options.timeout == 33000
    assert config.automatic_function_calling.disable is True
    assert (config.temperature, config.top_p, config.top_k, config.tool_config) == (None, None, None, None)
    declaration = config.tools[0].function_declarations[0]
    assert declaration.name == "listProducts" and declaration.description == "상품 목록 조회"
    assert declaration.parameters_json_schema == {k: v for k, v in TOOL_SCHEMA.items() if k != "additionalProperties"}
    assert config.response_mime_type is None


def test_gemini_schema_strips_only_unsupported_keywords():
    cleaned = gemini_schema(GUARD_SCHEMA)
    assert "$schema" not in cleaned and "additionalProperties" not in cleaned
    detail = cleaned["properties"]["detail"]
    assert "additionalProperties" not in detail
    assert detail["properties"] == {"additionalProperties": {"type": "string"}}  # a property *name* is kept
    assert "additionalProperties" in GUARD_SCHEMA  # input untouched


async def test_gemini_json_schema_and_effort():
    client = FakeGenaiClient(gemini_response([{"text": '{"verdict":"allow"}'}]))
    await GeminiProvider(None, LLMSettings(), client=client).complete(
        request(json_schema=GUARD_SCHEMA, effort="high"), model="m")
    config = client.recorder.calls[0]["config"]
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema == gemini_schema(GUARD_SCHEMA)
    assert config.thinking_config.thinking_level == gtypes.ThinkingLevel.HIGH and config.tools is None


async def test_gemini_contents_conversion_and_echo():
    client = FakeGenaiClient(gemini_response([{"function_call": {"name": "listProducts", "args": {"branch": "main"}}}]))
    provider = GeminiProvider(None, LLMSettings(), client=client)
    first = await provider.complete(request(user("복사용지?"), tools=[TOOL]), model="gemini-3.8-flash")
    assert first.tool_calls == [ToolCall("gemini-gen-1", "listProducts", {"branch": "main"})]
    assert first.stop_reason == "tool_use"

    foreign = LLMMessage(role="assistant", content="확인", tool_calls=[ToolCall("toolu_3", "getPrices", {"sku": "A"})])
    messages = [
        user("복사용지?"), first.assistant_message,
        LLMMessage(role="tool", tool_results=[ToolResult("gemini-gen-1", "DATA")]),
        foreign,
        LLMMessage(role="tool", tool_results=[ToolResult("toolu_3", "bad", True)]),
    ]
    client.recorder.result = gemini_response([{"text": "끝"}])
    await provider.complete(request(*messages), model="gemini-3.8-flash")
    contents = client.recorder.calls[1]["contents"]
    assert contents[0].role == "user" and contents[0].parts[0].text == "복사용지?"
    assert contents[1] is first.assistant_message.provider_blocks.blocks  # raw candidate content echoed
    echoed = contents[2].parts[0].function_response
    assert (contents[2].role, echoed.id, echoed.name, echoed.response) == ("user", None, "listProducts", {"result": "DATA"})
    rebuilt = contents[3]
    assert rebuilt.role == "model" and rebuilt.parts[0].text == "확인"
    assert (rebuilt.parts[1].function_call.id, rebuilt.parts[1].function_call.name) == ("toolu_3", "getPrices")
    error_part = contents[4].parts[0].function_response
    assert (error_part.id, error_part.name, error_part.response) == ("toolu_3", "getPrices", {"error": "bad"})


async def test_gemini_response_mapping():
    parts = [{"text": "생각 중", "thought": True}, {"text": "복사용지 있어요."}]
    resp = await GeminiProvider(None, LLMSettings(), client=FakeGenaiClient(gemini_response(parts))).complete(
        request(), model="gemini-3.8-flash")
    assert (resp.text, resp.stop_reason, resp.request_id) == ("복사용지 있어요.", "end_turn", "gr_1")
    u = resp.usage
    assert (u.input_tokens, u.output_tokens, u.cache_read_tokens, u.cache_write_tokens) == (30, 17, 20, 0)


@pytest.mark.parametrize(
    ("response", "stop", "category"),
    [
        (gemini_response(None, block_reason="SAFETY"), "refusal", "safety"),
        (gemini_response([{"text": "부분"}], finish="PROHIBITED_CONTENT"), "refusal", "prohibited_content"),
        (gemini_response([{"text": "잘린"}, {"function_call": {"name": "x", "args": {}}}], finish="MAX_TOKENS"),
         "max_tokens", None),
        (gemini_response(None), "other", None),
        (gemini_response([{"text": "x"}], finish="MALFORMED_FUNCTION_CALL"), "other", None),
    ],
)
async def test_gemini_stop_and_refusal_mapping(response, stop, category):
    resp = await GeminiProvider(None, LLMSettings(), client=FakeGenaiClient(response)).complete(request(), model="m")
    assert (resp.stop_reason, resp.refusal_category) == (stop, category)
    assert resp.tool_calls == []
    if stop == "refusal":
        assert resp.text == ""


def _genai_error(cls: type, code: int, status: str, message: str) -> Exception:
    return cls(code, {"error": {"code": code, "status": status, "message": message}})


@pytest.mark.parametrize(
    ("exc", "kind"),
    [
        (_genai_error(genai_errors.ClientError, 429, "RESOURCE_EXHAUSTED", "You exceeded your current quota"), K.RATE_LIMIT),
        (_genai_error(genai_errors.ClientError, 400, "INVALID_ARGUMENT", "API key not valid. Please pass a valid API key."), K.AUTH),
        (_genai_error(genai_errors.ClientError, 400, "FAILED_PRECONDITION", "Please enable billing on your project"), K.BILLING),
        (_genai_error(genai_errors.ClientError, 400, "INVALID_ARGUMENT", "Invalid JSON payload"), K.BAD_REQUEST),
        (_genai_error(genai_errors.ClientError, 403, "PERMISSION_DENIED", "denied"), K.AUTH),
        (_genai_error(genai_errors.ServerError, 503, "UNAVAILABLE", "overloaded"), K.SERVER),
        (httpx.ReadTimeout("slow"), K.TIMEOUT),
        (httpx.ConnectError("down"), K.NETWORK),
        (ValueError("odd"), K.UNKNOWN),
    ],
)
async def test_gemini_sdk_exceptions_become_llm_errors(exc, kind):
    with pytest.raises(LLMError) as info:
        await GeminiProvider(None, LLMSettings(), client=FakeGenaiClient(exc)).complete(request(), model="m")
    assert info.value.kind is kind and info.value.provider == "gemini"


async def test_gemini_real_sdk_accepts_the_call_shape():
    bodies: list[dict[str, Any]] = []
    replies = [
        httpx.Response(200, json={
            "candidates": [{"content": {"role": "model", "parts": [
                {"functionCall": {"name": "listProducts", "args": {"branch": "annex"}}}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 1}}),
        httpx.Response(429, json={"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "slow down"}}),
    ]

    def handler(req: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(req.content))
        return replies.pop(0)

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = genai.Client(api_key="fixture-38343", http_options=gtypes.HttpOptions(
        httpx_async_client=http, retry_options=gtypes.HttpRetryOptions(attempts=1)))
    provider = GeminiProvider(None, LLMSettings(), client=client)
    try:
        resp = await provider.complete(request(tools=[TOOL]), model="gemini-3.8-flash")
        with pytest.raises(LLMError) as info:
            await provider.complete(request(), model="gemini-3.8-flash")
    finally:
        await http.aclose()
    assert resp.tool_calls == [ToolCall("gemini-gen-1", "listProducts", {"branch": "annex"})]
    body = bodies[0]
    assert body["systemInstruction"]["parts"][0]["text"] == "SYS"
    declaration = body["tools"][0]["functionDeclarations"][0]
    schema = declaration.get("parametersJsonSchema") or declaration["parameters_json_schema"]  # SDK 2.33 sends the proto name
    assert declaration["name"] == "listProducts" and schema["required"] == ["branch"]
    assert "additionalProperties" not in schema
    assert info.value.kind is K.RATE_LIMIT and info.value.status == 429


# =============================================================================================
# build_providers
# =============================================================================================


def test_build_providers_test_mode_returns_only_the_fake():
    script = FakeScript(default_text="테스트")
    providers = build_providers(LLMSettings(), {"ANTHROPIC_API_KEY": "fixture-39766"}, test_mode=True, fake_script=script)
    assert list(providers) == ["fake"]
    assert isinstance(providers["fake"], FakeLLMProvider) and providers["fake"].script is script


async def test_build_providers_real_mode_creates_only_configured_providers():
    settings = LLMSettings()
    env = {"ANTHROPIC_API_KEY": "fixture-40092", "OPENAI_API_KEY": "fixture-40125", "GEMINI_API_KEY": "  "}
    providers = build_providers(settings, env, test_mode=False)
    assert sorted(providers) == ["anthropic", "openai"]
    assert isinstance(providers["anthropic"], AnthropicProvider) and isinstance(providers["openai"], OpenAIProvider)
    assert build_providers(settings, {"GEMINI_API_KEY": "AIza-x"}, test_mode=False).keys() == {"gemini"}
    assert build_providers(settings, {}, test_mode=False) == {}

    anthropic_client = providers["anthropic"]._get_client()  # lazily built, offline
    openai_client = providers["openai"]._get_client()
    try:
        assert anthropic_client.max_retries == 0 and anthropic_client.timeout == 45.0
        assert openai_client.max_retries == 0 and openai_client.timeout == 45.0
    finally:
        await anthropic_client.close()
        await openai_client.close()


# =============================================================================================
# forced final answer: tools stay declared, the provider's "none" tool choice is sent
# =============================================================================================

FINAL_HISTORY = [
    LLMMessage(role="user", content="복사용지 재고 알려 줘"),
    LLMMessage(role="assistant", content="", tool_calls=[ToolCall("toolu_9", "listProducts", {"branch": "main"})]),
    LLMMessage(role="tool", tool_results=[ToolResult("toolu_9", "DATA")]),
    LLMMessage(role="user", content="[시스템 알림] 최종 답변 단계다."),
]


async def test_anthropic_tools_disabled_sends_tool_choice_none_and_keeps_tools():
    client = FakeClient(anthropic_message([{"type": "text", "text": "복사용지는 12박스 남았어요."}]))
    provider = AnthropicProvider(None, LLMSettings(), client=client)
    resp = await provider.complete(request(*FINAL_HISTORY, tools=[TOOL], tools_disabled=True), model="claude-sonnet-5-5")
    kwargs = client.messages.calls[0]
    assert kwargs["tool_choice"] == {"type": "none"}
    assert [t["name"] for t in kwargs["tools"]] == ["listProducts"]  # tool_use history needs the definitions
    for name in ("temperature", "top_p", "top_k", "thinking", "stop_sequences"):
        assert name not in kwargs
    assert kwargs["messages"][-1] == {"role": "user", "content": "[시스템 알림] 최종 답변 단계다."}
    assert kwargs["messages"][-2]["content"][0]["type"] == "tool_result"
    assert resp.text == "복사용지는 12박스 남았어요."
    # without tools there is nothing to disable: no tool_choice at all
    await provider.complete(request(tools_disabled=True), model="claude-sonnet-5-5")
    assert "tool_choice" not in client.messages.calls[1] and "tools" not in client.messages.calls[1]


async def test_anthropic_real_sdk_serialises_tool_choice_none():
    seen: dict[str, Any] = {}

    def handler(req: httpx2.Request) -> httpx2.Response:
        seen["body"] = json.loads(req.content)
        return httpx2.Response(200, json={
            "id": "msg_2", "type": "message", "role": "assistant", "model": "claude-sonnet-5-5",
            "content": [{"type": "text", "text": "답"}], "stop_reason": "end_turn", "stop_details": None,
            "usage": {"input_tokens": 3, "output_tokens": 2}})

    provider, http = _real_anthropic(handler)
    try:
        await provider.complete(request(*FINAL_HISTORY, tools=[TOOL], tools_disabled=True), model="claude-sonnet-5-5")
    finally:
        await http.aclose()
    body = seen["body"]
    assert body["tool_choice"] == {"type": "none"} and body["tools"][0]["name"] == "listProducts"
    assert set(body) == {"model", "max_tokens", "messages", "system", "tools", "tool_choice", "output_config",
                         "cache_control"}


async def test_openai_tools_disabled_sends_tool_choice_none():
    client = FakeClient(openai_response([text_message("답")]))
    provider = OpenAIProvider(None, LLMSettings(), client=client)
    await provider.complete(request(*FINAL_HISTORY, tools=[TOOL], tools_disabled=True), model="gpt-6.1-sol")
    kwargs = client.responses.calls[0]
    assert kwargs["tool_choice"] == "none" and kwargs["tools"][0]["name"] == "listProducts"
    assert "temperature" not in kwargs and "top_p" not in kwargs
    assert kwargs["input"][-1] == {"role": "user", "content": "[시스템 알림] 최종 답변 단계다."}
    assert kwargs["input"][-2]["type"] == "function_call_output"


async def test_openai_real_sdk_serialises_tool_choice_none():
    seen: dict[str, Any] = {}

    def handler(req: httpx2.Request) -> httpx2.Response:
        seen["body"] = json.loads(req.content)
        return httpx2.Response(200, json=openai_response([text_message("답")]).model_dump(mode="json"))

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    client = openai.AsyncOpenAI(api_key="fixture-44778", base_url="https://llm.example.com/v1", max_retries=0, http_client=http)
    try:
        resp = await OpenAIProvider(None, LLMSettings(), client=client).complete(
            request(*FINAL_HISTORY, tools=[TOOL], tools_disabled=True), model="gpt-6.1-sol")
    finally:
        await http.aclose()
    assert seen["body"]["tool_choice"] == "none" and resp.text == "답"


async def test_gemini_tools_disabled_sets_function_calling_mode_none_and_merges_user_turns():
    client = FakeGenaiClient(gemini_response([{"text": "답"}]))
    provider = GeminiProvider(None, LLMSettings(), client=client)
    await provider.complete(request(*FINAL_HISTORY, tools=[TOOL], tools_disabled=True), model="gemini-3.8-flash")
    kwargs = client.recorder.calls[0]
    config: gtypes.GenerateContentConfig = kwargs["config"]
    assert config.tool_config.function_calling_config.mode == gtypes.FunctionCallingConfigMode.NONE
    assert config.tools[0].function_declarations[0].name == "listProducts"
    assert (config.temperature, config.top_p, config.top_k) == (None, None, None)
    contents = kwargs["contents"]
    assert [c.role for c in contents] == ["user", "model", "user"]  # note merged into the function-response turn
    assert contents[-1].parts[0].function_response is not None
    assert contents[-1].parts[1].text == "[시스템 알림] 최종 답변 단계다."
    # a normal request keeps tool_config unset (auto)
    await provider.complete(request(tools=[TOOL]), model="gemini-3.8-flash")
    assert client.recorder.calls[1]["config"].tool_config is None


async def test_gemini_real_sdk_serialises_function_calling_mode_none():
    bodies: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(req.content))
        return httpx.Response(200, json={
            "candidates": [{"content": {"role": "model", "parts": [{"text": "답"}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 1}})

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = genai.Client(api_key="fixture-46867", http_options=gtypes.HttpOptions(
        httpx_async_client=http, retry_options=gtypes.HttpRetryOptions(attempts=1)))
    try:
        resp = await GeminiProvider(None, LLMSettings(), client=client).complete(
            request(*FINAL_HISTORY, tools=[TOOL], tools_disabled=True), model="gemini-3.8-flash")
    finally:
        await http.aclose()
    tool_config = bodies[0].get("toolConfig") or bodies[0]["tool_config"]
    calling = tool_config.get("functionCallingConfig") or tool_config["function_calling_config"]
    assert calling["mode"] == "NONE" and resp.text == "답"


async def test_fake_provider_never_calls_tools_when_disabled():
    script = FakeScript(rules=[FakeRule(pattern="재고", tool_calls=[{"name": "listProducts", "arguments": {}}])],
                        default_text="도구 없이 답해요")
    provider = FakeLLMProvider(script)
    called = await provider.complete(request(user("재고"), tools=[TOOL]), model="m")
    disabled = await provider.complete(request(user("재고"), tools=[TOOL], tools_disabled=True), model="m")
    assert called.tool_calls and not disabled.tool_calls and disabled.text == "도구 없이 답해요"
