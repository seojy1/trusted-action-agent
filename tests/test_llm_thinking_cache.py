"""Output budget (8000 default, max_tokens stop), "+nothink" thinking-off variants and the Anthropic
tool-loop prompt cache. Injected / mock-transport clients only, never the network."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest

from trusted_action_agent.config import (
    DEFAULT_MAIN_CHAIN,
    NOTHINK_SUFFIX,
    format_chain_entry,
    load_settings,
    parse_chain,
    read_env_file,
)
from trusted_action_agent.interfaces import (
    DEFAULT_MAX_TOKENS,
    FakeRule,
    FakeScript,
    LLMError,
    LLMErrorKind,
    LLMMessage,
    LLMRequest,
    LLMSettings,
    ModelSpec,
    ProviderBlocks,
    ToolCall,
    ToolResult,
    ToolSpec,
    thinking_off_request,
)
from trusted_action_agent.llm.anthropic_provider import MAX_CACHE_BREAKPOINTS, AnthropicProvider, count_cache_breakpoints
from trusted_action_agent.llm.fake_provider import FakeLLMProvider
from trusted_action_agent.llm.gemini_provider import GeminiProvider
from trusted_action_agent.llm.gemini_provider import _usage as gemini_usage
from trusted_action_agent.llm.openai_provider import OpenAIProvider
from trusted_action_agent.llm.openai_provider import _usage as openai_usage
from trusted_action_agent.llm.router import LLMRouter

TOOL = ToolSpec(name="listProducts", description="상품 조회", input_schema={
    "type": "object", "properties": {"branch": {"type": "string"}}, "required": ["branch"],
    "additionalProperties": False})
EPHEMERAL_1H = {"type": "ephemeral", "ttl": "1h"}
EPHEMERAL_5M = {"type": "ephemeral", "ttl": "5m"}


class Recorder:
    def __init__(self, result: Any = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.result = result

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.result


class FakeClient:
    def __init__(self, result: Any = None) -> None:
        self.messages = Recorder(result)
        self.responses = self.messages
        self.beta = SimpleNamespace(messages=Recorder(result))

    def with_options(self, **_: Any) -> "FakeClient":
        return self


def text_message(text: str = "답", usage: dict | None = None) -> anthropic.types.Message:
    return anthropic.types.Message.model_validate({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-5-5",
        "content": [{"type": "text", "text": text}], "stop_reason": "end_turn", "stop_details": None,
        "usage": usage or {"input_tokens": 10, "output_tokens": 5},
    })


def request(*messages: LLMMessage, **kwargs: Any) -> LLMRequest:
    kwargs.setdefault("timeout_s", 30.0)
    return LLMRequest(system="SYS", messages=list(messages) or [LLMMessage("user", "안녕")], **kwargs)


# a turn in its third step: user -> assistant(tool_use) -> tool_result -> assistant(tool_use) -> tool_result
TOOL_LOOP = [
    LLMMessage("user", "복사용지 있어요?"),
    LLMMessage("assistant", "", tool_calls=[ToolCall("toolu_1", "listProducts", {"branch": "main"})],
               provider_blocks=ProviderBlocks("anthropic", "claude-sonnet-5-5", [
                   {"type": "thinking", "thinking": "", "signature": "c2ln"},
                   {"type": "tool_use", "id": "toolu_1", "name": "listProducts", "input": {"branch": "main"}}])),
    LLMMessage("tool", tool_results=[ToolResult("toolu_1", "복사용지 12박스")]),
    LLMMessage("assistant", "", tool_calls=[ToolCall("toolu_2", "listProducts", {"branch": "annex"})],
               provider_blocks=ProviderBlocks("anthropic", "claude-sonnet-5-5", [
                   {"type": "tool_use", "id": "toolu_2", "name": "listProducts", "input": {"branch": "annex"}}])),
    LLMMessage("tool", tool_results=[ToolResult("toolu_2", "케이블 3개")]),
]


# =============================================================================================
# 1. output budget
# =============================================================================================


def test_default_output_cap_is_8000_everywhere() -> None:
    assert DEFAULT_MAX_TOKENS == 8000
    assert all(spec.max_tokens == 8000 for spec in parse_chain(DEFAULT_MAIN_CHAIN))
    assert all(spec.max_tokens == 8000 for spec in LLMSettings().main_chain)
    assert ModelSpec("anthropic", "claude-sonnet-5-5").max_tokens == 8000
    assert parse_chain("anthropic:claude-sonnet-5-5:medium")[0].max_tokens == 8000  # omitted field
    assert load_settings({"TEST_MODE": "1"}, env_file=None).llm.main_chain[0].max_tokens == 8000


def test_env_example_main_chain_uses_8000(repo_root: Path) -> None:
    values = read_env_file(repo_root / ".env.example")
    chain = parse_chain(values.get("LLM_MAIN_CHAIN") or DEFAULT_MAIN_CHAIN)
    assert [s.max_tokens for s in chain] == [8000, 8000]
    assert ":4000" not in (values.get("LLM_MAIN_CHAIN") or DEFAULT_MAIN_CHAIN)


async def test_router_logs_a_max_tokens_stop_clearly(caplog: pytest.LogCaptureFixture) -> None:
    provider = FakeLLMProvider(FakeScript(rules=[FakeRule(".", text="잘린 답", stop_reason="max_tokens")]))
    settings = LLMSettings(main_chain=[ModelSpec("anthropic", "claude-sonnet-5-5", "medium", 8000, 45.0)])
    router = LLMRouter({"anthropic": provider}, settings, clock=lambda: 1000.0)
    caplog.set_level(logging.INFO)
    resp = await router.complete(request(), deadline=1240.0)
    assert resp.stop_reason == "max_tokens"  # returned, not an error: the handler decides what the user sees
    [record] = [r for r in caplog.records if getattr(r, "event", None) == "llm.max_tokens"]
    assert record.levelname == "WARNING"
    fields = record.fields  # type: ignore[attr-defined]
    assert (fields.get("max_tokens"), fields.get("effort"), fields.get("model")) == (8000, "medium", "claude-sonnet-5-5")


# =============================================================================================
# 3. thinking off (+nothink)
# =============================================================================================


def test_parse_chain_nothink_forms_and_round_trip() -> None:
    sonnet, haiku = parse_chain("anthropic:claude-sonnet-5-5:low+nothink,anthropic:claude-haiku-5-5:MEDIUM+NoThink:6000:30")
    assert (sonnet.effort, sonnet.thinking, sonnet.max_tokens) == ("low", "off", 8000)
    assert (haiku.effort, haiku.thinking, haiku.max_tokens, haiku.timeout_s) == ("medium", "off", 6000, 30.0)
    assert parse_chain("anthropic:claude-sonnet-5-5:low")[0].thinking == "auto"  # backward compatible
    for spec in (sonnet, haiku, *parse_chain("openai:gpt-6.1-sol:high:9000:50")):
        assert parse_chain(format_chain_entry(spec)) == [spec]
    assert format_chain_entry(sonnet, full=False) == "anthropic:claude-sonnet-5-5:low+nothink"
    assert NOTHINK_SUFFIX == "+nothink"


@pytest.mark.parametrize("entry", [
    "anthropic:claude-opus-5-5:low+nothink",
    "openai:gpt-6.1-sol:low+nothink",
    "gemini:gemini-3.8-flash:low+nothink",
    "fake:fake-a:low+nothink",
    "openai:claude-sonnet-5-5:low+nothink",  # right model id, wrong provider
])
def test_parse_chain_rejects_nothink_for_models_that_always_think(entry: str) -> None:
    with pytest.raises(ValueError) as info:
        parse_chain(entry)
    message = str(info.value)
    assert message.startswith("LLM_MAIN_CHAIN: entry 1") and "cannot turn thinking off" in message
    assert "claude-sonnet-5-5" in message and "claude-haiku-5-5" in message


@pytest.mark.parametrize("entry", ["anthropic:claude-sonnet-5-5:low+fast", "anthropic:claude-sonnet-5-5:max+nothink",
                                   "anthropic:claude-sonnet-5-5:+nothink"])
def test_parse_chain_rejects_unknown_modifiers_and_efforts(entry: str) -> None:
    with pytest.raises(ValueError, match="LLM_MAIN_CHAIN"):
        parse_chain(entry)


def test_load_settings_names_the_key_for_an_invalid_nothink() -> None:
    with pytest.raises(ValueError, match="LLM_GUARD_CHAIN"):
        load_settings({"TEST_MODE": "1", "LLM_GUARD_CHAIN": "anthropic:claude-opus-5-5:low+nothink"}, env_file=None)
    s = load_settings({"TEST_MODE": "1", "LLM_MAIN_CHAIN": "anthropic:claude-haiku-5-5:low+nothink"}, env_file=None)
    assert s.llm.main_chain == [ModelSpec("fake", "claude-haiku-5-5", "low", 8000, 45.0, "off")]  # TEST_MODE keeps it


def test_thinking_off_request_table() -> None:
    assert thinking_off_request("claude-sonnet-5-5") == {"type": "between_tools"}
    assert thinking_off_request("claude-haiku-5-5", "high") == {"type": "disabled"}
    assert thinking_off_request("claude-haiku-5-5-20300101") == {"type": "disabled"}  # dated snapshot
    assert thinking_off_request("claude-opus-5-5") is None and thinking_off_request("gpt-6.1-sol") is None
    assert thinking_off_request("claude-haiku-5-5", "xhigh") is None and thinking_off_request("claude-haiku-5-5", "max") is None


@pytest.mark.parametrize(("model", "effort", "expected"), [
    ("claude-sonnet-5-5", "low", {"type": "between_tools"}),
    ("claude-sonnet-5-5", "high", {"type": "between_tools"}),
    ("claude-haiku-5-5", "medium", {"type": "disabled"}),
])
async def test_anthropic_thinking_off_request_shape(model: str, effort: str, expected: dict) -> None:
    client = FakeClient(text_message())
    provider = AnthropicProvider(None, LLMSettings(), client=client)
    await provider.complete(request(tools=[TOOL], thinking="off", effort=effort), model=model)
    kwargs = client.messages.calls[0]
    assert kwargs["thinking"] == expected  # exactly the type, no budget_tokens / display
    assert kwargs["output_config"] == {"effort": effort}
    for name in ("temperature", "top_p", "top_k", "tool_choice", "stop_sequences"):
        assert name not in kwargs
    assert kwargs["messages"][-1]["role"] == "user"  # no assistant prefill


async def test_anthropic_thinking_auto_sends_no_thinking_field() -> None:
    client = FakeClient(text_message())
    await AnthropicProvider(None, LLMSettings(), client=client).complete(request(tools=[TOOL]), model="claude-haiku-5-5")
    assert "thinking" not in client.messages.calls[0]


async def test_anthropic_thinking_off_on_opus_is_a_bad_request_without_a_call() -> None:
    client = FakeClient(text_message())
    with pytest.raises(LLMError) as info:
        await AnthropicProvider(None, LLMSettings(), client=client).complete(request(thinking="off"), model="claude-opus-5-5")
    assert info.value.kind is LLMErrorKind.BAD_REQUEST and client.messages.calls == []


@pytest.mark.parametrize(("cls", "model"), [(OpenAIProvider, "gpt-6.1-sol"), (GeminiProvider, "gemini-3.8-flash")])
async def test_other_providers_reject_thinking_off_without_a_call(cls: Any, model: str) -> None:
    client = FakeClient(None)
    with pytest.raises(LLMError) as info:
        await cls(None, LLMSettings(), client=client).complete(request(thinking="off"), model=model)
    assert info.value.kind is LLMErrorKind.BAD_REQUEST and client.messages.calls == []


async def test_router_copies_thinking_from_the_chain_entry_for_both_roles() -> None:
    main, guard = FakeLLMProvider(), FakeLLMProvider()
    settings = LLMSettings(main_chain=[ModelSpec("anthropic", "claude-sonnet-5-5", "low", 8000, 45.0, "off")],
                           guard_chain=[ModelSpec("haiku", "claude-haiku-5-5", "low", 300, 6.0, "off")])
    router = LLMRouter({"anthropic": main, "haiku": guard}, settings, clock=lambda: 1000.0)
    await router.complete(request(), deadline=1240.0)
    await router.complete(request(json_schema={"type": "object"}, max_tokens=300), role="guard", deadline=1240.0)
    assert main.calls[0].thinking == "off" and guard.calls[0].thinking == "off"
    plain = LLMRouter({"anthropic": FakeLLMProvider()}, LLMSettings(main_chain=[ModelSpec("anthropic", "x")]),
                      clock=lambda: 1000.0)
    await plain.complete(request(), deadline=1240.0)
    assert plain.providers["anthropic"].calls[0].thinking == "auto"


def _real_anthropic(seen: dict[str, Any], ttl: str = "1h") -> tuple[AnthropicProvider, httpx2.AsyncClient]:
    def handler(req: httpx2.Request) -> httpx2.Response:
        seen["body"] = json.loads(req.content)
        return httpx2.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
            "content": [{"type": "text", "text": "답"}], "stop_reason": "end_turn", "stop_details": None,
            "usage": {"input_tokens": 3, "output_tokens": 2, "cache_read_input_tokens": 900,
                      "cache_creation_input_tokens": 120, "output_tokens_details": {"thinking_tokens": 0}}})

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    client = anthropic.AsyncAnthropic(api_key="fixture-12546", base_url="https://llm.example.com", max_retries=0, http_client=http)
    return AnthropicProvider(None, LLMSettings(anthropic_cache_ttl=ttl), client=client), http  # type: ignore[arg-type]


@pytest.mark.parametrize(("model", "expected"), [("claude-sonnet-5-5", {"type": "between_tools"}),
                                                 ("claude-haiku-5-5", {"type": "disabled"})])
async def test_real_sdk_serialises_thinking_off(model: str, expected: dict) -> None:
    seen: dict[str, Any] = {}
    provider, http = _real_anthropic(seen)
    try:
        await provider.complete(request(*TOOL_LOOP, tools=[TOOL], thinking="off"), model=model)
    finally:
        await http.aclose()
    assert seen["body"]["thinking"] == expected


# =============================================================================================
# 2. Anthropic tool-loop caching
# =============================================================================================


@pytest.mark.parametrize(("ttl", "marker"), [("1h", EPHEMERAL_1H), ("5m", EPHEMERAL_5M)])
async def test_tool_loop_request_caches_system_and_the_growing_messages(ttl: str, marker: dict) -> None:
    client = FakeClient(text_message())
    provider = AnthropicProvider(None, LLMSettings(anthropic_cache_ttl=ttl), client=client)  # type: ignore[arg-type]
    await provider.complete(request(*TOOL_LOOP, tools=[TOOL]), model="claude-sonnet-5-5")
    kwargs = client.messages.calls[0]
    assert kwargs["system"] == [{"type": "text", "text": "SYS", "cache_control": marker}]  # tools + system
    assert kwargs["cache_control"] == marker  # top-level automatic breakpoint: last block of the messages
    assert all("cache_control" not in t for t in kwargs["tools"])
    blocks = [b for m in kwargs["messages"] if isinstance(m["content"], list) for b in m["content"]]
    assert all("cache_control" not in b for b in blocks)  # no explicit message markers
    assert count_cache_breakpoints(kwargs) == 2 <= MAX_CACHE_BREAKPOINTS
    assert [m["role"] for m in kwargs["messages"]] == ["user", "assistant", "user", "assistant", "user"]


async def test_first_step_already_sets_the_message_breakpoint_so_step_two_can_read_it() -> None:
    client = FakeClient(text_message())
    provider = AnthropicProvider(None, LLMSettings(), client=client)
    await provider.complete(request(LLMMessage("user", "복사용지 있어요?"), tools=[TOOL]), model="claude-sonnet-5-5")
    await provider.complete(request(*TOOL_LOOP[:3], tools=[TOOL]), model="claude-sonnet-5-5")
    await provider.complete(request(*TOOL_LOOP, LLMMessage("user", "[시스템 알림] 최종 답변"), tools=[TOOL],
                                    tools_disabled=True), model="claude-sonnet-5-5")
    for kwargs in client.messages.calls:
        assert kwargs["cache_control"] == EPHEMERAL_1H and count_cache_breakpoints(kwargs) == 2
    assert client.messages.calls[2]["tool_choice"] == {"type": "none"}


async def test_requests_without_tools_or_without_caching_keep_the_old_shape() -> None:
    client = FakeClient(text_message())
    provider = AnthropicProvider(None, LLMSettings(), client=client)
    await provider.complete(request(json_schema={"type": "object"}), model="claude-haiku-5-5")  # guard classifier
    await provider.complete(request(tools=[TOOL], cache_system=False), model="claude-sonnet-5-5")  # smoke
    guard, smoke = client.messages.calls
    assert "cache_control" not in guard and guard["system"][0]["cache_control"] == EPHEMERAL_1H
    assert "cache_control" not in smoke and smoke["system"] == "SYS"


async def test_server_fallback_path_gets_the_same_cache_shape() -> None:
    client = FakeClient(text_message())
    provider = AnthropicProvider(None, LLMSettings(anthropic_server_fallbacks=True), client=client)
    await provider.complete(request(*TOOL_LOOP, tools=[TOOL]), model="claude-sonnet-5-5")
    kwargs = client.beta.messages.calls[0]
    assert kwargs["cache_control"] == EPHEMERAL_1H and count_cache_breakpoints(kwargs) == 2


def test_breakpoint_limit_is_respected() -> None:
    marked = {"type": "text", "text": "x", "cache_control": EPHEMERAL_1H}
    kwargs: dict[str, Any] = {
        "system": [marked, marked],
        "tools": [{"name": "a", "cache_control": EPHEMERAL_1H}],
        "messages": [{"role": "user", "content": [marked]}, {"role": "user", "content": "plain"}],
    }
    assert count_cache_breakpoints(kwargs) == 4
    kwargs["cache_control"] = EPHEMERAL_1H
    assert count_cache_breakpoints(kwargs) == 5


async def test_no_top_level_marker_when_four_breakpoints_are_already_used(monkeypatch: pytest.MonkeyPatch) -> None:
    from trusted_action_agent.llm import anthropic_provider as module

    monkeypatch.setattr(module, "count_cache_breakpoints", lambda kwargs: 4)
    client = FakeClient(text_message())
    await AnthropicProvider(None, LLMSettings(), client=client).complete(request(*TOOL_LOOP, tools=[TOOL]),
                                                                        model="claude-sonnet-5-5")
    assert "cache_control" not in client.messages.calls[0]


async def test_real_sdk_serialises_the_cache_shape_and_reads_usage() -> None:
    seen: dict[str, Any] = {}
    provider, http = _real_anthropic(seen, ttl="5m")
    try:
        resp = await provider.complete(request(*TOOL_LOOP, tools=[TOOL]), model="claude-sonnet-5-5")
    finally:
        await http.aclose()
    body = seen["body"]
    assert body["cache_control"] == EPHEMERAL_5M and body["system"][0]["cache_control"] == EPHEMERAL_5M
    assert "thinking" not in body
    assert (resp.usage.cache_read_tokens, resp.usage.cache_write_tokens) == (900, 120)


# =============================================================================================
# usage: reasoning tokens are part of output (informational field)
# =============================================================================================


def test_reasoning_tokens_are_reported_but_not_added_twice() -> None:
    from trusted_action_agent.llm.anthropic_provider import _usage as anthropic_usage

    a = anthropic_usage(SimpleNamespace(input_tokens=10, output_tokens=500, cache_read_input_tokens=0,
                                        cache_creation_input_tokens=0,
                                        output_tokens_details=SimpleNamespace(thinking_tokens=420)))
    assert (a.output_tokens, a.reasoning_tokens) == (500, 420)
    o = openai_usage(SimpleNamespace(input_tokens=100, output_tokens=300,
                                     input_tokens_details=SimpleNamespace(cached_tokens=60, cache_write_tokens=0),
                                     output_tokens_details=SimpleNamespace(reasoning_tokens=250)))
    assert (o.input_tokens, o.cache_read_tokens, o.output_tokens, o.reasoning_tokens) == (40, 60, 300, 250)
    g = gemini_usage(SimpleNamespace(prompt_token_count=100, cached_content_token_count=0,
                                     candidates_token_count=50, thoughts_token_count=200))
    assert (g.output_tokens, g.reasoning_tokens) == (250, 200)
    assert g.total == 100 + 250  # reasoning is inside output, not added again
