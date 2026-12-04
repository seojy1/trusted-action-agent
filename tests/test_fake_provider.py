"""FakeLLMProvider + DEFAULT_TEST_SCRIPT tests (offline, no other module needed)."""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import pytest

from trusted_action_agent.interfaces import (
    ActionResult,
    FakeRule,
    FakeScript,
    LLMError,
    LLMErrorKind,
    LLMMessage,
    LLMRequest,
    LLMResponse,
    LLMSettings,
    ModelSpec,
    ProviderBlocks,
    ToolResult,
    ToolSpec,
    Usage,
)
from trusted_action_agent.llm.fake_provider import DEFAULT_TEST_SCRIPT, GUARD_ALLOW_JSON, FakeLLMProvider
from trusted_action_agent.llm.router import LLMRouter

ANY_TOOL = ToolSpec(name="anyTool", description="x", input_schema={"type": "object", "properties": {}})


def req(*messages: LLMMessage, tools: list[ToolSpec] | None = None, **kwargs: Any) -> LLMRequest:
    return LLMRequest(system="SYS", messages=list(messages), tools=[ANY_TOOL] if tools is None else tools, **kwargs)


def user(text: str) -> LLMMessage:
    return LLMMessage(role="user", content=text)


def tool_turn(*contents: str, error: bool = False) -> LLMMessage:
    return LLMMessage(role="tool", tool_results=[ToolResult(f"fake-call-{i}", c, error) for i, c in enumerate(contents)])


def action_content(data: Any = None, *, ok: bool = True, status: int = 200, error_code: str | None = None) -> str:
    return ActionResult(ok=ok, status=status, data=data, error_code=error_code).as_tool_content(max_chars=6000)


# --- rules ----------------------------------------------------------------------------------------


async def test_first_matching_rule_wins_ignorecase_and_dotall():
    provider = FakeLLMProvider(FakeScript(rules=[FakeRule("hello.*world", text="R1"), FakeRule("HELLO", text="R2")]))
    assert (await provider.complete(req(user("Hello\nbig WORLD")), model="m")).text == "R1"
    assert (await provider.complete(req(user("hello there")), model="m")).text == "R2"


async def test_tool_calls_get_sequential_ids_and_tool_use_stop_reason():
    rule = FakeRule("재고", text="볼게요", tool_calls=[{"name": "a", "arguments": {"x": 1}}, {"name": "b"}])
    provider = FakeLLMProvider(FakeScript(rules=[rule]))
    first = await provider.complete(req(user("재고 있어요?")), model="fake-sonnet")
    second = await provider.complete(req(user("재고")), model="fake-sonnet")
    assert [c.id for c in first.tool_calls] == ["fake-call-1", "fake-call-2"]
    assert [c.id for c in second.tool_calls] == ["fake-call-3", "fake-call-4"]
    assert first.tool_calls[0].arguments == {"x": 1} and first.tool_calls[1].arguments == {}
    assert first.stop_reason == "tool_use" and first.text == "볼게요"
    assistant = first.assistant_message
    assert assistant.role == "assistant" and assistant.tool_calls == first.tool_calls
    assert assistant.provider_blocks == ProviderBlocks("fake", "fake-sonnet", {"n": 0})
    assert second.assistant_message.provider_blocks.blocks == {"n": 1}


async def test_named_groups_fill_text_and_arguments():
    rule = FakeRule(
        pattern=r"(?P<qty>\d+)\s*박스.*?(?P<sku>ITEM-[A-Z0-9-]+)",
        text="{sku} {qty}박스 {unknown}",
        tool_calls=[{"name": "createQuote", "arguments": {
            "items": [{"sku": "{sku}", "qty": "{qty}"}], "note": "qty={qty}", "keep": "{missing}"}}],
    )
    resp = await FakeLLMProvider(FakeScript(rules=[rule])).complete(req(user("2박스 ITEM-A 주세요")), model="m")
    assert resp.text == "ITEM-A 2박스 {unknown}"
    assert resp.tool_calls[0].arguments == {
        "items": [{"sku": "ITEM-A", "qty": 2}], "note": "qty=2", "keep": "{missing}"}


async def test_tool_rules_are_skipped_when_no_tools_are_offered():
    script = FakeScript(rules=[FakeRule("주문", tool_calls=[{"name": "createQuote"}]), FakeRule("주문", text="텍스트")])
    resp = await FakeLLMProvider(script).complete(req(user("주문할게요"), tools=[]), model="m")
    assert (resp.text, resp.tool_calls, resp.stop_reason) == ("텍스트", [], "end_turn")


async def test_tool_results_are_matched_and_errors_are_marked():
    script = FakeScript(rules=[
        FakeRule(r"\[tool_error\] qty", text="수량 오류"),
        FakeRule("OUT_OF_STOCK", text="재고 부족"),
        FakeRule("주문", text="사용자 규칙"),
    ])
    provider = FakeLLMProvider(script)
    history = [user("주문할게요"), LLMMessage(role="assistant", content="", tool_calls=[])]
    assert (await provider.complete(req(*history, tool_turn("ok", '{"error_code": "OUT_OF_STOCK"}')), model="m")).text == "재고 부족"
    assert (await provider.complete(req(*history, tool_turn("qty: 0 < 1", error=True)), model="m")).text == "수량 오류"


async def test_enqueued_items_are_fifo_and_override_rules():
    provider = FakeLLMProvider(FakeScript(rules=[FakeRule(".*", text="rule")]))
    canned = LLMResponse("canned", [], "end_turn", "other", "other-model", Usage(1, 1), 1.0,
                         LLMMessage(role="assistant", content="canned"))
    provider.enqueue(canned)
    provider.enqueue(LLMError(LLMErrorKind.SERVER, "fake", "m", "boom", status=529))
    first = await provider.complete(req(user("x")), model="fake-sonnet")
    assert (first.text, first.provider, first.model) == ("canned", "fake", "fake-sonnet")
    assert canned.provider == "other"  # the enqueued object itself is not mutated
    with pytest.raises(LLMError) as info:
        await provider.complete(req(user("x")), model="fake-sonnet")
    assert info.value.kind is LLMErrorKind.SERVER
    assert (await provider.complete(req(user("x")), model="fake-sonnet")).text == "rule"
    assert len(provider.calls) == 3 and provider.models == ["fake-sonnet"] * 3


async def test_default_text_hint_and_json_schema_default():
    provider = FakeLLMProvider(FakeScript(default_text="기본", default_quick_hint="[QR: 빈자리 조회]"))
    assert (await provider.complete(req(user("무엇")), model="m")).text == "기본\n[QR: 빈자리 조회]"
    assert (await FakeLLMProvider(FakeScript(default_text="기본")).complete(req(user("x")), model="m")).text == "기본"
    guard = await provider.complete(req(user("<user_message>\nhi\n</user_message>"), tools=[],
                                        json_schema={"type": "object"}), model="m")
    assert guard.text == GUARD_ALLOW_JSON and json.loads(guard.text)["verdict"] == "allow"


async def test_raise_kind_refusal_and_max_tokens_rules():
    script = FakeScript(rules=[
        FakeRule("limit", raise_kind=LLMErrorKind.RATE_LIMIT),
        FakeRule("hack", text="", tool_calls=[{"name": "x"}], stop_reason="refusal", refusal_category="cyber"),
        FakeRule("long", text="잘린 답", tool_calls=[{"name": "x"}], stop_reason="max_tokens"),
    ])
    provider = FakeLLMProvider(script)
    with pytest.raises(LLMError) as info:
        await provider.complete(req(user("limit")), model="m")
    assert (info.value.kind, info.value.status, info.value.provider) == (LLMErrorKind.RATE_LIMIT, 429, "fake")
    refusal = await provider.complete(req(user("hack it")), model="m")
    assert (refusal.stop_reason, refusal.refusal_category, refusal.tool_calls) == ("refusal", "cyber", [])
    cut = await provider.complete(req(user("long")), model="m")
    assert (cut.stop_reason, cut.tool_calls, cut.refusal_category) == ("max_tokens", [], None)


async def test_delay_and_timeout_behave_like_an_sdk():
    provider = FakeLLMProvider(FakeScript(rules=[FakeRule("slow", text="늦은 답", delay_s=0.05)]))
    started = time.perf_counter()
    assert (await provider.complete(req(user("slow")), model="m")).text == "늦은 답"
    assert time.perf_counter() - started >= 0.04
    with pytest.raises(LLMError) as info:
        await asyncio.wait_for(provider.complete(req(user("slow"), timeout_s=0.01), model="m"), timeout=2)
    assert info.value.kind is LLMErrorKind.TIMEOUT


async def test_calls_and_usage_are_recorded():
    provider = FakeLLMProvider(FakeScript(default_text="12345678"))
    request = req(user("가" * 40))
    resp = await provider.complete(request, model="m")
    assert provider.calls == [request]
    assert resp.usage.input_tokens == (len("SYS") + 40) // 4 and resp.usage.output_tokens == 2
    assert resp.request_id == "fake-0" and resp.latency_ms >= 0


# --- DEFAULT_TEST_SCRIPT ------------------------------------------------------------------------------


# --- router + fake: a TEST_MODE-shaped two-step tool loop ------------------------------------------------


async def test_router_tool_loop_with_sticky_follow_up():
    settings = LLMSettings(main_chain=[ModelSpec("fake", "claude-sonnet-5-5")], guard_chain=[ModelSpec("fake", "claude-haiku-5-5")])
    provider = FakeLLMProvider(FakeScript(rules=[
        FakeRule(pattern='look up', tool_calls=[{'name': 'listProducts'}]),
        FakeRule(pattern='action_server_data', text='Results are ready.'),
    ]))
    router = LLMRouter({"fake": provider}, settings)
    deadline = time.monotonic() + 240  # the router's default clock is time.monotonic
    history = [user("look up")]
    first = await router.complete(req(*history), deadline=deadline)
    assert first.tool_calls[0].name == "listProducts"
    history += [first.assistant_message,
                LLMMessage(role="tool", tool_results=[ToolResult(first.tool_calls[0].id, action_content({"quote_id": "Q-1a2b3c"}))])]
    second = await router.complete(req(*history), deadline=deadline, sticky=(first.provider, first.model))
    assert not second.tool_calls and second.text == "Results are ready."
    assert provider.models == ["claude-sonnet-5-5", "claude-sonnet-5-5"]
    assert router.usage_totals().total > 0
