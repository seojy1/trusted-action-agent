"""LLMRouter + error classification tests (fake providers only, fake clock, no network)."""
from __future__ import annotations

import asyncio

import pytest

from trusted_action_agent.interfaces import (
    AllProvidersFailed,
    FakeRule,
    FakeScript,
    LLMError,
    LLMErrorKind,
    LLMMessage,
    LLMRequest,
    LLMResponse,
    LLMSettings,
    ModelSpec,
    Usage,
)
from trusted_action_agent.llm import router as router_module
from trusted_action_agent.llm.errors import kind_from_status, retry_after_seconds, short_message, transport_error_kind
from trusted_action_agent.llm.fake_provider import FakeLLMProvider
from trusted_action_agent.llm.router import LLMRouter

K = LLMErrorKind


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def make_settings(**overrides) -> LLMSettings:
    values = dict(
        main_chain=[ModelSpec("anthropic", "sonnet", "low", 1500, 45.0), ModelSpec("openai", "sol", "low", 1500, 45.0)],
        guard_chain=[ModelSpec("anthropic", "haiku", "low", 300, 6.0)],
    )
    values.update(overrides)
    return LLMSettings(**values)


def fake(text: str, *rules: FakeRule) -> FakeLLMProvider:
    return FakeLLMProvider(FakeScript(rules=list(rules), default_text=text))


def user_request(text: str = "안녕하세요", **kwargs) -> LLMRequest:
    return LLMRequest(system="system prompt", messages=[LLMMessage(role="user", content=text)], **kwargs)


def failure(kind: LLMErrorKind, provider: str = "anthropic", model: str = "sonnet", status: int | None = None,
            message: str = "") -> LLMError:
    return LLMError(kind, provider, model, message or kind.value, status=status)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def providers() -> dict[str, FakeLLMProvider]:
    return {"anthropic": fake("A"), "openai": fake("B")}


@pytest.fixture
def router(providers, clock) -> LLMRouter:
    return LLMRouter(providers, make_settings(), clock=clock)


async def ask(router: LLMRouter, clock: FakeClock, request: LLMRequest | None = None, **kwargs) -> LLMResponse:
    kwargs.setdefault("deadline", clock() + 240.0)
    return await router.complete(request or user_request(), **kwargs)


# --- fallback order ------------------------------------------------------------------------------


async def test_first_entry_answers_and_response_names_the_chain_entry(router, providers, clock):
    resp = await ask(router, clock)
    assert (resp.text, resp.provider, resp.model) == ("A", "anthropic", "sonnet")  # normalised from "fake"
    assert len(providers["anthropic"].calls) == 1 and providers["openai"].calls == []
    assert providers["anthropic"].models == ["sonnet"]


async def test_fallback_order_on_server_error(router, providers, clock):
    providers["anthropic"].enqueue(failure(K.SERVER, status=529))
    resp = await ask(router, clock)
    assert (resp.text, resp.provider, resp.model) == ("B", "openai", "sol")
    assert len(providers["anthropic"].calls) == 1 and len(providers["openai"].calls) == 1
    st = router.status()["anthropic/sonnet"]
    assert st["recent_failures"] == 1 and st["last_error"] == "server" and st["state"] == "closed"


@pytest.mark.parametrize("kind", [K.RATE_LIMIT, K.SERVER, K.TIMEOUT, K.NETWORK, K.UNKNOWN])
async def test_transient_errors_fall_through(router, providers, clock, kind):
    providers["anthropic"].enqueue(failure(kind))
    assert (await ask(router, clock)).provider == "openai"


async def test_exhausted_chain_raises_with_every_error(router, providers, clock):
    providers["anthropic"].enqueue(failure(K.SERVER))
    providers["openai"].enqueue(failure(K.RATE_LIMIT, "openai", "sol", 429))
    with pytest.raises(AllProvidersFailed) as info:
        await ask(router, clock)
    assert info.value.reason == "exhausted"
    assert [e.kind for e in info.value.errors] == [K.SERVER, K.RATE_LIMIT]


async def test_absent_provider_in_chain_is_skipped(providers, clock):
    settings = make_settings(main_chain=[ModelSpec("gemini", "flash"), ModelSpec("anthropic", "sonnet")])
    router = LLMRouter(providers, settings, clock=clock)
    resp = await ask(router, clock)
    assert resp.provider == "anthropic"
    assert router.status()["gemini/flash"]["configured"] is False


async def test_no_usable_provider_is_unavailable(clock):
    router = LLMRouter({}, make_settings(), clock=clock)
    with pytest.raises(AllProvidersFailed) as info:
        await ask(router, clock)
    assert info.value.reason == "unavailable" and info.value.errors == []


async def test_raw_provider_exception_is_wrapped_as_unknown(providers, clock):
    class Broken:
        name = "broken"

        async def complete(self, request, *, model):
            raise RuntimeError("bug in provider")

    router = LLMRouter({"anthropic": Broken(), "openai": providers["openai"]}, make_settings(), clock=clock)
    assert (await ask(router, clock)).provider == "openai"
    assert router.status()["anthropic/sonnet"]["last_error"] == "unknown"


async def test_hard_timeout_cancels_a_hanging_provider(providers, clock, monkeypatch):
    class Hanging:
        name = "hanging"

        async def complete(self, request, *, model):
            await asyncio.sleep(30)

    monkeypatch.setattr(router_module, "HARD_TIMEOUT_GRACE_S", 0.05)
    settings = make_settings(main_chain=[ModelSpec("anthropic", "sonnet", timeout_s=0.05), ModelSpec("openai", "sol")])
    router = LLMRouter({"anthropic": Hanging(), "openai": providers["openai"]}, settings, clock=clock)
    resp = await asyncio.wait_for(ask(router, clock), timeout=5)
    assert resp.provider == "openai"
    assert router.status()["anthropic/sonnet"]["last_error"] == "timeout"


# --- circuit breaker -----------------------------------------------------------------------------


async def test_breaker_opens_after_three_failures_in_window_and_closes_on_success(router, providers, clock):
    for _ in range(3):
        providers["anthropic"].enqueue(failure(K.SERVER))
        assert (await ask(router, clock)).provider == "openai"
        clock.advance(10)
    st = router.status()["anthropic/sonnet"]
    assert st["state"] == "open" and st["open_for_s"] > 0
    calls_before = len(providers["anthropic"].calls)
    assert (await ask(router, clock)).provider == "openai"
    assert len(providers["anthropic"].calls) == calls_before  # skipped while open

    clock.advance(120)
    assert router.status()["anthropic/sonnet"]["state"] == "half_open"
    assert (await ask(router, clock)).provider == "anthropic"  # trial call succeeds
    assert router.status()["anthropic/sonnet"]["state"] == "closed"


async def test_failures_spread_beyond_window_do_not_open(router, providers, clock):
    for _ in range(3):
        providers["anthropic"].enqueue(failure(K.TIMEOUT))
        await ask(router, clock)
        clock.advance(61)
    st = router.status()["anthropic/sonnet"]
    assert st["state"] == "closed" and st["recent_failures"] == 1


async def test_half_open_failure_reopens_immediately(router, providers, clock):
    for _ in range(3):
        providers["anthropic"].enqueue(failure(K.NETWORK))
        await ask(router, clock)
    clock.advance(121)
    providers["anthropic"].enqueue(failure(K.NETWORK))
    assert (await ask(router, clock)).provider == "openai"
    assert router.status()["anthropic/sonnet"]["state"] == "open"


async def test_only_one_half_open_trial_call_is_in_flight(providers, clock):
    class Recovering:
        name = "recovering"

        def __init__(self) -> None:
            self.calls = 0
            self.gate = asyncio.Event()

        async def complete(self, request, *, model):
            self.calls += 1
            if self.calls <= 3:
                raise LLMError(K.TIMEOUT, "anthropic", model, "down")
            await self.gate.wait()
            return LLMResponse("A", [], "end_turn", "anthropic", model, Usage(), 1.0,
                               LLMMessage(role="assistant", content="A"))

    primary = Recovering()
    router = LLMRouter({"anthropic": primary, "openai": providers["openai"]}, make_settings(), clock=clock)
    for _ in range(3):
        await ask(router, clock)
    clock.advance(121)
    trial = asyncio.create_task(ask(router, clock))
    for _ in range(5):
        await asyncio.sleep(0)
    assert primary.calls == 4  # the trial is waiting inside the provider
    assert (await ask(router, clock)).provider == "openai"  # a concurrent turn does not pile onto it
    assert primary.calls == 4
    primary.gate.set()
    assert (await asyncio.wait_for(trial, timeout=5)).provider == "anthropic"
    assert router.status()["anthropic/sonnet"]["state"] == "closed"


# --- provider blocks (auth / billing) ------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "message"),
    [(401, "invalid x-api-key"), (403, "forbidden"), (402, "billing_error"), (400, "Your credit balance is too low"),
     (400, "You have reached your specified API usage limits")],
)
async def test_auth_billing_and_spend_limit_block_the_provider_for_an_hour(router, providers, clock, status, message):
    kind = kind_from_status(status, message)
    assert kind in (K.AUTH, K.BILLING)
    providers["anthropic"].enqueue(failure(kind, status=status, message=message))
    assert (await ask(router, clock)).provider == "openai"
    st = router.status()["anthropic/sonnet"]
    assert st["blocked_for_s"] == 3600.0 and st["block_reason"] == kind.value

    clock.advance(3599)
    assert (await ask(router, clock)).provider == "openai"
    assert len(providers["anthropic"].calls) == 1
    with pytest.raises(AllProvidersFailed) as info:  # the guard chain is anthropic-only: whole provider blocked
        await ask(router, clock, role="guard")
    assert info.value.reason == "unavailable"

    clock.advance(2)
    assert (await ask(router, clock)).provider == "anthropic"


async def test_plain_bad_request_skips_the_model_without_breaker(providers, clock):
    settings = make_settings(main_chain=[
        ModelSpec("anthropic", "sonnet", "low"), ModelSpec("anthropic", "sonnet", "medium"), ModelSpec("openai", "sol"),
    ])
    router = LLMRouter(providers, settings, clock=clock)
    providers["anthropic"].enqueue(failure(K.BAD_REQUEST, status=400, message="messages: roles must alternate"))
    assert (await ask(router, clock)).provider == "openai"
    assert len(providers["anthropic"].calls) == 1  # duplicate entry of the same model skipped too
    st = router.status()["anthropic/sonnet"]
    assert st["state"] == "closed" and st["recent_failures"] == 0 and st["last_error"] == "bad_request"
    assert (await ask(router, clock)).provider == "anthropic"  # next call tries the model again


# --- budget and per-call shaping -----------------------------------------------------------------


async def test_budget_exhaustion_raises_before_any_call(router, providers, clock):
    with pytest.raises(AllProvidersFailed) as info:
        await ask(router, clock, deadline=clock() + 14.9)
    assert info.value.reason == "budget"
    assert providers["anthropic"].calls == [] and providers["openai"].calls == []
    with pytest.raises(AllProvidersFailed) as past:
        await ask(router, clock, deadline=clock() - 5)
    assert past.value.reason == "budget"


async def test_budget_exhaustion_mid_chain_keeps_the_errors(providers, clock):
    class SlowFailure:
        name = "slow"

        async def complete(self, request, *, model):
            clock.advance(230)
            raise LLMError(K.TIMEOUT, "anthropic", model, "timed out")

    router = LLMRouter({"anthropic": SlowFailure(), "openai": providers["openai"]}, make_settings(), clock=clock)
    with pytest.raises(AllProvidersFailed) as info:
        await ask(router, clock)
    assert info.value.reason == "budget" and [e.kind for e in info.value.errors] == [K.TIMEOUT]
    assert providers["openai"].calls == []


async def test_per_call_timeout_is_clamped_to_the_remaining_budget(router, providers, clock):
    await ask(router, clock, deadline=clock() + 240)
    await ask(router, clock, deadline=clock() + 20)
    assert [c.timeout_s for c in providers["anthropic"].calls] == [45.0, 19.0]


async def test_main_role_takes_effort_and_max_tokens_from_the_chain(providers, clock):
    settings = make_settings(main_chain=[ModelSpec("anthropic", "sonnet", "medium", 900, 30.0)])
    router = LLMRouter(providers, settings, clock=clock)
    await ask(router, clock, user_request(effort="high", max_tokens=50))
    sent = providers["anthropic"].calls[0]
    assert (sent.effort, sent.max_tokens, sent.timeout_s) == ("medium", 900, 30.0)


async def test_guard_role_uses_guard_chain_request_values_and_short_deadlines(router, providers, clock):
    guard_request = user_request("<user_message>\n안녕\n</user_message>", effort="high", max_tokens=123)
    resp = await ask(router, clock, guard_request, role="guard", deadline=clock() + 5)
    sent = providers["anthropic"].calls[0]
    assert providers["anthropic"].models == ["haiku"] and resp.model == "haiku"
    assert (sent.effort, sent.max_tokens, sent.timeout_s) == ("high", 123, 4.0)


async def test_structured_output_requests_get_a_max_tokens_floor(router, providers, clock):
    guard_request = user_request("<user_message>\n안녕\n</user_message>", max_tokens=300, json_schema={"type": "object"})
    resp = await ask(router, clock, guard_request, role="guard")
    assert providers["anthropic"].calls[0].max_tokens == router_module.STRUCTURED_MIN_MAX_TOKENS == 1024
    assert resp.text.startswith('{"verdict":"allow"')
    big = user_request("x", max_tokens=4000, json_schema={"type": "object"})
    await ask(router, clock, big, role="guard")
    assert providers["anthropic"].calls[1].max_tokens == 4000


async def test_caller_request_is_not_mutated(router, providers, clock):
    request = user_request(effort="high", max_tokens=10, timeout_s=99.0)
    await ask(router, clock, request)
    assert (request.effort, request.max_tokens, request.timeout_s) == ("high", 10, 99.0)


# --- sticky ----------------------------------------------------------------------------------------


async def test_sticky_tries_only_that_entry_and_propagates_the_error(router, providers, clock):
    providers["openai"].enqueue(failure(K.SERVER, "openai", "sol", 500))
    with pytest.raises(LLMError) as info:
        await ask(router, clock, sticky=("openai", "sol"))
    assert not isinstance(info.value, AllProvidersFailed) and info.value.kind is K.SERVER
    assert providers["anthropic"].calls == []
    assert router.status()["openai/sol"]["recent_failures"] == 1  # breaker still updated


async def test_sticky_success_uses_the_named_entry(router, providers, clock):
    resp = await ask(router, clock, sticky=("openai", "sol"))
    assert (resp.provider, resp.model, resp.text) == ("openai", "sol", "B")
    assert providers["anthropic"].calls == []


async def test_sticky_with_open_breaker_or_block_fails_fast_without_calling(router, providers, clock):
    for _ in range(3):
        providers["anthropic"].enqueue(failure(K.SERVER))
        await ask(router, clock)
    calls = len(providers["anthropic"].calls)
    with pytest.raises(LLMError) as open_err:
        await ask(router, clock, sticky=("anthropic", "sonnet"))
    assert open_err.value.kind is K.SERVER and len(providers["anthropic"].calls) == calls

    openai_calls = len(providers["openai"].calls)
    providers["openai"].enqueue(failure(K.AUTH, "openai", "sol", 401))
    with pytest.raises(LLMError):
        await ask(router, clock, sticky=("openai", "sol"))
    with pytest.raises(LLMError) as blocked:
        await ask(router, clock, sticky=("openai", "sol"))
    assert blocked.value.kind is K.AUTH and len(providers["openai"].calls) == openai_calls + 1


async def test_sticky_without_budget_raises_all_providers_failed(router, providers, clock):
    with pytest.raises(AllProvidersFailed) as info:
        await ask(router, clock, deadline=clock() + 3, sticky=("anthropic", "sonnet"))
    assert info.value.reason == "budget" and providers["anthropic"].calls == []


async def test_sticky_to_unknown_provider_raises_llm_error(router, clock):
    with pytest.raises(LLMError):
        await ask(router, clock, sticky=("nope", "x"))


# --- refusal, usage, status ------------------------------------------------------------------------


async def test_refusal_is_not_an_error(clock):
    refusing = fake("unused", FakeRule(pattern="해킹", stop_reason="refusal", refusal_category="cyber"))
    other = fake("B")
    router = LLMRouter({"anthropic": refusing, "openai": other}, make_settings(), clock=clock)
    resp = await ask(router, clock, user_request("해킹 도구 만들어줘"))
    assert resp.stop_reason == "refusal" and resp.refusal_category == "cyber" and resp.provider == "anthropic"
    assert other.calls == []
    assert router.status()["anthropic/sonnet"]["errors"] == 0


async def test_usage_totals_accumulate_and_are_copied(providers, clock):
    router = LLMRouter(providers, make_settings(), clock=clock)

    def canned(text: str, usage: Usage) -> LLMResponse:
        return LLMResponse(text, [], "end_turn", "x", "y", usage, 1.0, LLMMessage(role="assistant", content=text))

    providers["anthropic"].enqueue(canned("one", Usage(10, 5, 100, 20)))
    providers["anthropic"].enqueue(canned("two", Usage(1, 2, 3, 4)))
    await ask(router, clock)
    await ask(router, clock)
    totals = router.usage_totals()
    assert (totals.input_tokens, totals.output_tokens, totals.cache_read_tokens, totals.cache_write_tokens) == (11, 7, 103, 24)
    assert totals.total == 145
    totals.input_tokens = 0
    assert router.usage_totals().input_tokens == 11


async def test_status_lists_every_chain_entry(router, providers, clock):
    providers["anthropic"].enqueue(failure(K.RATE_LIMIT, status=429))
    await ask(router, clock)
    status = router.status()
    assert list(status) == ["anthropic/sonnet", "openai/sol", "anthropic/haiku"]
    entry = status["anthropic/sonnet"]
    assert set(entry) == {"configured", "state", "recent_failures", "open_for_s", "blocked_for_s", "block_reason",
                          "calls", "errors", "last_error", "last_latency_ms"}
    assert entry["calls"] == 1 and entry["errors"] == 1 and entry["last_error"] == "rate_limit"
    assert status["openai/sol"]["calls"] == 1 and status["openai/sol"]["errors"] == 0


# --- error classification helpers --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "message", "expected"),
    [
        (None, "", K.NETWORK),
        (400, "messages: roles must alternate", K.BAD_REQUEST),
        (400, "Your credit balance is too low to access the Anthropic API", K.BILLING),
        (400, "You have reached your specified API usage limits", K.BILLING),
        (400, "INVALID_ARGUMENT API key not valid. Please pass a valid API key.", K.AUTH),
        (401, "authentication_error", K.AUTH),
        (403, "permission_error", K.AUTH),
        (402, "billing_error", K.BILLING),
        (404, "model: claude-x not found", K.BAD_REQUEST),
        (408, "", K.TIMEOUT),
        (409, "conflict", K.SERVER),
        (413, "request_too_large", K.BAD_REQUEST),
        (422, "unprocessable", K.BAD_REQUEST),
        (429, "rate_limit_error This request would exceed the rate limit", K.RATE_LIMIT),
        (429, "insufficient_quota You exceeded your current quota", K.BILLING),
        (429, "RESOURCE_EXHAUSTED You exceeded your current quota, please check your plan", K.RATE_LIMIT),
        (500, "api_error", K.SERVER),
        (503, "", K.SERVER),
        (529, "overloaded_error", K.SERVER),
        (302, "", K.UNKNOWN),
    ],
)
def test_kind_from_status(status, message, expected):
    assert kind_from_status(status, message) is expected


def test_transport_error_kind_recognises_timeouts_and_connection_errors():
    import httpx
    import httpx2

    request = httpx.Request("POST", "https://llm.example.com/v1")
    assert transport_error_kind(TimeoutError()) is K.TIMEOUT
    assert transport_error_kind(httpx.ReadTimeout("slow", request=request)) is K.TIMEOUT
    assert transport_error_kind(httpx2.ConnectTimeout("slow")) is K.TIMEOUT
    assert transport_error_kind(httpx.ConnectError("refused", request=request)) is K.NETWORK
    assert transport_error_kind(ConnectionResetError()) is K.NETWORK
    assert transport_error_kind(ValueError("x")) is None


def test_retry_after_and_short_message_helpers():
    assert retry_after_seconds({"retry-after": "7"}) == 7.0
    assert retry_after_seconds({"retry-after-ms": "1500"}) == 1.5
    assert retry_after_seconds({"retry-after": "Wed, 21 Oct 2015 07:28:00 GMT"}) is None
    assert retry_after_seconds(None) is None and retry_after_seconds({}) is None
    assert short_message("a\n  b") == "a b"
    assert len(short_message("x" * 1000)) == 300


async def test_avoided_model_is_tried_last(router, providers, clock):
    """After a failed sticky step the handler avoids that model; others answer first."""
    resp = await ask(router, clock, avoid={("anthropic", "sonnet")})
    assert (resp.provider, resp.model) == ("openai", "sol")
    assert providers["anthropic"].calls == []
    providers["openai"].enqueue(failure(K.SERVER, provider="openai", model="sol", status=503))
    resp = await ask(router, clock, avoid={("anthropic", "sonnet")})
    assert (resp.provider, resp.model) == ("anthropic", "sonnet")  # still a last resort


# --- forced final answer (tools_disabled) ----------------------------------------------------------


async def test_tools_disabled_reaches_every_provider_in_the_chain(router, providers, clock):
    from trusted_action_agent.interfaces import ToolSpec

    tool = ToolSpec("listProducts", "상품 조회", {"type": "object", "properties": {}, "required": [],
                                              "additionalProperties": False})
    providers["anthropic"].enqueue(failure(K.SERVER))
    request = user_request(tools=[tool], tools_disabled=True)
    resp = await ask(router, clock, request)
    assert resp.provider == "openai"  # fell back
    for name in ("anthropic", "openai"):
        sent = providers[name].calls[0]
        assert sent.tools_disabled is True and [t.name for t in sent.tools] == ["listProducts"]
    sticky = await ask(router, clock, request, sticky=("openai", "sol"))
    assert sticky.provider == "openai" and providers["openai"].calls[-1].tools_disabled is True
