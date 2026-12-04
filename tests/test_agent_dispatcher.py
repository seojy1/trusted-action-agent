"""agent.dispatcher: Dispatcher end to end with fakes.

Real: SQLiteStore(":memory:") (dedup, metrics), guard.templates via prompts.safe_render, kakao.skill builder.
Fakes: the turn handler (counting / slow / raising doubles) and FakeCallbackSender (records every send).
Covered: the record-and-return receive path (submit only dedups + enqueues), per-user FIFO, the global
concurrency bound and the single-use callback with a watchdog fallback (T15).
"""
from __future__ import annotations

import asyncio
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable

import pytest

from trusted_action_agent.agent.dispatcher import (
    ALERT_THRESHOLDS,
    DEGRADED_MIN_FAILURES,
    SEND_TTL_MARGIN_S,
    WATCHDOG_MARGIN_S,
    Dispatcher,
)
from trusted_action_agent.interfaces import CALLBACK_TOKEN_TTL_S
from trusted_action_agent.agent.prompts import EMERGENCY_TEXT, safe_render
from trusted_action_agent.interfaces import (
    JSON,
    AgentSettings,
    KakaoEvent,
    ReplyPlan,
    TurnOutcome,
)
from trusted_action_agent.store.sqlite_store import SQLiteStore
from tests.fakes.fake_gateway import wait_until
from tests.fakes.fake_kakao_api import FakeCallbackSender

T15_TEXT = safe_render("T15").text
BUSY_TEXT = safe_render("busy").text

_ids = iter(range(891234567890123456, 891234567890123456 + 1_000_000))


def make_event(
    user: str,
    content: str = "안녕하세요",
    *,
    type_: str = "MESSAGE_CREATE",
    token: str | None = "auto",
    message_id: int | None = None,
    received_at: float | None = None,
) -> KakaoEvent:
    mid = message_id if message_id is not None else next(_ids)
    if token == "auto":
        token = f"cb-{mid}"
    is_msg = type_ == "MESSAGE_CREATE"
    return KakaoEvent(
        type=type_,  # type: ignore[arg-type]
        event_key=f"id:{mid}" if is_msg else f"{type_}:bgk-1:{user}:{mid}",
        bot_group_key="bgk-1",
        bot_user_key=None if type_ == "LEAVE" else user,
        callback_token=None if type_ == "LEAVE" else token,
        content=content if is_msg else "",
        message_id=mid if is_msg else None,
        is_channel_chatroom=True,
        timestamp=datetime(2030, 6, 1, 1, 20, tzinfo=timezone.utc),
        raw_timestamp="2030-06-01T01:20:22Z",
        seq=None,
        params={},
        received_at=time.monotonic() if received_at is None else received_at,
        source="local",
    )


def text_of(sr: JSON) -> str:
    return "\n".join(o["simpleText"]["text"] for o in sr["template"]["outputs"] if "simpleText" in o)


class EchoHandler:
    """Replies with the message text; optional async hook to slow down / block / count."""

    def __init__(self, hook: Callable[[KakaoEvent], Awaitable[None]] | None = None) -> None:
        self.hook = hook
        self.calls: list[tuple[KakaoEvent, float]] = []

    async def handle(self, event: KakaoEvent, *, deadline: float) -> TurnOutcome:
        self.calls.append((event, deadline))
        if self.hook is not None:
            await self.hook(event)
        return TurnOutcome(plan=ReplyPlan(text=f"echo:{event.content}", quick_replies=["처음으로"]), stage="answer")


class CountingHandler(EchoHandler):
    def __init__(self) -> None:
        super().__init__(self._work)
        self.active = 0
        self.max_active = 0
        self.order: dict[str, list[str]] = {}

    async def _work(self, event: KakaoEvent) -> None:
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        assert event.bot_user_key is not None
        self.order.setdefault(event.bot_user_key, []).append(event.content)
        try:
            await asyncio.sleep(random.uniform(0.001, 0.02))
        finally:
            self.active -= 1


@pytest.fixture
async def store() -> AsyncIterator[SQLiteStore]:
    s = SQLiteStore(":memory:")
    await s.open()
    yield s
    await s.close()


def make_dispatcher(store: Any, handler: Any, callback: Any = None, **overrides: Any) -> Dispatcher:
    settings = AgentSettings(**{"global_concurrency": 4, "per_user_queue_max": 5, **overrides})
    return Dispatcher(store=store, handler=handler, callback=callback or FakeCallbackSender(), settings=settings)


# ---------------------------------------------------------------------------------------------
# submit: dedup, LEAVE, record-and-return
# ---------------------------------------------------------------------------------------------


class MenuHandler(EchoHandler):
    """Returns a plan that never went through TurnHandler.attach_buttons (like T15 / busy)."""

    async def handle(self, event: KakaoEvent, *, deadline: float) -> TurnOutcome:
        self.calls.append((event, deadline))
        return TurnOutcome(plan=ReplyPlan(text="메뉴예요.", quick_replies=["빈자리 조회", "좌석 예약", "처음으로"]),
                           stage="answer")


@pytest.mark.parametrize("style, cards, qrs", [("both", 1, 3), ("card", 1, 0), ("quick", 0, 3)])
async def test_dispatcher_adds_button_cards_to_plans_from_anywhere(store: SQLiteStore, style: str, cards: int,
                                                                   qrs: int) -> None:
    cb = FakeCallbackSender()
    d = make_dispatcher(store, MenuHandler(), cb, button_style=style)
    assert await d.submit(make_event("u1", "메뉴")) is True
    await d.drain(5)
    (_, sr), = cb.sent
    outputs = sr["template"]["outputs"]
    assert "simpleText" in outputs[0] and sum("textCard" in o for o in outputs) == cards
    assert len(sr["template"].get("quickReplies", [])) == qrs


async def test_duplicate_event_is_rejected_and_answered_once(store: SQLiteStore) -> None:
    cb = FakeCallbackSender()
    d = make_dispatcher(store, EchoHandler(), cb)
    ev = make_event("u1", "복사용지 있어요?")
    assert await d.submit(ev) is True
    assert await d.submit(ev) is False  # same event_key (e.g. a gateway RESUME replay)
    await d.drain(5)
    assert len(cb.sent) == 1
    assert cb.sent[0][0] == ev.callback_token
    assert d.stats["duplicates"] == 1 and d.stats["processed"] == 1


async def test_int64_event_key_is_exact_in_dedup(store: SQLiteStore) -> None:
    d = make_dispatcher(store, EchoHandler())
    a = make_event("u1", message_id=891234567890123456)
    b = make_event("u1", message_id=891234567890123457)  # differs only beyond float precision
    assert await d.submit(a) is True
    assert await d.submit(b) is True
    await d.drain(5)
    assert d.stats["processed"] == 2


async def test_leave_is_recorded_without_handler_or_callback(store: SQLiteStore) -> None:
    cb = FakeCallbackSender()
    handler = EchoHandler()
    d = make_dispatcher(store, handler, cb)
    assert await d.submit(make_event("u1", type_="LEAVE")) is True
    await d.drain(5)
    assert handler.calls == [] and cb.sent == []
    events = await store.recent("event")
    assert events and events[0]["type"] == "LEAVE"
    assert "bgk-1" not in str(events[0])  # raw group key never stored


async def test_submit_returns_fast_with_a_slow_handler(store: SQLiteStore) -> None:
    async def slow(_: KakaoEvent) -> None:
        await asyncio.sleep(0.5)

    d = make_dispatcher(store, EchoHandler(slow))
    t0 = time.perf_counter()
    assert await d.submit(make_event("u1")) is True
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.05, elapsed
    await d.drain(5)


async def test_closed_dispatcher_rejects(store: SQLiteStore) -> None:
    d = make_dispatcher(store, EchoHandler())
    await d.close()
    assert await d.submit(make_event("u1")) is False


async def test_dedup_store_failure_fails_open(store: SQLiteStore) -> None:
    class BrokenDedup:
        def __init__(self, inner: SQLiteStore) -> None:
            self.inner = inner

        async def mark_event_processed(self, *_: Any, **__: Any) -> bool:
            raise RuntimeError("disk I/O error")

        def __getattr__(self, name: str) -> Any:
            return getattr(self.inner, name)

    cb = FakeCallbackSender()
    d = make_dispatcher(BrokenDedup(store), EchoHandler(), cb)
    assert await d.submit(make_event("u1")) is True
    await d.drain(5)
    assert len(cb.sent) == 1  # a possible double reply beats no reply


# ---------------------------------------------------------------------------------------------
# ordering and concurrency
# ---------------------------------------------------------------------------------------------


async def test_20_users_x_3_events_order_concurrency_and_drain(store: SQLiteStore) -> None:
    cb = FakeCallbackSender()
    handler = CountingHandler()
    d = make_dispatcher(store, handler, cb, global_concurrency=4)
    users = [f"user-{i:02d}" for i in range(20)]
    for turn in range(3):
        for u in users:
            assert await d.submit(make_event(u, f"{u}#{turn}")) is True
    await d.drain(30)
    # every callback sent before drain() returned
    assert len(cb.sent) == 60
    assert d.stats["processed"] == 60 and d.stats["inflight"] == 0 and d.stats["queued"] == 0
    # per-user order preserved (handler order and callback order)
    for u in users:
        assert handler.order[u] == [f"{u}#0", f"{u}#1", f"{u}#2"]
        sent = [text_of(sr) for _, sr in cb.sent if f"echo:{u}#" in text_of(sr)]
        assert sent == [f"echo:{u}#0", f"echo:{u}#1", f"echo:{u}#2"]
    assert 1 < handler.max_active <= 4
    # one callback per token (single-use)
    tokens = [t for t, _ in cb.sent]
    assert len(set(tokens)) == len(tokens)
    turns = await store.recent("turn", limit=100)
    assert len(turns) == 60 and all(t["stage"] == "answer" for t in turns)


async def test_one_user_turns_never_overlap(store: SQLiteStore) -> None:
    active = {"n": 0, "max": 0}

    async def hook(_: KakaoEvent) -> None:
        active["n"] += 1
        active["max"] = max(active["max"], active["n"])
        await asyncio.sleep(0.01)
        active["n"] -= 1

    d = make_dispatcher(store, EchoHandler(hook), global_concurrency=8)
    for i in range(5):
        await d.submit(make_event("u1", f"m{i}"))
    await d.drain(5)
    assert active["max"] == 1


async def test_full_user_queue_gets_busy_reply(store: SQLiteStore) -> None:
    gate = asyncio.Event()

    async def blocked(_: KakaoEvent) -> None:
        await gate.wait()

    cb = FakeCallbackSender()
    handler = EchoHandler(blocked)
    d = make_dispatcher(store, handler, cb, per_user_queue_max=1)
    e1, e2, e3 = make_event("u1", "1"), make_event("u1", "2"), make_event("u1", "3")
    assert await d.submit(e1)
    await asyncio.sleep(0.05)  # worker picks e1 up and blocks in the handler
    assert await d.submit(e2)  # waits in the queue
    assert await d.submit(e3)  # queue full -> busy
    await asyncio.sleep(0.05)
    assert [t for t, _ in cb.sent] == [e3.callback_token]
    assert text_of(cb.sent[0][1]) == BUSY_TEXT
    gate.set()
    await d.drain(5)
    assert [t for t, _ in cb.sent] == [e3.callback_token, e1.callback_token, e2.callback_token]
    assert [e.content for e, _ in handler.calls] == ["1", "2"]
    assert d.stats["busy"] == 1


# ---------------------------------------------------------------------------------------------
# watchdog / errors -> exactly one Korean reply
# ---------------------------------------------------------------------------------------------


async def test_slow_handler_beyond_deadline_gets_t15(store: SQLiteStore) -> None:
    async def hang(_: KakaoEvent) -> None:
        await asyncio.sleep(30)

    cb = FakeCallbackSender()
    settings_budget = 240.0
    # deadline = received_at + 240 -> watchdog fires WATCHDOG_MARGIN_S before it, i.e. after ~0.3 s
    received_at = time.monotonic() - settings_budget + WATCHDOG_MARGIN_S + 0.3
    d = make_dispatcher(store, EchoHandler(hang), cb, turn_budget_s=settings_budget)
    t0 = time.perf_counter()
    await d.submit(make_event("u1", received_at=received_at))
    await d.drain(5)
    assert time.perf_counter() - t0 < 3
    assert len(cb.sent) == 1 and text_of(cb.sent[0][1]) == T15_TEXT
    assert d.stats["timeouts"] == 1
    turns = await store.recent("turn")
    assert turns[0]["error"] == "timeout" and turns[0]["template_id"] == "T15"


async def test_event_already_past_its_budget_gets_t15_without_handler(store: SQLiteStore) -> None:
    cb = FakeCallbackSender()
    handler = EchoHandler()
    d = make_dispatcher(store, handler, cb)
    await d.submit(make_event("u1", received_at=time.monotonic() - 239.0))
    await d.drain(5)
    assert handler.calls == []
    assert len(cb.sent) == 1 and text_of(cb.sent[0][1]) == T15_TEXT


async def test_event_past_turn_budget_but_token_alive_still_gets_t15(store: SQLiteStore) -> None:
    """The 240 s turn budget bounds compute, not delivery: the token lives 300 s, so an event that
    waited 245 s (queue / semaphore) must still get its T15 (not a silent 'deadline')."""
    cb = FakeCallbackSender(clock=time.monotonic, validate=True)
    handler = EchoHandler()
    d = make_dispatcher(store, handler, cb, turn_budget_s=240.0)
    ev = make_event("u1", received_at=time.monotonic() - 245.0)
    await d.submit(ev)
    await d.drain(5)
    assert handler.calls == []
    assert [t for t, _ in cb.delivered] == [ev.callback_token]
    assert text_of(cb.delivered[0][1]) == T15_TEXT
    assert d.stats["timeouts"] == 1 and d.stats["callback_fail"] == 0


async def test_send_deadline_is_token_ttl_not_turn_budget(store: SQLiteStore) -> None:
    deadlines: list[float] = []

    class Recording(FakeCallbackSender):
        async def send(self, callback_token: str, skill_response: JSON, *, deadline: float) -> Any:
            deadlines.append(deadline)
            return await super().send(callback_token, skill_response, deadline=deadline)

    d = make_dispatcher(store, EchoHandler(), Recording(), turn_budget_s=240.0)
    ev = make_event("u1")
    await d.submit(ev)
    await d.drain(5)
    assert deadlines == [pytest.approx(ev.received_at + CALLBACK_TOKEN_TTL_S - SEND_TTL_MARGIN_S)]


async def test_hopeless_event_does_not_wait_for_a_concurrency_slot(store: SQLiteStore) -> None:
    gate = asyncio.Event()

    async def blocked(_: KakaoEvent) -> None:
        await gate.wait()

    cb = FakeCallbackSender()
    d = make_dispatcher(store, EchoHandler(blocked), cb, global_concurrency=1)
    await d.submit(make_event("busy-user"))
    await asyncio.sleep(0.05)  # the only slot is taken
    late = make_event("late-user", received_at=time.monotonic() - 239.0)
    await d.submit(late)
    await asyncio.sleep(0.1)
    assert [t for t, _ in cb.sent] == [late.callback_token]  # T15 at once, not after the slot frees
    gate.set()
    await d.drain(5)


async def test_slot_wait_is_bounded_by_the_turn_deadline(store: SQLiteStore) -> None:
    """global_concurrency=1 and a slow turn holding the slot: a second user's event must not wait
    silently for the slot past its own deadline - it gets T15 (well before its token expires) and its
    handler never runs; the slow turn still finishes normally and no permit leaks."""
    gate = asyncio.Event()

    async def blocked(event: KakaoEvent) -> None:
        if event.bot_user_key == "slow-user":
            await gate.wait()

    cb = FakeCallbackSender(clock=time.monotonic, validate=True)
    handler = EchoHandler(blocked)
    d = make_dispatcher(store, handler, cb, global_concurrency=1, turn_budget_s=240.0)
    await d.submit(make_event("slow-user", "first"))
    await asyncio.sleep(0.05)  # the only slot is taken
    # deadline - now - WATCHDOG_MARGIN_S = 0.3 s: the slot wait must give up after ~0.3 s
    waiting = make_event("waiting-user", received_at=time.monotonic() - 240.0 + WATCHDOG_MARGIN_S + 0.3)
    t0 = time.monotonic()
    await d.submit(waiting)
    await wait_until(lambda: len(cb.delivered) == 1, timeout=3)
    elapsed = time.monotonic() - t0
    assert 0.2 <= elapsed < 2.0
    assert [t for t, _ in cb.delivered] == [waiting.callback_token]
    assert text_of(cb.delivered[0][1]) == T15_TEXT
    assert time.monotonic() < waiting.received_at + CALLBACK_TOKEN_TTL_S  # token still alive
    assert [e.bot_user_key for e, _ in handler.calls] == ["slow-user"]
    assert d.stats["slot_timeouts"] == 1 and d.stats["timeouts"] == 1 and d.stats["inflight"] == 1
    gate.set()
    await d.drain(5)
    assert [text_of(sr) for _, sr in cb.delivered] == [T15_TEXT, "echo:first"]
    assert d._sem._value == 1 and d.stats["inflight"] == 0  # every permit returned
    later = make_event("third-user", "next")
    await d.submit(later)
    await d.drain(5)
    assert text_of(cb.delivered[-1][1]) == "echo:next"
    turns = await store.recent("turn")
    assert any(t["error"] == "timeout" and t["template_id"] == "T15" for t in turns)


async def test_slot_wait_timeouts_and_cancellation_never_leak_permits(store: SQLiteStore) -> None:
    gate = asyncio.Event()

    async def blocked(_: KakaoEvent) -> None:
        await gate.wait()

    cb = FakeCallbackSender()
    d = make_dispatcher(store, EchoHandler(blocked), cb, global_concurrency=2, turn_budget_s=240.0)
    for i in range(2):
        await d.submit(make_event(f"holder-{i}"))
    await asyncio.sleep(0.05)
    soon = time.monotonic() - 240.0 + WATCHDOG_MARGIN_S
    for i in range(5):  # all give up waiting for a slot, at slightly different times
        await d.submit(make_event(f"short-{i}", received_at=soon + 0.1 + 0.02 * i))
    await asyncio.sleep(0.5)
    assert d.stats["slot_timeouts"] == 5 and len(cb.sent) == 5
    for i in range(3):  # these wait (long deadline) and are cancelled by close() while waiting
        await d.submit(make_event(f"long-{i}"))
    await asyncio.sleep(0.05)
    assert d._sem._value == 0 and d.stats["inflight"] == 2
    await d.close()  # cancels the 2 holders (inside the slot) and the 3 waiters (before it)
    assert d._sem._value == 2 and d.stats["inflight"] == 0
    assert not d._sem.locked()


async def test_repeated_fallback_turns_alert_and_mark_degraded(store: SQLiteStore) -> None:
    """All LLM providers out of credit: callbacks succeed (HTTP 200) but every user gets T15. That
    must reach the operator (alert) and the health source (degraded -> no Healthchecks ping)."""
    alerts: list[tuple[str, JSON]] = []

    async def alert(kind: str, details: JSON) -> None:
        alerts.append((kind, details))

    class AllProvidersDown:
        async def handle(self, event: KakaoEvent, *, deadline: float) -> TurnOutcome:
            return TurnOutcome(plan=safe_render("T15"), stage="fallback_static", error="llm_unavailable")

    cb = FakeCallbackSender()
    d = Dispatcher(store=store, handler=AllProvidersDown(), callback=cb, settings=AgentSettings(), alert=alert)
    for i in range(DEGRADED_MIN_FAILURES - 1):
        await d.submit(make_event(f"u{i}"))
    await d.drain(5)
    assert not d.degraded()
    assert alerts == []
    await d.submit(make_event("last"))
    await d.drain(5)
    assert d.degraded()
    assert [k for k, _ in alerts] == ["turn_fallback_static"]
    assert alerts[0][1]["last_error"] == "llm_unavailable"
    assert d.stats["callback_fail"] == 0


async def test_mostly_healthy_turns_are_not_degraded(store: SQLiteStore) -> None:
    class Mixed:
        def __init__(self) -> None:
            self.n = 0

        async def handle(self, event: KakaoEvent, *, deadline: float) -> TurnOutcome:
            self.n += 1
            if self.n % 3 == 0:
                return TurnOutcome(plan=safe_render("T15"), stage="fallback_static", error="llm_timeout")
            return TurnOutcome(plan=ReplyPlan(text="ok", quick_replies=["처음으로"]), stage="answer")

    d = make_dispatcher(store, Mixed())
    for i in range(18):
        await d.submit(make_event(f"u{i}"))
    await d.drain(5)
    assert not d.degraded()  # 6 failures of 18 turns: below the 50 % ratio


async def test_photos_without_an_image_model_are_no_failed_turns(store: SQLiteStore) -> None:
    """A photo while no main-chain model takes images is answered with a fixed text: nothing failed, so no
    turn_fallback_static alert ("every LLM provider failed") and no degraded health."""
    alerts: list[str] = []

    async def alert(kind: str, details: JSON) -> None:
        alerts.append(kind)

    class NoImageModel:
        async def handle(self, event: KakaoEvent, *, deadline: float) -> TurnOutcome:
            return TurnOutcome(plan=ReplyPlan(text="지금은 사진을 읽을 수 없어요."), stage="media_unsupported",
                               error="media_no_image_model")

    d = Dispatcher(store=store, handler=NoImageModel(), callback=FakeCallbackSender(), settings=AgentSettings(),
                   alert=alert)
    for i in range(DEGRADED_MIN_FAILURES * 2):
        await d.submit(make_event(f"u{i}"))
    await d.drain(5)
    assert not d.degraded() and alerts == []


async def test_ip_mismatch_latches_degraded_for_the_cooldown(store: SQLiteStore) -> None:
    now = {"t": 1000.0}

    async def alert(kind: str, details: JSON) -> None:
        return None

    cb = FakeCallbackSender()
    d = Dispatcher(store=store, handler=EchoHandler(), callback=cb, settings=AgentSettings(), alert=alert,
                   clock=lambda: now["t"])
    bad = make_event("u1", received_at=now["t"])
    cb.fail_classes[bad.callback_token or ""] = "ip_mismatch"
    await d.submit(bad)
    await d.drain(5)
    assert d.degraded(now["t"] + 60.0)  # stays DOWN (no flapping back to UP on the next ping)
    assert not d.degraded(now["t"] + 901.0)


async def test_handler_gets_event_deadline(store: SQLiteStore) -> None:
    handler = EchoHandler()
    d = make_dispatcher(store, handler, turn_budget_s=240.0)
    ev = make_event("u1")
    await d.submit(ev)
    await d.drain(5)
    assert handler.calls[0][1] == pytest.approx(ev.received_at + 240.0)


async def test_handler_exception_gets_t15(store: SQLiteStore) -> None:
    class Boom:
        async def handle(self, event: KakaoEvent, *, deadline: float) -> TurnOutcome:
            raise RuntimeError("bug")

    cb = FakeCallbackSender()
    d = make_dispatcher(store, Boom(), cb)
    await d.submit(make_event("u1"))
    await d.submit(make_event("u1", "next"))  # the user's worker survives
    await d.drain(5)
    assert [text_of(sr) for _, sr in cb.sent] == [T15_TEXT, T15_TEXT]
    assert d.stats["errors"] == 2


async def test_no_plan_or_no_token_sends_nothing(store: SQLiteStore) -> None:
    class Silent:
        async def handle(self, event: KakaoEvent, *, deadline: float) -> TurnOutcome:
            return TurnOutcome(plan=None, stage="greeting")

    cb = FakeCallbackSender()
    d = make_dispatcher(store, Silent(), cb)
    await d.submit(make_event("u1", type_="ENTRANCE"))
    await d.drain(5)
    d2 = make_dispatcher(store, EchoHandler(), cb)
    await d2.submit(make_event("u2", token=None))
    await d2.drain(5)
    assert cb.sent == []


async def test_builder_failure_sends_emergency_text(store: SQLiteStore) -> None:
    def broken(_: ReplyPlan) -> JSON:
        raise ValueError("builder bug")

    cb = FakeCallbackSender()
    d = Dispatcher(store=store, handler=EchoHandler(), callback=cb, settings=AgentSettings(), build_response=broken)
    await d.submit(make_event("u1"))
    await d.drain(5)
    assert len(cb.sent) == 1 and text_of(cb.sent[0][1]) == EMERGENCY_TEXT


async def test_callback_sender_raising_never_breaks_the_worker(store: SQLiteStore) -> None:
    class Raising:
        def __init__(self) -> None:
            self.calls = 0

        async def send(self, token: str, sr: JSON, *, deadline: float) -> Any:
            self.calls += 1
            raise ConnectionError("boom")

    cb = Raising()
    d = make_dispatcher(store, EchoHandler(), cb)
    await d.submit(make_event("u1"))
    await d.submit(make_event("u1"))
    await d.drain(5)
    assert cb.calls == 2  # one attempt per token, never a resend from the dispatcher
    assert d.stats["callback_fail"] == 2


# ---------------------------------------------------------------------------------------------
# callback failures -> metrics + alerts
# ---------------------------------------------------------------------------------------------


async def test_ip_mismatch_alerts_at_once_not_friend_after_burst(store: SQLiteStore) -> None:
    alerts: list[tuple[str, JSON]] = []

    async def alert(kind: str, details: JSON) -> None:
        alerts.append((kind, details))

    cb = FakeCallbackSender()
    d = Dispatcher(store=store, handler=EchoHandler(), callback=cb, settings=AgentSettings(), alert=alert)
    bad = make_event("u1")
    cb.fail_classes[bad.callback_token or ""] = "ip_mismatch"
    await d.submit(bad)
    await d.drain(5)
    assert [k for k, _ in alerts] == ["callback_ip_mismatch"]

    threshold = ALERT_THRESHOLDS["not_friend"]
    for i in range(threshold + 2):
        ev = make_event(f"nf-{i}")
        cb.fail_classes[ev.callback_token or ""] = "not_friend"
        await d.submit(ev)
    ok = make_event("happy")
    await d.submit(ok)
    await d.drain(5)
    assert [k for k, _ in alerts].count("callback_not_friend") == 1  # once per cooldown
    assert d.stats["callback_fail"] == 1 + threshold + 2
    assert ok.callback_token in [t for t, _ in cb.delivered]  # next user unaffected
    records = await store.recent("callback", limit=50)
    assert any(r["error_class"] == "not_friend" for r in records)


async def test_invalid_bot_alerts_at_once_and_latches_degraded(store: SQLiteStore) -> None:
    now = {"t": 1000.0}
    alerts: list[str] = []

    async def alert(kind: str, details: JSON) -> None:
        alerts.append(kind)

    cb = FakeCallbackSender()
    d = Dispatcher(store=store, handler=EchoHandler(), callback=cb, settings=AgentSettings(), alert=alert,
                   clock=lambda: now["t"])
    bad = make_event("u1", received_at=now["t"])
    cb.fail_classes[bad.callback_token or ""] = "invalid_bot"
    await d.submit(bad)
    await d.drain(5)
    assert alerts == ["callback_invalid_bot"] and d.stats["callback_fail"] == 1
    assert d.degraded(now["t"] + 60.0)


async def test_notifications_off_is_a_quiet_failure(store: SQLiteStore) -> None:
    alerts: list[str] = []

    async def alert(kind: str, details: JSON) -> None:
        alerts.append(kind)

    cb = FakeCallbackSender()
    d = Dispatcher(store=store, handler=EchoHandler(), callback=cb, settings=AgentSettings(), alert=alert)
    ev = make_event("muted-room")
    cb.fail_classes[ev.callback_token or ""] = "notifications_off"
    await d.submit(ev)
    await d.drain(5)
    assert alerts == [] and d.stats["callback_fail"] == 1 and len(cb.sent) == 1  # one send, no retry
    assert not d.degraded()


async def test_unverified_callbacks_count_as_delivered_but_alert_on_a_burst(store: SQLiteStore) -> None:
    alerts: list[str] = []

    async def alert(kind: str, details: JSON) -> None:
        alerts.append(kind)

    cb = FakeCallbackSender()
    d = Dispatcher(store=store, handler=EchoHandler(), callback=cb, settings=AgentSettings(), alert=alert)
    threshold = ALERT_THRESHOLDS["unverified"]
    for i in range(threshold):
        ev = make_event(f"uv-{i}")
        cb.fail_classes[ev.callback_token or ""] = "unverified"
        await d.submit(ev)
    await d.drain(5)
    assert d.stats["callback_fail"] == 0 and len(cb.delivered) == threshold
    assert alerts == ["callback_unverified"] and not d.degraded()
    records = await store.recent("callback", limit=50)
    assert all(r["ok"] and r["error_class"] == "unverified" for r in records)


async def test_alert_hook_failure_is_swallowed(store: SQLiteStore) -> None:
    async def alert(kind: str, details: JSON) -> None:
        raise RuntimeError("webhook down")

    cb = FakeCallbackSender()
    d = Dispatcher(store=store, handler=EchoHandler(), callback=cb, settings=AgentSettings(), alert=alert)
    ev = make_event("u1")
    cb.fail_classes[ev.callback_token or ""] = "ip_mismatch"
    await d.submit(ev)
    await d.drain(5)
    assert d.stats["callback_fail"] == 1


# ---------------------------------------------------------------------------------------------
# drain / close
# ---------------------------------------------------------------------------------------------


async def test_drain_times_out_without_raising(store: SQLiteStore) -> None:
    async def hang(_: KakaoEvent) -> None:
        await asyncio.sleep(30)

    d = make_dispatcher(store, EchoHandler(hang))
    await d.submit(make_event("u1"))
    t0 = time.perf_counter()
    await d.drain(0.2)
    assert time.perf_counter() - t0 < 1.0
    await d.close()
    assert d.stats["inflight"] == 0


async def test_close_cancels_workers_and_drops_queue(store: SQLiteStore) -> None:
    async def hang(_: KakaoEvent) -> None:
        await asyncio.sleep(30)

    cb = FakeCallbackSender()
    d = make_dispatcher(store, EchoHandler(hang), cb)
    for i in range(3):
        await d.submit(make_event("u1", f"m{i}"))
    await asyncio.sleep(0.02)
    await d.close()
    assert d.stats["queued"] == 0 and cb.sent == []


async def test_dedup_survives_restart_with_file_store(tmp_path: Path) -> None:
    db = str(tmp_path / "bot.db")
    ev = make_event("u1")
    s1 = SQLiteStore(db)
    await s1.open()
    d1 = make_dispatcher(s1, EchoHandler())
    assert await d1.submit(ev) is True
    await d1.drain(5)
    await s1.close()
    s2 = SQLiteStore(db)
    await s2.open()
    try:
        d2 = make_dispatcher(s2, EchoHandler())
        assert await d2.submit(ev) is False  # replay after a restart is still a duplicate
    finally:
        await s2.close()


# ---------------------------------------------------------------------------------------------
# integration: Dispatcher -> real TurnHandler (fake LLM, real guards/tools, mock action server)
# ---------------------------------------------------------------------------------------------
