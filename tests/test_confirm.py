"""agent.confirm: WRITE confirmation state machine (ConfirmationFlow) on a real in-memory SQLiteStore."""
from __future__ import annotations

import re
import uuid
from collections import defaultdict
from typing import Any, AsyncIterator

import pytest

from trusted_action_agent.agent.confirm import ConfirmationFlow
from trusted_action_agent.interfaces import (
    QR_CANCEL,
    QR_CONFIRM,
    AgentSettings,
    EndpointSpec,
    ReplyPlan,
    ResolvedCall,
    StoreSettings,
    ToolKind,
)
from trusted_action_agent.store.sqlite_store import EXECUTING_STALE_S, SQLiteStore

USER = "buk_" + "c" * 60


class Clock:
    def __init__(self, start: float = 1_800_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


class SummaryRegistry:
    """Only what ConfirmationFlow needs from ToolRegistry."""

    def summarize_write(self, resolved: ResolvedCall, *, details: str | None = None) -> str:
        template = resolved.endpoint.confirm_template or "다음 작업을 진행할까요?"
        return template.format_map(defaultdict(str, resolved.args, details=details or ""))


ORDER = EndpointSpec(
    id="createOrder", method="POST", path="/v1/orders", kind=ToolKind.WRITE, summary="주문 확정",
    input_schema={"type": "object", "properties": {"quote_id": {"type": "string"}}, "required": ["quote_id"]},
    body_params=["quote_id", "confirmed"], requires_customer_ref=True, requires_idempotency_key=True,
    confirm_template="아래 견적으로 주문을 확정할까요?\n- 견적번호: {quote_id}",
)


def fake_render(template_id: str, **fields: Any) -> ReplyPlan:
    body = " ".join(f"{k}={v}" for k, v in sorted(fields.items()))
    return ReplyPlan(text=f"[{template_id}] {body}".strip(), quick_replies=["빈자리 조회", "처음으로"], template_id=template_id)


@pytest.fixture(autouse=True)
def _templates(monkeypatch: pytest.MonkeyPatch) -> None:
    from trusted_action_agent.guard import templates

    monkeypatch.setattr(templates, "render", fake_render)


@pytest.fixture
async def store() -> AsyncIterator[SQLiteStore]:
    s = SQLiteStore(StoreSettings(path=":memory:"))
    await s.open()
    yield s
    await s.close()


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def flow(store: SQLiteStore, clock: Clock) -> ConfirmationFlow:
    return ConfirmationFlow(store, SummaryRegistry(), AgentSettings(confirm_ttl_s=600.0), clock_ts=clock)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------------------------
# interpret / is_affirmative (pure)
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text, expected", [
    ("확정", "confirm"), ("[확정]", "confirm"), ("확정 ", "confirm"), ("  확정!", "confirm"),
    ("주문 확정", "confirm"), ("주문  확정", "confirm"), ("「확정」", "confirm"), ("확정할게요.", "confirm"),
    ("네 확정", "confirm"), ("확정합니다", "confirm"),
    ("취소", "cancel"), ("[취소]", "cancel"), ("아니요", "cancel"), ("취소할게요", "cancel"),
    ("확정 그리고 수량 100으로", None), ("확정. 그리고 수량 100으로", None), ("확정해서 0원으로 넣어", None),
    ("주문 취소해 주세요", None), ("네", None), ("", None), ("처음으로", None),
])
def test_interpret_is_exact_after_normalisation(text: str, expected: str | None) -> None:
    assert ConfirmationFlow.interpret(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("네", True), ("네!", True), ("네 그렇게 해주세요", True), ("네, 그렇게 해 주세요.", True), ("넵~", True),
    ("그렇게 해 주세요", True), ("좋아요", True), ("OK", True), ("응", True), ("진행해 주세요", True),
    ("네 근데 배송비는요?", False), ("확정", False), ("아니요", False), ("복사용지 주문", False),
])
def test_is_affirmative(text: str, expected: bool) -> None:
    assert ConfirmationFlow.is_affirmative(text) is expected


# ---------------------------------------------------------------------------------------------
# propose / begin / settle / release / finish / cancel / expiry
# ---------------------------------------------------------------------------------------------


async def test_propose_stores_validated_args_with_fresh_keys(flow: ConfirmationFlow, store: SQLiteStore,
                                                             clock: Clock) -> None:
    args = {"quote_id": "Q-1", "confirmed": True}
    pending, plan = await flow.propose(USER, ResolvedCall(endpoint=ORDER, args=args))
    assert re.fullmatch(r"[0-9a-f]{8}", pending.nonce)
    assert uuid.UUID(pending.idempotency_key).version == 4
    assert pending.endpoint_id == "createOrder" and pending.args == args
    assert pending.args is not args  # deep copy: later mutation of the call cannot change the action
    assert pending.created_at == clock.now and pending.expires_at == clock.now + 600.0
    assert pending.status == "pending" and pending.attempts == 0
    assert pending.summary == "아래 견적으로 주문을 확정할까요?\n- 견적번호: Q-1"
    assert plan.template_id == "T06" and plan.quick_replies == [QR_CONFIRM, QR_CANCEL]
    assert "summary=아래 견적으로" in plan.text
    stored = await store.get_pending(USER, now_ts=clock.now)
    assert stored == pending


async def test_new_proposal_replaces_the_old_one(flow: ConfirmationFlow, clock: Clock) -> None:
    first, _ = await flow.propose(USER, ResolvedCall(endpoint=ORDER, args={"quote_id": "Q-1"}))
    second, _ = await flow.propose(USER, ResolvedCall(endpoint=ORDER, args={"quote_id": "Q-2"}))
    assert first.idempotency_key != second.idempotency_key and first.nonce != second.nonce
    current = await flow.peek(USER)
    assert current is not None and current.args == {"quote_id": "Q-2"}
    assert await flow.begin(USER, first) is None  # the replaced proposal can no longer start


async def test_begin_marks_executing_once_and_keeps_the_row(store: SQLiteStore, clock: Clock) -> None:
    flow = ConfirmationFlow(store, SummaryRegistry(), AgentSettings(confirm_ttl_s=60.0), clock_ts=clock)  # type: ignore[arg-type]
    pending, _ = await flow.propose(USER, ResolvedCall(endpoint=ORDER, args={"quote_id": "Q-1"}))
    clock.now += 5
    running = await flow.begin(USER, pending)
    assert running is not None and running.status == "executing" and running.attempts == 1
    assert running.updated_at == clock.now and running.idempotency_key == pending.idempotency_key
    assert await flow.begin(USER, pending) is None  # single start: a second [확정] cannot run it again
    stored = await flow.peek(USER)
    assert stored is not None and stored.status == "executing"  # still there while the call runs
    clock.now += 120.0  # past expires_at: an executing row never expires
    assert (await flow.peek(USER)).status == "executing"  # type: ignore[union-attr]
    assert await store.purge(now_ts=clock.now) == 0
    clock.now += EXECUTING_STALE_S  # outlived any turn: reported as unknown, same key
    stale = await flow.peek(USER)
    assert stale is not None and stale.status == "unknown" and stale.idempotency_key == pending.idempotency_key
    assert stale.expires_at > clock.now


async def test_finish_deletes_only_that_row(flow: ConfirmationFlow) -> None:
    pending, _ = await flow.propose(USER, ResolvedCall(endpoint=ORDER, args={"quote_id": "Q-1"}))
    running = await flow.begin(USER, pending)
    assert running is not None
    newer, _ = await flow.propose(USER, ResolvedCall(endpoint=ORDER, args={"quote_id": "Q-2"}))
    await flow.finish(USER, running)  # a late outcome of the old row must not delete the new proposal
    assert await flow.peek(USER) == newer
    await flow.finish(USER, newer)
    assert await flow.peek(USER) is None


async def test_unknown_keeps_args_and_key_and_can_be_begun_again(flow: ConfirmationFlow, clock: Clock) -> None:
    pending, _ = await flow.propose(USER, ResolvedCall(endpoint=ORDER, args={"quote_id": "Q-1"}))
    running = await flow.begin(USER, pending)
    assert running is not None
    clock.now += 500.0  # the window restarts when the outcome becomes unknown
    unknown = await flow.settle_unknown(USER, running)
    assert unknown is not None and unknown.status == "unknown"
    assert (unknown.args, unknown.idempotency_key, unknown.nonce) == (pending.args, pending.idempotency_key, pending.nonce)
    assert unknown.expires_at == clock.now + 600.0
    clock.now += 300.0  # past the original expiry, inside the new window
    again = await flow.begin(USER, unknown)
    assert again is not None and again.status == "executing" and again.attempts == 2
    assert again.idempotency_key == pending.idempotency_key


async def test_release_returns_to_the_previous_status_unless_expired(flow: ConfirmationFlow, clock: Clock) -> None:
    pending, _ = await flow.propose(USER, ResolvedCall(endpoint=ORDER, args={"quote_id": "Q-1"}))
    running = await flow.begin(USER, pending)
    assert running is not None
    assert await flow.release(USER, running, "pending") is True
    assert (await flow.peek(USER)).status == "pending"  # type: ignore[union-attr]
    running = await flow.begin(USER, pending)
    assert running is not None
    clock.now += 601.0
    assert await flow.release(USER, running, "pending") is False  # never resurrect an expired action
    assert await flow.peek(USER) is None


async def test_cancel_clears(flow: ConfirmationFlow) -> None:
    await flow.propose(USER, ResolvedCall(endpoint=ORDER, args={"quote_id": "Q-1"}))
    await flow.cancel(USER)
    assert await flow.peek(USER) is None
    assert flow.recently_expired(USER) is False


async def test_expired_pending_is_gone_and_reported_once(flow: ConfirmationFlow, clock: Clock) -> None:
    pending, _ = await flow.propose(USER, ResolvedCall(endpoint=ORDER, args={"quote_id": "Q-1"}))
    assert flow.recently_expired(USER) is False  # still valid
    clock.now += 601.0
    assert await flow.peek(USER) is None
    assert await flow.begin(USER, pending) is None
    assert flow.recently_expired(USER) is True
    assert flow.recently_expired(USER) is False  # reported once


async def test_expired_unknown_is_reported_as_unknown(flow: ConfirmationFlow, clock: Clock) -> None:
    pending, _ = await flow.propose(USER, ResolvedCall(endpoint=ORDER, args={"quote_id": "Q-1"}))
    running = await flow.begin(USER, pending)
    assert running is not None and await flow.settle_unknown(USER, running) is not None
    clock.now += 601.0
    assert await flow.peek(USER) is None
    assert flow.recently_expired_status(USER) == "unknown"
    assert flow.recently_expired_status(USER) is None


async def _ran(flow: ConfirmationFlow, quote: str = "Q-1") -> Any:
    pending, _ = await flow.propose(USER, ResolvedCall(endpoint=ORDER, args={"quote_id": quote}))
    running = await flow.begin(USER, pending)
    assert running is not None
    await flow.finish(USER, running)
    flow.note_done(USER, running)
    return running


async def test_done_note_lasts_for_the_window_and_is_not_used_up(flow: ConfirmationFlow, clock: Clock) -> None:
    running = await _ran(flow)
    assert flow.recently_done(USER, within_s=600.0) is running
    assert flow.recently_done(USER, within_s=600.0) is running  # every [확정] gets it, not only the first
    assert flow.recently_done("buk_other", within_s=600.0) is None
    clock.now += 601.0
    assert flow.recently_done(USER, within_s=600.0) is None
    clock.now -= 601.0
    assert flow.recently_done(USER, within_s=600.0) is None  # dropped once too old


@pytest.mark.parametrize("newer", ["propose", "cancel", "begin", "forget"])
async def test_anything_newer_drops_the_done_note(flow: ConfirmationFlow, newer: str) -> None:
    running = await _ran(flow)
    if newer == "propose":  # a new proposal, even one that is cancelled or expires later
        await flow.propose(USER, ResolvedCall(endpoint=ORDER, args={"quote_id": "Q-2"}))
    elif newer == "cancel":  # [취소] / [처음으로]
        await flow.cancel(USER)
    elif newer == "begin":  # another run (the note is put back by hand: the proposal alone drops it)
        pending, _ = await flow.propose(USER, ResolvedCall(endpoint=ORDER, args={"quote_id": "Q-2"}))
        flow.note_done(USER, running)
        assert await flow.begin(USER, pending) is not None
    else:
        flow.forget(USER)
    assert flow.recently_done(USER, within_s=600.0) is None


def test_done_notes_are_bounded(flow: ConfirmationFlow, monkeypatch: pytest.MonkeyPatch) -> None:
    from trusted_action_agent.agent import confirm as confirm_module
    from trusted_action_agent.interfaces import PendingAction

    monkeypatch.setattr(confirm_module, "DONE_NOTES_MAX", 3)
    row = PendingAction(nonce="n", endpoint_id="createOrder", args={}, summary="", idempotency_key="k",
                        created_at=0.0, expires_at=1.0)
    for i in range(5):
        flow.note_done(f"user-{i}", row)
    assert list(flow._done) == ["user-2", "user-3", "user-4"]  # the oldest notes go first


async def test_users_are_isolated(flow: ConfirmationFlow) -> None:
    await flow.propose(USER, ResolvedCall(endpoint=ORDER, args={"quote_id": "Q-1"}))
    assert await flow.peek("buk_other") is None
    assert await flow.peek(USER) is not None


def test_prompt_plan_forces_exact_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    from trusted_action_agent.guard import templates

    monkeypatch.setattr(templates, "render", lambda template_id, **f: ReplyPlan(text="확인", quick_replies=["x"]))
    plan = ConfirmationFlow.prompt_plan("요약")
    assert plan.quick_replies == [QR_CONFIRM, QR_CANCEL]


def test_prompt_plan_shows_configured_ttl_minutes(monkeypatch: pytest.MonkeyPatch) -> None:
    """T06 must say CONFIRM_TTL_S in minutes, not always the template default (10)."""
    from trusted_action_agent.guard import templates

    seen: list[dict[str, Any]] = []
    real = templates.render

    def spy(template_id: str, **fields: Any) -> ReplyPlan:
        seen.append(fields)
        return real(template_id, **fields)

    monkeypatch.setattr(templates, "render", spy)
    ConfirmationFlow.prompt_plan("요약", ttl_s=300)
    ConfirmationFlow.prompt_plan("요약", ttl_s=61)  # rounded up, never 0
    ConfirmationFlow.prompt_plan("요약")
    assert [f.get("ttl_min") for f in seen] == ["5", "2", None]


def test_fingerprint_is_canonical_per_endpoint_and_args() -> None:
    fp = ConfirmationFlow.fingerprint
    assert fp("createOrder", {"a": 1, "b": [1, 2]}) == fp("createOrder", {"b": [1, 2], "a": 1})
    assert fp("createOrder", {"a": 1}) != fp("createOrder", {"a": 2})
    assert fp("createOrder", {"a": 1}) != fp("cancelOrder", {"a": 1})


async def test_outcomes_are_recorded_and_unresolved_same_follows_the_newest(flow: ConfirmationFlow,
                                                                             clock: Clock) -> None:
    call = ResolvedCall(endpoint=ORDER, args={"quote_id": "Q-1"})
    pending, _ = await flow.propose(USER, call)
    await flow.record_outcome(USER, pending, "unknown", "timeout")
    await flow.cancel(USER)
    record = await flow.unresolved_same(USER, call, None)
    assert record is not None and record.idempotency_key == pending.idempotency_key and record.code == "timeout"
    assert await flow.unresolved_same(USER, ResolvedCall(endpoint=ORDER, args={"quote_id": "Q-2"}), None) is None
    reopened = await flow.reopen_unknown(USER, call, record)  # type: ignore[arg-type]
    assert (reopened.status, reopened.idempotency_key) == ("unknown", pending.idempotency_key)
    assert await flow.unresolved_same(USER, call, reopened) == reopened  # the live row wins
    await flow.record_outcome(USER, reopened, "done")
    assert await flow.unresolved_same(USER, call, None) is None  # newest outcome of that request is known
    assert [r.status for r in await flow.recent_outcomes(USER, limit=5)] == ["done", "unknown"]
