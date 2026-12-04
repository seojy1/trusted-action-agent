"""Event dispatcher: dedup -> per-user FIFO -> global concurrency -> handler -> callback.

Implements interfaces.EventSink.
  submit(event):                                   (no awaits except the dedup insert / LEAVE record)
    - closed -> False
    - if not await store.mark_event_processed(event.event_key, now_ts): return False (duplicate). A store
      failure is logged and the event is processed anyway (a possible double reply beats no reply; the
      callback token is single-use anyway)
    - LEAVE: record + return True (no work)
    - per-user queue (deque keyed by handler.identity_key: the botUserKey, or a key of the event's own when
      it has none); if it already holds >= settings.per_user_queue_max waiting events, this event is
      answered with templates "busy" directly (no handler, background task) and dropped
    - one worker task per user pops events in order -> per-user replies keep arrival order
    - return True immediately (< 50 ms; all processing happens in the worker)
  worker, per event:
      deadline = event.deadline(settings.turn_budget_s)  (compute budget; no time left -> T15 at once,
      without waiting for a slot); every reply uses received_at + token TTL - 5 s as its send deadline
      under the global asyncio.Semaphore(settings.global_concurrency), acquired with
      wait_for(acquire(), deadline - now - 10) (no slot in time -> T15, stats.slot_timeouts += 1):
        outcome = await asyncio.wait_for(handler.handle(event, deadline=deadline), timeout=deadline - now - 10)
        TimeoutError / any exception -> plan = templates.render("T15")
      (the semaphore bounds concurrent TURNS - LLM/tool work; it is released before the callback)
      if plan and event.callback_token: sr = build_skill_response(plan) (failure -> emergency SimpleText);
        result = await callback.send(token, sr, deadline=deadline)
        not ok -> stats.callback_fail += 1, log callback.fail, alert (immediately for ip_mismatch/key_error,
        after a burst for not_friend/expired_token/no_token/...; one alert per class per cooldown;
        ok + "unverified" (2xx without counts) is not a failure but alerts after a burst too)
      store.record("turn", {...}) and store.record("callback", {...}) (best effort)
  drain(timeout_s): wait until every worker and background task finished (never raises).
  close(): stop accepting, cancel workers/background tasks.
  stats: {"inflight", "queued", "processed", "duplicates", "callback_fail", "busy", "timeouts",
          "slot_timeouts" (subset of timeouts: no concurrency slot before the deadline), "errors"}
  Failed turns (stage fallback_static / error, watchdog; not media_unsupported, a photo no model can read)
  alert after a burst (turn_* thresholds);
  degraded(now) feeds the health source so Healthchecks goes DOWN while most turns fail, and stays
  DOWN for ALERT_COOLDOWN_S after an ip_mismatch / key_error / invalid_bot alert (no flapping).
"""
from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from collections import deque
from typing import Any, Callable, Coroutine

from trusted_action_agent.agent.handler import attach_buttons, identity_key, safe_event_key
from trusted_action_agent.agent.prompts import EMERGENCY_TEXT, safe_render
from trusted_action_agent.interfaces import (
    CALLBACK_TOKEN_TTL_S,
    JSON,
    QR_HOME,
    AgentSettings,
    AlertHook,
    CallbackResult,
    CallbackSender,
    Clock,
    KakaoEvent,
    ReplyPlan,
    Store,
    TurnHandlerProtocol,
    TurnOutcome,
    is_group_room,
    user_hash,
)
from trusted_action_agent.kakao.skill import build_skill_response

__all__ = ["Dispatcher", "WATCHDOG_MARGIN_S"]

_log = logging.getLogger("trusted_action_agent.agent.dispatcher")

#: The watchdog fires this many seconds before the turn deadline, leaving time for the T15 callback.
WATCHDOG_MARGIN_S = 10.0
#: Callback error class -> failures within ALERT_WINDOW_S before an operator alert (1 = at once).
ALERT_THRESHOLDS: dict[str, int] = {
    "ip_mismatch": 1,  # admin-key allowed-IP list (-401): nothing will be delivered until fixed
    "key_error": 1,  # -876
    "invalid_bot": 1,  # -873: bot invalid / app link broken - nothing can be delivered
    "bot_api_error": 1,  # -2/-871/-872/-874/-875: help/command API errors should never come back here
    "not_friend": 3,
    "expired_token": 3,  # -881: replies arriving too late / token reuse bug
    "bot_not_in_room": 3,  # -880
    "no_token": 5,
    "deadline": 3,
    "invalid_bubble": 3,
    "message_api_error": 3,
    "notifications_off": 5,  # -879: rooms that turned bot messages off (a user setting, not ours)
    "unverified": 5,  # 2xx without delivery counts (proxy / API change?) - delivered as far as we know
    # turn outcomes (not callback errors): users got T15 although the callback itself worked
    "turn_fallback_static": 5,  # every LLM provider failed / blocked (billing, auth, outage), budget
    "turn_error": 5,  # handler raised (bug)
    "turn_timeout": 3,  # watchdog fired (hung store / provider)
}
ALERT_DEFAULT_THRESHOLD = 5
ALERT_WINDOW_S = 600.0
ALERT_COOLDOWN_S = 900.0
ALERT_TIMEOUT_S = 10.0
#: The callback token lives CALLBACK_TOKEN_TTL_S; replies (incl. T15) may be sent until
#: received_at + TTL - this margin, even after the (shorter) turn budget is spent.
SEND_TTL_MARGIN_S = 5.0
#: degraded(): failed turns (T15 fallback / error / watchdog) within DEGRADED_WINDOW_S that make the
#: health source report unhealthy (Healthchecks goes DOWN) - at least DEGRADED_MIN_FAILURES and at
#: least DEGRADED_MIN_RATIO of the turns finished in that window.
DEGRADED_WINDOW_S = 600.0
DEGRADED_MIN_FAILURES = 5
DEGRADED_MIN_RATIO = 0.5
#: callback classes meaning "nothing can be delivered until the operator fixes it": after such an
#: alert degraded() stays True for ALERT_COOLDOWN_S so the check stays DOWN instead of flapping.
LATCH_ERROR_CLASSES = frozenset({"ip_mismatch", "key_error", "invalid_bot"})


def _emit(event: str, msg: str = "", *, level: int = logging.INFO, **fields: Any) -> None:
    try:
        from trusted_action_agent.logging_setup import log_event

        log_event(_log, event, msg, level=level, **fields)
    except Exception:  # noqa: BLE001
        try:
            _log.log(level, msg or event, extra={"event": event, "fields": fields})
        except Exception:  # noqa: BLE001
            pass


def _emergency_response(text: str = EMERGENCY_TEXT) -> JSON:
    return {
        "version": "2.0",
        "template": {
            "outputs": [{"simpleText": {"text": text}}],
            "quickReplies": [{"label": QR_HOME, "action": "message", "messageText": QR_HOME}],
        },
    }


class _AlertGate:
    """Counts callback failures per class; says when to alert (threshold in window, then cooldown)."""

    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._last_alert: dict[str, float] = {}

    def hit(self, error_class: str) -> int | None:
        """Record one failure; return the count in the window when an alert is due, else None."""
        now = self.clock()
        hits = self._hits.setdefault(error_class, deque())
        hits.append(now)
        while hits and now - hits[0] > ALERT_WINDOW_S:
            hits.popleft()
        if len(hits) < ALERT_THRESHOLDS.get(error_class, ALERT_DEFAULT_THRESHOLD):
            return None
        last = self._last_alert.get(error_class)
        if last is not None and now - last < ALERT_COOLDOWN_S:
            return None
        self._last_alert[error_class] = now
        return len(hits)


class Dispatcher:
    def __init__(
        self,
        *,
        store: Store,
        handler: TurnHandlerProtocol,
        callback: CallbackSender,
        settings: AgentSettings,
        build_response: Callable[[ReplyPlan], JSON] = build_skill_response,
        clock: Clock = time.monotonic,
        clock_ts: Callable[[], float] = time.time,
        alert: AlertHook | None = None,
    ) -> None:
        self.store = store
        self.handler = handler
        self.callback = callback
        self.settings = settings
        self.build_response = build_response
        self.clock = clock
        self.clock_ts = clock_ts
        self.alert = alert
        self.stats: JSON = {"inflight": 0, "queued": 0, "processed": 0, "duplicates": 0, "callback_fail": 0,
                            "busy": 0, "timeouts": 0, "slot_timeouts": 0, "errors": 0}
        self._queues: dict[str, deque[KakaoEvent]] = {}
        self._workers: dict[str, asyncio.Task[None]] = {}
        self._side_tasks: set[asyncio.Task[Any]] = set()
        self._sem = asyncio.Semaphore(max(1, int(settings.global_concurrency)))
        self._alerts = _AlertGate(clock)
        self._turns: deque[tuple[float, bool]] = deque()  # (finished_at, failed) for degraded()
        self._latched_until: float | None = None
        self._closed = False

    # ------------------------------------------------------------------------------------------
    # EventSink
    # ------------------------------------------------------------------------------------------

    async def submit(self, event: KakaoEvent) -> bool:
        if self._closed:
            _emit("evt.drop", "dispatcher closed", level=logging.WARNING, event_key=safe_event_key(event.event_key))
            return False
        try:
            fresh = await self.store.mark_event_processed(event.event_key, now_ts=self.clock_ts())
        except Exception as exc:  # noqa: BLE001 - fail open (see module doc)
            _emit("evt.dedup_error", "dedup store failed; processing anyway", level=logging.ERROR,
                  event_key=safe_event_key(event.event_key), error=f"{type(exc).__name__}: {exc}"[:200])
            fresh = True
        if not fresh:
            self.stats["duplicates"] += 1
            _emit("evt.dup", event_key=safe_event_key(event.event_key), type=event.type, source=event.source)
            return False
        if event.type == "LEAVE":
            await self._record("event", {"type": "LEAVE", "group": user_hash(event.bot_group_key or "-"),
                                         "event_key": safe_event_key(event.event_key)})
            return True

        key = identity_key(event)
        queue = self._queues.setdefault(key, deque())
        if len(queue) >= max(1, int(self.settings.per_user_queue_max)):
            self.stats["busy"] += 1
            _emit("evt.busy", "per-user queue full", level=logging.WARNING, user=user_hash(key),
                  event_key=safe_event_key(event.event_key), queued=len(queue))
            self._spawn(self._reply_busy(event))
            return True
        queue.append(event)
        self.stats["queued"] += 1
        if key not in self._workers:
            self._workers[key] = asyncio.create_task(self._worker(key, queue), name=f"turns-{user_hash(key)}")
        return True

    async def drain(self, timeout_s: float = 30.0) -> None:
        loop = asyncio.get_running_loop()
        end = loop.time() + max(0.0, timeout_s)
        while True:
            pending = [t for t in (*self._workers.values(), *self._side_tasks) if not t.done()]
            if not pending:
                return
            remaining = end - loop.time()
            if remaining <= 0:
                _emit("evt.drain_timeout", "drain timed out", level=logging.WARNING, tasks=len(pending),
                      queued=self.stats["queued"], inflight=self.stats["inflight"])
                return
            await asyncio.wait(pending, timeout=remaining)

    async def close(self) -> None:
        self._closed = True
        tasks = [t for t in (*self._workers.values(), *self._side_tasks) if not t.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        dropped = sum(len(q) for q in self._queues.values())
        self._workers.clear()
        self._side_tasks.clear()
        self._queues.clear()
        self.stats["queued"] = 0
        if dropped:
            _emit("evt.drop", "events dropped on close", level=logging.WARNING, dropped=dropped)

    # ------------------------------------------------------------------------------------------
    # workers
    # ------------------------------------------------------------------------------------------

    async def _worker(self, key: str, queue: deque[KakaoEvent]) -> None:
        try:
            while queue:
                event = queue.popleft()
                self.stats["queued"] -= 1
                try:
                    await self._process(event)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001 - one bad event must not kill the user's worker
                    self.stats["errors"] += 1
                    _emit("turn.error", "dispatcher failed to process event", level=logging.ERROR,
                          event_key=safe_event_key(event.event_key), error=f"{type(exc).__name__}: {exc}"[:300],
                          exc_info=True)
        finally:
            # no awaits here: a submit() cannot interleave between the empty check and the cleanup
            if self._queues.get(key) is queue and not queue:
                del self._queues[key]
            if self._workers.get(key) is asyncio.current_task():
                del self._workers[key]

    async def _process(self, event: KakaoEvent) -> None:
        started = self.clock()
        # Two deadlines: the turn budget bounds compute; the reply may still go out until the
        # single-use callback token expires (a T15 for an event that waited in a queue beats silence).
        deadline = event.deadline(self.settings.turn_budget_s)
        send_deadline = self._send_deadline(event)
        outcome: TurnOutcome | None = None
        plan: ReplyPlan | None = None
        error: str | None = None
        failure: str | None = None
        got_slot = False
        try:
            slot_wait = deadline - self.clock() - WATCHDOG_MARGIN_S
            if slot_wait <= 0:
                raise TimeoutError("no time left for the turn")  # hopeless: do not wait for a slot first
            # Bounded slot wait: when every slot is busy until past this turn's deadline, answer T15 in
            # time instead of waiting silently. A timed-out/cancelled acquire() holds no permit
            # (asyncio.Semaphore undoes a wake-up it could not use), so only a successful one is released.
            await asyncio.wait_for(self._sem.acquire(), timeout=slot_wait)
            got_slot = True
            self.stats["inflight"] += 1
            try:
                timeout = deadline - self.clock() - WATCHDOG_MARGIN_S
                if timeout <= 0:
                    raise TimeoutError("no time left for the turn")
                outcome = await asyncio.wait_for(self.handler.handle(event, deadline=deadline), timeout=timeout)
                plan = outcome.plan
            finally:
                self.stats["inflight"] -= 1
                self._sem.release()
        except TimeoutError:
            self.stats["timeouts"] += 1
            error = failure = "timeout"
            if got_slot:
                _emit("turn.error", "turn watchdog fired", level=logging.ERROR, user=self._user(event),
                      event_key=safe_event_key(event.event_key),
                      queue_wait_ms=round((started - event.received_at) * 1000))
            else:
                self.stats["slot_timeouts"] += 1
                _emit("turn.error", "no concurrency slot before the deadline", level=logging.ERROR,
                      user=self._user(event), event_key=safe_event_key(event.event_key),
                      queue_wait_ms=round((self.clock() - event.received_at) * 1000),
                      inflight=self.stats["inflight"])
            plan = safe_render("T15")
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - handler contract is "never raises"; enforce it
            self.stats["errors"] += 1
            error = f"{type(exc).__name__}: {exc}"[:300]
            failure = "error"
            _emit("turn.error", "handler raised", level=logging.ERROR, user=self._user(event),
                  event_key=safe_event_key(event.event_key), error=error, exc_info=True)
            plan = safe_render("T15")
        if failure is None and outcome is not None and outcome.stage in ("fallback_static", "error"):
            failure = str(outcome.stage)
        self._note_turn(failure, outcome)
        result: CallbackResult | None = None
        if plan is not None:
            if event.callback_token:
                result = await self._send(event, plan, send_deadline)
            else:
                _emit("callback.fail", "event has no callback token", level=logging.WARNING, user=self._user(event),
                      event_key=safe_event_key(event.event_key), error_class="no_token")
        self.stats["processed"] += 1
        await self._record_turn(event, outcome, plan, result, started, error)

    async def _reply_busy(self, event: KakaoEvent) -> None:
        if not event.callback_token:
            return
        result = await self._send(event, safe_render("busy"), self._send_deadline(event))
        await self._record("callback", self._callback_payload(event, result, stage="busy"))

    async def _send(self, event: KakaoEvent, plan: ReplyPlan, deadline: float) -> CallbackResult:
        try:
            # T15 / busy never pass the handler; handler plans already carry their buttons (idempotent)
            attach_buttons(plan, self.settings, channel_chat=event.is_channel_chatroom, group=is_group_room(event))
        except Exception as exc:  # noqa: BLE001 - the quick replies still carry the choices
            _emit("callback.build_error", "button cards unavailable", level=logging.WARNING,
                  error=type(exc).__name__, template_id=plan.template_id)
        try:
            skill_response = self.build_response(plan)
        except Exception as exc:  # noqa: BLE001 - builder contract is "always valid"; enforce it
            _emit("callback.build_error", "SkillResponse build failed", level=logging.ERROR,
                  error=f"{type(exc).__name__}: {exc}"[:200], template_id=plan.template_id)
            skill_response = _emergency_response()
        token = event.callback_token or ""
        try:
            result = await self.callback.send(token, skill_response, deadline=deadline)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - sender contract is "never raises"; enforce it
            _emit("callback.fail", "callback sender raised", level=logging.ERROR, error=f"{type(exc).__name__}: {exc}"[:200])
            result = CallbackResult(ok=False, error_class="network")
        fields = {
            "user": self._user(event), "event_key": safe_event_key(event.event_key), "error_class": result.error_class,
            "status": result.http_status, "code": result.kakao_code, "attempts": result.attempts,
            "degraded": result.degraded, "latency_ms": round(result.latency_ms, 1), "stage": plan.meta.get("stage"),
        }
        if result.ok:
            _emit("callback.ok", **fields)
            if result.error_class == "unverified":  # delivered as far as we know; alert only on a burst
                self._maybe_alert(result)
        else:
            self.stats["callback_fail"] += 1
            _emit("callback.fail", level=logging.WARNING, **fields)
            self._maybe_alert(result)
        return result

    @staticmethod
    def _send_deadline(event: KakaoEvent) -> float:
        return event.received_at + CALLBACK_TOKEN_TTL_S - SEND_TTL_MARGIN_S

    def degraded(self, now: float | None = None) -> bool:
        """True while most recent turns end in T15 (LLM chain down, hung store, handler bug) or right
        after an alert for a callback error that blocks every reply (ip_mismatch / key_error / invalid_bot)."""
        now = self.clock() if now is None else now
        if self._latched_until is not None and now < self._latched_until:
            return True
        turns = self._turns
        while turns and now - turns[0][0] > DEGRADED_WINDOW_S:
            turns.popleft()
        failed = sum(1 for _, bad in turns if bad)
        return failed >= DEGRADED_MIN_FAILURES and failed >= DEGRADED_MIN_RATIO * len(turns)

    def _note_turn(self, failure: str | None, outcome: TurnOutcome | None) -> None:
        now = self.clock()
        self._turns.append((now, failure is not None))
        while self._turns and now - self._turns[0][0] > DEGRADED_WINDOW_S:
            self._turns.popleft()
        if failure is None:
            return
        kind = f"turn_{failure}"
        count = self._alerts.hit(kind)
        if count is None or self.alert is None:
            return
        details: JSON = {"kind": kind, "count": count, "window_s": ALERT_WINDOW_S,
                         "last_error": (outcome.error if outcome is not None else failure)}
        self._spawn(self._send_alert(kind, details))

    def _maybe_alert(self, result: CallbackResult) -> None:
        count = self._alerts.hit(result.error_class)
        if count is not None and result.error_class in LATCH_ERROR_CLASSES:
            self._latched_until = self.clock() + ALERT_COOLDOWN_S
        if count is None or self.alert is None:
            return
        details: JSON = {"error_class": result.error_class, "count": count, "window_s": ALERT_WINDOW_S,
                         "http_status": result.http_status, "kakao_code": result.kakao_code}
        self._spawn(self._send_alert(f"callback_{result.error_class}", details))

    async def _send_alert(self, kind: str, details: JSON) -> None:
        assert self.alert is not None
        try:
            await asyncio.wait_for(self.alert(kind, details), timeout=ALERT_TIMEOUT_S)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - alerting is best effort
            _emit("alert", "alert hook failed", level=logging.WARNING, kind=kind, error=type(exc).__name__)

    # ------------------------------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------------------------------

    def _spawn(self, coro: Coroutine[Any, Any, Any]) -> None:
        task = asyncio.create_task(coro)
        self._side_tasks.add(task)
        task.add_done_callback(self._side_tasks.discard)

    @staticmethod
    def _user(event: KakaoEvent) -> str:
        return user_hash(identity_key(event))

    def _callback_payload(self, event: KakaoEvent, result: CallbackResult | None, *, stage: str | None) -> JSON:
        payload: JSON = {"event_key": safe_event_key(event.event_key), "user": self._user(event), "stage": stage}
        if result is not None:
            payload.update(ok=result.ok, error_class=result.error_class, http_status=result.http_status,
                           kakao_code=result.kakao_code, attempts=result.attempts, degraded=result.degraded,
                           send_count=result.send_count, error_count=result.error_count,
                           latency_ms=round(result.latency_ms, 1))
        return payload

    async def _record_turn(
        self,
        event: KakaoEvent,
        outcome: TurnOutcome | None,
        plan: ReplyPlan | None,
        result: CallbackResult | None,
        started: float,
        error: str | None,
    ) -> None:
        now = self.clock()
        stage = outcome.stage if outcome is not None else ("error" if error else None)
        payload: JSON = {
            "event_key": safe_event_key(event.event_key),
            "type": event.type,
            "source": event.source,
            "user": self._user(event),
            "stage": stage,
            "template_id": plan.template_id if plan is not None else None,
            "queue_ms": round(max(0.0, started - event.received_at) * 1000.0, 1),
            "total_ms": round(max(0.0, now - event.received_at) * 1000.0, 1),
            "error": error or (outcome.error if outcome is not None else None),
        }
        if outcome is not None:
            payload.update(llm_calls=outcome.llm_calls, tool_calls=outcome.tool_calls,
                           usage=dataclasses.asdict(outcome.usage), elapsed_ms=outcome.elapsed_ms)
            if outcome.guard is not None:
                payload["guard"] = {"verdict": outcome.guard.verdict.value, "category": outcome.guard.category}
        if result is not None:
            payload["callback"] = {"ok": result.ok, "error_class": result.error_class, "attempts": result.attempts,
                                   "http_status": result.http_status, "kakao_code": result.kakao_code,
                                   "degraded": result.degraded, "latency_ms": round(result.latency_ms, 1)}
        await self._record("turn", payload)
        if result is not None:
            await self._record("callback", self._callback_payload(event, result, stage=stage))

    async def _record(self, kind: str, payload: JSON) -> None:
        try:
            await self.store.record(kind, payload, ts=self.clock_ts())
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - metrics are best effort
            _emit("turn.error", "metric record failed", level=logging.WARNING, kind=kind, error=type(exc).__name__)
