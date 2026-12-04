"""Kakao bot gateway (WebSocket) client.

Protocol & policy follow the official Kakao bot gateway docs. Summary:
  connect -> HELLO(op10) -> IDENTIFY(op2 {token}) or RESUME(op6 {token, session_id, seq}) -> READY(op3)
  heartbeat every interval*ratio (interval from HELLO, default 41250 ms), expect ACK(op11); a missing ACK
  (``missed_acks_to_reconnect``) closes the socket (code 4000) and reconnects with RESUME.
  DISPATCH(op0): store ``s`` every time, parse via kakao.events.parse_dispatch(source="gateway") and
  hand the event to ``sink.submit`` (one bad event never breaks the connection). A MESSAGE_CREATE without
  botUserKey is dropped (``gw.dispatch_drop``, no user data logged): it cannot be tied to anyone's state.
  Close codes: 1001 -> RESUME (fallback IDENTIFY if the resumed connection closes before any frame
  within ready_timeout); network drop -> RESUME then IDENTIFY; 4009 -> reset session (session_id=None,
  last_seq=None) + IDENTIFY; 4001/4003/4004 -> state STOPPED, alert("gateway_fatal", {...}), raise
  GatewayStopped (no reconnect loop) - except 4003 on an unconfirmed RESUME (see below). Only ONE
  connection per bot token may exist (4004 = we were replaced; official docs: stop and check for a
  duplicate connection) - run() refuses to run twice and never reconnects after a fatal close.
  Opt-in (``settings.superseded_retry``, env GATEWAY_4004_RETRY=1, default off): 4004 -> slow reconnect: log
  ``gw.superseded_retry`` + alert("gateway_superseded"), drop the session, wait superseded_retry_s (120 s),
  then IDENTIFY anew. A 4004 within superseded_repeat_window_s (10 min) of the previous one makes every
  later wait superseded_retry_long_s (600 s) until a session stays READY for superseded_stable_s (30 min),
  which brings the wait back to 120 s (``gw.superseded_reset``). No attempt limit.

Implementation notes (deliberate choices where the docs leave room):
- Frames are read by one loop; DISPATCH events go through an in-order queue to a single "pump" task
  that awaits ``sink.submit``. A slow sink therefore never delays HEARTBEAT_ACK processing (which
  would trigger the ACK watchdog and a reconnect). If one submit runs longer than ``SINK_STALL_S``,
  ``is_healthy`` reports False so the health ping stops. On stop()/fatal close the queue is drained
  for up to ``DRAIN_TIMEOUT_S``.
- RESUME is attempted whenever a session_id is known, with ``seq = last_seq or 0`` (official sample:
  last_seq starts at 0 after READY), so a drop before the first DISPATCH still replays buffered events.
- RESUME is accepted implicitly: the first frame after RESUME (replayed DISPATCH or HEARTBEAT_ACK)
  switches the state to READY (a READY frame is handled too). Like the official sample, no
  extra HEARTBEAT is sent after RESUME by default: the heartbeat loop starts right after RESUME on its
  normal schedule and the first frame must arrive within one heartbeat period + ``ready_timeout_s``
  ("resume_timeout" otherwise). With ``settings.resume_probe_heartbeat`` a HEARTBEAT is sent at once
  as a probe and the first frame must arrive within ``ready_timeout_s``. A RESUME attempt that
  produced no frame resets the session so the next attempt IDENTIFYs (IDENTIFY path: the heartbeat
  loop starts after READY).
- Close 4003 ("invalid payload") received while a RESUME is still unconfirmed is treated as a
  rejected RESUME, not as fatal: the session is reset and the next attempt IDENTIFYs. Only a 4003 on
  IDENTIFY or inside a confirmed session stops the bot (an exit-3 stop for a stale session would keep
  the bot down for the rest of the run). 4001 stays fatal in every phase: a new token cannot
  appear by itself. 4004 in any phase is fatal (or follows the opt-in slow-reconnect policy above).
- Backoff: ``failures`` counts consecutive attempts that did not produce a stable session (READY for
  at least one heartbeat period). Delay = 0 when failures == 0 (first reconnect after a healthy
  session, e.g. 1001), else min(backoff_max_s, backoff_initial_s * 2**(failures-1)) * (1 +- jitter):
  1, 2, 4, ... 30 s. A server that closes right after READY therefore cannot cause a tight loop.
- A close code received from the server is honoured even if we started the close (we never send
  4001/4003/4004 ourselves, so such a code is the server's decision). An invalid gateway URL is fatal
  too (GatewayStopped(code=None)); every other exception only causes a logged reconnect.
- stop() waits at most ``STOP_CLOSE_TIMEOUT_S`` for the closing handshake, then aborts the transport.
- Logging goes through ``logging_setup.log_event`` but never raises; the bot token is never logged
  and session ids are shortened.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import random
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Literal, NoReturn, Protocol, TypeVar

from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import ConnectionClosed, InvalidURI

from trusted_action_agent.interfaces import (
    GATEWAY_FATAL_CLOSE_CODES,
    GATEWAY_SESSION_EXPIRED_CLOSE_CODE,
    GATEWAY_SUPERSEDED_CLOSE_CODE,
    JSON,
    OP_DISPATCH,
    OP_HEARTBEAT,
    OP_HEARTBEAT_ACK,
    OP_HELLO,
    OP_IDENTIFY,
    OP_READY,
    OP_RESUME,
    AlertHook,
    Clock,
    EventSink,
    GatewaySettings,
    GatewayState,
    GatewayStatus,
    GatewayStopped,
    KakaoEvent,
    is_userless_message,
)
from trusted_action_agent.kakao.events import parse_dispatch
from trusted_action_agent.logging_setup import log_event

__all__ = ["GatewayClient", "GatewayStopped", "backoff_delay"]

log = logging.getLogger(__name__)

CLIENT_CLOSE_CODE = 4000  # we close: missing HEARTBEAT_ACK, HELLO/READY timeout, client error
RESUME_REJECT_CLOSE_CODE = 4003  # "invalid payload" in answer to an unconfirmed RESUME -> IDENTIFY instead
STOP_CLOSE_CODE = 1000  # graceful stop()
STOP_CLOSE_TIMEOUT_S = 5.0  # stop(): wait this long for the closing handshake, then abort the transport
LONG_DOWNTIME_S = 60.0  # RESUME after longer downtime may have lost events (server keeps the last 100)
SINK_STALL_S = 120.0  # one sink.submit running longer than this -> is_healthy() is False
DRAIN_TIMEOUT_S = 5.0  # stop()/fatal: time allowed to hand already-received events to the sink
ALERT_TIMEOUT_S = 10.0
MIN_HEARTBEAT_PERIOD_S = 0.05
_HEARTBEAT_FRAME = json.dumps({"op": OP_HEARTBEAT})
_FATAL_HINTS = {
    4001: "authentication failed: check KAKAO_BOT_TOKEN",
    4003: "invalid payload: client protocol bug, check gw.* logs",
    4004: "replaced by another connection with the same token: stop the duplicate process, then restart "
          "(GATEWAY_4004_RETRY=1 reconnects after a wait instead)",
}

T = TypeVar("T")
Mode = Literal["identify", "resume"]


class _WebSocket(Protocol):
    """The subset of ``websockets.asyncio.client.ClientConnection`` this client uses."""

    async def recv(self) -> str | bytes: ...

    async def send(self, message: str) -> None: ...

    async def close(self, code: int = 1000, reason: str = "") -> None: ...


@dataclass(slots=True)
class _Conn:
    """Bookkeeping for one WebSocket connection."""

    mode: Mode
    opened_at: float
    resume_sent_at: float | None = None
    frames: int = 0  # decodable frames received after IDENTIFY/RESUME was sent
    ready_at: float | None = None
    awaiting_ack: bool = False
    misses: int = 0
    local_close: str | None = None  # why WE closed it (heartbeat_ack_timeout, hello_timeout, ...)


@dataclass(slots=True)
class _Closed:
    """How a connection attempt ended."""

    code: int | None  # close code received from the server; None = no close frame / never opened
    reason: str
    conn: _Conn | None  # None when the socket never opened
    error: str | None = None


class _LocalClose(Exception):
    """Raised inside a session when the client decides to close the socket (timeouts)."""


class _StopRequested(Exception):
    """stop() was called while run() was waiting (connect or backoff)."""


def backoff_delay(failures: int, settings: GatewaySettings, rng: random.Random | None = None) -> float:
    """Seconds to wait before the next attempt after ``failures`` consecutive unsuccessful ones.

    0 -> reconnect now; n >= 1 -> min(backoff_max_s, backoff_initial_s * 2**(n-1)) * U(1-jitter, 1+jitter).
    The exponent is capped so days of failures can never overflow.
    """
    if failures <= 0:
        return 0.0
    base = min(settings.backoff_max_s, settings.backoff_initial_s * 2.0 ** min(failures - 1, 32))
    jitter = min(max(settings.backoff_jitter, 0.0), 1.0)
    return max(0.0, base * (rng or random).uniform(1.0 - jitter, 1.0 + jitter))


class GatewayClient:
    def __init__(
        self,
        settings: GatewaySettings,
        sink: EventSink,
        *,
        alert: AlertHook | None = None,
        clock: Clock = time.monotonic,
        connect: Callable[..., Any] | None = None,
    ) -> None:
        """``connect`` defaults to ``websockets.asyncio.client.connect``; tests may inject another
        factory with the same signature (url, max_size=..., open_timeout=...) returning an awaitable
        that yields an object with ``recv/send/close``."""
        self.settings = settings
        self.sink = sink
        self.alert = alert
        self.clock = clock
        self._connect = connect
        default_ms = settings.default_heartbeat_interval_ms
        self._default_interval_ms: float = default_ms if _positive(default_ms) else 41250
        self.status = GatewayStatus(heartbeat_interval_s=self._default_interval_ms / 1000.0)
        # Test seams (not constructor arguments): backoff sleep and jitter source.
        self._sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep
        self._rng = random.Random()
        self._stop_event = asyncio.Event()
        self._stopping = False
        self._running = False
        self._fatal: GatewayStopped | None = None
        self._ws: _WebSocket | None = None
        self._queue: asyncio.Queue[KakaoEvent] = asyncio.Queue()
        self._failures = 0
        self._disconnected_at: float | None = None
        self._submit_started_at: float | None = None
        # 4004 slow-reconnect state: when the last 4004 arrived, and whether waits are now the long ones
        self._superseded_at: float | None = None
        self._superseded_long = False

    # ------------------------------------------------------------------ public API

    async def run(self) -> None:
        """Connect/reconnect until ``stop()``, then return. Raises GatewayStopped on a fatal close
        code (after alerting); calling run() again after that raises the same error immediately."""
        if self._fatal is not None:
            raise self._fatal
        if self._stopping:
            return
        if self._running:
            raise RuntimeError("GatewayClient.run() is already running (one connection per bot token)")
        self._running = True
        self._queue = asyncio.Queue()
        pump = asyncio.create_task(self._pump(), name="kakao-gateway-pump")
        exit_reason = "error"
        try:
            await self._connect_loop()
            exit_reason = "stop()"
        except asyncio.CancelledError:
            exit_reason = "cancelled"
            raise
        finally:
            self._running = False
            await self._shutdown_pump(pump, drain=exit_reason != "cancelled")
            if self._fatal is None:
                self.status.state = GatewayState.STOPPED
                self.status.stop_reason = "stop()" if self._stopping else exit_reason

    async def stop(self) -> None:
        """Graceful shutdown: no more reconnects, close the socket with 1000; run() then returns."""
        if not self._stopping:
            self._stopping = True
            self._stop_event.set()
            _log("gw.stop", state=self.status.state.value)
        if self._fatal is None:
            self.status.state = GatewayState.STOPPED
            self.status.stop_reason = "stop()"
        ws = self._ws
        if ws is not None:
            await _close_quietly(ws, STOP_CLOSE_CODE, "client stop", timeout=STOP_CLOSE_TIMEOUT_S)

    def is_healthy(self, now: float) -> bool:
        """READY with a recent ACK (GatewayStatus.is_healthy) and the sink is not stuck."""
        started = self._submit_started_at
        if started is not None and now - started > SINK_STALL_S:
            return False
        return self.status.is_healthy(now)

    # ------------------------------------------------------------------ connection loop

    async def _connect_loop(self) -> None:
        first = True
        while not self._stopping:
            if not first:
                self.status.reconnects += 1
            first = False
            mode: Mode = "resume" if self._can_resume() else "identify"
            try:
                closed = await self._connect_once(mode)
            except _StopRequested:
                return
            if self._stopping:
                return
            if closed.code == GATEWAY_SUPERSEDED_CLOSE_CODE and self.settings.superseded_retry:
                delay = await self._superseded(closed)
            else:
                if closed.code in GATEWAY_FATAL_CLOSE_CODES and not _resume_rejected(closed):
                    await self._fatal_stop(closed.code, closed.reason)
                delay = self._after_close(closed)
            if delay <= 0:
                await asyncio.sleep(0)  # always yield between attempts
                continue
            try:
                await self._until_stop(self._sleep(delay))
            except _StopRequested:
                return

    def _can_resume(self) -> bool:
        st = self.status
        # like the official sample: resume whenever a session_id exists (seq 0 before the
        # first DISPATCH); a rejected RESUME (4009 / close before any frame) falls back to IDENTIFY.
        return bool(self.settings.resume_first_on_drop and st.session_id)

    async def _connect_once(self, mode: Mode) -> _Closed:
        st = self.status
        st.state = GatewayState.CONNECTING
        st.last_ack_at = None
        st.last_heartbeat_sent_at = None
        _log("gw.connect", url=self.settings.url, mode=mode, attempt=self._failures + 1, reconnects=st.reconnects)
        try:
            ws = await self._until_stop(self._open())
        except _StopRequested:
            raise
        except InvalidURI as exc:  # configuration error: retrying cannot fix it
            await self._fatal_stop(None, f"invalid gateway url: {exc}")
        except Exception as exc:  # OSError, handshake rejection, open timeout, DNS failure ...
            return _Closed(code=None, reason="connect_failed", conn=None, error=_err(exc))
        self._ws = ws
        conn = _Conn(mode=mode, opened_at=self.clock())
        try:
            if self._stopping:  # stop() raced with the opening handshake
                return _Closed(code=None, reason="stop", conn=conn)
            return await self._session(ws, conn)
        except Exception as exc:  # unexpected (bug or library error): never let it kill the loop
            _log("gw.client_error", "unexpected error in gateway session; reconnecting", level=logging.ERROR,
                 error=_err(exc), exc_info=True)
            return _Closed(code=None, reason="client_error", conn=conn, error=_err(exc))
        finally:
            self._ws = None
            await _close_quietly(ws, STOP_CLOSE_CODE if self._stopping else CLIENT_CLOSE_CODE, "client closing")
            if st.state is not GatewayState.STOPPED:
                st.state = GatewayState.DISCONNECTED
            st.connected_since = None

    def _open(self) -> Awaitable[Any]:
        factory = self._connect or ws_connect
        return factory(
            self.settings.url,
            max_size=self.settings.max_frame_bytes,
            open_timeout=self.settings.hello_timeout_s,
        )

    async def _session(self, ws: _WebSocket, conn: _Conn) -> _Closed:
        heartbeat: asyncio.Task[None] | None = None
        try:
            await self._await_hello(ws)
            if conn.mode == "resume":
                await self._send_resume(ws, conn)
                if not self.settings.resume_probe_heartbeat:
                    # official sample: heartbeat on the normal schedule; its ACK confirms an idle RESUME
                    heartbeat = asyncio.create_task(self._heartbeat(ws, conn), name="kakao-gateway-heartbeat")
                await self._await_resume_ack(ws, conn)
            else:
                await self._send_identify(ws)
                await self._await_ready(ws, conn)
            if heartbeat is None:
                heartbeat = asyncio.create_task(self._heartbeat(ws, conn), name="kakao-gateway-heartbeat")
            while True:
                self._on_frame(await ws.recv(), conn)
        except _LocalClose as exc:
            conn.local_close = str(exc)
            await _close_quietly(ws, CLIENT_CLOSE_CODE, conn.local_close)
            return _Closed(code=None, reason=conn.local_close, conn=conn)
        except ConnectionClosed as exc:
            rcvd = exc.rcvd
            return _Closed(code=rcvd.code if rcvd else None, reason=rcvd.reason if rcvd else "", conn=conn)
        finally:
            if heartbeat is not None:
                heartbeat.cancel()
                await asyncio.wait({heartbeat})

    async def _await_hello(self, ws: _WebSocket) -> None:
        hello: JSON | None = None
        try:
            async with asyncio.timeout(self.settings.hello_timeout_s):
                while hello is None:
                    frame = _decode(await ws.recv())
                    if frame is not None and frame.get("op") == OP_HELLO:
                        hello = frame
                    else:
                        _log("gw.unexpected_frame", level=logging.WARNING, stage="hello",
                             op=frame.get("op") if frame else None)
        except TimeoutError:
            raise _LocalClose("hello_timeout") from None
        d = hello.get("d") if isinstance(hello.get("d"), dict) else {}
        interval_ms = d.get("heartbeat_interval")
        if not _positive(interval_ms):
            interval_ms = self._default_interval_ms
        self.status.heartbeat_interval_s = float(interval_ms) / 1000.0
        _log("gw.hello", heartbeat_interval_ms=interval_ms)

    async def _send_identify(self, ws: _WebSocket) -> None:
        self.status.state = GatewayState.IDENTIFYING
        await ws.send(json.dumps({"op": OP_IDENTIFY, "d": {"token": self.settings.token}}))
        _log("gw.identify")

    async def _send_resume(self, ws: _WebSocket, conn: _Conn) -> None:
        st = self.status
        st.state = GatewayState.RESUMING
        d = {"token": self.settings.token, "session_id": st.session_id, "seq": st.last_seq or 0}
        frame = {"op": OP_RESUME, "d": d}
        await ws.send(json.dumps(frame))
        conn.resume_sent_at = self.clock()
        _log("gw.resume", phase="sent", session=_short(st.session_id), seq=st.last_seq or 0,
             probe=self.settings.resume_probe_heartbeat)
        if self.settings.resume_probe_heartbeat:
            # Optional probe (not in the gateway docs): a valid resumed session answers this HEARTBEAT within
            # one RTT, so _await_resume_ack can tell "accepted but idle" from "silently ignored" fast.
            conn.awaiting_ack = True
            st.last_heartbeat_sent_at = self.clock()
            await ws.send(_HEARTBEAT_FRAME)

    def _resume_confirm_timeout(self) -> float:
        """Probe: ready_timeout_s. No probe: the first regular HEARTBEAT goes out after one heartbeat
        period, so an idle (nothing to replay) but accepted RESUME is confirmed by its ACK in time."""
        if self.settings.resume_probe_heartbeat:
            return self.settings.ready_timeout_s
        return self._heartbeat_period() + self.settings.ready_timeout_s

    async def _await_resume_ack(self, ws: _WebSocket, conn: _Conn) -> None:
        """Bounded RESUME confirmation: the first frame (replayed DISPATCH, HEARTBEAT_ACK or READY)
        must arrive within _resume_confirm_timeout(), else the socket is closed and the next attempt
        IDENTIFYs."""
        try:
            async with asyncio.timeout(self._resume_confirm_timeout()):
                while conn.frames == 0:
                    self._on_frame(await ws.recv(), conn)
        except TimeoutError:
            raise _LocalClose("resume_timeout") from None

    async def _await_ready(self, ws: _WebSocket, conn: _Conn) -> None:
        try:
            async with asyncio.timeout(self.settings.ready_timeout_s):
                while conn.ready_at is None:
                    self._on_frame(await ws.recv(), conn)
        except TimeoutError:
            raise _LocalClose("ready_timeout") from None

    # ------------------------------------------------------------------ frames

    def _on_frame(self, raw: str | bytes, conn: _Conn) -> None:
        now = self.clock()
        frame = _decode(raw)
        if frame is None:
            _log("gw.bad_frame", level=logging.WARNING, size=len(raw))
            return
        conn.frames += 1
        op = frame.get("op")
        if op == OP_READY:
            self._on_ready(frame, conn, now)
            return
        if self.status.state is GatewayState.RESUMING:
            self._mark_ready(conn, now, resumed=True)  # any frame after RESUME means it was accepted
        if op == OP_HEARTBEAT_ACK:
            self.status.last_ack_at = now
            conn.awaiting_ack = False
            conn.misses = 0
        elif op == OP_DISPATCH:
            self._on_dispatch(frame, now)
        else:
            _log("gw.unexpected_frame", level=logging.DEBUG, stage="session", op=op)

    def _on_ready(self, frame: JSON, conn: _Conn, now: float) -> None:
        st = self.status
        d = frame.get("d") if isinstance(frame.get("d"), dict) else {}
        session_id = str(d["session_id"]) if d.get("session_id") not in (None, "") else None
        bot = d.get("bot")
        bot_id = bot.get("id") if isinstance(bot, dict) else None
        same_session = session_id is not None and session_id == st.session_id
        resumed = conn.mode == "resume" and same_session
        if not same_session or (conn.mode == "identify" and conn.ready_at is None):
            st.last_seq = None  # fresh session: s restarts at 1
        st.session_id = session_id
        if bot_id is not None:
            st.bot_id = str(bot_id)
        self._mark_ready(conn, now, resumed=resumed)

    def _mark_ready(self, conn: _Conn, now: float, *, resumed: bool) -> None:
        if conn.ready_at is not None or self._stopping:
            return
        st = self.status
        conn.ready_at = now
        st.state = GatewayState.READY
        st.connected_since = now
        downtime = None if self._disconnected_at is None else round(now - self._disconnected_at, 1)
        self._disconnected_at = None
        if resumed:
            st.resumes += 1
            long_gap = downtime is not None and downtime > LONG_DOWNTIME_S
            _log("gw.resume", "resumed; events beyond the server's 100-event buffer may be lost" if long_gap else "resumed",
                 level=logging.WARNING if long_gap else logging.INFO, phase="ok", session=_short(st.session_id),
                 seq=st.last_seq, downtime_s=downtime)
        else:
            _log("gw.ready", session=_short(st.session_id), bot_id=st.bot_id, downtime_s=downtime)

    def _on_dispatch(self, frame: JSON, now: float) -> None:
        seq = frame.get("s")
        if isinstance(seq, int) and not isinstance(seq, bool):
            self.status.last_seq = seq
        self.status.last_dispatch_at = now
        try:
            event = parse_dispatch(frame, source="gateway", received_at=now)
        except Exception as exc:
            _log("gw.dispatch_error", level=logging.WARNING, stage="parse", t=str(frame.get("t"))[:40], seq=seq,
                 error=_err(exc))
            return
        if is_userless_message(event):
            _log("gw.dispatch_drop", "MESSAGE_CREATE without botUserKey dropped", level=logging.WARNING,
                 reason="no_user", seq=seq, message_id=event.message_id)
            return
        self._queue.put_nowait(event)

    # ------------------------------------------------------------------ heartbeat & sink pump

    def _heartbeat_period(self) -> float:
        ratio = self.settings.heartbeat_ratio
        if not 0.0 < ratio <= 1.0:
            ratio = 0.9
        return max(MIN_HEARTBEAT_PERIOD_S, self.status.heartbeat_interval_s * ratio)

    async def _heartbeat(self, ws: _WebSocket, conn: _Conn) -> None:
        period = self._heartbeat_period()
        limit = max(1, self.settings.missed_acks_to_reconnect)
        try:
            while True:
                await asyncio.sleep(period)
                if conn.awaiting_ack:
                    conn.misses += 1
                    _log("gw.heartbeat_miss", level=logging.WARNING, misses=conn.misses, limit=limit)
                    if conn.misses >= limit:
                        conn.local_close = "heartbeat_ack_timeout"
                        await ws.close(CLIENT_CLOSE_CODE, "heartbeat ack timeout")
                        return
                conn.awaiting_ack = True
                self.status.last_heartbeat_sent_at = self.clock()
                await ws.send(_HEARTBEAT_FRAME)
        except ConnectionClosed:
            return
        except Exception as exc:  # never die silently: close so the main loop reconnects
            _log("gw.heartbeat_error", level=logging.ERROR, error=_err(exc))
            conn.local_close = "heartbeat_error"
            await _close_quietly(ws, CLIENT_CLOSE_CODE, "heartbeat error")

    async def _pump(self) -> None:
        """Hand parsed events to the sink in arrival order, off the read loop."""
        queue = self._queue
        while True:
            event = await queue.get()
            self._submit_started_at = self.clock()
            try:
                await self.sink.submit(event)
            except Exception as exc:
                _log("gw.dispatch_error", level=logging.ERROR, stage="submit", t=event.type, seq=event.seq,
                     message_id=event.message_id, error=_err(exc))
            finally:
                self._submit_started_at = None
                queue.task_done()

    async def _shutdown_pump(self, pump: asyncio.Task[None], *, drain: bool) -> None:
        if drain and not pump.done():
            try:
                await asyncio.wait_for(self._queue.join(), DRAIN_TIMEOUT_S)
            except TimeoutError:
                _log("gw.drain_timeout", level=logging.WARNING, pending=self._queue.qsize())
        pump.cancel()
        await asyncio.wait({pump})

    # ------------------------------------------------------------------ close policy

    def _after_close(self, closed: _Closed) -> float:
        """Apply the close-code policy; return the delay before the next attempt."""
        st = self.status
        now = self.clock()
        conn = closed.conn
        self._superseded_stable_check(conn, now)
        stable = conn is not None and conn.ready_at is not None and now - conn.ready_at >= self._heartbeat_period()
        self._failures = 0 if stable else self._failures + 1
        if self._disconnected_at is None:
            self._disconnected_at = now
        st.last_close_code = closed.code
        reset: str | None = None
        if closed.code == GATEWAY_SESSION_EXPIRED_CLOSE_CODE:
            reset = "session_expired"
        elif _resume_rejected(closed):
            # 4003 before the RESUME was confirmed: the server refused our RESUME (stale session / seq).
            # Not fatal: IDENTIFY once with a fresh session; a 4003 on that IDENTIFY stops the bot.
            reset = "resume_rejected"
            _log("gw.resume", "RESUME rejected with 4003; re-identifying with a new session",
                 level=logging.ERROR, phase="rejected", code=closed.code, reason=closed.reason[:120],
                 session=_short(st.session_id), seq=st.last_seq)
        elif conn is not None and conn.mode == "resume" and conn.frames == 0 and conn.resume_sent_at is not None:
            # RESUME produced no frame at all (server closed or stayed silent until resume_timeout):
            # treat it as rejected and IDENTIFY next (gateway docs: "RESUME 먼저 시도, 실패 시 새 IDENTIFY").
            reset = "resume_failed"
        if reset is not None:
            st.session_id = None
            st.last_seq = None
        delay = backoff_delay(self._failures, self.settings, self._rng)
        _log("gw.close", level=logging.WARNING, code=closed.code, reason=closed.reason[:120],
             local=conn.local_close if conn else None, error=closed.error, phase=_phase(conn),
             session_reset=reset, next="resume" if self._can_resume() else "identify",
             delay_s=round(delay, 2), failures=self._failures)
        return delay

    def _superseded_stable_check(self, conn: _Conn | None, now: float) -> None:
        """A session READY for superseded_stable_s ends the 4004 escalation (waits back to 120 s)."""
        if self._superseded_at is None or conn is None or conn.ready_at is None:
            return
        if now - conn.ready_at < self.settings.superseded_stable_s:
            return
        _log("gw.superseded_reset", "stable session after 4004; next 4004 wait is the short one",
             ready_s=round(now - conn.ready_at, 1), was_long=self._superseded_long)
        self._superseded_at = None
        self._superseded_long = False

    async def _superseded(self, closed: _Closed) -> float:
        """4004 with superseded_retry on: drop the session (the next attempt IDENTIFYs), alert, and return
        the wait - superseded_retry_s, or superseded_retry_long_s once a 4004 repeated within
        superseded_repeat_window_s (sticky until a session stays READY for superseded_stable_s)."""
        st = self.status
        s = self.settings
        now = self.clock()
        conn = closed.conn
        self._superseded_stable_check(conn, now)
        repeat = self._superseded_at is not None and now - self._superseded_at < s.superseded_repeat_window_s
        if repeat:
            self._superseded_long = True
        self._superseded_at = now
        delay = max(0.0, float(s.superseded_retry_long_s if self._superseded_long else s.superseded_retry_s))
        self._failures = 0  # the wait replaces the backoff; a failed reconnect after it backs off from 1 s
        if self._disconnected_at is None:
            self._disconnected_at = now
        st.superseded += 1
        st.last_close_code = closed.code
        st.session_id = None  # never RESUME a session another connection took over
        st.last_seq = None
        details: JSON = {"code": closed.code, "reason": closed.reason[:200], "delay_s": delay,
                         "count": st.superseded, "repeat": repeat, "long": self._superseded_long}
        _log("gw.superseded_retry", "replaced by another connection with the same token (4004); "
             "re-identifying after a wait", level=logging.ERROR, phase=_phase(conn),
             hint="stop the duplicate process (one connection per bot token)", **details)
        await self._alert("gateway_superseded", details)
        return delay

    async def _fatal_stop(self, code: int | None, reason: str) -> NoReturn:
        st = self.status
        st.state = GatewayState.STOPPED
        st.stop_reason = f"close_{code}" if code is not None else "fatal"
        st.last_close_code = code
        hint = _FATAL_HINTS.get(code or 0, "fatal gateway error")
        _log("gw.fatal", "fatal gateway close; not reconnecting", level=logging.CRITICAL, code=code,
             reason=reason[:200], hint=hint)
        stopped = GatewayStopped(code, reason)
        self._fatal = stopped
        await self._alert("gateway_fatal", {"code": code, "reason": reason, "hint": hint})
        raise stopped

    async def _alert(self, kind: str, details: JSON) -> None:
        if self.alert is None:
            return
        try:
            await asyncio.wait_for(self.alert(kind, details), ALERT_TIMEOUT_S)
        except Exception as exc:  # an alert failure must not change the outcome
            _log("gw.alert_error", level=logging.ERROR, kind=kind, error=_err(exc))

    async def _until_stop(self, aw: Awaitable[T]) -> T:
        """Await ``aw`` unless stop() is requested first; then cancel it and raise _StopRequested."""
        task = asyncio.ensure_future(aw)
        waiter = asyncio.ensure_future(self._stop_event.wait())
        try:
            await asyncio.wait({task, waiter}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            waiter.cancel()
            if not task.done():
                task.cancel()
                await asyncio.wait({task})
        if task.cancelled():
            raise _StopRequested
        return task.result()


# ---------------------------------------------------------------------- helpers


def _log(event: str, msg: str = "", *, level: int = logging.INFO, **fields: Any) -> None:
    """``log_event`` wrapper: logging must never take the gateway down."""
    try:
        log_event(log, event, msg, level=level, **fields)
    except Exception:
        log.log(level, "%s %s %s", event, msg, fields)


def _decode(raw: Any) -> JSON | None:
    """JSON object or None. ``json`` keeps int64 ids exact (never float)."""
    try:
        frame = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return frame if isinstance(frame, dict) else None


def _positive(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def _short(session_id: str | None) -> str | None:
    return None if not session_id else session_id[:8] + ("..." if len(session_id) > 8 else "")


def _err(exc: BaseException) -> str:
    text = str(exc)
    return f"{type(exc).__name__}: {text[:160]}" if text else type(exc).__name__


def _resume_rejected(closed: _Closed) -> bool:
    """4003 received on a RESUME connection before any frame confirmed the RESUME."""
    conn = closed.conn
    return (
        closed.code == RESUME_REJECT_CLOSE_CODE
        and conn is not None
        and conn.mode == "resume"
        and conn.resume_sent_at is not None
        and conn.ready_at is None
    )


def _phase(conn: _Conn | None) -> str:
    if conn is None:
        return "connect"
    if conn.ready_at is not None:
        return "ready"
    if conn.resume_sent_at is not None:
        return "resuming"
    return "handshake"


async def _close_quietly(ws: _WebSocket, code: int, reason: str, *, timeout: float | None = None) -> None:
    """Close (idempotent in websockets); errors are irrelevant once we are closing. With ``timeout``,
    a peer that never answers the closing handshake gets its transport aborted instead."""
    with contextlib.suppress(Exception):
        if timeout is None:
            await ws.close(code, reason)
            return
        try:
            await asyncio.wait_for(ws.close(code, reason), timeout)
        except TimeoutError:
            transport = getattr(ws, "transport", None)
            if transport is not None:
                transport.abort()
