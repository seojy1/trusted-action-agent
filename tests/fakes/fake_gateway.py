"""Local fake of wss://gateway.example.com/gateway for tests.

Behaviour (follows the Kakao bot gateway protocol):
- On connect: send HELLO {"op":10,"d":{"heartbeat_interval": heartbeat_interval_ms}}.
- IDENTIFY with the right token -> READY {"op":3,"d":{"session_id": "sess_<n>","bot":{"id":"bot_test"}}};
  wrong token -> close 4001. A second live connection for the same token -> the OLD one is closed 4004.
- RESUME {token, session_id, seq}: if session known and not ``reject_resume`` -> replay buffered
  DISPATCH frames with s > seq (no READY is sent); else -> close ``resume_reject_code`` (4009).
- HEARTBEAT -> HEARTBEAT_ACK unless ``ack_heartbeats`` is False. If no heartbeat for
  ``heartbeat_timeout_ms`` -> close 4009. Invalid JSON / unknown op from the client -> close 4003.
- dispatch(t, d) -> assigns s (per session, from 1), buffers the last 100, sends to the live connection
  (or only buffers while no connection is live, or when ``send_live`` is False - "events during an
  outage" that a RESUME must replay).
- close_current(code, reason) closes the live connection with that code (e.g. 1001).
- Records every client frame in ``received`` and counters identifies/resumes/heartbeats; also
  ``connections`` (accepted sockets), ``client_close_codes`` (closes the CLIENT initiated) and
  ``replayed`` (frames re-sent on RESUME).
Extra knobs for timeout tests: ``send_hello`` / ``send_ready`` (False = never send), ``hello_d``
(override HELLO ``d``, e.g. {} to exercise the client's default interval).
Binds 127.0.0.1 only; never touches the network.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Coroutine

from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.exceptions import ConnectionClosed
from websockets.protocol import State

from trusted_action_agent.interfaces import (
    JSON,
    OP_DISPATCH,
    OP_HEARTBEAT,
    OP_HEARTBEAT_ACK,
    OP_HELLO,
    OP_IDENTIFY,
    OP_READY,
    OP_RESUME,
)

__all__ = ["FakeGatewayServer", "make_message", "wait_until"]

EVENT_BUFFER = 100  # the real gateway keeps the last 100 events per connection
BOT_ID = "bot_test"


@dataclass(slots=True)
class _Session:
    id: str
    seq: int = 0
    buffer: deque[JSON] = field(default_factory=lambda: deque(maxlen=EVENT_BUFFER))


@dataclass(slots=True)
class _Conn:
    ws: ServerConnection
    last_beat: float
    session: _Session | None = None


class FakeGatewayServer:
    def __init__(
        self,
        *,
        token: str = "test-token",
        heartbeat_interval_ms: int = 1000,
        heartbeat_timeout_ms: int = 5000,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self.token = token
        self.heartbeat_interval_ms = heartbeat_interval_ms
        self.heartbeat_timeout_ms = heartbeat_timeout_ms
        self.host = host
        self.port = port
        self.url: str = ""
        self.received: list[JSON] = []
        self.identifies = 0
        self.resumes: list[JSON] = []
        self.heartbeats = 0
        self.ack_heartbeats = True
        self.reject_resume = False
        # extra knobs / observations
        self.resume_reject_code = 4009
        self.send_live = True
        self.send_hello = True
        self.send_ready = True
        self.hello_d: JSON | None = None
        self.connections = 0
        self.client_close_codes: list[int | None] = []
        self.replayed = 0
        self._sessions: dict[str, _Session] = {}
        self._last_session: _Session | None = None
        self._live: _Conn | None = None
        self._server: Server | None = None
        self._tasks: set[asyncio.Task[Any]] = set()

    # ------------------------------------------------------------------ lifecycle

    async def start(self) -> None:
        self._server = await serve(self._handle, self.host, self.port, ping_interval=None)
        self.port = int(self._server.sockets[0].getsockname()[1])
        self.url = f"ws://{self.host}:{self.port}"

    async def stop(self) -> None:
        """Stop listening and close live connections with 1001 (server going away)."""
        server, self._server = self._server, None
        if server is not None:
            server.close()
            await server.wait_closed()
        self._live = None
        for task in list(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.wait(self._tasks)

    async def __aenter__(self) -> FakeGatewayServer:
        await self.start()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.stop()

    # ------------------------------------------------------------------ test controls

    @property
    def live(self) -> bool:
        return self._live is not None

    @property
    def session_id(self) -> str | None:
        live = self._live
        return live.session.id if live is not None and live.session is not None else None

    async def dispatch(self, t: str, d: JSON) -> int:
        """Send DISPATCH ``t``/``d`` to the live connection (buffered for RESUME). Returns its ``s``."""
        live = self._live
        session = live.session if live is not None and live.session is not None else self._last_session
        if session is None:
            raise RuntimeError("no gateway session yet: wait until the client has IDENTIFYed")
        session.seq += 1
        frame = {"op": OP_DISPATCH, "s": session.seq, "t": t, "d": d}
        session.buffer.append(frame)
        if self.send_live and live is not None and live.session is session:
            with contextlib.suppress(ConnectionClosed):
                await live.ws.send(json.dumps(frame))
        return session.seq

    async def close_current(self, code: int, reason: str = "") -> None:
        live, self._live = self._live, None
        if live is None:
            raise RuntimeError("no live gateway connection")
        await live.ws.close(code, reason)

    async def send_raw(self, text: str) -> None:
        """Send an arbitrary text frame to the live connection (malformed-frame tests)."""
        live = self._live
        if live is None:
            raise RuntimeError("no live gateway connection")
        await live.ws.send(text)

    # ------------------------------------------------------------------ protocol

    async def _handle(self, ws: ServerConnection) -> None:
        self.connections += 1
        conn = _Conn(ws=ws, last_beat=_now())
        watchdog = asyncio.create_task(self._watchdog(conn))
        try:
            if self.send_hello:
                d = self.hello_d if self.hello_d is not None else {"heartbeat_interval": self.heartbeat_interval_ms}
                await ws.send(json.dumps({"op": OP_HELLO, "d": d}))
            async for raw in ws:
                await self._on_client_frame(conn, raw)
        except ConnectionClosed:
            pass
        finally:
            watchdog.cancel()
            await asyncio.wait({watchdog})
            if self._live is conn:
                self._live = None
            self._record_client_close(ws)

    async def _on_client_frame(self, conn: _Conn, raw: str | bytes) -> None:
        try:
            frame = json.loads(raw)
        except ValueError:
            frame = None
        if not isinstance(frame, dict):
            await conn.ws.close(4003, "invalid payload")
            return
        self.received.append(frame)
        op = frame.get("op")
        d = frame.get("d") if isinstance(frame.get("d"), dict) else {}
        if op == OP_HEARTBEAT:
            self.heartbeats += 1
            conn.last_beat = _now()
            if self.ack_heartbeats:
                await conn.ws.send(json.dumps({"op": OP_HEARTBEAT_ACK}))
        elif op == OP_IDENTIFY:
            await self._identify(conn, d)
        elif op == OP_RESUME:
            await self._resume(conn, d)
        else:
            await conn.ws.close(4003, f"unknown op {op!r}")

    async def _identify(self, conn: _Conn, d: JSON) -> None:
        self.identifies += 1
        if d.get("token") != self.token:
            await conn.ws.close(4001, "authentication failed")
            return
        session = _Session(id=f"sess_{len(self._sessions) + 1}")
        self._sessions[session.id] = session
        self._take_over(conn, session)
        if self.send_ready:
            await conn.ws.send(json.dumps({"op": OP_READY, "d": {"session_id": session.id, "bot": {"id": BOT_ID}}}))

    async def _resume(self, conn: _Conn, d: JSON) -> None:
        self.resumes.append(dict(d))
        if d.get("token") != self.token:
            await conn.ws.close(4001, "authentication failed")
            return
        session = self._sessions.get(str(d.get("session_id")))
        if self.reject_resume or session is None:
            await conn.ws.close(self.resume_reject_code, "session expired")
            return
        self._take_over(conn, session)
        seq = d.get("seq")
        after = seq if isinstance(seq, int) and not isinstance(seq, bool) else 0
        for frame in list(session.buffer):
            if frame["s"] > after:
                await conn.ws.send(json.dumps(frame))
                self.replayed += 1

    def _take_over(self, conn: _Conn, session: _Session) -> None:
        """Make ``conn`` the live connection; an older OPEN connection is replaced with 4004."""
        old = self._live
        if old is not None and old is not conn and old.ws.state is State.OPEN:
            self._spawn(old.ws.close(4004, "replaced by another connection"))
        conn.session = session
        conn.last_beat = _now()
        self._live = conn
        self._last_session = session

    async def _watchdog(self, conn: _Conn) -> None:
        timeout = self.heartbeat_timeout_ms / 1000.0
        while True:
            remaining = conn.last_beat + timeout - _now()
            if remaining <= 0:
                await conn.ws.close(4009, "heartbeat timeout")
                return
            await asyncio.sleep(remaining)

    def _record_client_close(self, ws: ServerConnection) -> None:
        proto = ws.protocol
        rcvd, sent = proto.close_rcvd, proto.close_sent
        if rcvd is not None and (sent is None or proto.close_rcvd_then_sent):
            self.client_close_codes.append(rcvd.code)
        elif rcvd is None and sent is None:
            self.client_close_codes.append(None)  # connection dropped without a close frame

    def _spawn(self, coro: Coroutine[Any, Any, Any]) -> None:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)


def _now() -> float:
    return asyncio.get_running_loop().time()


def make_message(
    msg_id: int,
    content: str = "안녕하세요",
    *,
    user_key: str = "buk_" + "b" * 60,
    group_key: str = "bgk_" + "a" * 60,
    callback_token: str | None = None,
    timestamp: str = "2030-06-01T01:20:22.512392989Z",
) -> JSON:
    """A real-shaped MESSAGE_CREATE ``d`` payload (int64 ``id`` kept as int)."""
    return {
        "id": msg_id,
        "content": content,
        "timestamp": timestamp,
        "isChannelChatroom": True,
        "botGroupKey": group_key,
        "botUserKey": user_key,
        "callbackToken": callback_token if callback_token is not None else f"cb-{msg_id}",
    }


async def wait_until(predicate: Callable[[], bool], timeout: float = 5.0, interval: float = 0.01) -> None:
    """Poll ``predicate`` until it is true; TimeoutError after ``timeout`` seconds."""
    deadline = _now() + timeout
    while not predicate():
        if _now() >= deadline:
            raise TimeoutError(f"condition not met within {timeout}s")
        await asyncio.sleep(interval)
