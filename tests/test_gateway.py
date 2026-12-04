"""GatewayClient against the local FakeGatewayServer (protocol, close-code policy, backoff, health).

``parse_dispatch`` (kakao.events) and ``log_event`` (logging_setup) belong to other modules, so an autouse
fixture patches small local fakes into the gateway module; the ``integration`` tests use the real ones.
Everything binds 127.0.0.1 only.
"""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import logging
import random
import time
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Callable

import pytest
from websockets.exceptions import ConnectionClosedError
from websockets.frames import Close

from trusted_action_agent.interfaces import JSON, EventParseError, GatewaySettings, GatewayState, GatewayStopped, KakaoEvent
from trusted_action_agent.kakao import gateway as gw
from trusted_action_agent.kakao.gateway import GatewayClient, backoff_delay
from tests.fakes.fake_gateway import FakeGatewayServer, make_message, wait_until

BIG_ID = 891234567890123456  # > 2**53: a float would corrupt it
TOKEN = "test-token"
INTERVAL_MS = 300
INTERVAL_S = INTERVAL_MS / 1000

LogRecord = tuple[str, int, dict[str, Any]]


# ---------------------------------------------------------------------------- fakes & helpers

_EVENT_TYPES = {"MESSAGE_CREATE", "ENTRANCE", "CHAT_JOIN", "LEAVE", "AD_REWARD"}


def fake_parse(frame: JSON, *, source: Any, received_at: float | None = None) -> KakaoEvent:
    """Minimal stand-in for kakao.events.parse_dispatch."""
    t, d = frame.get("t"), frame.get("d")
    if t not in _EVENT_TYPES or not isinstance(d, dict):
        raise EventParseError(f"unusable frame t={t!r}")
    return KakaoEvent(
        type=t, event_key=f"id:{d.get('id')}", bot_group_key=d.get("botGroupKey", ""),
        bot_user_key=d.get("botUserKey"), callback_token=d.get("callbackToken"), content=d.get("content", ""),
        message_id=d.get("id"), is_channel_chatroom=bool(d.get("isChannelChatroom")),
        timestamp=datetime.now(timezone.utc), raw_timestamp=d.get("timestamp"), seq=frame.get("s"), params={},
        received_at=time.monotonic() if received_at is None else received_at, source=source,
    )


class RecordingSink:
    """EventSink that records events; optionally slow, optionally failing for some ``seq`` values."""

    def __init__(self, *, delay: float = 0.0, fail_seqs: frozenset[int] = frozenset()) -> None:
        self.events: list[KakaoEvent] = []
        self.delay = delay
        self.fail_seqs = fail_seqs

    async def submit(self, event: KakaoEvent) -> bool:
        if self.delay:
            await asyncio.sleep(self.delay)
        if event.seq in self.fail_seqs:
            raise RuntimeError("sink exploded")
        self.events.append(event)
        return True


@pytest.fixture(autouse=True)
def gw_logs(monkeypatch: pytest.MonkeyPatch) -> list[LogRecord]:
    records: list[LogRecord] = []

    def record(logger: logging.Logger, event: str, msg: str = "", *, level: int = logging.INFO, **fields: Any) -> None:
        records.append((event, level, {"msg": msg, **fields}))

    monkeypatch.setattr(gw, "log_event", record)
    monkeypatch.setattr(gw, "parse_dispatch", fake_parse)
    return records


@pytest.fixture
async def fake() -> AsyncIterator[FakeGatewayServer]:
    server = FakeGatewayServer(token=TOKEN, heartbeat_interval_ms=INTERVAL_MS)
    await server.start()
    try:
        yield server
    finally:
        await server.stop()


def settings_for(url: str, **overrides: Any) -> GatewaySettings:
    values: dict[str, Any] = {
        "url": url, "token": TOKEN, "hello_timeout_s": 2.0, "ready_timeout_s": 2.0,
        "backoff_initial_s": 0.05, "backoff_max_s": 0.2,
    }
    values.update(overrides)
    return GatewaySettings(**values)


@contextlib.asynccontextmanager
async def running(client: GatewayClient) -> AsyncIterator[asyncio.Task[None]]:
    task = asyncio.create_task(client.run())
    try:
        yield task
    finally:
        await client.stop()
        with contextlib.suppress(GatewayStopped):
            await asyncio.wait_for(task, 5)


def ready(client: GatewayClient) -> Callable[[], bool]:
    return lambda: client.status.state is GatewayState.READY


def logged(records: list[LogRecord], event: str) -> list[dict[str, Any]]:
    return [fields for name, _level, fields in records if name == event]


def refusing_connect(attempts: list[tuple[str, dict[str, Any]]]) -> Callable[..., Any]:
    """connect factory that fails immediately (no 2 s Windows SYN retries)."""

    def factory(url: str, **kwargs: Any) -> Any:
        attempts.append((url, kwargs))

        async def refuse() -> Any:
            raise ConnectionRefusedError("connection refused")

        return refuse()

    return factory


# ---------------------------------------------------------------------------- handshake & heartbeat


async def test_handshake_identify_then_ready(fake: FakeGatewayServer, gw_logs: list[LogRecord]) -> None:
    client = GatewayClient(settings_for(fake.url), RecordingSink())
    async with running(client):
        await wait_until(ready(client))
        st = client.status
        assert st.session_id == "sess_1" and st.bot_id == "bot_test" and st.last_seq is None
        assert st.heartbeat_interval_s == pytest.approx(INTERVAL_S)
        assert st.connected_since is not None
        assert client.is_healthy(time.monotonic())
        assert fake.received[0] == {"op": 2, "d": {"token": TOKEN}}
        assert fake.identifies == 1 and fake.resumes == []
    assert client.status.state is GatewayState.STOPPED and client.status.stop_reason == "stop()"
    await wait_until(lambda: fake.client_close_codes == [1000])  # stop() closes with 1000
    names = [name for name, _, _ in gw_logs]
    assert {"gw.connect", "gw.hello", "gw.identify", "gw.ready", "gw.stop"} <= set(names)
    assert TOKEN not in repr(gw_logs)  # the bot token never reaches the logs


async def test_heartbeats_are_sent_and_acked(fake: FakeGatewayServer) -> None:
    client = GatewayClient(settings_for(fake.url), RecordingSink())
    async with running(client):
        await wait_until(lambda: fake.heartbeats >= 2 and client.status.last_ack_at is not None, timeout=3)
        assert client.status.last_heartbeat_sent_at is not None
        assert [f for f in fake.received if f.get("op") == 1][0] == {"op": 1}
        assert fake.connections == 1 and client.is_healthy(time.monotonic())


async def test_missing_ack_closes_with_4000_and_resumes(fake: FakeGatewayServer, gw_logs: list[LogRecord]) -> None:
    client = GatewayClient(settings_for(fake.url), RecordingSink())
    async with running(client):
        await wait_until(ready(client))
        await fake.dispatch("MESSAGE_CREATE", make_message(BIG_ID))
        await wait_until(lambda: client.status.last_seq == 1)
        fake.ack_heartbeats = False
        t0 = time.monotonic()
        await wait_until(lambda: 4000 in fake.client_close_codes, timeout=3)
        closed_after = time.monotonic() - t0
        await wait_until(lambda: len(fake.resumes) >= 1, timeout=3)
        assert closed_after <= 2 * INTERVAL_S + 0.3
        assert fake.resumes[0] == {"token": TOKEN, "session_id": "sess_1", "seq": 1}
        assert fake.connections >= 2
    assert logged(gw_logs, "gw.heartbeat_miss")
    first_close = logged(gw_logs, "gw.close")[0]
    assert first_close["local"] == "heartbeat_ack_timeout" and first_close["next"] == "resume"


async def test_is_healthy_false_after_two_intervals_without_ack(fake: FakeGatewayServer) -> None:
    fake.ack_heartbeats = False
    client = GatewayClient(settings_for(fake.url, missed_acks_to_reconnect=1000), RecordingSink())
    async with running(client):
        await wait_until(ready(client))
        st = client.status
        assert st.connected_since is not None and client.is_healthy(time.monotonic())
        window = 2 * st.heartbeat_interval_s
        assert client.is_healthy(st.connected_since + window - 0.01)
        assert not client.is_healthy(st.connected_since + window + 0.01)
        await asyncio.sleep(window + 0.15)
        assert st.state is GatewayState.READY and st.last_ack_at is None and fake.heartbeats >= 2
        assert not client.is_healthy(time.monotonic())
        assert fake.connections == 1  # watchdog limit not reached: no reconnect


async def test_hello_without_interval_uses_default(fake: FakeGatewayServer) -> None:
    fake.hello_d = {}
    client = GatewayClient(settings_for(fake.url), RecordingSink())
    async with running(client):
        await wait_until(ready(client))
        assert client.status.heartbeat_interval_s == pytest.approx(41.25)


async def test_hello_and_ready_timeouts_close_and_retry(fake: FakeGatewayServer, gw_logs: list[LogRecord]) -> None:
    fake.send_hello = False
    client = GatewayClient(settings_for(fake.url, hello_timeout_s=0.2), RecordingSink())
    async with running(client):
        await wait_until(lambda: fake.connections >= 2, timeout=3)
        assert fake.identifies == 0 and 4000 in fake.client_close_codes
    fake.send_hello, fake.send_ready = True, False
    client = GatewayClient(settings_for(fake.url, ready_timeout_s=0.2), RecordingSink())
    async with running(client):
        await wait_until(lambda: fake.identifies >= 2, timeout=3)
        assert client.status.state is not GatewayState.READY
    reasons = {fields["reason"] for fields in logged(gw_logs, "gw.close")}
    assert {"hello_timeout", "ready_timeout"} <= reasons


# ---------------------------------------------------------------------------- dispatch


async def test_dispatch_reaches_sink_in_order_with_exact_ids(fake: FakeGatewayServer) -> None:
    sink = RecordingSink()
    client = GatewayClient(settings_for(fake.url), sink)
    ids = [BIG_ID, BIG_ID + 1, BIG_ID + 2]
    async with running(client):
        await wait_until(ready(client))
        for n, msg_id in enumerate(ids):
            assert await fake.dispatch("MESSAGE_CREATE", make_message(msg_id, f"메시지 {n}")) == n + 1
        await wait_until(lambda: len(sink.events) == 3)
        assert [e.seq for e in sink.events] == [1, 2, 3]
        assert [e.message_id for e in sink.events] == ids  # exact int64, no float round-trip
        assert all(type(e.message_id) is int and e.source == "gateway" for e in sink.events)
        assert [e.content for e in sink.events] == ["메시지 0", "메시지 1", "메시지 2"]
        assert client.status.last_seq == 3 and client.status.last_dispatch_at is not None


async def test_received_at_comes_from_injected_clock(fake: FakeGatewayServer) -> None:
    sink = RecordingSink()
    client = GatewayClient(settings_for(fake.url), sink, clock=lambda: 1234.5)
    async with running(client):
        await wait_until(ready(client))
        await fake.dispatch("MESSAGE_CREATE", make_message(BIG_ID))
        await wait_until(lambda: len(sink.events) == 1)
        assert sink.events[0].received_at == 1234.5 and client.status.connected_since == 1234.5


async def test_bad_frames_and_sink_errors_do_not_break_the_connection(
    fake: FakeGatewayServer, gw_logs: list[LogRecord]
) -> None:
    sink = RecordingSink(fail_seqs=frozenset({2}))
    client = GatewayClient(settings_for(fake.url), sink)
    async with running(client):
        await wait_until(ready(client))
        await fake.send_raw("this is not json")
        await fake.send_raw("[1, 2, 3]")
        await fake.dispatch("UNKNOWN_EVENT", {"x": 1})  # s=1 -> parse error
        await fake.dispatch("MESSAGE_CREATE", make_message(BIG_ID))  # s=2 -> sink raises
        await fake.dispatch("MESSAGE_CREATE", make_message(BIG_ID + 1))  # s=3 -> delivered
        await wait_until(lambda: len(sink.events) == 1)
        assert sink.events[0].seq == 3 and client.status.last_seq == 3
        assert fake.connections == 1 and client.status.state is GatewayState.READY
    assert {fields["stage"] for fields in logged(gw_logs, "gw.dispatch_error")} == {"parse", "submit"}
    assert len(logged(gw_logs, "gw.bad_frame")) == 2


async def test_slow_sink_does_not_block_heartbeat_acks(
    fake: FakeGatewayServer, gw_logs: list[LogRecord], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gw, "SINK_STALL_S", 0.3)
    sink = RecordingSink(delay=0.5)
    client = GatewayClient(settings_for(fake.url), sink)
    async with running(client):
        await wait_until(ready(client))
        t0 = time.monotonic()
        for n in range(3):
            await fake.dispatch("MESSAGE_CREATE", make_message(BIG_ID + n))
        await asyncio.sleep(0.4)
        assert not client.is_healthy(time.monotonic())  # one submit has been running > SINK_STALL_S
        await wait_until(lambda: len(sink.events) == 3, timeout=5)
        assert [e.seq for e in sink.events] == [1, 2, 3]
        last_ack = client.status.last_ack_at
        assert last_ack is not None and last_ack > t0  # ACKs kept flowing while the sink was busy
        assert fake.connections == 1 and not logged(gw_logs, "gw.heartbeat_miss")
        await wait_until(lambda: client.is_healthy(time.monotonic()))


# ---------------------------------------------------------------------------- reconnect policy


async def test_resume_after_1001_replays_missed_events(fake: FakeGatewayServer) -> None:
    sink = RecordingSink()
    client = GatewayClient(settings_for(fake.url), sink)
    async with running(client):
        await wait_until(ready(client))
        await fake.dispatch("MESSAGE_CREATE", make_message(BIG_ID))
        await fake.dispatch("MESSAGE_CREATE", make_message(BIG_ID + 1))
        await wait_until(lambda: len(sink.events) == 2)
        fake.send_live = False
        await fake.dispatch("MESSAGE_CREATE", make_message(BIG_ID + 2))  # s=3 never reached the client
        fake.send_live = True
        await fake.close_current(1001)
        await wait_until(lambda: len(sink.events) == 3)
        await wait_until(ready(client))
        assert fake.resumes == [{"token": TOKEN, "session_id": "sess_1", "seq": 2}]
        assert sink.events[-1].message_id == BIG_ID + 2 and sink.events[-1].seq == 3
        assert fake.replayed == 1 and fake.identifies == 1
        st = client.status
        assert st.session_id == "sess_1" and st.last_seq == 3 and st.resumes == 1 and st.last_close_code == 1001


async def test_drop_before_first_dispatch_resumes_with_seq_0(fake: FakeGatewayServer) -> None:
    """Official sample: after READY last_seq is 0 and a drop still RESUMEs (events sent while we were
    away are replayed instead of being lost with a fresh IDENTIFY)."""
    sink = RecordingSink()
    client = GatewayClient(settings_for(fake.url), sink)
    async with running(client):
        await wait_until(ready(client))
        assert client.status.last_seq is None
        fake.send_live = False
        await fake.dispatch("MESSAGE_CREATE", make_message(BIG_ID))  # s=1 only buffered
        fake.send_live = True
        await fake.close_current(1001)
        await wait_until(lambda: len(sink.events) == 1)
        assert fake.resumes == [{"token": TOKEN, "session_id": "sess_1", "seq": 0}]
        assert fake.identifies == 1 and sink.events[0].message_id == BIG_ID
        assert client.status.last_seq == 1 and client.status.resumes == 1


async def test_rejected_resume_4009_resets_session_and_identifies(fake: FakeGatewayServer) -> None:
    fake.reject_resume = True
    client = GatewayClient(settings_for(fake.url), RecordingSink())
    async with running(client):
        await wait_until(ready(client))
        await fake.dispatch("MESSAGE_CREATE", make_message(BIG_ID))
        await wait_until(lambda: client.status.last_seq == 1)
        await fake.close_current(1001)
        await wait_until(lambda: client.status.session_id == "sess_2" and ready(client)())
        assert fake.resumes == [{"token": TOKEN, "session_id": "sess_1", "seq": 1}]
        assert fake.identifies == 2
        st = client.status
        assert st.last_seq is None and st.last_close_code == 4009 and st.resumes == 0


async def test_resume_closed_before_any_frame_falls_back_to_identify(
    fake: FakeGatewayServer, gw_logs: list[LogRecord]
) -> None:
    fake.reject_resume, fake.resume_reject_code = True, 1011
    client = GatewayClient(settings_for(fake.url), RecordingSink())
    async with running(client):
        await wait_until(ready(client))
        await fake.dispatch("MESSAGE_CREATE", make_message(BIG_ID))
        await wait_until(lambda: client.status.last_seq == 1)
        await fake.close_current(1001)
        await wait_until(lambda: client.status.session_id == "sess_2" and ready(client)())
        assert len(fake.resumes) == 1 and fake.identifies == 2
    assert "resume_failed" in {fields["session_reset"] for fields in logged(gw_logs, "gw.close")}


@pytest.mark.parametrize("probe", [True, False])
async def test_silent_resume_times_out_and_falls_back_to_identify(
    fake: FakeGatewayServer, gw_logs: list[LogRecord], probe: bool
) -> None:
    """A server that accepts the socket but ignores RESUME (no replay, no ACK, no close) must not be
    resumed forever: resume_timeout (or the regular heartbeat watchdog) -> session reset -> IDENTIFY."""
    settings = settings_for(fake.url, ready_timeout_s=0.3, resume_probe_heartbeat=probe)
    client = GatewayClient(settings, RecordingSink())
    async with running(client):
        await wait_until(ready(client))
        assert fake.identifies == 1

        async def silent_resume(conn: Any, d: JSON) -> None:
            fake.resumes.append(dict(d))
            fake.ack_heartbeats = False

        fake._resume = silent_resume  # type: ignore[method-assign]
        await fake.close_current(1001)
        await wait_until(lambda: len(fake.resumes) == 1)
        await wait_until(lambda: fake.identifies == 2, timeout=3.0)
        fake.ack_heartbeats = True
        await wait_until(lambda: client.status.session_id == "sess_2" and ready(client)())
        assert len(fake.resumes) == 1
    closes = logged(gw_logs, "gw.close")
    # with the probe the bounded wait always fires first; without it the first regular heartbeat may
    # miss its ACK first - either way the RESUME produced no frame and the session is reset
    local = {"resume_timeout"} if probe else {"resume_timeout", "heartbeat_ack_timeout"}
    assert any(f["local"] in local and f["session_reset"] == "resume_failed" for f in closes)


def _frames_after_last_resume(fake: FakeGatewayServer) -> list[JSON]:
    idx = max(i for i, f in enumerate(fake.received) if f.get("op") == 6)
    return fake.received[idx + 1:]


async def test_resume_without_ready_is_confirmed_by_replayed_dispatch_without_probe(gw_logs: list[LogRecord]) -> None:
    """Default (no probe, like the official sample): RESUME -> the fake sends no READY, only the replayed
    DISPATCH -> the client is READY, delivered the event, and sent no HEARTBEAT before that frame."""
    async with FakeGatewayServer(token=TOKEN, heartbeat_interval_ms=2000) as fake:  # first beat after 1.8 s
        sink = RecordingSink()
        client = GatewayClient(settings_for(fake.url), sink)
        assert client.settings.resume_probe_heartbeat is False  # the default
        async with running(client):
            await wait_until(ready(client))
            fake.send_live = False
            await fake.dispatch("MESSAGE_CREATE", make_message(BIG_ID))  # only buffered
            fake.send_live = True
            await fake.close_current(1001)
            await wait_until(lambda: len(sink.events) == 1 and ready(client)())
            assert fake.resumes == [{"token": TOKEN, "session_id": "sess_1", "seq": 0}]
            assert [f.get("op") for f in _frames_after_last_resume(fake)] == []  # no probe HEARTBEAT
            st = client.status
            assert st.resumes == 1 and st.last_seq == 1 and fake.identifies == 1
    assert [f["probe"] for f in logged(gw_logs, "gw.resume") if f.get("phase") == "sent"] == [False]


async def test_idle_resume_without_probe_is_confirmed_by_the_first_regular_heartbeat_ack(
    fake: FakeGatewayServer, gw_logs: list[LogRecord]
) -> None:
    """Nothing to replay and no probe: the heartbeat loop runs during the RESUME wait, so its first ACK
    confirms the RESUME (no resume_timeout, no needless IDENTIFY)."""
    client = GatewayClient(settings_for(fake.url, ready_timeout_s=1.0), RecordingSink())
    async with running(client):
        await wait_until(ready(client))
        await fake.close_current(1001)
        await wait_until(lambda: len(fake.resumes) == 1)
        await wait_until(lambda: client.status.resumes == 1 and ready(client)(), timeout=3)
        assert fake.identifies == 1 and client.status.session_id == "sess_1"
        assert [f.get("op") for f in _frames_after_last_resume(fake)][:1] == [1]  # regular heartbeat
    assert not any(f["local"] == "resume_timeout" for f in logged(gw_logs, "gw.close"))


async def test_resume_probe_option_sends_heartbeat_right_after_resume(fake: FakeGatewayServer) -> None:
    client = GatewayClient(settings_for(fake.url, resume_probe_heartbeat=True), RecordingSink())
    async with running(client):
        await wait_until(ready(client))
        await fake.close_current(1001)
        await wait_until(lambda: client.status.resumes == 1 and ready(client)())
        assert _frames_after_last_resume(fake)[0] == {"op": 1}
        assert fake.identifies == 1


async def test_resume_rejected_with_4003_reidentifies_instead_of_stopping(
    fake: FakeGatewayServer, gw_logs: list[LogRecord]
) -> None:
    """4003 in answer to an unconfirmed RESUME = rejected RESUME: reset the session and IDENTIFY once.
    Exit code 3 here would keep the bot down for the rest of the runtime session."""
    alerts: list[str] = []

    async def alert(kind: str, details: JSON) -> None:
        alerts.append(kind)

    fake.reject_resume, fake.resume_reject_code = True, 4003
    client = GatewayClient(settings_for(fake.url), RecordingSink(), alert=alert)
    async with running(client) as task:
        await wait_until(ready(client))
        await fake.dispatch("MESSAGE_CREATE", make_message(BIG_ID))
        await wait_until(lambda: client.status.last_seq == 1)
        await fake.close_current(1001)
        await wait_until(lambda: client.status.session_id == "sess_2" and ready(client)())
        assert not task.done() and alerts == []
        assert fake.resumes == [{"token": TOKEN, "session_id": "sess_1", "seq": 1}] and fake.identifies == 2
        st = client.status
        assert st.last_close_code == 4003 and st.last_seq is None and st.resumes == 0
        assert fake.connections == 3
    assert any(f["code"] == 4003 and f["session_reset"] == "resume_rejected" and f["next"] == "identify"
               for f in logged(gw_logs, "gw.close"))
    assert [f for f in logged(gw_logs, "gw.resume") if f.get("phase") == "rejected"]
    assert not logged(gw_logs, "gw.fatal")


async def test_4003_on_the_identify_after_a_rejected_resume_is_fatal(fake: FakeGatewayServer) -> None:
    alerts: list[tuple[str, JSON]] = []

    async def alert(kind: str, details: JSON) -> None:
        alerts.append((kind, details))

    client = GatewayClient(settings_for(fake.url), RecordingSink(), alert=alert)
    task = asyncio.create_task(client.run())
    try:
        await wait_until(ready(client))
        fake.reject_resume, fake.resume_reject_code = True, 4003

        async def identify_4003(conn: Any, d: JSON) -> None:
            fake.identifies += 1
            await conn.ws.close(4003, "invalid payload")

        fake._identify = identify_4003  # type: ignore[method-assign]
        await fake.close_current(1001)
        with pytest.raises(GatewayStopped) as excinfo:
            await asyncio.wait_for(task, 5)
    finally:
        await client.stop()
    assert excinfo.value.code == 4003
    assert len(fake.resumes) == 1 and fake.identifies == 2 and fake.connections == 3
    assert [kind for kind, _ in alerts] == ["gateway_fatal"] and alerts[0][1]["code"] == 4003
    assert client.status.state is GatewayState.STOPPED and client.status.stop_reason == "close_4003"
    await asyncio.sleep(0.3)
    assert fake.connections == 3  # no further attempts


async def test_4003_inside_a_confirmed_resumed_session_is_still_fatal(fake: FakeGatewayServer) -> None:
    client = GatewayClient(settings_for(fake.url), RecordingSink())
    task = asyncio.create_task(client.run())
    try:
        await wait_until(ready(client))
        await fake.close_current(1001)
        await wait_until(lambda: client.status.resumes == 1 and ready(client)(), timeout=3)
        await fake.close_current(4003, "bad frame")
        with pytest.raises(GatewayStopped) as excinfo:
            await asyncio.wait_for(task, 3)
    finally:
        await client.stop()
    assert excinfo.value.code == 4003 and fake.identifies == 1


@pytest.mark.parametrize("code", [4001, 4004])
async def test_4001_and_4004_during_resume_stay_fatal(fake: FakeGatewayServer, code: int) -> None:
    """4001 is always fatal; 4004 is fatal mid-RESUME too when GATEWAY_4004_RETRY=0 (superseded_retry off)."""
    fake.reject_resume, fake.resume_reject_code = True, code
    client = GatewayClient(settings_for(fake.url, superseded_retry=False), RecordingSink())
    task = asyncio.create_task(client.run())
    try:
        await wait_until(ready(client))
        await fake.close_current(1001)
        with pytest.raises(GatewayStopped) as excinfo:
            await asyncio.wait_for(task, 3)
    finally:
        await client.stop()
    assert excinfo.value.code == code and fake.identifies == 1 and len(fake.resumes) == 1


@pytest.mark.parametrize("code", [4001, 4003, 4004])
async def test_fatal_close_codes_stop_and_alert_once(
    fake: FakeGatewayServer, gw_logs: list[LogRecord], code: int
) -> None:
    alerts: list[tuple[str, JSON]] = []

    async def alert(kind: str, details: JSON) -> None:
        alerts.append((kind, details))

    client = GatewayClient(settings_for(fake.url, superseded_retry=False), RecordingSink(), alert=alert)
    task = asyncio.create_task(client.run())
    await wait_until(ready(client))
    await fake.close_current(code, "bye")
    with pytest.raises(GatewayStopped) as excinfo:
        await asyncio.wait_for(task, 3)
    assert excinfo.value.code == code and excinfo.value.reason == "bye"
    assert [kind for kind, _ in alerts] == ["gateway_fatal"] and alerts[0][1]["code"] == code
    st = client.status
    assert st.state is GatewayState.STOPPED and st.stop_reason == f"close_{code}" and st.last_close_code == code
    assert not client.is_healthy(time.monotonic())
    await asyncio.sleep(1.0 if code == 4004 else 0.2)
    assert fake.connections == 1  # no reconnect loop (never fight another connection)
    with pytest.raises(GatewayStopped):
        await client.run()
    assert fake.connections == 1 and len(alerts) == 1
    assert logged(gw_logs, "gw.fatal")


async def test_wrong_token_is_fatal_4001(fake: FakeGatewayServer) -> None:
    alerts: list[str] = []

    async def alert(kind: str, details: JSON) -> None:
        alerts.append(kind)

    client = GatewayClient(settings_for(fake.url, token="wrong-token"), RecordingSink(), alert=alert)
    with pytest.raises(GatewayStopped) as excinfo:
        await asyncio.wait_for(client.run(), 3)
    assert excinfo.value.code == 4001 and alerts == ["gateway_fatal"]
    assert fake.identifies == 1 and fake.connections == 1


async def test_second_connection_replaces_first_with_4004(fake: FakeGatewayServer) -> None:
    alerts: list[str] = []

    async def alert(kind: str, details: JSON) -> None:
        alerts.append(kind)

    first = GatewayClient(settings_for(fake.url, superseded_retry=False), RecordingSink(), alert=alert)
    second = GatewayClient(settings_for(fake.url), RecordingSink())
    first_task = asyncio.create_task(first.run())
    await wait_until(ready(first))
    async with running(second):
        await wait_until(ready(second))
        with pytest.raises(GatewayStopped) as excinfo:
            await asyncio.wait_for(first_task, 3)
        assert excinfo.value.code == 4004 and alerts == ["gateway_fatal"]
        assert fake.session_id == "sess_2" and second.status.state is GatewayState.READY
        assert fake.connections == 2


async def test_invalid_url_is_fatal_without_retry() -> None:
    alerts: list[JSON] = []

    async def alert(kind: str, details: JSON) -> None:
        alerts.append(details)

    client = GatewayClient(GatewaySettings(url="not-a-websocket-url", token=TOKEN), RecordingSink(), alert=alert)
    with pytest.raises(GatewayStopped) as excinfo:
        await asyncio.wait_for(client.run(), 3)
    assert excinfo.value.code is None and len(alerts) == 1
    assert client.status.state is GatewayState.STOPPED and client.status.reconnects == 0


async def test_resume_disabled_reidentifies_after_drop(fake: FakeGatewayServer) -> None:
    client = GatewayClient(settings_for(fake.url, resume_first_on_drop=False), RecordingSink())
    async with running(client):
        await wait_until(ready(client))
        await fake.dispatch("MESSAGE_CREATE", make_message(BIG_ID))
        await wait_until(lambda: client.status.last_seq == 1)
        await fake.close_current(1001)
        await wait_until(lambda: client.status.session_id == "sess_2" and ready(client)())
        assert fake.resumes == [] and fake.identifies == 2


async def test_alert_failure_does_not_mask_gateway_stopped(fake: FakeGatewayServer) -> None:
    async def broken_alert(kind: str, details: JSON) -> None:
        raise RuntimeError("alert webhook down")

    client = GatewayClient(settings_for(fake.url, superseded_retry=False), RecordingSink(), alert=broken_alert)
    task = asyncio.create_task(client.run())
    await wait_until(ready(client))
    await fake.close_current(4004)
    with pytest.raises(GatewayStopped):
        await asyncio.wait_for(task, 3)


# ---------------------------------------------------------------------------- 4004 slow reconnect (opt-in)


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t


class ScriptedSocket:
    """recv() plays a script: dict -> that frame; ("advance", s) -> moves the fake clock; ("close", code) ->
    the server closes with ``code``. An exhausted script parks until close() (stop) is called."""

    def __init__(self, script: list[Any], clock: FakeClock) -> None:
        self.script = list(script)
        self.clock = clock
        self.sent: list[JSON] = []
        self.closed_with: list[int] = []
        self._closed = asyncio.Event()

    async def recv(self) -> str:
        while self.script:
            item = self.script.pop(0)
            if isinstance(item, dict):
                return json.dumps(item)
            kind, value = item
            if kind == "advance":
                self.clock.t += value
            elif kind == "close":
                raise ConnectionClosedError(Close(value, "replaced"), None)
        await self._closed.wait()
        raise ConnectionClosedError(None, None)

    async def send(self, message: str) -> None:
        self.sent.append(json.loads(message))

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed_with.append(code)
        self._closed.set()


_BIG_INTERVAL_MS = 1_000_000  # 1000 s: the heartbeat loop never fires; READY >= 900 s counts as stable


def _hello() -> JSON:
    return {"op": 10, "d": {"heartbeat_interval": _BIG_INTERVAL_MS}}


def _ready(session: str) -> JSON:
    return {"op": 3, "d": {"session_id": session, "bot": {"id": "bot_test"}}}


def scripted_client(scripts: list[list[Any]], *, clock: FakeClock | None = None, **overrides: Any
                    ) -> tuple[GatewayClient, list[ScriptedSocket], list[float], list[tuple[str, JSON]], FakeClock]:
    """GatewayClient over ScriptedSockets (one script per connection) with a fake clock and a fake
    backoff sleep that advances the clock by the requested delay."""
    clock = clock or FakeClock()
    sockets: list[ScriptedSocket] = []
    remaining = list(scripts)

    async def open_next() -> ScriptedSocket:
        if not remaining:
            raise ConnectionRefusedError("no more scripted connections")
        sockets.append(ScriptedSocket(remaining.pop(0), clock))
        return sockets[-1]

    alerts: list[tuple[str, JSON]] = []

    async def alert(kind: str, details: JSON) -> None:
        alerts.append((kind, dict(details)))

    values: dict[str, Any] = {"url": "ws://127.0.0.1:9/gateway", "token": TOKEN, "hello_timeout_s": 2.0,
                              "ready_timeout_s": 2.0, "superseded_retry": True}  # opted in
    values.update(overrides)
    client = GatewayClient(GatewaySettings(**values), RecordingSink(), alert=alert, clock=clock,
                           connect=lambda url, **kw: open_next())
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)
        clock.t += delay

    client._sleep = fake_sleep
    return client, sockets, sleeps, alerts, clock


def _superseded(alerts: list[tuple[str, JSON]]) -> list[JSON]:
    return [details for kind, details in alerts if kind == "gateway_superseded"]


async def test_4004_waits_120s_then_identifies_anew(gw_logs: list[LogRecord]) -> None:
    client, sockets, sleeps, alerts, _clock = scripted_client([
        [_hello(), _ready("sess_1"), ("advance", 5.0), ("close", 4004)],
        [_hello(), _ready("sess_2")],
    ])
    assert client.settings.superseded_retry is True  # opted in (GATEWAY_4004_RETRY=1)
    async with running(client) as task:
        await wait_until(lambda: client.status.session_id == "sess_2" and ready(client)())
        assert not task.done()
    assert sleeps == [120.0]
    assert sockets[0].sent == [{"op": 2, "d": {"token": TOKEN}}]
    assert sockets[1].sent == [{"op": 2, "d": {"token": TOKEN}}]  # a fresh IDENTIFY, never RESUME
    assert [kind for kind, _ in alerts] == ["gateway_superseded"]
    first = alerts[0][1]
    assert first["code"] == 4004 and first["delay_s"] == 120.0 and first["repeat"] is False and first["count"] == 1
    st = client.status
    assert st.superseded == 1 and st.last_close_code == 4004 and st.reconnects == 1
    logs = logged(gw_logs, "gw.superseded_retry")
    assert len(logs) == 1 and logs[0]["delay_s"] == 120.0 and logs[0]["phase"] == "ready"
    assert not logged(gw_logs, "gw.fatal")
    assert TOKEN not in repr(gw_logs)


async def test_4004_repeat_within_10_min_waits_600s_and_stays_long() -> None:
    client, _sockets, sleeps, alerts, _clock = scripted_client([
        [_hello(), _ready("sess_1"), ("advance", 5.0), ("close", 4004)],     # first -> 120 s
        [_hello(), _ready("sess_2"), ("advance", 60.0), ("close", 4004)],    # 180 s after the first -> 600 s
        [_hello(), _ready("sess_3"), ("advance", 700.0), ("close", 4004)],   # 1300 s later, READY < 30 min -> 600 s
        [_hello(), _ready("sess_4")],
    ])
    async with running(client):
        await wait_until(lambda: client.status.session_id == "sess_4" and ready(client)())
    assert sleeps == [120.0, 600.0, 600.0]
    details = _superseded(alerts)
    assert [d["repeat"] for d in details] == [False, True, False]
    assert [d["long"] for d in details] == [False, True, True]
    assert client.status.superseded == 3


async def test_4004_wait_resets_to_120s_after_30_min_ready(gw_logs: list[LogRecord]) -> None:
    client, _sockets, sleeps, _alerts, _clock = scripted_client([
        [_hello(), _ready("sess_1"), ("close", 4004)],                        # 120 s
        [_hello(), _ready("sess_2"), ("advance", 30.0), ("close", 4004)],    # repeat -> 600 s
        [_hello(), _ready("sess_3"), ("advance", 1800.0), ("close", 4004)],  # READY 30 min -> reset -> 120 s
        [_hello(), _ready("sess_4"), ("advance", 10.0), ("close", 4004)],    # repeat again -> 600 s
        [_hello(), _ready("sess_5")],
    ])
    async with running(client):
        await wait_until(lambda: client.status.session_id == "sess_5" and ready(client)())
    assert sleeps == [120.0, 600.0, 120.0, 600.0]
    resets = logged(gw_logs, "gw.superseded_reset")
    assert len(resets) == 1 and resets[0]["was_long"] is True and resets[0]["ready_s"] == 1800.0


async def test_4004_wait_also_resets_after_a_stable_session_that_ended_otherwise() -> None:
    """30 min READY ended by 1001 (RESUME) -> the next 4004 is a first one again (120 s)."""
    client, sockets, sleeps, _alerts, _clock = scripted_client([
        [_hello(), _ready("sess_1"), ("close", 4004)],                        # 120 s
        [_hello(), _ready("sess_2"), ("advance", 30.0), ("close", 4004)],    # repeat -> 600 s
        [_hello(), _ready("sess_3"), ("advance", 1800.0), ("close", 1001)],  # stable -> reset, RESUME at once
        [_hello(), _ready("sess_3"), ("advance", 10.0), ("close", 4004)],    # resumed; 4004 -> 120 s
        [_hello(), _ready("sess_4")],
    ])
    async with running(client):
        await wait_until(lambda: client.status.session_id == "sess_4" and ready(client)())
    assert sleeps == [120.0, 600.0, 120.0]
    assert sockets[3].sent[0]["op"] == 6  # RESUME after 1001 (unchanged behaviour)
    assert sockets[4].sent == [{"op": 2, "d": {"token": TOKEN}}]


@pytest.mark.parametrize("code", [4001, 4003])
async def test_4001_and_4003_still_stop_with_the_4004_retry_on(code: int) -> None:
    client, sockets, sleeps, alerts, _clock = scripted_client([
        [_hello(), _ready("sess_1"), ("close", code)],
        [_hello(), _ready("sess_2")],
    ])
    with pytest.raises(GatewayStopped) as excinfo:
        await asyncio.wait_for(client.run(), 3)
    assert excinfo.value.code == code and len(sockets) == 1 and sleeps == []
    assert [kind for kind, _ in alerts] == ["gateway_fatal"]
    assert client.status.state is GatewayState.STOPPED and client.status.stop_reason == f"close_{code}"
    assert client.status.superseded == 0


async def test_4004_stops_by_default_like_4001_and_4003() -> None:
    """Official docs: 4004 (replaced by another connection) -> stop and check for a duplicate connection."""
    from trusted_action_agent.config import load_settings

    default = load_settings({"TEST_MODE": "1"}, env_file=None).gateway.superseded_retry
    assert default is False
    client, sockets, sleeps, alerts, _clock = scripted_client(
        [[_hello(), _ready("sess_1"), ("close", 4004)], [_hello(), _ready("sess_2")]], superseded_retry=default)
    with pytest.raises(GatewayStopped) as excinfo:
        await asyncio.wait_for(client.run(), 3)
    assert excinfo.value.code == 4004 and len(sockets) == 1 and sleeps == []
    assert [kind for kind, _ in alerts] == ["gateway_fatal"] and alerts[0][1]["code"] == 4004
    assert client.status.stop_reason == "close_4004" and client.status.superseded == 0


async def test_4004_during_resume_also_waits_then_identifies() -> None:
    client, sockets, sleeps, _alerts, _clock = scripted_client([
        [_hello(), _ready("sess_1"), ("advance", 1000.0), ("close", 1001)],  # stable: RESUME at once
        [_hello(), ("close", 4004)],  # RESUME answered with 4004
        [_hello(), _ready("sess_2")],
    ])
    async with running(client):
        await wait_until(lambda: client.status.session_id == "sess_2" and ready(client)())
    assert sockets[1].sent[0]["op"] == 6 and sockets[2].sent == [{"op": 2, "d": {"token": TOKEN}}]
    assert sleeps == [120.0]


async def test_stop_is_prompt_during_the_4004_wait() -> None:
    """The process stays up while waiting (no exit 3), and SIGTERM/stop() during the wait returns at once."""
    client, _sockets, _sleeps, _alerts, _clock = scripted_client([[_hello(), _ready("sess_1"), ("close", 4004)]])
    client._sleep = asyncio.sleep  # a real 120 s wait
    task = asyncio.create_task(client.run())
    await wait_until(lambda: client.status.superseded == 1)
    await asyncio.sleep(0.05)
    assert not task.done() and client.status.state is GatewayState.DISCONNECTED
    assert not client.is_healthy(time.monotonic())  # no Healthchecks success ping while replaced
    t0 = time.monotonic()
    await client.stop()
    await asyncio.wait_for(task, 2)
    assert time.monotonic() - t0 < 1.0 and client.status.stop_reason == "stop()"


# ---------------------------------------------------------------------------- backoff & stop


def test_backoff_delay_bounds_and_cap() -> None:
    settings = GatewaySettings()
    rng = random.Random(7)
    assert backoff_delay(0, settings, rng) == 0.0
    for failures, base in [(1, 1), (2, 2), (3, 4), (4, 8), (5, 16), (6, 30), (7, 30)]:
        for _ in range(20):
            assert base * 0.8 <= backoff_delay(failures, settings, rng) <= base * 1.2
    assert backoff_delay(100_000, settings, rng) <= 36.0  # days of failures must never overflow
    flat = GatewaySettings(backoff_jitter=0.0)
    assert [backoff_delay(n, flat) for n in range(1, 8)] == [1, 2, 4, 8, 16, 30, 30]


async def test_backoff_grows_on_connect_failures() -> None:
    attempts: list[tuple[str, dict[str, Any]]] = []
    client = GatewayClient(
        GatewaySettings(url="ws://127.0.0.1:9/gateway", token=TOKEN), RecordingSink(),
        connect=refusing_connect(attempts),
    )
    delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)
        if len(delays) == 3:
            await client.stop()

    client._sleep = fake_sleep
    await asyncio.wait_for(client.run(), 5)
    assert len(attempts) == 3
    assert attempts[0] == ("ws://127.0.0.1:9/gateway", {"max_size": 4 * 1024 * 1024, "open_timeout": 15.0})
    for got, want in zip(delays, [1.0, 2.0, 4.0], strict=True):
        assert want * 0.8 <= got <= want * 1.2
    assert client.status.reconnects == 2 and client.status.state is GatewayState.STOPPED


async def test_backoff_with_fake_gateway_stopped() -> None:
    server = FakeGatewayServer(token=TOKEN, heartbeat_interval_ms=INTERVAL_MS)
    await server.start()
    settings = settings_for(server.url, hello_timeout_s=5.0, backoff_initial_s=1.0, backoff_max_s=30.0)
    client = GatewayClient(settings, RecordingSink())
    delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)
        if len(delays) == 3:
            await client.stop()

    client._sleep = fake_sleep
    task = asyncio.create_task(client.run())
    try:
        await wait_until(ready(client))
        await asyncio.sleep(INTERVAL_S + 0.1)  # READY for > one heartbeat period: a stable session
    finally:
        await server.stop()  # closes with 1001, then nothing listens on the port
    await asyncio.wait_for(task, 30)
    # stable session -> immediate retry; then 3 refused connects -> 1, 2, 4 s (+-20 %)
    for got, want in zip(delays, [1.0, 2.0, 4.0], strict=True):
        assert want * 0.8 <= got <= want * 1.2
    assert client.status.reconnects == 3 and client.status.last_close_code is None


async def test_stop_is_prompt_during_connect_and_backoff() -> None:
    async def hang() -> Any:
        await asyncio.sleep(3600)

    hanging = GatewayClient(
        GatewaySettings(url="ws://127.0.0.1:9", token=TOKEN), RecordingSink(), connect=lambda url, **kw: hang()
    )
    task = asyncio.create_task(hanging.run())
    await wait_until(lambda: hanging.status.state is GatewayState.CONNECTING)
    t0 = time.monotonic()
    await hanging.stop()
    await asyncio.wait_for(task, 1.0)
    assert time.monotonic() - t0 < 0.5

    attempts: list[tuple[str, dict[str, Any]]] = []
    backing_off = GatewayClient(
        GatewaySettings(url="ws://127.0.0.1:9", token=TOKEN, backoff_initial_s=60.0), RecordingSink(),
        connect=refusing_connect(attempts),
    )
    task = asyncio.create_task(backing_off.run())
    await wait_until(lambda: len(attempts) == 1)
    await asyncio.sleep(0.05)  # inside the 60 s backoff now
    t0 = time.monotonic()
    await backing_off.stop()
    await asyncio.wait_for(task, 1.0)
    assert time.monotonic() - t0 < 0.5 and len(attempts) == 1
    assert backing_off.status.state is GatewayState.STOPPED and backing_off.status.stop_reason == "stop()"


async def test_stop_is_bounded_when_peer_never_answers_close(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gw, "STOP_CLOSE_TIMEOUT_S", 0.2)

    class HalfOpenSocket:
        """READY connection whose peer vanished: close() never completes until the transport aborts."""

        def __init__(self) -> None:
            self.transport = self
            self.aborted = asyncio.Event()
            self.frames = [
                json.dumps({"op": 10, "d": {"heartbeat_interval": 30000}}),
                json.dumps({"op": 3, "d": {"session_id": "sess_x", "bot": {"id": "bot_x"}}}),
            ]

        def abort(self) -> None:
            self.aborted.set()

        async def recv(self) -> str:
            if self.frames:
                return self.frames.pop(0)
            await self.aborted.wait()
            raise ConnectionClosedError(None, None)

        async def send(self, message: str) -> None:
            return None

        async def close(self, code: int = 1000, reason: str = "") -> None:
            if not self.aborted.is_set():
                await asyncio.Event().wait()

    sock = HalfOpenSocket()

    async def open_half_open() -> HalfOpenSocket:
        return sock

    client = GatewayClient(
        GatewaySettings(url="ws://127.0.0.1:9", token=TOKEN), RecordingSink(), connect=lambda url, **kw: open_half_open()
    )
    task = asyncio.create_task(client.run())
    await wait_until(ready(client))
    t0 = time.monotonic()
    await asyncio.wait_for(client.stop(), 2.0)
    await asyncio.wait_for(task, 2.0)
    assert sock.aborted.is_set() and time.monotonic() - t0 < 1.0


async def test_stop_before_run_and_double_run_guard(fake: FakeGatewayServer) -> None:
    idle = GatewayClient(settings_for(fake.url), RecordingSink())
    await idle.stop()
    await asyncio.wait_for(idle.run(), 1.0)
    assert fake.connections == 0
    client = GatewayClient(settings_for(fake.url), RecordingSink())
    async with running(client):
        await wait_until(ready(client))
        with pytest.raises(RuntimeError, match="already running"):
            await client.run()
        assert fake.connections == 1


async def test_unexpected_session_error_reconnects_instead_of_crashing(gw_logs: list[LogRecord]) -> None:
    class BrokenSocket:
        def __init__(self) -> None:
            self.closed_with: list[int] = []

        async def recv(self) -> str:
            raise RuntimeError("library bug")

        async def send(self, message: str) -> None:
            return None

        async def close(self, code: int = 1000, reason: str = "") -> None:
            self.closed_with.append(code)

    sockets: list[BrokenSocket] = []

    async def open_broken() -> BrokenSocket:
        sockets.append(BrokenSocket())
        return sockets[-1]

    client = GatewayClient(
        GatewaySettings(url="ws://127.0.0.1:9", token=TOKEN), RecordingSink(), connect=lambda url, **kw: open_broken()
    )
    delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)
        if len(delays) == 2:
            await client.stop()

    client._sleep = fake_sleep
    await asyncio.wait_for(client.run(), 3)
    assert len(sockets) == 2 and sockets[0].closed_with[:1] == [4000]
    assert len(logged(gw_logs, "gw.client_error")) == 2
    assert client.status.state is GatewayState.STOPPED and client.status.stop_reason == "stop()"


async def test_logging_failures_never_break_the_gateway(fake: FakeGatewayServer, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken_log_event(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("log sink broken")

    monkeypatch.setattr(gw, "log_event", broken_log_event)
    sink = RecordingSink()
    client = GatewayClient(settings_for(fake.url), sink)
    async with running(client):
        await wait_until(ready(client))
        await fake.dispatch("MESSAGE_CREATE", make_message(BIG_ID))
        await wait_until(lambda: len(sink.events) == 1)


# ---------------------------------------------------------------------------- integration


@pytest.mark.integration
async def test_real_parse_dispatch_through_gateway(
    fake: FakeGatewayServer, monkeypatch: pytest.MonkeyPatch, sample_message_frame: JSON
) -> None:
    from trusted_action_agent.kakao import events

    monkeypatch.setattr(gw, "parse_dispatch", events.parse_dispatch)
    sink = RecordingSink()
    client = GatewayClient(settings_for(fake.url), sink)
    async with running(client):
        await wait_until(ready(client))
        await fake.dispatch("MESSAGE_CREATE", sample_message_frame["d"])
        await wait_until(lambda: len(sink.events) == 1)
    event = sink.events[0]
    assert event.message_id == BIG_ID and event.event_key == f"id:{BIG_ID}"
    assert event.seq == 1 and event.source == "gateway" and event.callback_token == "cb-test-0001"


@pytest.mark.integration
async def test_message_without_bot_user_key_is_dropped_without_user_data(
    fake: FakeGatewayServer, monkeypatch: pytest.MonkeyPatch, gw_logs: list[LogRecord]
) -> None:
    from trusted_action_agent.kakao import events

    monkeypatch.setattr(gw, "parse_dispatch", events.parse_dispatch)
    sink = RecordingSink()
    client = GatewayClient(settings_for(fake.url), sink)
    nameless = {k: v for k, v in make_message(BIG_ID, "비밀 내용").items() if k != "botUserKey"}
    async with running(client):
        await wait_until(ready(client))
        await fake.dispatch("MESSAGE_CREATE", nameless)  # s=1 -> dropped
        await fake.dispatch("MESSAGE_CREATE", make_message(BIG_ID + 1, user_key="  "))  # s=2 -> dropped
        await fake.dispatch("MESSAGE_CREATE", make_message(BIG_ID + 2))  # s=3 -> delivered
        await wait_until(lambda: len(sink.events) == 1)
        assert sink.events[0].seq == 3 and client.status.last_seq == 3
        assert client.status.state is GatewayState.READY
    drops = [(level, fields) for name, level, fields in gw_logs if name == "gw.dispatch_drop"]
    assert [(level, f["reason"], f["seq"], f["message_id"]) for level, f in drops] == [
        (logging.WARNING, "no_user", 1, BIG_ID), (logging.WARNING, "no_user", 2, BIG_ID + 1)]
    dumped = repr(drops)
    assert "비밀 내용" not in dumped and "bgk_" not in dumped and "cb-" not in dumped


@pytest.mark.integration
async def test_real_jsonl_logging_never_contains_the_token(
    fake: FakeGatewayServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    from trusted_action_agent import logging_setup

    monkeypatch.setattr(gw, "log_event", logging_setup.log_event)
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging_setup.JsonlFormatter())
    logger = logging.getLogger(gw.__name__)
    previous_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        client = GatewayClient(settings_for(fake.url), RecordingSink())
        async with running(client):
            await wait_until(ready(client))
            await fake.close_current(1001)
            await wait_until(lambda: fake.connections == 2 and ready(client)())
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
    text = stream.getvalue()
    records = [json.loads(line) for line in text.splitlines()]
    assert {"gw.connect", "gw.identify", "gw.ready", "gw.close", "gw.stop"} <= {r["event"] for r in records}
    assert all(list(r)[:5] == ["ts", "level", "logger", "event", "msg"] for r in records)
    assert TOKEN not in text
