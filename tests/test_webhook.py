"""Tests for the optional FastAPI webhook receiver.

Unit tests swap ``kakao.events.parse_dispatch`` for the small stand-in below, so
they exercise only this module. Tests marked ``integration`` use the real parser. Everything runs
in-process through ``httpx.ASGITransport``.
"""
from __future__ import annotations

import asyncio
import itertools
import json
import logging
import time
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Awaitable, Callable, cast

import httpx
import pytest
import uvicorn
from fastapi import FastAPI

from trusted_action_agent.interfaces import (
    EventParseError,
    EventSink,
    EventSource,
    KakaoEvent,
    WebhookSettings,
    user_hash,
)
from trusted_action_agent.kakao import webhook as webhook_mod
from trusted_action_agent.kakao.webhook import create_webhook_app

PATH = "/kakao/webhook/s3cret-segment"
MSG_ID = 891234567890123456  # > 2**53: a float round-trip would change it
BOT_USER_KEY = "buk_" + "b" * 60
CALLBACK_TOKEN = "cb-test-0001"
HEADERS = {"X-Kakao-Secret-1": "alpha-111", "X-Kakao-Secret-2": "bravo-222", "X-Kakao-Secret-3": "charlie-333"}
_EVENT_TYPES = {"MESSAGE_CREATE", "ENTRANCE", "CHAT_JOIN", "LEAVE", "AD_REWARD"}


def frame(msg_id: int = MSG_ID, *, content: str = "안녕하세요") -> dict[str, Any]:
    """Webhook body shaped like the official example (Kakao bot webhook docs: {op, t, d}, no ``s``)."""
    return {
        "op": 0,
        "t": "MESSAGE_CREATE",
        "d": {
            "id": msg_id,
            "content": content,
            "isChannelChatroom": True,
            "botGroupKey": "bgk_" + "a" * 60,
            "botUserKey": BOT_USER_KEY,
            "timestamp": "2030-06-01T01:20:22.512392989Z",
            "callbackToken": CALLBACK_TOKEN,
        },
    }


def fake_parse_dispatch(frame: dict[str, Any], *, source: EventSource, received_at: float | None = None) -> KakaoEvent:
    """Minimal stand-in for kakao.events.parse_dispatch: {op,t,d} or a bare ``d`` carrying ``type``."""
    if "d" in frame:
        d = frame["d"]
    elif "type" in frame:
        d = frame
    else:
        raise EventParseError("missing d")
    if not isinstance(d, dict):
        raise EventParseError("d is not an object")
    t = frame.get("t") or d.get("type")
    if t not in _EVENT_TYPES:
        raise EventParseError("unknown event type")
    raw_id = d.get("id")
    if raw_id is not None and (isinstance(raw_id, (bool, float)) or not str(raw_id).isdigit()):
        raise EventParseError("id must be an int64")
    msg_id = int(raw_id) if raw_id is not None else None
    user = d.get("botUserKey")
    group = str(d.get("botGroupKey") or "")
    return KakaoEvent(
        type=cast(Any, t),
        event_key=f"id:{msg_id}" if msg_id is not None else f"{t}:{group}:{user or '-'}:{d.get('timestamp')}",
        bot_group_key=group,
        bot_user_key=user,
        callback_token=d.get("callbackToken"),
        content=str(d.get("content") or ""),
        message_id=msg_id,
        is_channel_chatroom=bool(d.get("isChannelChatroom")),
        timestamp=datetime.now(timezone.utc),
        raw_timestamp=d.get("timestamp"),
        seq=None,
        params={},
        received_at=time.monotonic() if received_at is None else received_at,
        source=source,
    )


# --------------------------------------------------------------------------------------------- fakes


class RecordingSink:
    """EventSink with the Dispatcher's dedup contract: True for a new event_key, False for a repeat."""

    def __init__(self) -> None:
        self.events: list[KakaoEvent] = []
        self.results: list[bool] = []
        self._seen: set[str] = set()

    async def submit(self, event: KakaoEvent) -> bool:
        new = event.event_key not in self._seen
        self._seen.add(event.event_key)
        self.events.append(event)
        self.results.append(new)
        return new


class SchedulingSink(RecordingSink):
    """Honours the contract: returns at once and leaves ``work_s`` of processing to a detached task."""

    def __init__(self, work_s: float) -> None:
        super().__init__()
        self.work_s = work_s
        self.work: list[asyncio.Task[None]] = []

    async def submit(self, event: KakaoEvent) -> bool:
        accepted = await super().submit(event)
        self.work.append(asyncio.create_task(asyncio.sleep(self.work_s)))
        return accepted

    async def close(self) -> None:
        for task in self.work:
            task.cancel()
        await asyncio.gather(*self.work, return_exceptions=True)


class SlowSink(RecordingSink):
    """Breaks the contract: submit itself takes ``delay_s``."""

    def __init__(self, delay_s: float) -> None:
        super().__init__()
        self.delay_s = delay_s

    async def submit(self, event: KakaoEvent) -> bool:
        await asyncio.sleep(self.delay_s)
        return await super().submit(event)


class GatedSink(RecordingSink):
    """Breaks the contract: submit blocks until ``release`` is set, then records (or raises)."""

    def __init__(self, *, fail: bool = False) -> None:
        super().__init__()
        self.release = asyncio.Event()
        self.started = 0
        self.fail = fail

    async def submit(self, event: KakaoEvent) -> bool:
        self.started += 1
        await self.release.wait()
        if self.fail:
            raise RuntimeError("store unavailable")
        return await super().submit(event)


class BrokenSink:
    async def submit(self, event: KakaoEvent) -> bool:
        raise RuntimeError("database is locked")


# ------------------------------------------------------------------------------------------ fixtures

Serve = Callable[..., Awaitable[tuple[FastAPI, httpx.AsyncClient]]]
Logged = list[tuple[str, int, dict[str, Any]]]


@pytest.fixture(autouse=True)
def _stand_in_parser(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Unit tests use the stand-in parser; ``integration`` tests keep the real kakao.events one."""
    if request.node.get_closest_marker("integration") is None:
        monkeypatch.setattr(webhook_mod, "parse_dispatch", fake_parse_dispatch)


@pytest.fixture
def logs(monkeypatch: pytest.MonkeyPatch) -> Logged:
    """Captures exactly what the module hands to ``log_event`` (event, level, fields + msg)."""
    captured: Logged = []

    def fake_log_event(logger: logging.Logger, event: str, msg: str = "", *, level: int = logging.INFO,
                       **fields: Any) -> None:
        captured.append((event, level, {**fields, "msg": msg}))

    monkeypatch.setattr(webhook_mod, "log_event", fake_log_event)
    return captured


@pytest.fixture
async def serve() -> AsyncIterator[Serve]:
    opened: list[tuple[FastAPI, httpx.AsyncClient, Any]] = []

    async def _serve(sink: EventSink, settings: WebhookSettings | None = None,
                     **kwargs: Any) -> tuple[FastAPI, httpx.AsyncClient]:
        app = create_webhook_app(settings or WebhookSettings(path=PATH), sink, **kwargs)
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1")
        opened.append((app, client, sink))
        return app, client

    yield _serve
    for app, client, sink in opened:
        await client.aclose()
        await app.state.webhook.drain(0)  # cancel anything a test left in the background
        close = getattr(sink, "close", None)
        if close is not None:
            await close()


async def post(client: httpx.AsyncClient, body: Any, *, headers: dict[str, str] | None = None,
               path: str = PATH) -> httpx.Response:
    data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
    return await client.post(path, content=data, headers={"Content-Type": "application/json", **(headers or {})})


def fields_of(logs: Logged, event: str) -> list[dict[str, Any]]:
    return [f for e, _, f in logs if e == event]


# ------------------------------------------------------------------------------------------- happy path


async def test_valid_post_acks_204_and_submits_one_parsed_event(serve: Serve) -> None:
    sink = RecordingSink()
    _, client = await serve(sink)
    r = await post(client, frame())
    assert r.status_code == 204 and r.content == b""
    assert len(sink.events) == 1
    ev = sink.events[0]
    assert isinstance(ev, KakaoEvent) and ev.source == "webhook" and ev.type == "MESSAGE_CREATE"
    assert type(ev.message_id) is int and ev.message_id == MSG_ID  # exact int64, never a float
    assert ev.event_key == f"id:{MSG_ID}"
    assert (ev.callback_token, ev.bot_user_key, ev.content) == (CALLBACK_TOKEN, BOT_USER_KEY, "안녕하세요")


async def test_received_at_is_the_clock_at_arrival_and_slow_acks_warn(serve: Serve, logs: Logged) -> None:
    ticks = itertools.count(100.0, 1.0)  # every clock() read advances 1 s
    sink = RecordingSink()
    _, client = await serve(sink, clock=lambda: next(ticks))
    assert (await post(client, frame())).status_code == 204
    assert sink.events[0].received_at == 100.0  # first read, before the body is read/parsed
    (event, level, fields), = [x for x in logs if x[0] == "wh.ack"]
    assert level == logging.WARNING and fields["latency_ms"] == 1000.0  # > 0.8 s is flagged
    assert fields["outcome"] == "accepted" and fields["status"] == 204


async def test_duplicate_post_is_still_acked_and_dedup_is_left_to_the_sink(serve: Serve, logs: Logged) -> None:
    sink = RecordingSink()
    _, client = await serve(sink)
    first, second = await post(client, frame()), await post(client, frame())
    assert (first.status_code, second.status_code) == (204, 204)
    assert sink.results == [True, False]  # the sink saw both; the second was its duplicate
    assert [f["outcome"] for f in fields_of(logs, "wh.ack")] == ["accepted", "duplicate"]


# --------------------------------------------------------------------------------------- ack latency


@pytest.mark.parametrize("kind", ["sink_schedules_3s_of_work", "submit_itself_takes_3s"])
async def test_ack_is_sent_within_1s_whatever_the_sink_does(serve: Serve, kind: str) -> None:
    sink: RecordingSink = SchedulingSink(3.0) if kind == "sink_schedules_3s_of_work" else SlowSink(3.0)
    app, client = await serve(sink)
    t0 = time.perf_counter()
    r = await post(client, frame())
    elapsed = time.perf_counter() - t0
    assert r.status_code == 204
    assert elapsed < 1.0, f"ack took {elapsed:.3f}s"
    if isinstance(sink, SchedulingSink):
        assert len(sink.events) == 1 and not sink.work[0].done()  # processing continues after the ack
    else:
        assert app.state.webhook.inflight == 1  # backgrounded, not cancelled


async def test_slow_submit_finishes_in_the_background_and_is_not_lost(serve: Serve, logs: Logged) -> None:
    sink = GatedSink()
    app, client = await serve(sink)
    t0 = time.perf_counter()
    r = await post(client, frame())
    assert r.status_code == 204 and time.perf_counter() - t0 < 1.0
    assert sink.started == 1 and sink.events == []
    assert (await client.get("/healthz")).json() == {"ok": True, "inflight": 1}
    sink.release.set()
    assert await app.state.webhook.drain(2.0) == 0
    assert [e.message_id for e in sink.events] == [MSG_ID]
    assert (await client.get("/healthz")).json() == {"ok": True, "inflight": 0}
    assert [f["outcome"] for f in fields_of(logs, "wh.ack")] == ["backgrounded"]
    assert [f["outcome"] for f in fields_of(logs, "wh.submit_late")] == ["accepted"]


async def test_background_submit_failure_is_logged_never_raised(serve: Serve, logs: Logged) -> None:
    sink = GatedSink(fail=True)
    app, client = await serve(sink)
    assert (await post(client, frame())).status_code == 204
    sink.release.set()
    assert await app.state.webhook.drain(2.0) == 0
    late = [(lvl, f["outcome"], f["error"]) for e, lvl, f in logs if e == "wh.submit_late"]
    assert late == [(logging.ERROR, "error", "RuntimeError")]
    assert app.state.webhook.inflight == 0


async def test_a_cancelled_request_never_cancels_the_submit(serve: Serve, logs: Logged) -> None:
    sink = GatedSink()
    app, _ = await serve(sink)
    event = fake_parse_dispatch(frame(), source="webhook", received_at=0.0)
    request_side = asyncio.create_task(app.state.webhook.submit(event, started_at=0.0))
    await asyncio.sleep(0.05)
    request_side.cancel()  # e.g. the server cancels the request handler
    with pytest.raises(asyncio.CancelledError):
        await request_side
    assert app.state.webhook.inflight == 1
    sink.release.set()
    assert await app.state.webhook.drain(2.0) == 0
    assert [e.message_id for e in sink.events] == [MSG_ID]
    assert [f["outcome"] for f in fields_of(logs, "wh.submit_late")] == ["accepted"]


async def test_twenty_concurrent_posts_all_ack_within_1s(serve: Serve) -> None:
    sink = SlowSink(0.3)  # slow-ish but inside the 0.5 s bounded wait
    _, client = await serve(sink)
    t0 = time.perf_counter()
    responses = await asyncio.gather(*(post(client, frame(MSG_ID + i)) for i in range(20)))
    elapsed = time.perf_counter() - t0
    assert [r.status_code for r in responses] == [204] * 20
    assert elapsed < 1.0, f"20 concurrent acks took {elapsed:.3f}s"
    assert sorted(e.message_id for e in sink.events) == [MSG_ID + i for i in range(20)]


async def test_sink_exception_is_logged_and_still_acked(serve: Serve, logs: Logged) -> None:
    _, client = await serve(BrokenSink())
    assert (await post(client, frame())).status_code == 204
    errors = [(lvl, f["error"]) for e, lvl, f in logs if e == "wh.submit_error"]
    assert errors == [(logging.ERROR, "RuntimeError")]
    assert [f["outcome"] for f in fields_of(logs, "wh.ack")] == ["error"]


class SyncRaisingSink:
    def submit(self, event: KakaoEvent) -> bool:
        raise TypeError("submit is not a coroutine function")


class NotAwaitableSink:
    def submit(self, event: KakaoEvent) -> bool:
        return True


@pytest.mark.parametrize("sink", [SyncRaisingSink(), NotAwaitableSink()], ids=["raises_sync", "not_awaitable"])
async def test_non_conforming_sink_never_turns_into_a_500(serve: Serve, logs: Logged, sink: Any) -> None:
    _, client = await serve(cast(EventSink, sink))
    assert (await post(client, frame())).status_code == 204
    assert [f["error"] for f in fields_of(logs, "wh.submit_error")] == ["TypeError"]
    assert [f["outcome"] for f in fields_of(logs, "wh.ack")] == ["error"]


# ----------------------------------------------------------------------------------- custom headers


@pytest.mark.parametrize(
    "sent",
    [
        {},
        {k: HEADERS[k] for k in ("X-Kakao-Secret-1", "X-Kakao-Secret-2")},
        {**HEADERS, "X-Kakao-Secret-2": "bravo-22X"},
        {**HEADERS, "X-Kakao-Secret-3": "charlie-333-and-more"},
        {**HEADERS, "X-Kakao-Secret-1": ""},
        {"X-Other": "alpha-111"},
    ],
    ids=["none", "third_missing", "one_wrong", "longer_value", "empty_value", "wrong_name"],
)
async def test_missing_or_wrong_custom_header_is_401_and_not_submitted(serve: Serve, logs: Logged,
                                                                       sent: dict[str, str]) -> None:
    sink = RecordingSink()
    _, client = await serve(sink, WebhookSettings(path=PATH, required_headers=dict(HEADERS)))
    r = await post(client, frame(), headers=sent)
    assert r.status_code == 401 and r.content == b""
    assert sink.events == []
    assert [f["reason"] for f in fields_of(logs, "wh.reject")] == ["header"]


async def test_all_three_custom_headers_pass_case_insensitively(serve: Serve) -> None:
    sink = RecordingSink()
    _, client = await serve(sink, WebhookSettings(path=PATH, required_headers=dict(HEADERS)))
    assert (await post(client, frame(), headers=HEADERS)).status_code == 204
    lower = {k.lower(): v for k, v in HEADERS.items()}
    assert (await post(client, frame(MSG_ID + 1), headers=lower)).status_code == 204
    assert len(sink.events) == 2


async def test_headers_are_checked_before_the_body_is_read(serve: Serve) -> None:
    sink = RecordingSink()
    _, client = await serve(sink, WebhookSettings(path=PATH, required_headers=dict(HEADERS)))
    huge = b"x" * (300 * 1024)
    assert (await post(client, huge)).status_code == 401  # unauthenticated: 401, not 413
    assert (await post(client, huge, headers=HEADERS)).status_code == 413


@pytest.mark.parametrize(
    "settings, needle",
    [
        (WebhookSettings(path=PATH, required_headers={f"X-H{i}": "v" for i in range(4)}), "WEBHOOK_HEADERS"),
        (WebhookSettings(path=PATH, required_headers={"Bad Header": "v"}), "WEBHOOK_HEADERS"),
        (WebhookSettings(path=PATH, required_headers={"X-H": "   "}), "WEBHOOK_HEADERS"),
        (WebhookSettings(path=PATH, required_headers={"X-H": "topsecret", "x-h": "topsecret2"}), "WEBHOOK_HEADERS"),
        (WebhookSettings(path="kakao/webhook"), "WEBHOOK_PATH"),
        (WebhookSettings(path="/healthz"), "WEBHOOK_PATH"),
        (WebhookSettings(path=PATH, ack_status=500), "ack_status"),
        (WebhookSettings(path=PATH, max_body_bytes=0), "max_body_bytes"),
    ],
    ids=["four_headers", "bad_name", "blank_value", "duplicate_name", "relative_path", "health_path",
         "non_2xx_ack", "zero_limit"],
)
def test_misconfiguration_fails_fast_without_leaking_secrets(settings: WebhookSettings, needle: str) -> None:
    with pytest.raises(ValueError, match=needle) as info:
        create_webhook_app(settings, RecordingSink())
    assert "topsecret" not in str(info.value) and "s3cret" not in str(info.value)


# ------------------------------------------------------------------------------- junk, size, surface


@pytest.mark.parametrize(
    "raw",
    [
        b"{not json",
        b"",
        b"\xff\xfe\x00{",
        b"[1, 2, 3]",
        b'"just a string"',
        b"null",
        b"[" * 100_000,  # nesting bomb -> RecursionError, not ValueError
        b'{"op": 0, "t": "MESSAGE_CREATE", "d": {"id": 1' + b"0" * 5000 + b"}}",  # int beyond 4300 digits
    ],
    ids=["broken", "empty", "bad_utf", "array", "string", "null", "nesting_bomb", "huge_int"],
)
async def test_invalid_json_is_acked_and_dropped(serve: Serve, logs: Logged, raw: bytes) -> None:
    sink = RecordingSink()
    _, client = await serve(sink)
    r = await post(client, raw)
    assert r.status_code == 204 and r.content == b""
    assert sink.events == []
    assert [f["reason"] for f in fields_of(logs, "wh.reject")] in (["invalid_json"], ["not_object"])


@pytest.mark.parametrize(
    "body",
    [{"op": 0, "t": "UNKNOWN_EVENT", "d": {}}, {"op": 0, "t": "MESSAGE_CREATE"}, {"hello": "world"},
     {"op": 0, "t": "MESSAGE_CREATE", "d": {**frame()["d"], "id": 1.5}}],
    ids=["unknown_type", "missing_d", "not_a_dispatch", "float_id"],
)
async def test_unusable_event_is_acked_and_dropped(serve: Serve, logs: Logged, body: dict[str, Any]) -> None:
    sink = RecordingSink()
    _, client = await serve(sink)
    assert (await post(client, body)).status_code == 204
    assert sink.events == []
    (reject,) = fields_of(logs, "wh.reject")
    assert reject["reason"] == "parse_error" and reject["keys"] == sorted(body)


@pytest.mark.parametrize("user", [None, ""])
async def test_message_without_bot_user_key_is_acked_and_dropped(serve: Serve, logs: Logged,
                                                                 user: str | None) -> None:
    body = frame(content="비밀 내용")
    if user is None:
        del body["d"]["botUserKey"]
    else:
        body["d"]["botUserKey"] = user
    sink = RecordingSink()
    _, client = await serve(sink)
    r = await post(client, body)
    assert r.status_code == 204 and r.content == b""  # acknowledged: Kakao must not retry it
    assert sink.events == []
    rejects = [(lvl, f) for e, lvl, f in logs if e == "wh.reject"]
    assert [(lvl, f["reason"], f["msg_id"]) for lvl, f in rejects] == [(logging.WARNING, "no_user", MSG_ID)]
    dumped = json.dumps(logs, ensure_ascii=False, default=str)
    assert "비밀 내용" not in dumped and CALLBACK_TOKEN not in dumped and "bgk_" not in dumped
    assert not fields_of(logs, "wh.ack")


async def test_parser_bug_is_logged_and_still_acked(serve: Serve, logs: Logged,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    def exploding_parser(*args: Any, **kwargs: Any) -> KakaoEvent:
        raise KeyError("botUserKey")

    monkeypatch.setattr(webhook_mod, "parse_dispatch", exploding_parser)
    sink = RecordingSink()
    _, client = await serve(sink)
    assert (await post(client, frame())).status_code == 204
    assert sink.events == []
    rejects = [(lvl, f["reason"], f["error"]) for e, lvl, f in logs if e == "wh.reject"]
    assert rejects == [(logging.ERROR, "parse_bug", "KeyError")]


async def test_bodies_over_the_limit_are_413(serve: Serve) -> None:
    sink = RecordingSink()
    _, client = await serve(sink)
    big = json.dumps({**frame(), "pad": "x" * (256 * 1024)}).encode()
    assert (await post(client, big)).status_code == 413  # rejected from Content-Length

    async def chunked() -> AsyncIterator[bytes]:  # no Content-Length: cut off while streaming
        for _ in range(40):
            yield b" " * 8192

    r = await client.post(PATH, content=chunked(), headers={"Content-Type": "application/json"})
    assert "content-length" not in r.request.headers and r.status_code == 413
    assert sink.events == []


async def call_asgi(app: FastAPI, parts: list[bytes | None],
                    headers: list[tuple[bytes, bytes]]) -> list[dict[str, Any]]:
    """Drive the ASGI app directly (things httpx cannot send); ``None`` = the client disconnected."""
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
             "scheme": "http", "path": PATH, "raw_path": PATH.encode(), "query_string": b"", "root_path": "",
             "headers": headers, "client": ("127.0.0.1", 1234), "server": ("127.0.0.1", 80)}
    pending, sent = list(parts), []

    async def receive() -> dict[str, Any]:
        part = pending.pop(0) if pending else None
        if part is None:
            return {"type": "http.disconnect"}
        return {"type": "http.request", "body": part, "more_body": bool(pending)}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    await app(scope, receive, send)
    return sent


async def test_client_disconnect_mid_body_is_not_submitted(serve: Serve, logs: Logged) -> None:
    sink = RecordingSink()
    app, _ = await serve(sink)
    sent = await call_asgi(app, [b'{"op": 0, "t": "MESS', None], [(b"content-type", b"application/json")])
    assert sent[0]["type"] == "http.response.start" and sent[0]["status"] == 400
    assert sink.events == []
    assert [f["reason"] for f in fields_of(logs, "wh.reject")] == ["disconnect"]


async def test_malformed_content_length_falls_back_to_the_streamed_size(serve: Serve) -> None:
    sink = RecordingSink()
    app, _ = await serve(sink, WebhookSettings(path=PATH, max_body_bytes=4096))
    raw = json.dumps(frame()).encode()
    sent = await call_asgi(app, [raw[:100], raw[100:]], [(b"content-length", b"12abc")])
    assert sent[0]["status"] == 204 and [e.message_id for e in sink.events] == [MSG_ID]
    sent = await call_asgi(app, [b" " * 4000, b" " * 200], [(b"content-length", b"\xc2\xb2")])
    assert sent[0]["status"] == 413


async def test_body_exactly_at_the_limit_is_accepted(serve: Serve) -> None:
    sink = RecordingSink()
    _, client = await serve(sink, WebhookSettings(path=PATH, max_body_bytes=4096))
    raw = json.dumps(frame()).encode()
    raw += b" " * (4096 - len(raw))
    assert (await post(client, raw)).status_code == 204
    assert (await post(client, raw + b" ")).status_code == 413
    assert len(sink.events) == 1


async def test_healthz_exposes_only_ok_and_inflight(serve: Serve) -> None:
    _, client = await serve(RecordingSink(), WebhookSettings(path=PATH, required_headers=dict(HEADERS)))
    r = await client.get("/healthz")  # no custom headers needed
    assert r.status_code == 200 and r.json() == {"ok": True, "inflight": 0}


@pytest.mark.parametrize(
    "method, path, status",
    [("GET", "/docs", 404), ("GET", "/redoc", 404), ("GET", "/openapi.json", 404), ("GET", PATH, 405),
     ("POST", PATH + "/", 404), ("POST", "/kakao/webhook", 404)],
)
async def test_nothing_else_is_exposed(serve: Serve, method: str, path: str, status: int) -> None:
    sink = RecordingSink()
    _, client = await serve(sink)
    r = await client.request(method, path, content=json.dumps(frame()).encode())
    assert r.status_code == status
    assert sink.events == []


# ---------------------------------------------------------------------------------------- logging


async def test_logs_never_carry_tokens_user_keys_header_values_or_the_path(serve: Serve, logs: Logged) -> None:
    sink = RecordingSink()
    _, client = await serve(sink, WebhookSettings(path=PATH, required_headers=dict(HEADERS)))
    await post(client, frame(), headers=HEADERS)
    await post(client, frame(), headers={**HEADERS, "X-Kakao-Secret-1": "guess-1"})
    await post(client, b"{broken " + CALLBACK_TOKEN.encode(), headers=HEADERS)
    await post(client, {"op": 0, "t": "NOPE", "d": {"botUserKey": BOT_USER_KEY, "callbackToken": CALLBACK_TOKEN}},
               headers=HEADERS)
    dumped = json.dumps(logs, ensure_ascii=False, default=str)
    for secret in (CALLBACK_TOKEN, BOT_USER_KEY, "s3cret-segment", "guess-1", *HEADERS.values()):
        assert secret not in dumped
    (ack,) = fields_of(logs, "wh.ack")
    assert ack["user"] == user_hash(BOT_USER_KEY) and ack["msg_id"] == MSG_ID and ack["type"] == "MESSAGE_CREATE"
    assert [f["reason"] for f in fields_of(logs, "wh.reject")] == ["header", "invalid_json", "parse_error"]


async def test_a_failing_log_event_never_breaks_the_ack(serve: Serve, monkeypatch: pytest.MonkeyPatch,
                                                        caplog: pytest.LogCaptureFixture) -> None:
    def broken_log_event(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("log handler failed")

    monkeypatch.setattr(webhook_mod, "log_event", broken_log_event)
    caplog.set_level(logging.INFO, logger="trusted_action_agent")
    sink = RecordingSink()
    _, client = await serve(sink)
    assert (await post(client, frame())).status_code == 204
    assert len(sink.events) == 1
    acks = [r for r in caplog.records if getattr(r, "event", None) == "wh.ack"]
    assert len(acks) == 1 and acks[0].fields["outcome"] == "accepted"  # type: ignore[attr-defined]


async def test_missing_header_config_is_flagged_once_at_startup(logs: Logged) -> None:
    create_webhook_app(WebhookSettings(path=PATH), RecordingSink())
    create_webhook_app(WebhookSettings(path=PATH, required_headers=dict(HEADERS)), RecordingSink())
    configs = [(lvl, f["headers"]) for e, lvl, f in logs if e == "wh.config"]
    assert configs == [(logging.WARNING, 0), (logging.INFO, 3)]


# --------------------------------------------------------------------------------------- lifespan


async def test_lifespan_shutdown_lets_background_submits_finish(serve: Serve) -> None:
    sink = GatedSink()
    app, client = await serve(sink)
    async with app.router.lifespan_context(app):
        assert (await post(client, frame())).status_code == 204
        assert app.state.webhook.inflight == 1
        sink.release.set()
    assert [e.message_id for e in sink.events] == [MSG_ID]
    assert app.state.webhook.inflight == 0


async def test_lifespan_shutdown_cancels_stuck_submits_after_the_grace(serve: Serve, logs: Logged,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(webhook_mod, "DRAIN_TIMEOUT_S", 0.05)
    sink = GatedSink()  # never released
    app, client = await serve(sink)
    async with app.router.lifespan_context(app):
        assert (await post(client, frame())).status_code == 204
    assert app.state.webhook.inflight == 0
    assert [f["cancelled"] for f in fields_of(logs, "wh.drain")] == [1]
    assert [f["outcome"] for f in fields_of(logs, "wh.submit_late")] == ["cancelled"]


class ContentGatedSink(RecordingSink):
    """Blocks only the event whose content is "slow" until ``release`` is set."""

    def __init__(self) -> None:
        super().__init__()
        self.release = asyncio.Event()

    async def submit(self, event: KakaoEvent) -> bool:
        if event.content == "slow":
            await self.release.wait()
        return await super().submit(event)


async def test_served_by_uvicorn_over_a_real_local_socket() -> None:
    """Production path (uvicorn on 127.0.0.1, nothing leaves the machine): fast acks, an early 413
    leaves the keep-alive connection usable, and shutdown drains a blocked submit instead of dropping it."""
    sink = ContentGatedSink()
    app = create_webhook_app(WebhookSettings(path=PATH, required_headers=dict(HEADERS)), sink)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, lifespan="on", log_config=None,
                                           log_level="warning"))
    serving = asyncio.create_task(server.serve())
    try:
        async with asyncio.timeout(10):
            while not server.started:
                await asyncio.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", headers=HEADERS) as client:
            for body in (frame(), frame(MSG_ID + 1, content="slow")):
                t0 = time.perf_counter()
                assert (await post(client, body)).status_code == 204
                assert time.perf_counter() - t0 < 1.0
            assert (await post(client, b" " * (300 * 1024))).status_code == 413
            assert (await post(client, frame(MSG_ID + 2))).status_code == 204  # same connection still fine
            assert (await client.get("/healthz")).json() == {"ok": True, "inflight": 1}
    finally:
        asyncio.get_running_loop().call_later(0.2, sink.release.set)  # released during the shutdown drain
        server.should_exit = True
        await asyncio.wait_for(serving, 15)
    assert sorted(e.message_id for e in sink.events) == [MSG_ID, MSG_ID + 1, MSG_ID + 2]
    assert app.state.webhook.inflight == 0


# ---------------------------------------------------------------- integration (real kakao.events parser)


@pytest.mark.integration
async def test_real_parser_message_create_roundtrip(serve: Serve) -> None:
    body = frame()
    sink = RecordingSink()
    _, client = await serve(sink, clock=lambda: 4242.0)
    assert (await post(client, body)).status_code == 204
    (ev,) = sink.events
    assert ev.source == "webhook" and ev.type == "MESSAGE_CREATE" and ev.received_at == 4242.0
    assert type(ev.message_id) is int and ev.message_id == MSG_ID and ev.event_key == f"id:{MSG_ID}"
    assert (ev.callback_token, ev.bot_user_key, ev.content) == (CALLBACK_TOKEN, BOT_USER_KEY, "안녕하세요")
    assert ev.timestamp.tzinfo is not None


@pytest.mark.integration
async def test_real_parser_accepts_bare_payload_and_drops_unknown_type(serve: Serve) -> None:
    leave = {"botGroupKey": "bgk_" + "a" * 60, "timestamp": "2030-06-01T01:20:22Z", "type": "LEAVE"}
    sink = RecordingSink()
    _, client = await serve(sink)
    assert (await post(client, leave)).status_code == 204
    assert (await post(client, {"op": 0, "t": "NOT_A_TYPE", "d": {}})).status_code == 204
    (ev,) = sink.events
    assert ev.type == "LEAVE" and ev.callback_token is None and not ev.can_reply


@pytest.mark.integration
async def test_real_parser_message_with_blank_user_key_is_dropped(serve: Serve) -> None:
    body = frame()
    body["d"]["botUserKey"] = "   "
    sink = RecordingSink()
    _, client = await serve(sink)
    assert (await post(client, body)).status_code == 204
    assert sink.events == []
