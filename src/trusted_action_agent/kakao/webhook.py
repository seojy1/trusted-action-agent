"""Optional webhook receiver (FastAPI).

Behaviour (the Kakao bot webhook docs require: "answer 2xx within 1 s, before processing, no body"):
- POST ``settings.path`` (put a secret segment in it in production). Every entry of
  ``settings.required_headers`` (the <= 3 custom headers registered in the Kakao console) must match,
  compared with ``hmac.compare_digest`` (names case-insensitive, values byte-exact); any mismatch ->
  401 with an empty body, sink not called. Headers are checked before the body is read. An app without
  required headers accepts every POST; config.load_settings refuses that outside TEST_MODE.
- Body > ``max_body_bytes`` -> 413 (declared Content-Length first, then the streamed size).
- Invalid JSON, a non-object body, ``EventParseError`` (or any parser bug) -> ``ack_status`` anyway:
  acknowledge, log ``wh.reject``, drop, so Kakao never retries or suspends the webhook over junk. The
  same for a MESSAGE_CREATE without botUserKey (``reason="no_user"``): it cannot be tied to anyone's state.
- Otherwise ``parse_dispatch(body, source="webhook", received_at=<clock() when the request arrived>)``
  and ``sink.submit(event)``; dedup + enqueue happen in the sink (the Dispatcher, same EventSink as the
  gateway), which returns in ms. A duplicate (submit -> False) is still acknowledged.
- 1 s guarantee: submit runs as a task and the request waits for it at most ``SUBMIT_WAIT_S`` (0.5 s)
  - ``asyncio.wait`` with a timeout, i.e. ``wait_for`` without the cancellation. A slow submit is never
  cancelled half-way (that could lose an event after its dedup insert); it finishes in the background,
  strongly referenced, and its outcome is logged as ``wh.submit_late``.
- GET /healthz -> {"ok": true, "inflight": n} (n = submits not finished yet). Nothing else is exposed:
  no /docs, /redoc, /openapi.json, no trailing-slash redirects, FastAPI's OpenTelemetry hooks off (the
  body carries callback tokens and user text).
- Lifespan shutdown (uvicorn) waits up to ``DRAIN_TIMEOUT_S`` for backgrounded submits, then cancels.
  ``app.state.webhook`` exposes ``inflight`` and ``await drain(timeout_s)`` for app.py and tests.
- Logs never contain callback tokens, raw botUserKey, header values, the path or the body: ``wh.ack``
  (outcome, type, user hash, msg_id, latency_ms; WARNING above 0.8 s), ``wh.reject`` (reason, status,
  top-level key names only), ``wh.submit_error``, ``wh.submit_late``, ``wh.config``, ``wh.drain``.
- Misconfiguration fails fast with ValueError naming the env key (more than 3 headers, bad header
  name, empty value, path not starting with "/" or equal to /healthz, non-2xx ack_status).
- Never both gateway and webhook: app.py picks one by OpsSettings.event_mode.
"""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
import re
import time
from contextlib import aclosing, asynccontextmanager
from typing import Any, AsyncIterator, Literal

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from starlette.datastructures import Headers
from starlette.requests import ClientDisconnect

from trusted_action_agent.interfaces import (
    JSON,
    Clock,
    EventParseError,
    EventSink,
    KakaoEvent,
    WebhookSettings,
    is_userless_message,
    user_hash,
)
from trusted_action_agent.kakao.events import parse_dispatch
from trusted_action_agent.logging_setup import log_event

__all__ = ["create_webhook_app"]

logger = logging.getLogger(__name__)

MAX_CUSTOM_HEADERS = 3  # Kakao console: at most 3 custom webhook headers
SUBMIT_WAIT_S = 0.5  # longest the ack waits for sink.submit; the remainder runs in the background
SLOW_ACK_WARN_S = 0.8  # Kakao's limit is 1 s
DRAIN_TIMEOUT_S = 5.0  # lifespan shutdown grace for backgrounded submits
HEALTH_PATH = "/healthz"
_HEADER_NAME = re.compile(r"[!#$%&'*+.^_`|~0-9a-z-]+")  # RFC 9110 token (lower-cased)
# The body carries callback tokens and user text: never let auto-configured OpenTelemetry export it.
_NO_TELEMETRY: Any = {"tracing": False, "metrics": False, "logs": False, "operation_spans": False,
                      "auto_configure": False}

SubmitOutcome = Literal["accepted", "duplicate", "backgrounded", "error"]


def _log(event: str, msg: str = "", *, level: int = logging.INFO, **fields: Any) -> None:
    """``log_event`` that can never fail a request: if it raises (e.g. not built yet), emit the same
    record shape (``extra={"event", "fields"}``) on this module's logger instead."""
    try:
        log_event(logger, event, msg, level=level, **fields)
    except Exception:  # noqa: BLE001 - a log line must never cost the 1 s ack
        logger.log(level, msg or event, extra={"event": event, "fields": fields})


class _Submitter:
    """Runs ``sink.submit`` with a bounded wait and keeps every unfinished submit referenced."""

    def __init__(self, sink: EventSink, clock: Clock) -> None:
        self._sink = sink
        self._clock = clock
        self._tasks: set[asyncio.Future[bool]] = set()
        self._late: dict[asyncio.Future[bool], float] = {}  # backgrounded submit -> request start

    @property
    def inflight(self) -> int:
        return len(self._tasks)

    async def submit(self, event: KakaoEvent, *, started_at: float) -> SubmitOutcome:
        try:
            task: asyncio.Future[bool] = asyncio.ensure_future(self._sink.submit(event))
        except Exception as exc:  # submit() raised synchronously / returned a non-awaitable
            _log("wh.submit_error", level=logging.ERROR, error=type(exc).__name__)
            return "error"
        self._tasks.add(task)
        task.add_done_callback(self._on_done)
        try:
            done, _ = await asyncio.wait({task}, timeout=SUBMIT_WAIT_S)
        except asyncio.CancelledError:  # request cancelled: the submit keeps running
            if not task.done():  # (a done task's callback may already have run: nothing to track)
                self._late[task] = started_at
            raise
        if not done:
            self._late[task] = started_at
            return "backgrounded"
        exc = None if task.cancelled() else task.exception()
        if task.cancelled() or exc is not None:
            _log("wh.submit_error", level=logging.ERROR,
                 error="cancelled" if exc is None else type(exc).__name__)
            return "error"
        return "accepted" if task.result() else "duplicate"

    def _on_done(self, task: asyncio.Future[bool]) -> None:
        self._tasks.discard(task)
        started_at = self._late.pop(task, None)
        exc = None if task.cancelled() else task.exception()  # always retrieve the exception
        if started_at is None:  # finished within the wait: the request path already logged it
            return
        latency_ms = round((self._clock() - started_at) * 1000.0, 1)
        if task.cancelled():
            _log("wh.submit_late", level=logging.WARNING, outcome="cancelled", latency_ms=latency_ms)
        elif exc is not None:
            _log("wh.submit_late", level=logging.ERROR, outcome="error", error=type(exc).__name__,
                 latency_ms=latency_ms)
        else:
            _log("wh.submit_late", level=logging.WARNING,
                 outcome="accepted" if task.result() else "duplicate", latency_ms=latency_ms)

    async def drain(self, timeout_s: float) -> int:
        """Wait up to ``timeout_s`` for unfinished submits, cancel the rest; return how many were cancelled."""
        if not self._tasks:
            return 0
        _, pending = await asyncio.wait(set(self._tasks), timeout=max(0.0, timeout_s))
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.wait(pending, timeout=1.0)
        return len(pending)


def _required_headers(configured: dict[str, str]) -> list[tuple[str, bytes]]:
    """Validate the configured custom headers -> [(lower-case name, expected value bytes)]."""
    if len(configured) > MAX_CUSTOM_HEADERS:
        raise ValueError(f"WEBHOOK_HEADERS: Kakao allows at most {MAX_CUSTOM_HEADERS} custom headers, "
                         f"got {len(configured)}")
    out: list[tuple[str, bytes]] = []
    for name, value in configured.items():
        key = name.strip().lower()
        if not _HEADER_NAME.fullmatch(key):
            raise ValueError(f"WEBHOOK_HEADERS: invalid header name {name!r}")
        if any(key == seen for seen, _ in out):
            raise ValueError(f"WEBHOOK_HEADERS: duplicate header {name!r}")
        expected = (value or "").strip()  # surrounding whitespace is never part of a header value
        if not expected:
            raise ValueError(f"WEBHOOK_HEADERS: empty value for header {name!r}")
        out.append((key, expected.encode("utf-8")))
    return out


def _headers_match(headers: Headers, required: list[tuple[str, bytes]]) -> bool:
    ok = True
    for name, expected in required:  # evaluate every header: no early exit
        got = headers.get(name)  # Starlette decodes header bytes as latin-1 -> encode back = raw bytes
        ok &= got is not None and hmac.compare_digest(got.encode("latin-1"), expected)
    return ok


async def _read_body(request: Request, limit: int) -> bytes | None:
    """The request body, or None when it is larger than ``limit`` bytes."""
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            if int(declared) > limit:
                return None
        except ValueError:
            pass  # malformed header: the streamed size check below still applies
    chunks: list[bytes] = []
    size = 0
    async with aclosing(request.stream()) as stream:
        async for chunk in stream:
            size += len(chunk)
            if size > limit:
                return None
            chunks.append(chunk)
    return b"".join(chunks)


def _shape(payload: JSON) -> JSON:
    """Loggable description of an unusable body: top-level key names and ``t`` only, never values."""
    t = payload.get("t", payload.get("type"))
    return {"keys": sorted(str(k)[:24] for k in list(payload)[:8]), "t": t[:32] if isinstance(t, str) else None}


def _parse(body: bytes, *, received_at: float, ack_status: int) -> KakaoEvent | None:
    """Body -> KakaoEvent, or None (logged) when the body is not a usable DISPATCH."""
    try:
        payload = json.loads(body)  # ints stay exact Python ints (int64 ids never pass through float)
    except (ValueError, RecursionError):  # bad JSON / bad UTF-8 / huge int literal / nesting bomb
        _log("wh.reject", level=logging.WARNING, reason="invalid_json", status=ack_status, bytes=len(body))
        return None
    if not isinstance(payload, dict):
        _log("wh.reject", level=logging.WARNING, reason="not_object", status=ack_status,
             kind=type(payload).__name__)
        return None
    try:
        return parse_dispatch(payload, source="webhook", received_at=received_at)
    except EventParseError:
        _log("wh.reject", level=logging.WARNING, reason="parse_error", status=ack_status, **_shape(payload))
    except Exception as exc:  # parser bug: still ack (Kakao must not retry/suspend), fix offline
        _log("wh.reject", level=logging.ERROR, reason="parse_bug", status=ack_status,
             error=type(exc).__name__, **_shape(payload))
    return None


def create_webhook_app(settings: WebhookSettings, sink: EventSink, *, clock: Clock = time.monotonic) -> FastAPI:
    """FastAPI app that acknowledges Kakao webhook POSTs within 1 s and hands events to ``sink``."""
    if not settings.path.startswith("/") or settings.path.rstrip("/") == HEALTH_PATH:
        raise ValueError("WEBHOOK_PATH must start with '/' and must not be /healthz")
    if not 200 <= settings.ack_status <= 299:
        raise ValueError("webhook ack_status must be 2xx (Kakao requires a 2xx ack)")
    if settings.max_body_bytes <= 0:
        raise ValueError("webhook max_body_bytes must be > 0")
    required = _required_headers(settings.required_headers)
    ack_status = settings.ack_status
    limit = settings.max_body_bytes
    submitter = _Submitter(sink, clock)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        cancelled = await submitter.drain(DRAIN_TIMEOUT_S)
        if cancelled:
            _log("wh.drain", level=logging.WARNING, cancelled=cancelled)

    app = FastAPI(title="trusted-action-agent webhook", docs_url=None, redoc_url=None, openapi_url=None,
                  redirect_slashes=False, lifespan=lifespan, telemetry=_NO_TELEMETRY)
    app.state.webhook = submitter
    _log("wh.config", "" if required else "no custom header verification: any POST is accepted (TEST_MODE only)",
         level=logging.INFO if required else logging.WARNING, headers=len(required),
         max_body_bytes=limit, ack_status=ack_status)

    @app.post(settings.path, include_in_schema=False)
    async def kakao_webhook(request: Request) -> Response:
        started_at = clock()
        if required and not _headers_match(request.headers, required):
            _log("wh.reject", level=logging.WARNING, reason="header", status=401)
            return Response(status_code=401)
        try:
            body = await _read_body(request, limit)
        except ClientDisconnect:
            _log("wh.reject", level=logging.WARNING, reason="disconnect", status=400)
            return Response(status_code=400)
        if body is None:
            _log("wh.reject", level=logging.WARNING, reason="too_large", status=413, limit=limit)
            return Response(status_code=413)
        event = _parse(body, received_at=started_at, ack_status=ack_status)
        if event is None:
            return Response(status_code=ack_status)
        if is_userless_message(event):
            _log("wh.reject", level=logging.WARNING, reason="no_user", status=ack_status, msg_id=event.message_id)
            return Response(status_code=ack_status)
        outcome = await submitter.submit(event, started_at=started_at)
        latency_s = clock() - started_at
        _log("wh.ack", level=logging.WARNING if latency_s > SLOW_ACK_WARN_S else logging.INFO,
             status=ack_status, outcome=outcome, type=event.type,
             user=user_hash(event.bot_user_key) if event.bot_user_key else None,
             msg_id=event.message_id, latency_ms=round(latency_s * 1000.0, 1))
        return Response(status_code=ack_status)

    @app.get(HEALTH_PATH, include_in_schema=False)
    async def healthz() -> JSONResponse:
        return JSONResponse({"ok": True, "inflight": submitter.inflight})

    return app
