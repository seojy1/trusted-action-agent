"""Message callback API client (POST /v1/bot/callback).

Behaviour:
- Headers: Authorization: KakaoAK {bot_token}; X-Bot-Callback-Token: {token}; Content-Type JSON.
- Body: {"skillResponse": <sr>}.
- 200 -> parse {totalCount, sendCount, errorCount}. errorCount > 0 -> ok=False, class "partial",
  and NO resend (the token is consumed; a second call would get -881). A 2xx without all three counts
  (the callback API reference marks them required) -> class "unverified": logged as a warning, ok=True
  (it most likely landed and the token is spent), never resent.
- 400 with Kakao code -> classify (-877 not_friend, -881 expired_token, -878 invalid_bubble, -876 key_error,
  -880 bot_not_in_room, -870 message_api_error (+extras), -873 invalid_bot, -879 notifications_off,
  -2/-871/-872/-874/-875 bot_api_error, -401 ip_mismatch). Only -878 (bubble format) with
  ``degrade_on_invalid_bubble`` sends ``plain_fallback(sr)`` ONCE, then stops: no other error is fixed
  by a different body (-873 bot setup, -879 the room's notification setting, auth, keys, token).
- Network error / timeout / 5xx -> retry up to ``max_attempts`` with ``retry_backoff_s`` but never past
  ``deadline``; same token (request did not land). Never retry after any 2xx.
- All exceptions are caught; the method never raises. Latency and attempts are recorded in the result.

Details decided here (Kakao bot API error-code and app-settings docs):
- ``-1`` (HTTP 400, "봇 메타 서버 내부 오류", docs: retry later) and HTTP 429 are treated as
  ``server_error`` (retryable). Retrying with the same single-use token can never deliver twice: if an
  earlier attempt did land, the retry gets -881 (logged as ``callback.maybe_delivered``).
- The plain-text downgrade is tried for -878 only (error-code docs: "말풍선이 유효하지 않은 경우"); an HTTP 400
  without a known code is final like the others. A skill response that fails
  ``validate_skill_response`` is downgraded before the first request.
- ``CallbackResult.degraded`` is True only when the plain-text body is what finally landed (2xx).
- Each attempt is bounded by ``min(timeout_s, deadline - now)`` (httpx timeout + an asyncio timeout,
  because ASGI/mock transports ignore httpx timeouts). Cancellation is never swallowed.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

import httpx

from trusted_action_agent.interfaces import (
    CALLBACK_RETRYABLE,
    JSON,
    CallbackErrorClass,
    CallbackResult,
    CallbackSettings,
    Clock,
)
from trusted_action_agent.kakao.skill import plain_fallback, validate_skill_response
from trusted_action_agent.logging_setup import log_event

__all__ = ["KakaoCallbackClient", "classify_callback_response", "CALLBACK_PATH"]

_logger = logging.getLogger("trusted_action_agent.kakao.callback")

CALLBACK_PATH = "/v1/bot/callback"
_KAKAO_CODES: dict[int, CallbackErrorClass] = {
    -877: "not_friend",
    -881: "expired_token",
    -878: "invalid_bubble",
    -876: "key_error",
    -880: "bot_not_in_room",
    -870: "message_api_error",
    -873: "invalid_bot",  # bot invalid / app link broken: nothing can be delivered until fixed
    -879: "notifications_off",  # the room turned "알림메시지 받기" off: a different body cannot help
    -2: "bot_api_error",  # help/command API body format (not expected from the callback API)
    -871: "bot_api_error",  # help API
    -872: "bot_api_error",  # command API
    -874: "bot_api_error",  # more than 30 commands
    -875: "bot_api_error",  # duplicate command
    -1: "server_error",  # bot meta server internal error -> "잠시 후 재시도"
}
_ALERT_CLASSES = frozenset({"ip_mismatch", "key_error", "not_friend", "bot_not_in_room", "message_api_error",
                            "invalid_bot", "bot_api_error"})
_COUNT_FIELDS = ("totalCount", "sendCount", "errorCount")
#: classes that mean "the request landed" (2xx): never resent
_LANDED = frozenset({"ok", "unverified", "partial"})


def _emit(event: str, msg: str = "", *, level: int = logging.INFO, **fields: Any) -> None:
    """``log_event``; if it fails, the same record shape via plain logging (logging never breaks a send)."""
    try:
        log_event(_logger, event, msg, level=level, **fields)
    except Exception:
        _logger.log(level, msg or event, extra={"event": event, "fields": fields})


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return None
    return None


def classify_callback_response(status: int, body: Any) -> tuple[CallbackErrorClass, int | None, str | None, JSON | None]:
    """(error_class, kakao_code, kakao_msg, extras) for an HTTP status + parsed/unparsed body."""
    data = body if isinstance(body, dict) else {}
    code = _as_int(data.get("code"))
    raw_msg = data.get("msg") or data.get("message") or (body if isinstance(body, str) else None)
    msg = (str(raw_msg).strip()[:300] if raw_msg else "") or None
    extras = data.get("extras") if isinstance(data.get("extras"), dict) else None
    if 200 <= status < 300:
        errors = _as_int(data.get("errorCount")) or 0
        total, sent = _as_int(data.get("totalCount")), _as_int(data.get("sendCount"))
        if errors > 0 or (total is not None and sent is not None and sent < total):
            return "partial", code, msg, extras
        if any(_as_int(data.get(name)) is None for name in _COUNT_FIELDS):
            return "unverified", code, msg, extras  # 2xx but no delivery counts: cannot confirm
        return "ok", code, msg, extras
    if code in _KAKAO_CODES:
        return _KAKAO_CODES[code], code, msg, extras
    if (code == -401 or status == 401) and "ip mismatch" in (msg or "").lower():
        return "ip_mismatch", code, msg, extras
    if status == 429 or status >= 500:
        return "server_error", code, msg, extras
    return "client_error", code, msg, extras


@dataclass(slots=True)
class _Attempt:
    error_class: CallbackErrorClass
    http_status: int | None = None
    kakao_code: int | None = None
    kakao_msg: str | None = None
    extras: JSON | None = None
    total_count: int = 0
    send_count: int = 0
    error_count: int = 0


class KakaoCallbackClient:
    """Implements interfaces.CallbackSender."""

    def __init__(
        self,
        settings: CallbackSettings,
        http: httpx.AsyncClient,
        *,
        clock: Clock = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.settings = settings
        self.http = http
        self.clock = clock
        self.sleep = sleep
        self._url = settings.api_base.rstrip("/") + CALLBACK_PATH

    async def send(self, callback_token: str, skill_response: JSON, *, deadline: float) -> CallbackResult:
        start = self.clock()
        token = callback_token.strip() if isinstance(callback_token, str) else ""
        if not token:
            return self._finish(start, _Attempt("no_token"), attempts=0, degraded=False)
        if start >= deadline:
            return self._finish(start, _Attempt("deadline"), attempts=0, degraded=False)

        body, degraded = self._prepare(skill_response)
        attempts = retryable_failures = 0
        last = _Attempt("deadline")
        while True:
            remaining = deadline - self.clock()
            if remaining <= 0:
                break
            attempts += 1
            last = await self._post(token, body, min(self.settings.timeout_s, remaining))
            if last.error_class in _LANDED:
                break
            if last.error_class == "expired_token" and retryable_failures:
                _emit("callback.maybe_delivered", "token consumed by an earlier ambiguous attempt",
                      level=logging.WARNING, attempts=attempts)
            if last.error_class in CALLBACK_RETRYABLE:
                retryable_failures += 1
                delay = self._backoff(retryable_failures)
                if retryable_failures >= max(1, self.settings.max_attempts) or self.clock() + delay >= deadline:
                    break
                _emit("callback.retry", level=logging.INFO, error_class=last.error_class,
                      status=last.http_status, attempt=attempts, delay_s=delay)
                if delay > 0:
                    await self.sleep(delay)
                continue
            if self._degradable(last) and not degraded:
                fallback = self._fallback(skill_response)
                if fallback is not None and fallback != body:
                    _emit("callback.degrade", "retrying once as plain text", level=logging.WARNING,
                          error_class=last.error_class, code=last.kakao_code)
                    body, degraded = fallback, True
                    continue
            break
        return self._finish(start, last, attempts=attempts, degraded=degraded)

    # -- internals -------------------------------------------------------------------------------

    def _prepare(self, skill_response: JSON) -> tuple[JSON, bool]:
        """Downgrade a response that would be rejected anyway, before the first request."""
        try:
            problems = validate_skill_response(skill_response)
        except Exception as exc:  # pragma: no cover - the validator never raises on dicts
            problems = [f"validator error: {type(exc).__name__}"]
        if not problems:
            return skill_response, False
        _emit("callback.invalid_skill_response", level=logging.WARNING, problems=problems[:5])
        if self.settings.degrade_on_invalid_bubble:
            fallback = self._fallback(skill_response)
            if fallback is not None:
                return fallback, True
        return skill_response, False

    @staticmethod
    def _fallback(skill_response: JSON) -> JSON | None:
        try:
            return plain_fallback(skill_response)
        except Exception as exc:  # pragma: no cover - plain_fallback tolerates any dict
            _emit("callback.fallback_error", level=logging.ERROR, error=type(exc).__name__)
            return None

    def _degradable(self, attempt: _Attempt) -> bool:
        return self.settings.degrade_on_invalid_bubble and attempt.error_class == "invalid_bubble"

    def _backoff(self, failures: int) -> float:
        delays = self.settings.retry_backoff_s
        return float(delays[min(failures, len(delays)) - 1]) if delays else 0.0

    async def _post(self, token: str, skill_response: JSON, timeout: float) -> _Attempt:
        try:
            content = json.dumps(
                {"skillResponse": skill_response}, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            ).encode("utf-8")
        except (TypeError, ValueError, RecursionError) as exc:
            return _Attempt("client_error", kakao_msg=f"unserialisable skillResponse ({type(exc).__name__})")
        headers = {
            "Authorization": f"KakaoAK {self.settings.bot_token.strip()}",
            "X-Bot-Callback-Token": token,
            "Content-Type": "application/json",
        }
        http_timeout = httpx.Timeout(timeout, connect=min(self.settings.connect_timeout_s, timeout))
        try:
            async with asyncio.timeout(timeout):
                response = await self.http.post(self._url, content=content, headers=headers, timeout=http_timeout)
        except (TimeoutError, httpx.TimeoutException):
            return _Attempt("timeout")
        except httpx.LocalProtocolError as exc:  # e.g. an illegal header value: a retry cannot help
            return _Attempt("client_error", kakao_msg=f"local protocol error ({type(exc).__name__})")
        except httpx.TransportError as exc:
            return _Attempt("network", kakao_msg=type(exc).__name__)
        except Exception as exc:  # e.g. the shared client was already closed; never raise
            return _Attempt("client_error", kakao_msg=f"request failed ({type(exc).__name__})")
        try:
            parsed: Any = response.json()
        except Exception:
            parsed = response.text[:500]
        error_class, code, msg, extras = classify_callback_response(response.status_code, parsed)
        counts = parsed if isinstance(parsed, dict) else {}
        return _Attempt(
            error_class,
            http_status=response.status_code,
            kakao_code=code,
            kakao_msg=msg,
            extras=extras,
            total_count=_as_int(counts.get("totalCount")) or 0,
            send_count=_as_int(counts.get("sendCount")) or 0,
            error_count=_as_int(counts.get("errorCount")) or 0,
        )

    def _finish(self, start: float, attempt: _Attempt, *, attempts: int, degraded: bool) -> CallbackResult:
        landed = attempt.error_class in _LANDED
        result = CallbackResult(
            ok=attempt.error_class in ("ok", "unverified"),
            error_class=attempt.error_class,
            http_status=attempt.http_status,
            kakao_code=attempt.kakao_code,
            kakao_msg=attempt.kakao_msg,
            extras=attempt.extras,
            total_count=attempt.total_count,
            send_count=attempt.send_count,
            error_count=attempt.error_count,
            attempts=attempts,
            degraded=degraded and landed,
            latency_ms=round(max(0.0, self.clock() - start) * 1000.0, 1),
        )
        fields = {
            "error_class": result.error_class, "status": result.http_status, "code": result.kakao_code,
            "attempts": result.attempts, "degraded": result.degraded, "latency_ms": result.latency_ms,
        }
        if result.error_class == "unverified":
            _emit("callback.unverified", "2xx without delivery counts; treated as delivered, not resent",
                  level=logging.WARNING, body=(result.kakao_msg or "")[:120], **fields)
        elif result.ok:
            _emit("callback.ok", level=logging.INFO, **fields)
        else:
            level = logging.ERROR if result.error_class in _ALERT_CLASSES else logging.WARNING
            _emit("callback.fail", result.kakao_msg or "", level=level, extras=result.extras,
                  error_count=result.error_count, **fields)
        return result
