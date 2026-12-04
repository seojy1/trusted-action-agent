"""httpx client for the action server.

- URL = settings.base_url + endpoint.path with {path_params} substituted (percent-encoded; empty, ".",
  ".." and values containing "/" or "\\" are rejected so a value can never reach another path, even on
  servers that decode %2F before routing); query params from args
  (lists repeat the key, booleans "true"/"false"); JSON body from the body params (+ injected body
  fields), serialised with sorted keys so a retried WRITE sends byte-identical JSON. Args that belong
  to no list are not sent; an injected field that no list declares goes to the query for
  GET/HEAD/DELETE/OPTIONS and to the body otherwise. A raw (non-object) body is args["body"].
- Headers: Accept: application/json; settings.api_key_header: api_key (if set); customer_ref_header:
  ctx.customer_ref when endpoint.requires_customer_ref; idempotency_header: ctx.idempotency_key for
  every WRITE and every endpoint with requires_idempotency_key. A WRITE without ctx.idempotency_key ->
  ActionResult(ok=False, error_code="idempotency_key_missing") WITHOUT sending (WRITE runs only via
  the confirmation flow); a READ that demands a key gets a fresh one per call. injected_fields are
  applied here as well ("const:" again, "ctx:*" from ActionContext, "settings:api_key", "header:<Name>"
  keys -> headers).
- Timeout per attempt: min(settings.timeout_s, ctx.deadline - now - 1 s) as httpx timeouts AND a hard
  asyncio.timeout (httpx timeouts are per phase and ASGI transports ignore them). Less than 0.5 s
  left -> error_code "deadline" without sending. READ: retried settings.read_retries times after
  0.5 s on network/timeout/connect_failed/5xx. WRITE: never retried here.
- No connection (httpx ConnectError / ConnectTimeout / PoolTimeout: refused, DNS, TLS handshake, no free
  pool slot) -> "connect_failed": the request never left, so a WRITE is certainly not processed. Every
  other transport error -> "network", a timeout after connecting -> "timeout" (it may have been sent).
- Response: at most 1 MB is read. JSON parsed when content-type says json (or the body looks like
  JSON), else {"text": body[:max_response_chars]}. 2xx -> ok=True (a READ always: the model reads the
  body itself). A WRITE's 2xx fails only when its body says so explicitly (_body_failed; some APIs
  answer 200 {"success": false, ...}): a top-level "success" / "ok" false (False or "false"), no explicit
  true next to it, and no already-processed notice (_already_processed: a code / status / error.code such
  as DUPLICATE_REQUEST / ALREADY_PROCESSED / IDEMPOTENT_REPLAY, or "이미 처리된 요청" / "이미 접수" /
  "중복 요청" / "already processed" / "duplicate request" in a message - the request landed earlier; not
  "이미 접수가 마감되었습니다", and "이미 처리되었" / "이미 접수" not next to a cancel refusal).
  Status words, result codes and "error" members alone are never read as a failure: a success misread
  as one deletes the row, says "아직 접수되지 않았어요" and invites a repeat under a NEW idempotency key.
  Then ok=False, status 2xx, data = the whole body, error_code = error.code / code / errorCode /
  resultCode / status (else "FAILED"; a 5xx number -> "http_5xx", uncertain like an HTTP 5xx),
  error_message = the server message. Otherwise ok=False with
  error_code = body.error.code (also {"code"}, {"error": "<code>"}; FastAPI {"detail"} -> message;
  problem+json {"code", "title"/"detail"/"type"} -> code + detail/title, without "code" the last
  segment of a non-blank "type" URI) else "http_<status>", error_message = the server message, data = error.details. 429 -> error_code
  "RATE_LIMITED" (+ "retry_after_s=N" in error_message) and a client-side cool-down: calls within
  Retry-After (default 5 s, max 60 s) return RATE_LIMITED without a request, so a looping model cannot
  hammer the action server. ``replayed`` from Idempotent-Replayed, request_id from X-Request-Id.
- Circuit breaker: BREAKER_FAILURES consecutive network/timeout/connect_failed/5xx
  attempts open it for BREAKER_OPEN_S - calls then return error_code "circuit_open" without a request;
  after the window one trial call goes through (one more failure re-opens, any answer that is not
  network/timeout/connect_failed/5xx closes it). Protects the action server and keeps failing turns fast.
- Untrusted data (sanitize_untrusted): control / zero-width / bidi characters removed, our
  <action_server_data> wrapper tag neutralised, URLs whose host is not in settings.allowed_url_hosts
  (or a subdomain) replaced by "[링크 제거]", strings > 500 chars truncated, depth/list/key caps, and
  the longest lists halved (with a "…(+N more)" marker) until the JSON fits max_response_chars. The
  LLM sees it only via ActionResult.as_tool_content.
- Never raises (CancelledError aside): network errors -> "connect_failed"/"network"/"timeout", bugs ->
  "internal_error".
  Logs tool.call / tool.error with endpoint, status, code, attempts, latency and user_hash - never
  argument values (PII) or keys. Extra error codes: "deadline", "customer_ref_missing", "invalid_args",
  "circuit_open", "internal_error".
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import math
import re
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from trusted_action_agent.interfaces import (
    ActionContext, ActionResult, Clock, ResolvedCall, ToolKind, ToolsSettings, user_hash,
)
from trusted_action_agent.logging_setup import log_event
from trusted_action_agent.tools.openapi_loader import RAW_BODY_FLAG, parse_injection

__all__ = [
    "ActionClient", "sanitize_untrusted", "LINK_REMOVED", "MAX_STRING_CHARS", "MAX_RESPONSE_BYTES",
    "BREAKER_FAILURES", "BREAKER_OPEN_S",
]

LINK_REMOVED = "[링크 제거]"
MAX_STRING_CHARS = 500
MAX_RESPONSE_BYTES = 1_000_000
MAX_LIST_ITEMS = 100
MAX_DICT_KEYS = 100
MAX_DEPTH = 10
RETRY_DELAY_S = 0.5
MIN_ATTEMPT_S = 0.5
DEADLINE_MARGIN_S = 1.0
RATE_LIMIT_DEFAULT_S = 5.0
RATE_LIMIT_MAX_S = 60.0
BREAKER_FAILURES = 5
BREAKER_OPEN_S = 30.0
_ENVELOPE_CHARS = 400  # room for ok/status/error_code/error_message around data in as_tool_content
_MESSAGE_MAX = 300

_URL = re.compile(r"(?i)\b(?:https?|ftp)://[^\s\"'<>\[\]{}|\\^`]+")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]")
_WRAPPER_TAG = re.compile(r"(?i)<\s*/?\s*action_server_data\b[^>]*>")
_MORE = re.compile(r"^…\(\+(\d+) more\)$")
_CODE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$")
#: result codes meaning success or a normal state (numbers: 0 and 200-299, "0000" included)
_OK_CODES = frozenset({
    "OK", "SUCCESS", "SUCCEED", "SUCCEEDED", "SUCCESSFUL", "S", "Y", "YES", "TRUE", "NORMAL", "NORMAL_SERVICE",
    "DONE", "NONE", "NO_ERROR", "CREATED", "ACCEPTED", "COMPLETE", "COMPLETED", "CONFIRMED", "RECEIVED", "RESERVED",
    "REGISTERED", "APPROVED", "PROCESSED", "PROCESSING", "IN_PROGRESS", "PENDING", "QUEUED", "SCHEDULED",
    "SUBMITTED", "BOOKED", "PAID", "CANCELLED", "CANCELED",
})
_RESULT_CODE_KEYS = ("resultCode", "result_code", "code", "errorCode", "error_code")
_RESULT_MESSAGE_KEYS = ("message", "msg", "resultMsg", "resultMessage", "result_msg", "result_message",
                        "errorMessage", "error_message")

#: Already-processed notices (a server answering a repeated idempotency key or a double submit with a notice
#: instead of the original response): it landed earlier, so "success": false next to it is no failure (_body_failed).
#: Codes compared upper-case with spaces / "." / "-" as "_"; the wording is searched in the message-like fields.
_ALREADY_PROCESSED_CODES = frozenset({"DUPLICATE", "DUPLICATE_REQUEST", "DUPLICATED_REQUEST", "ALREADY_PROCESSED",
                                      "REQUEST_ALREADY_PROCESSED", "IDEMPOTENT_REPLAY", "REPLAYED"})
_ALREADY_PROCESSED_TEXT = re.compile(r"(?i)이미\s*처리된\s*요청|중복(?:된)?\s*요청|"
                                     r"\balready\s+(?:been\s+)?processed\b|\bduplicated?\s+request")
#: Weaker wording: "이미 처리되었습니다" / "이미 접수된 예약입니다" count too, but never "이미 접수가 마감되었습니다"
#: (closed) or next to a cancel refusal ("예약이 이미 처리되었습니다. 취소할 수 없습니다": a final state, not a replay).
_ALREADY_PROCESSED_WEAK = re.compile(r"이미\s*처리되었|이미\s*접수(?!\s*(?:가|이|는)?\s*(?:마감|종료|끝|기간|기한))")
_CANCEL_REFUSAL = re.compile(r"(?i)취소.{0,8}?(?:수\s*없|불가)|can(?:not|'t)\s+be\s+cancel")
_ALREADY_PROCESSED_CODE_KEYS = (*_RESULT_CODE_KEYS, "status", "result")
_ALREADY_PROCESSED_TEXT_KEYS = (*_RESULT_MESSAGE_KEYS, "detail", "title", "reason", "description")

log = logging.getLogger(__name__)
Sleep = Callable[[float], Awaitable[None]]


@dataclasses.dataclass(slots=True)
class _Request:
    method: str
    url: str
    params: list[tuple[str, str]]
    headers: dict[str, str]
    content: bytes | None
    write: bool = False


class ActionClient:
    def __init__(
        self,
        settings: ToolsSettings,
        http: httpx.AsyncClient,
        *,
        clock: Clock = time.monotonic,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        self.settings = settings
        self.http = http
        self.clock = clock
        self.sleep = sleep
        self._cooldown_until = 0.0
        self._failures = 0  # consecutive network/timeout/5xx attempts
        self._open_until = 0.0

    async def execute(self, resolved: ResolvedCall, ctx: ActionContext) -> ActionResult:
        started = self.clock()
        endpoint = resolved.endpoint
        try:
            result, attempts = await self._execute(resolved, ctx)
        except Exception as exc:  # never raise into the turn handler
            log_event(log, "tool.error", "unexpected error in ActionClient", level=logging.ERROR,
                      endpoint=endpoint.id, error=type(exc).__name__, exc_info=True)
            result, attempts = _fail("internal_error", "internal error while calling the action server"), 0
        result.latency_ms = round((self.clock() - started) * 1000.0, 1)
        log_event(
            log, "tool.call" if result.ok else "tool.error", level=logging.INFO if result.ok else logging.WARNING,
            endpoint=endpoint.id, kind=endpoint.kind.value, status=result.status, ok=result.ok,
            error_code=result.error_code, attempts=attempts, latency_ms=result.latency_ms,
            replayed=result.replayed, request_id=result.request_id, arg_names=sorted(resolved.args),
            user=user_hash(ctx.user_key) if ctx.user_key else None, turn_id=ctx.turn_id or None,
        )
        return result

    async def _execute(self, resolved: ResolvedCall, ctx: ActionContext) -> tuple[ActionResult, int]:
        endpoint = resolved.endpoint
        now = self.clock()
        if self._cooldown_until > now:
            wait = math.ceil(self._cooldown_until - now)
            return _fail("RATE_LIMITED", f"action server rate limit; retry_after_s={wait}"), 0
        if self._open_until > now:
            wait = math.ceil(self._open_until - now)
            return _fail("circuit_open", f"action server failing; calls paused for {wait}s"), 0
        request = self._build(resolved, ctx)
        if isinstance(request, ActionResult):
            return request, 0
        max_attempts = 1 if endpoint.kind is ToolKind.WRITE else 1 + max(0, self.settings.read_retries)
        result: ActionResult | None = None
        attempts = 0
        while attempts < max_attempts:
            if attempts:
                await self.sleep(RETRY_DELAY_S)
            remaining = ctx.deadline - self.clock() - DEADLINE_MARGIN_S
            if remaining < MIN_ATTEMPT_S:
                break
            attempts += 1
            result = await self._attempt(request, min(self.settings.timeout_s, remaining))
            if result.ok or not _retryable(result):
                self._failures = 0
                break
            self._failures += 1
            if self._failures >= BREAKER_FAILURES:
                self._open_until = self.clock() + BREAKER_OPEN_S
                self._failures = BREAKER_FAILURES - 1  # half-open: the next failure re-opens at once
                log_event(log, "tool.breaker_open", "action server failing; pausing calls", level=logging.WARNING,
                          endpoint=endpoint.id, error_code=result.error_code, open_s=BREAKER_OPEN_S)
                break
        if result is None:
            return _fail("deadline", "no time left before the turn deadline; request not sent"), 0
        return result, attempts

    # ------------------------------------------------------------------------------------ request

    def _build(self, resolved: ResolvedCall, ctx: ActionContext) -> _Request | ActionResult:
        endpoint = resolved.endpoint
        args = dict(resolved.args)
        headers = {"Accept": "application/json"}
        if self.settings.api_key:
            headers[self.settings.api_key_header] = self.settings.api_key
        extra_query: list[str] = []
        extra_body: list[str] = []
        declared = {*endpoint.path_params, *endpoint.query_params, *endpoint.body_params}
        for field, source in endpoint.injected_fields.items():
            kind, value = parse_injection(source)
            if kind == "ctx":
                value = getattr(ctx, value, None) or None
            elif kind == "settings":
                value = getattr(self.settings, value, None) or None
            if value is None:
                continue
            if field.startswith("header:"):
                headers[field[len("header:"):]] = _query_value(value)
            else:
                args[field] = value
                if field not in declared:  # undeclared injected field: query for GET-like, else body
                    (extra_query if endpoint.method in ("GET", "HEAD", "DELETE", "OPTIONS") else extra_body).append(field)
        if endpoint.requires_customer_ref:
            if not ctx.customer_ref:
                return _fail("customer_ref_missing", "customer reference missing; request not sent")
            headers[self.settings.customer_ref_header] = ctx.customer_ref
        if endpoint.kind is ToolKind.WRITE or endpoint.requires_idempotency_key:
            key = ctx.idempotency_key
            if not key:
                if endpoint.kind is ToolKind.WRITE:
                    return _fail("idempotency_key_missing",
                                 "WRITE actions run only through the confirmation flow; request not sent")
                key = uuid.uuid4().hex  # READ endpoint that demands a key: fresh key, reused by retries
            headers[self.settings.idempotency_header] = key

        path = endpoint.path
        for name in endpoint.path_params:
            value = args.get(name)
            text = _query_value(value) if value is not None else ""
            if text.strip() in ("", ".", "..") or "/" in text or "\\" in text:
                return _fail("invalid_args", f"path parameter {name!r} is missing or invalid; request not sent")
            path = path.replace("{" + name + "}", quote(text, safe=""))
        if "{" in path or "}" in path:
            return _fail("invalid_args", "unfilled path parameter; request not sent")

        params: list[tuple[str, str]] = []
        for name in [*endpoint.query_params, *extra_query]:
            value = args.get(name)
            if isinstance(value, list):
                params.extend((name, _query_value(v)) for v in value if v is not None)
            elif value is not None:
                params.append((name, _query_value(value)))

        body: Any = None
        raw_body = (endpoint.input_schema.get("properties") or {}).get("body")
        if endpoint.body_params == ["body"] and isinstance(raw_body, dict) and raw_body.get(RAW_BODY_FLAG):
            body = args.get("body")
        else:
            names = list(dict.fromkeys([*endpoint.body_params, *extra_body]))
            fields = {n: args[n] for n in names if n in args}
            if fields or (endpoint.body_params and endpoint.method in ("POST", "PUT", "PATCH")):
                body = fields
        content = None
        if body is not None:
            content = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            headers["Content-Type"] = "application/json"
        url = self.settings.base_url.rstrip("/") + path
        return _Request(endpoint.method, url, params, headers, content, write=endpoint.kind is ToolKind.WRITE)

    async def _attempt(self, request: _Request, timeout_s: float) -> ActionResult:
        timeout = httpx.Timeout(timeout_s, connect=min(self.settings.connect_timeout_s, timeout_s))
        try:
            async with asyncio.timeout(timeout_s + 0.25):
                async with self.http.stream(
                    request.method, request.url, params=request.params, headers=request.headers,
                    content=request.content, timeout=timeout,
                ) as response:
                    raw, truncated = await _read_capped(response, MAX_RESPONSE_BYTES)
                    return self._result(response, raw, truncated, request)
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as exc:  # before TimeoutException
            # no connection was made (refused / DNS / TLS handshake / no pool slot): nothing was sent
            return _fail("connect_failed", f"could not connect; request not sent ({type(exc).__name__})")
        except (TimeoutError, httpx.TimeoutException):
            return _fail("timeout", f"no response within {timeout_s:.1f}s")
        except httpx.HTTPError as exc:  # TransportError (connect/read/protocol...), DecodingError...
            return _fail("network", f"network error: {type(exc).__name__}")

    # ------------------------------------------------------------------------------------ response

    def _result(self, response: httpx.Response, raw: bytes, truncated: bool, request: _Request) -> ActionResult:
        status = response.status_code
        request_id = response.headers.get("x-request-id")
        request_id = request_id[:100] if request_id else None
        replayed = response.headers.get("idempotent-replayed", "").strip().lower() in ("true", "1", "yes")
        body = self._parse(raw, response.headers.get("content-type", ""), truncated)
        if 200 <= status < 300:
            if not (request.write and _body_failed(body)):  # a READ's body is the model's to read
                return ActionResult(ok=True, status=status, data=self._clean(body), request_id=request_id,
                                    replayed=replayed)
            code, message = _body_failure_fields(body)  # a WRITE 2xx whose body says success / ok false
            details: Any = body
        else:
            code, message, details = _error_fields(body)
        if status == 429:
            retry_after = _retry_after(response.headers.get("retry-after"))
            self._cooldown_until = self.clock() + min(RATE_LIMIT_MAX_S, retry_after or RATE_LIMIT_DEFAULT_S)
            code = "RATE_LIMITED"
            message = message or "too many requests"
            if retry_after is not None:
                message = f"{message} (retry_after_s={retry_after:g})"
        clean_message = self._clean(message) if isinstance(message, str) else None
        return ActionResult(
            ok=False, status=status, data=self._clean(details), error_code=code or f"http_{status}",
            error_message=clean_message[:_MESSAGE_MAX] if clean_message else None,
            request_id=request_id, replayed=replayed,
        )

    def _parse(self, raw: bytes, content_type: str, truncated: bool) -> Any:
        if not raw:
            return None
        unzipped = None if truncated else _gunzip_headerless(raw)
        if unzipped is not None:
            raw, truncated = unzipped
        looks_json = raw.lstrip()[:1] in (b"{", b"[")
        if not truncated and ("json" in content_type.lower() or looks_json):
            try:
                return json.loads(raw)
            except (ValueError, RecursionError):
                pass
        text = raw.decode("utf-8", errors="replace")[: self.settings.max_response_chars]
        return {"text": text, "truncated": True} if truncated else {"text": text}

    def _clean(self, value: Any) -> Any:
        return sanitize_untrusted(value, allowed_hosts=self.settings.allowed_url_hosts,
                                  max_chars=self.settings.max_response_chars)


# ------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------


def _fail(code: str, message: str) -> ActionResult:
    return ActionResult(ok=False, status=None, data=None, error_code=code, error_message=message)


def _retryable(result: ActionResult) -> bool:
    return result.error_code in ("network", "timeout", "connect_failed") or (result.status or 0) >= 500


def _query_value(value: Any) -> str:
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return str(value)


async def _read_capped(response: httpx.Response, cap: int) -> tuple[bytes, bool]:
    chunks: list[bytes] = []
    size = 0
    async for chunk in response.aiter_bytes():
        if size + len(chunk) > cap:
            chunks.append(chunk[: cap - size])
            return b"".join(chunks), True
        chunks.append(chunk)
        size += len(chunk)
    return b"".join(chunks), False


def _gunzip_headerless(raw: bytes, cap: int = MAX_RESPONSE_BYTES) -> tuple[bytes, bool] | None:
    """A gzip body sent without Content-Encoding (httpx only decodes it with the header): the inflated
    bytes (at most ``cap``, so a gzip bomb costs nothing) and whether more followed. None when ``raw`` is not
    gzip (no 1f 8b magic) or does not inflate; the caller then parses ``raw`` as it is."""
    if raw[:2] != b"\x1f\x8b":
        return None
    import gzip
    import io

    try:
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
            data = stream.read(cap + 1)
    except Exception:  # noqa: BLE001 - BadGzipFile / EOFError / zlib.error: keep the body as it came
        return None
    return data[:cap], len(data) > cap


def _retry_after(value: str | None) -> float | None:
    try:
        seconds = float(value) if value is not None else None
    except ValueError:
        return None  # HTTP-date form: fall back to the default cool-down
    return max(0.0, seconds) if seconds is not None and math.isfinite(seconds) else None


def _error_fields(body: Any) -> tuple[str | None, str | None, Any]:
    """(code, message, details) from the common error envelopes."""
    if not isinstance(body, dict):
        return None, None, None
    error = body.get("error")
    if isinstance(error, dict):
        return _code(error.get("code")), _text(error.get("message")), error.get("details")
    if isinstance(error, str):
        return _code(error), _text(body.get("message") or body.get("error_description") or error), body.get("details")
    detail = body.get("detail")
    if _is_problem(body):  # RFC 7807/9457 problem+json, possibly with a top-level "code" extension
        code = _code(body.get("code")) if "code" in body else None
        message = _text(detail) or _text(body.get("title")) or _validation_text(detail) or _text(body.get("message"))
        details = body.get("details", body.get("errors"))
        return code or _type_code(body.get("type")), message, details
    if "code" in body and ("message" in body or "msg" in body):
        return _code(body.get("code")), _text(body.get("message") or body.get("msg")), body.get("details")
    if isinstance(detail, str):
        return None, detail, None
    if isinstance(detail, list):  # FastAPI validation errors
        return None, _validation_text(detail), None
    return None, _text(body.get("message") or body.get("text")), None


def _is_problem(body: dict[str, Any]) -> bool:
    """problem+json shape: a top-level "code" next to title/detail/type, or (without "code") title or
    detail next to type/status. A bare FastAPI {"detail": ...} is not a problem body."""
    if "code" in body:
        return "title" in body or "detail" in body or "type" in body
    return ("type" in body or "status" in body) and ("title" in body or "detail" in body)


def _type_code(value: Any) -> str | None:
    """Fallback code from a problem ``type`` URI: its last path segment (``.../errors/slot-unavailable``
    -> ``slot-unavailable``) or the last part of a URN; "about:blank" and bare hosts give None."""
    if not isinstance(value, str) or not value.strip() or value.strip().lower() == "about:blank":
        return None
    parts = urlsplit(value.strip())
    if parts.netloc or parts.path.startswith("/"):
        segment = parts.path.rstrip("/").rsplit("/", 1)[-1]
    else:  # urn:...:slot-unavailable or a bare relative token
        segment = parts.path.rstrip("/").rsplit("/", 1)[-1].rsplit(":", 1)[-1]
    return _code(segment) if segment else None


def _validation_text(detail: Any) -> str | None:
    if not isinstance(detail, list):
        return None
    messages = [str(d.get("msg")) for d in detail if isinstance(d, dict) and d.get("msg")]
    return "; ".join(messages[:3]) or None


def _code(value: Any) -> str | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return str(value)
    return value if isinstance(value, str) and _CODE.match(value) else None


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _body_failed(body: Any) -> bool:
    """Does a WRITE's 2xx body report a failure? Only when it says so explicitly: a top-level "success" / "ok"
    false (False or "false"), no explicit true next to it, and no already-processed notice (_already_processed).
    Status words ("FAILED"), result codes ({"code": "E001", ...}) and "error" members alone are never read as a
    failure: a success misread as one deletes the row and invites a repeat under a new idempotency key."""
    if not isinstance(body, dict):
        return False
    flags = [_flag(body[key]) for key in ("success", "ok") if key in body]
    return False in flags and True not in flags and not _already_processed(body)


def _already_processed(body: dict[str, Any]) -> bool:
    """A WRITE answer saying this very request was processed before (idempotent replay, double submit): a code /
    status / error.code in _ALREADY_PROCESSED_CODES (any case) or already-processed wording (_ALREADY_PROCESSED_TEXT;
    _ALREADY_PROCESSED_WEAK unless the same text refuses a cancellation) in a message / detail / title /
    error.message - at the top level, in an "error" object (a plain "error" string counts as both) or in a "data" /
    "result" object."""
    error = body.get("error")
    scopes = [body, error if isinstance(error, dict) else {"code": error, "message": error},
              body.get("data"), body.get("result")]
    for scope in scopes:
        if not isinstance(scope, dict):
            continue
        for key in _ALREADY_PROCESSED_CODE_KEYS:
            value = scope.get(key)
            if isinstance(value, str) and re.sub(r"[\s.-]+", "_", value.strip()).upper() in _ALREADY_PROCESSED_CODES:
                return True
        for key in _ALREADY_PROCESSED_TEXT_KEYS:
            value = scope.get(key)
            if isinstance(value, str) and (_ALREADY_PROCESSED_TEXT.search(value) or (
                    _ALREADY_PROCESSED_WEAK.search(value) and not _CANCEL_REFUSAL.search(value))):
                return True
    return False


def _flag(value: Any) -> bool | None:
    """An explicit success/ok flag: true / false (also the strings "true" / "false"), else None - a count such as
    {"success": 0, "failed": 2} in a READ is not a flag."""
    if isinstance(value, bool):
        return value
    text = value.strip().lower() if isinstance(value, str) else ""
    return True if text == "true" else False if text == "false" else None


def _ok_code(value: Any) -> bool:
    """A result code that means success or a normal state: 0 / 200-299 (also as digits: "0000", "00", "200") or a
    word in _OK_CODES."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value == 0 or 200 <= value < 300
    if isinstance(value, str):
        text = value.strip()
        if text.isascii() and text.isdigit():
            return int(text) == 0 or 200 <= int(text) < 300
        return re.sub(r"[\s.-]+", "_", text).strip("_").upper() in _OK_CODES
    return False


def _body_failure_fields(body: Any) -> tuple[str, str | None]:
    """(error_code, message) of a 2xx failure body (top level first, then a "data"/"result" object): error.code /
    code / errorCode / resultCode / a status word or HTTP-like status number (else "FAILED"), and error.message /
    message / errorMessage / resultMsg / reason. Success-looking codes ("0000", "OK") are skipped. A 5xx number
    ({"success": false, "code": 500}) becomes "http_500": as uncertain as an HTTP 500 (the handler keeps the row
    as unknown instead of saying "아직 접수되지 않았어요")."""
    code: str | None = None
    message: str | None = None
    scopes = (body, body.get("data"), body.get("result")) if isinstance(body, dict) else ()
    for scope in scopes:
        if not isinstance(scope, dict):
            continue
        found, text, _ = _error_fields(scope)
        code = code or (found if found is not None and not _ok_code(found) else None) or _first_code(scope)
        message = message or text or _first_text(scope)
        if code and message:
            break
    code = code or "FAILED"
    if code.isascii() and code.isdigit() and 500 <= int(code) < 600:
        code = f"http_{int(code)}"
    return code, message


def _first_text(scope: dict[str, Any]) -> str | None:
    return next((scope[k] for k in (*_RESULT_MESSAGE_KEYS, "reason") if _text(scope.get(k))), None)


def _first_code(scope: dict[str, Any]) -> str | None:
    for key in ("errorCode", "error_code", "resultCode", "result_code", "code"):
        value = scope.get(key)
        if value is not None and not _ok_code(value) and _code(value):
            return _code(value)
    for key in ("status", "result"):
        value = scope.get(key)
        if isinstance(value, str) and not _ok_code(value) and _code(value.strip().upper()):
            return _code(value.strip().upper())
        if isinstance(value, int) and not isinstance(value, bool) and 400 <= value < 600:
            return f"http_{value}"
    return None


def sanitize_untrusted(value: Any, *, allowed_hosts: Sequence[str] = (), max_chars: int | None = None) -> Any:
    """Clean action-server data before the LLM sees it (see module docstring). Returns new containers."""
    hosts = tuple(h.strip().lower().strip(".") for h in allowed_hosts if h and h.strip())
    cleaned = _clean_value(value, hosts, 0)
    return _fit(cleaned, max_chars) if max_chars else cleaned


def _clean_value(value: Any, hosts: tuple[str, ...], depth: int) -> Any:
    if isinstance(value, str):
        return _clean_str(value, hosts)
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if depth >= MAX_DEPTH:
        return "[…]"
    if isinstance(value, dict):
        items = list(value.items())
        out = {_clean_str(str(k), hosts)[:100]: _clean_value(v, hosts, depth + 1) for k, v in items[:MAX_DICT_KEYS]}
        if len(items) > MAX_DICT_KEYS:
            out["…"] = f"+{len(items) - MAX_DICT_KEYS} more keys"
        return out
    if isinstance(value, (list, tuple)):
        cleaned = [_clean_value(v, hosts, depth + 1) for v in value[:MAX_LIST_ITEMS]]
        if len(value) > MAX_LIST_ITEMS:
            cleaned.append(f"…(+{len(value) - MAX_LIST_ITEMS} more)")
        return cleaned
    return _clean_str(str(value), hosts)


def _clean_str(text: str, hosts: tuple[str, ...]) -> str:
    text = text[: MAX_STRING_CHARS * 4]  # bound the regex work first
    text = _CONTROL.sub("", text)
    text = _WRAPPER_TAG.sub("[태그 제거]", text)
    text = _URL.sub(lambda m: m.group(0) if _host_allowed(m.group(0), hosts) else LINK_REMOVED, text)
    return text if len(text) <= MAX_STRING_CHARS else text[:MAX_STRING_CHARS] + "…[truncated]"


def _host_allowed(url: str, hosts: tuple[str, ...]) -> bool:
    try:
        host = (urlsplit(url).hostname or "").lower()
    except ValueError:
        return False
    return bool(host) and any(host == h or host.endswith("." + h) for h in hosts)


def _fit(data: Any, max_chars: int) -> Any:
    """Halve the largest list until the JSON fits ``max_chars`` minus the as_tool_content envelope."""
    budget = max(200, max_chars - _ENVELOPE_CHARS)
    for _ in range(16):
        if _size(data) <= budget:
            break
        target = _largest_list(data)
        if target is None:
            break
        items = [x for x in target if not (isinstance(x, str) and _MORE.match(x))]
        omitted = sum(int(m.group(1)) for x in target if isinstance(x, str) and (m := _MORE.match(x)))
        if len(items) <= 1:
            break
        keep = len(items) // 2
        target[:] = [*items[:keep], f"…(+{omitted + len(items) - keep} more)"]
    return data


def _size(data: Any) -> int:
    return len(json.dumps(data, ensure_ascii=False, sort_keys=True, default=str))


def _largest_list(data: Any) -> list[Any] | None:
    best: list[Any] | None = None
    best_size = -1
    stack = [data]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
            real = sum(1 for x in node if not (isinstance(x, str) and _MORE.match(x)))
            if real > 1:
                size = _size(node)
                if size > best_size:
                    best, best_size = node, size
    return best
