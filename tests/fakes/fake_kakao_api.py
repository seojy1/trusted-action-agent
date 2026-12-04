"""Fake https://callbacks.example.com/v1/bot/callback for tests.

FakeKakaoApi is an ASGI app (FastAPI) used through ``httpx.AsyncClient(transport=httpx.ASGITransport(app=...),
base_url="http://127.0.0.1")`` - no sockets.
  POST /v1/bot/callback: requires Authorization "KakaoAK <token>" (else 401 {"code": -401, "msg": "..."}),
  X-Bot-Callback-Token (missing/used/expired -> 400 {"code": -881}). Knobs:
    fail_first: int        -> first N requests return 500
    not_friend_tokens: set -> 400 {"code": -877}
    invalid_bubble: bool   -> 400 {"code": -878} for any non-SimpleText-only body (once per token)
    ip_mismatch: bool      -> 401 {"code": -401, "msg": "ip mismatched"}
    partial_error: bool    -> 200 {"totalCount": n, "sendCount": n-1, "errorCount": 1}
  Records ``calls``: [{"token":..., "body":..., "headers": {...}}]. Tokens are single-use (second use -> -881).
FakeCallbackSender implements interfaces.CallbackSender in memory for agent/e2e tests: records
(token, skill_response) in ``sent`` and returns ok unless ``fail_classes`` says otherwise.

Extra knobs: ``fail_status`` (status used by fail_first, default 500),
``expired_tokens`` (-881), ``token_errors`` {token: (status, body)} for any other Kakao error, ``delays``
(per-call seconds, consumed front to back), ``strict`` (default True: a body failing
``validate_skill_response`` gets -878, like the real API). Each call record also carries ``status`` and
``response``; ``delivered`` lists the skill responses that were accepted (HTTP 200). A -878 does NOT
consume the token, so the client's single plain-text retry can succeed ("once per token" in practice).
FakeCallbackSender also treats tokens as single-use (a second send -> expired_token) so double replies
show up in agent tests; ``FakeCallbackSender(clock=..., validate=True)`` adds deadline/format checks.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from trusted_action_agent.interfaces import JSON, CallbackErrorClass, CallbackResult, Clock
from trusted_action_agent.kakao.skill import validate_skill_response

__all__ = ["FakeKakaoApi", "FakeCallbackSender"]

_IP_MISMATCH_MSG = "ip mismatched! callerIp=127.0.0.1. check out registered ips."


def _error(code: int, msg: str) -> JSON:
    return {"code": code, "msg": msg}


def _simple_text_only(sr: JSON) -> bool:
    outputs = sr.get("template", {}).get("outputs", []) if isinstance(sr.get("template"), dict) else []
    return bool(outputs) and all(isinstance(o, dict) and set(o) == {"simpleText"} for o in outputs)


def _output_count(sr: Any) -> int:
    template = sr.get("template") if isinstance(sr, dict) else None
    outputs = template.get("outputs") if isinstance(template, dict) else None
    return len(outputs) if isinstance(outputs, list) else 0


class FakeKakaoApi:
    def __init__(self, *, bot_token: str = "test-bot-token") -> None:
        self.bot_token = bot_token
        self.calls: list[JSON] = []
        self.fail_first = 0
        self.fail_status = 500
        self.not_friend_tokens: set[str] = set()
        self.expired_tokens: set[str] = set()
        self.invalid_bubble = False
        self.ip_mismatch = False
        self.partial_error = False
        self.used_tokens: set[str] = set()
        self.token_errors: dict[str, tuple[int, JSON]] = {}
        self.delays: list[float] = []
        self.strict = True
        self._app: Any = None

    @property
    def app(self) -> Any:
        """The ASGI application (FastAPI)."""
        if self._app is None:
            self._app = self._build_app()
        return self._app

    @property
    def delivered(self) -> list[JSON]:
        """Skill responses accepted with HTTP 200 (what a user would have seen), in order."""
        return [
            c["body"]["skillResponse"]
            for c in self.calls
            if c.get("status") == 200 and isinstance(c.get("body"), dict)
        ]

    def reset(self) -> None:
        """Forget calls and token state; knobs keep their values."""
        self.calls.clear()
        self.used_tokens.clear()

    def _build_app(self) -> FastAPI:
        app = FastAPI(title="fake-kakao-api")

        @app.post("/v1/bot/callback")
        async def callback(request: Request) -> JSONResponse:
            raw = await request.body()
            try:
                body: Any = json.loads(raw)
            except ValueError:
                body = raw.decode("utf-8", "replace")
            token = request.headers.get("x-bot-callback-token", "")
            call: JSON = {
                "token": token,
                "body": body,
                "headers": {
                    k: v for k, v in request.headers.items()
                    if k in ("authorization", "x-bot-callback-token", "content-type")
                },
            }
            self.calls.append(call)
            if self.delays:
                await asyncio.sleep(self.delays.pop(0))
            status, payload = self._decide(token, request.headers.get("authorization", ""), body)
            call["status"], call["response"] = status, payload
            return JSONResponse(payload, status_code=status)

        return app

    def _decide(self, token: str, authorization: str, body: Any) -> tuple[int, JSON]:
        if self.fail_first > 0:
            self.fail_first -= 1
            return self.fail_status, {"msg": "simulated server error"}
        if self.ip_mismatch:
            return 401, _error(-401, _IP_MISMATCH_MSG)
        if authorization != f"KakaoAK {self.bot_token}":
            return 401, _error(-401, "invalid bot token")
        if not token:
            return 400, _error(-881, "callback token is missing")
        if token in self.token_errors:
            status, payload = self.token_errors[token]
            return status, dict(payload)
        if token in self.used_tokens or token in self.expired_tokens:
            return 400, _error(-881, "expired or already used callback token")
        if token in self.not_friend_tokens:
            return 400, _error(-877, "not a channel friend")
        sr = body.get("skillResponse") if isinstance(body, dict) else None
        if not isinstance(sr, dict):
            return 400, _error(-878, "skillResponse is missing")
        if self.invalid_bubble and not _simple_text_only(sr):
            return 400, _error(-878, "invalid bubble")
        if self.strict:
            problems = validate_skill_response(sr)
            if problems:
                return 400, _error(-878, f"invalid bubble: {problems[0]}")
        self.used_tokens.add(token)
        n = _output_count(sr)
        if self.partial_error:
            return 200, {"totalCount": n, "sendCount": max(0, n - 1), "errorCount": 1}
        return 200, {"totalCount": n, "sendCount": n, "errorCount": 0}


# Typical HTTP status / Kakao code for each simulated failure class.
_FAKE_ERRORS: dict[str, tuple[int | None, int | None]] = {
    "not_friend": (400, -877),
    "expired_token": (400, -881),
    "invalid_bubble": (400, -878),
    "key_error": (400, -876),
    "bot_not_in_room": (400, -880),
    "ip_mismatch": (401, -401),
    "message_api_error": (400, -870),
    "invalid_bot": (400, -873),
    "notifications_off": (400, -879),
    "bot_api_error": (400, -874),
    "client_error": (400, None),
    "server_error": (500, None),
}


class FakeCallbackSender:
    def __init__(self, *, clock: Clock | None = None, validate: bool = False) -> None:
        self.sent: list[tuple[str, JSON]] = []
        self.fail_classes: dict[str, CallbackErrorClass] = {}  # token -> error class to simulate
        self.delivered: list[tuple[str, JSON]] = []  # accepted sends only
        self.used_tokens: set[str] = set()
        self.clock = clock
        self.validate = validate

    async def send(self, callback_token: str, skill_response: JSON, *, deadline: float) -> CallbackResult:
        if not callback_token:
            return CallbackResult(ok=False, error_class="no_token")
        if self.clock is not None and self.clock() >= deadline:
            return CallbackResult(ok=False, error_class="deadline")
        self.sent.append((callback_token, skill_response))
        outcome = self.fail_classes.get(callback_token)
        if outcome is None and callback_token in self.used_tokens:
            outcome = "expired_token"
        if outcome is None and self.validate and validate_skill_response(skill_response):
            outcome = "invalid_bubble"
        n = _output_count(skill_response)
        if outcome in (None, "ok"):
            self.used_tokens.add(callback_token)
            self.delivered.append((callback_token, skill_response))
            return CallbackResult(ok=True, error_class="ok", http_status=200, total_count=n, send_count=n, attempts=1)
        if outcome == "unverified":  # 2xx without counts: delivered as far as the client can tell
            self.used_tokens.add(callback_token)
            self.delivered.append((callback_token, skill_response))
            return CallbackResult(ok=True, error_class="unverified", http_status=200, attempts=1)
        if outcome == "partial":
            self.used_tokens.add(callback_token)
            return CallbackResult(ok=False, error_class="partial", http_status=200, total_count=n,
                                  send_count=max(0, n - 1), error_count=1, attempts=1)
        status, code = _FAKE_ERRORS.get(outcome, (None, None))
        attempts = 0 if outcome in ("no_token", "deadline") else 1
        return CallbackResult(ok=False, error_class=outcome, http_status=status, kakao_code=code, attempts=attempts)
