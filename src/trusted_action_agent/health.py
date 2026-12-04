"""Health monitoring pinger and alert hook.

``HealthPinger.run()``: every ``interval_s`` seconds, if ``source.is_healthy(now)`` -> GET ``url``
(success ping); otherwise do nothing - a missed ping IS the alert (configure the check's period to
``HEALTHCHECK_INTERVAL_S`` and a grace time of a few minutes). ``fail(reason)`` -> POST
``<url>/fail`` with the reason as the request body (Healthchecks stores POST bodies in the event
log; GET bodies are not reliable through proxies). Used by the alert hook for 4001/4003/4004 etc.

``make_alert_hook(pinger, webhook_url, http)`` returns an AlertHook that always logs an ``alert``
event and, at most once per ``cooldown_s`` per alert kind, pings ``/fail`` and POSTs
``{"text": ..., "content": ...}`` to the optional chat webhook (``text`` for Slack-style hooks,
``content`` for Discord). Details are sanitised with the logging masker first (no tokens, user keys
hashed). All network errors are swallowed and logged; nothing here ever raises; ``stop()`` ends
``run()`` promptly.
"""
from __future__ import annotations

import asyncio
import json
import logging
import socket
import time
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from trusted_action_agent.interfaces import JSON, AlertHook, Clock, HealthSource
from trusted_action_agent.logging_setup import log_event, mask_secrets, sanitize_fields

__all__ = ["HealthPinger", "make_alert_hook"]

logger = logging.getLogger("trusted_action_agent.health")

_MAX_FAIL_BODY = 10_000
_MAX_ALERT_TEXT = 1800  # Discord "content" limit is 2000


def _fail_url(url: str) -> str:
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, parts.path.rstrip("/") + "/fail", parts.query, parts.fragment))


class HealthPinger:
    """Dead-man's-switch pinger. ``url=None`` disables it (run() returns at once, fail() is a no-op)."""

    def __init__(
        self,
        url: str | None,
        source: HealthSource,
        *,
        interval_s: float,
        http: httpx.AsyncClient,
        clock: Clock = time.monotonic,
        timeout_s: float = 10.0,
    ) -> None:
        self.url = (url or "").strip() or None
        self.source = source
        self.interval_s = max(0.001, float(interval_s))
        self.http = http
        self.clock = clock
        self.timeout_s = timeout_s
        self.pings_ok = 0
        self.pings_failed = 0
        self.skipped = 0
        self.fails_sent = 0
        self.last_ping_ok_at: float | None = None
        self._stopped = False
        self._wake: asyncio.Event | None = None
        self._last_healthy: bool | None = None

    @property
    def fail_url(self) -> str | None:
        return _fail_url(self.url) if self.url else None

    def stats(self) -> JSON:
        return {
            "enabled": bool(self.url),
            "pings_ok": self.pings_ok,
            "pings_failed": self.pings_failed,
            "skipped": self.skipped,
            "fails_sent": self.fails_sent,
            "last_ping_ok_at": self.last_ping_ok_at,
        }

    async def run(self) -> None:
        if not self.url:
            log_event(logger, "health.disabled", "HEALTHCHECK_URL not set; no dead-man's-switch pings")
            return
        self._wake = asyncio.Event()
        if self._stopped:
            return
        log_event(logger, "health.start", interval_s=self.interval_s)
        while not self._stopped:
            await self.tick()
            if self._stopped:
                break
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=self.interval_s)
            except asyncio.TimeoutError:
                pass
        log_event(logger, "health.stop", **self.stats())

    async def tick(self) -> bool:
        """One check: success-ping when the source is healthy. Returns True if a ping was delivered."""
        if not self.url:
            return False
        try:
            healthy = bool(self.source.is_healthy(self.clock()))
        except Exception as exc:  # a broken source counts as unhealthy (no ping -> alert)
            healthy = False
            log_event(logger, "health.source_error", level=logging.WARNING, error=type(exc).__name__)
        if healthy != self._last_healthy:
            log_event(logger, "health.state", healthy=healthy)
            self._last_healthy = healthy
        if not healthy:
            self.skipped += 1
            return False
        ok = await self._send("GET", self.url, None)
        if ok:
            self.pings_ok += 1
            self.last_ping_ok_at = self.clock()
            log_event(logger, "health.ping", level=logging.DEBUG, ok=True)
        else:
            self.pings_failed += 1
        return ok

    async def stop(self) -> None:
        self._stopped = True
        if self._wake is not None:
            self._wake.set()

    async def fail(self, reason: str) -> None:
        """Signal failure now (Healthchecks marks the check down and notifies). Never raises."""
        fail_url = self.fail_url
        if not fail_url:
            return
        body = mask_secrets(str(reason))[:_MAX_FAIL_BODY]
        if await self._send("POST", fail_url, body):
            self.fails_sent += 1

    async def _send(self, method: str, url: str, body: str | None) -> bool:
        try:
            response = await self.http.request(
                method,
                url,
                content=body.encode("utf-8") if body is not None else None,
                headers={"Content-Type": "text/plain; charset=utf-8"} if body is not None else None,
                timeout=self.timeout_s,
            )
        except Exception as exc:  # network errors are logged, never raised
            log_event(logger, "health.ping_fail", level=logging.WARNING, method=method, error=type(exc).__name__)
            return False
        if 200 <= response.status_code < 300:
            return True
        log_event(logger, "health.ping_fail", level=logging.WARNING, method=method, status=response.status_code)
        return False


def _alert_text(kind: str, details: JSON) -> str:
    try:
        host = socket.gethostname()
    except Exception:  # pragma: no cover
        host = "?"
    body = json.dumps(details, ensure_ascii=False, default=str, sort_keys=True)
    return mask_secrets(f"[trusted-action-agent] ALERT {kind} on {host}: {body}")[:_MAX_ALERT_TEXT]


def make_alert_hook(
    pinger: HealthPinger | None,
    webhook_url: str | None,
    http: httpx.AsyncClient,
    *,
    cooldown_s: float = 300.0,
    clock: Clock = time.monotonic,
    timeout_s: float = 10.0,
) -> AlertHook:
    """Build the operator AlertHook: log always; /fail ping + chat webhook at most once per
    ``cooldown_s`` per ``kind`` (a burst of -877s must not flood the phone). Never raises."""
    last_sent: dict[str, float] = {}

    async def alert(kind: str, details: JSON) -> None:
        try:
            safe = sanitize_fields(details or {})
            log_event(logger, "alert", level=logging.ERROR, kind=kind, details=safe)
            now = clock()
            previous = last_sent.get(kind)
            if previous is not None and now - previous < cooldown_s:
                log_event(logger, "alert.suppressed", kind=kind, cooldown_s=cooldown_s)
                return
            last_sent[kind] = now
            text = _alert_text(kind, safe)
            if pinger is not None:
                await pinger.fail(text)
            if webhook_url:
                await _post_webhook(http, webhook_url, text, timeout_s)
        except Exception as exc:  # pragma: no cover - defensive: an alert must never break a caller
            log_event(logger, "alert.error", level=logging.WARNING, error=type(exc).__name__)

    return alert


async def _post_webhook(http: httpx.AsyncClient, url: str, text: str, timeout_s: float) -> None:
    payload: dict[str, Any] = {"text": text, "content": text}
    try:
        response = await http.post(url, json=payload, timeout=timeout_s)
    except Exception as exc:
        log_event(logger, "alert.webhook_fail", level=logging.WARNING, error=type(exc).__name__)
        return
    if not 200 <= response.status_code < 300:
        log_event(logger, "alert.webhook_fail", level=logging.WARNING, status=response.status_code)
