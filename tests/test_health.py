"""health: Healthchecks pinger + alert hook (fake httpx transport, no network)."""
from __future__ import annotations

import asyncio
import json
import logging

import httpx
import pytest

from trusted_action_agent.health import HealthPinger, make_alert_hook

PING_URL = "http://localhost/ping/0b7e3c1a-uuid"


class Source:
    def __init__(self, healthy: bool = True) -> None:
        self.healthy = healthy
        self.calls = 0

    def is_healthy(self, now: float) -> bool:
        self.calls += 1
        return self.healthy


class BrokenSource:
    def is_healthy(self, now: float) -> bool:
        raise RuntimeError("status unavailable")


def recording_client(status: int = 200, exc: Exception | None = None) -> tuple[list[httpx.Request], httpx.AsyncClient]:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if exc is not None:
            raise exc
        return httpx.Response(status, text="OK")

    return requests, httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_pings_only_when_source_is_healthy() -> None:
    requests, http = recording_client()
    source = Source(healthy=True)
    pinger = HealthPinger(PING_URL, source, interval_s=60, http=http)
    async with http:
        assert await pinger.tick() is True
        source.healthy = False
        assert await pinger.tick() is False
        source.healthy = True
        assert await pinger.tick() is True
    assert [(r.method, str(r.url)) for r in requests] == [("GET", PING_URL), ("GET", PING_URL)]
    assert pinger.pings_ok == 2 and pinger.skipped == 1 and pinger.last_ping_ok_at is not None


async def test_run_loop_pings_every_interval_and_stops_promptly() -> None:
    requests, http = recording_client()
    source = Source(healthy=True)
    pinger = HealthPinger(PING_URL, source, interval_s=0.02, http=http)
    async with http:
        task = asyncio.create_task(pinger.run())
        await asyncio.sleep(0.15)
        healthy_count = len(requests)
        assert healthy_count >= 3
        source.healthy = False
        await asyncio.sleep(0.1)
        assert len(requests) <= healthy_count + 1  # at most one ping was already in flight
        await pinger.stop()
        await asyncio.wait_for(task, timeout=1.0)
    assert source.calls >= 4


async def test_fail_posts_reason_to_fail_url_and_masks_secrets() -> None:
    requests, http = recording_client()
    pinger = HealthPinger(PING_URL + "?rid=1", Source(), interval_s=60, http=http)
    async with http:
        await pinger.fail("gateway_fatal close=4004 KakaoAK abcdef0123456789")
    assert len(requests) == 1
    request = requests[0]
    assert request.method == "POST"
    assert str(request.url) == "http://localhost/ping/0b7e3c1a-uuid/fail?rid=1"
    body = request.content.decode("utf-8")
    assert "4004" in body and "abcdef0123456789" not in body
    assert pinger.fails_sent == 1


@pytest.mark.parametrize("failure", [httpx.ConnectError("refused"), httpx.ReadTimeout("slow")])
async def test_network_errors_are_swallowed(failure: Exception) -> None:
    requests, http = recording_client(exc=failure)
    pinger = HealthPinger(PING_URL, Source(), interval_s=60, http=http)
    async with http:
        assert await pinger.tick() is False
        await pinger.fail("boom")  # must not raise
    assert len(requests) == 2 and pinger.pings_failed == 1 and pinger.fails_sent == 0


async def test_http_error_status_counts_as_failed_ping() -> None:
    _, http = recording_client(status=500)
    pinger = HealthPinger(PING_URL, Source(), interval_s=60, http=http)
    async with http:
        assert await pinger.tick() is False
    assert pinger.pings_failed == 1


async def test_broken_source_counts_as_unhealthy() -> None:
    requests, http = recording_client()
    pinger = HealthPinger(PING_URL, BrokenSource(), interval_s=60, http=http)
    async with http:
        assert await pinger.tick() is False
    assert requests == [] and pinger.skipped == 1


async def test_disabled_pinger_is_a_no_op() -> None:
    requests, http = recording_client()
    pinger = HealthPinger(None, Source(), interval_s=0.01, http=http)
    async with http:
        await asyncio.wait_for(pinger.run(), timeout=1.0)  # returns at once
        assert await pinger.tick() is False
        await pinger.fail("x")
    assert requests == [] and pinger.fail_url is None


async def test_stop_before_run_returns_immediately() -> None:
    requests, http = recording_client()
    pinger = HealthPinger(PING_URL, Source(), interval_s=60, http=http)
    async with http:
        await pinger.stop()
        await asyncio.wait_for(pinger.run(), timeout=1.0)
    assert requests == []


# ------------------------------------------------------------------------------------------------
# alert hook
# ------------------------------------------------------------------------------------------------


async def test_alert_hook_logs_pings_fail_and_posts_webhook(caplog: pytest.LogCaptureFixture) -> None:
    requests, http = recording_client()
    pinger = HealthPinger(PING_URL, Source(), interval_s=60, http=http)
    alert = make_alert_hook(pinger, "http://localhost/hook/abc", http)
    user_key = "buk_" + "c" * 40
    async with http:
        with caplog.at_level(logging.ERROR, logger="trusted_action_agent.health"):
            await alert("gateway_fatal", {"code": 4004, "reason": "replaced", "token": "secret-token-123456",
                                          "botUserKey": user_key})
    assert [(r.method, r.url.path) for r in requests] == [("POST", "/ping/0b7e3c1a-uuid/fail"), ("POST", "/hook/abc")]
    payload = json.loads(requests[1].content)
    assert payload["text"] == payload["content"]
    assert "gateway_fatal" in payload["text"] and "4004" in payload["text"]
    for request in requests:
        body = request.content.decode("utf-8")
        assert "secret-token-123456" not in body and user_key not in body
    record = next(r for r in caplog.records if getattr(r, "event", None) == "alert")
    assert record.fields["kind"] == "gateway_fatal"  # type: ignore[attr-defined]


async def test_alert_hook_cooldown_per_kind() -> None:
    requests, http = recording_client()
    now = [1000.0]
    alert = make_alert_hook(None, "http://localhost/hook", http, cooldown_s=300, clock=lambda: now[0])
    async with http:
        await alert("not_friend", {"n": 1})
        await alert("not_friend", {"n": 2})  # suppressed (logged only)
        await alert("ip_mismatch", {"n": 3})  # other kind -> sent
        now[0] += 301
        await alert("not_friend", {"n": 4})  # cooldown over -> sent
    texts = [json.loads(r.content)["text"] for r in requests]
    assert len(texts) == 3
    assert "not_friend" in texts[0] and "ip_mismatch" in texts[1] and '"n": 4' in texts[2]


async def test_alert_hook_never_raises_on_network_errors() -> None:
    requests, http = recording_client(exc=httpx.ConnectError("down"))
    pinger = HealthPinger(PING_URL, Source(), interval_s=60, http=http)
    alert = make_alert_hook(pinger, "http://localhost/hook", http)
    async with http:
        await alert("gateway_fatal", {"code": 4001})
    assert len(requests) == 2


async def test_alert_hook_without_targets_only_logs(caplog: pytest.LogCaptureFixture) -> None:
    requests, http = recording_client()
    alert = make_alert_hook(None, None, http)
    async with http:
        with caplog.at_level(logging.ERROR, logger="trusted_action_agent.health"):
            await alert("callback_ip_mismatch", {"status": 401})
    assert requests == []
    assert any(getattr(r, "event", None) == "alert" for r in caplog.records)
