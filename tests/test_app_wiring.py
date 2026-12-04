"""app: Runtime lifecycle with pure fakes, and build_runtime wiring of the real modules (``integration`` marker)."""
from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import socket
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx
import pytest

from trusted_action_agent.app import (
    EXIT_CONFIG,
    EXIT_ERROR,
    EXIT_GATEWAY_FATAL,
    EXIT_OK,
    LoopWatchdog,
    Runtime,
    RuntimeOverrides,
    _dir_writable,
    _ensure_parent_dir,
    _loop_watchdog_s,
    _preflight_settings,
    _rewrite_chains_for_test,
    _state_checks,
    build_runtime,
    main,
)
from trusted_action_agent.config import Settings, load_settings
from trusted_action_agent.interfaces import GatewayState, GatewayStatus, GatewayStopped, KakaoEvent, LLMSettings
from trusted_action_agent.logging_setup import close_logging

# ------------------------------------------------------------------------------------------------
# fakes
# ------------------------------------------------------------------------------------------------


class Recorder:
    def __init__(self) -> None:
        self.calls: list[Any] = []


class FakeStore:
    def __init__(self, rec: Recorder) -> None:
        self.rec = rec
        self.purges = 0

    async def open(self) -> None:
        self.rec.calls.append("store.open")

    async def close(self) -> None:
        self.rec.calls.append("store.close")

    async def purge(self, *, now_ts: float) -> int:
        self.purges += 1
        return 0


class FakeDispatcher:
    def __init__(self, rec: Recorder) -> None:
        self.rec = rec
        self.stats = {"inflight": 0, "queued": 0, "processed": 0}

    async def submit(self, event: KakaoEvent) -> bool:
        return True

    async def drain(self, timeout_s: float = 30.0) -> None:
        self.rec.calls.append(("dispatcher.drain", timeout_s))

    async def close(self) -> None:
        self.rec.calls.append("dispatcher.close")


class FakeGateway:
    def __init__(self, rec: Recorder, *, fatal_code: int | None = None, error: BaseException | None = None,
                 ready: bool = False, returns: bool = False) -> None:
        self.rec = rec
        self.fatal_code = fatal_code
        self.error = error
        self.ready = ready
        self.returns = returns
        self.status = GatewayStatus(heartbeat_interval_s=1.0)
        self._stopped: asyncio.Event | None = None

    async def run(self) -> None:
        self.rec.calls.append("gateway.run")
        self._stopped = self._stopped or asyncio.Event()
        if self.ready:
            now = time.monotonic()
            self.status.state = GatewayState.READY
            self.status.connected_since = now
            self.status.last_ack_at = now
        await asyncio.sleep(0)
        if self.error is not None:
            raise self.error
        if self.fatal_code is not None:
            raise GatewayStopped(self.fatal_code, "replaced by another connection")
        if self.returns:
            return
        await self._stopped.wait()

    async def stop(self) -> None:
        self.rec.calls.append("gateway.stop")
        self._stopped = self._stopped or asyncio.Event()
        self._stopped.set()

    def is_healthy(self, now: float) -> bool:
        return self.status.is_healthy(now)


class AlertSpy:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    async def __call__(self, kind: str, details: dict) -> None:
        self.calls.append((kind, details))


def _default_settings() -> Settings:
    return load_settings({"TEST_MODE": "1"}, env_file=None)


def make_runtime(rec: Recorder, *, settings: Settings | None = None, **kwargs: Any) -> Runtime:
    kwargs.setdefault("loop_watchdog_s", 0)
    return Runtime(
        settings=settings or _default_settings(),
        store=FakeStore(rec),  # type: ignore[arg-type]
        router=None,
        registry=None,
        action_client=None,
        handler=None,
        dispatcher=FakeDispatcher(rec),
        callback=None,  # type: ignore[arg-type]
        **kwargs,
    )


async def wait_until(cond: Callable[[], bool], timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        await asyncio.sleep(0.02)
    return cond()


# ------------------------------------------------------------------------------------------------
# Runtime lifecycle (unit, fakes only)
# ------------------------------------------------------------------------------------------------


async def test_gateway_stopped_returns_exit_3_and_alerts() -> None:
    rec, alert = Recorder(), AlertSpy()
    runtime = make_runtime(rec, gateway=FakeGateway(rec, fatal_code=4004), alert=alert)
    code = await asyncio.wait_for(runtime.start(), timeout=5)
    assert code == EXIT_GATEWAY_FATAL == 3
    assert alert.calls[0][0] == "gateway_fatal" and alert.calls[0][1]["code"] == 4004
    assert runtime.exit_reason == "gateway_fatal_4004" and isinstance(runtime.last_error, GatewayStopped)
    await runtime.stop()
    assert rec.calls[-1] == "store.close"


async def test_stop_makes_start_return_0_with_ordered_shutdown() -> None:
    rec = Recorder()
    runtime = make_runtime(rec, gateway=FakeGateway(rec))
    task = asyncio.create_task(runtime.start())
    await asyncio.sleep(0.05)
    await runtime.stop()
    assert await asyncio.wait_for(task, timeout=5) == EXIT_OK
    assert runtime.exit_reason == "stopped"
    calls = rec.calls
    assert calls[0] == "gateway.run"
    assert calls.index("gateway.stop") < calls.index(("dispatcher.drain", 20.0)) < calls.index("dispatcher.close") \
        < calls.index("store.close")
    await runtime.stop()  # idempotent
    assert calls.count("store.close") == 1 and calls.count("gateway.stop") == 1


async def test_concurrent_stop_calls_share_one_shutdown() -> None:
    rec = Recorder()
    runtime = make_runtime(rec, gateway=FakeGateway(rec))
    task = asyncio.create_task(runtime.start())
    await asyncio.sleep(0.02)
    await asyncio.gather(runtime.stop(), runtime.stop(), runtime.stop())
    assert await asyncio.wait_for(task, timeout=5) == EXIT_OK
    assert rec.calls.count("store.close") == 1


async def test_unexpected_event_source_error_returns_1_and_alerts() -> None:
    rec, alert = Recorder(), AlertSpy()
    runtime = make_runtime(rec, gateway=FakeGateway(rec, error=RuntimeError("socket exploded")), alert=alert)
    assert await asyncio.wait_for(runtime.start(), timeout=5) == EXIT_ERROR
    assert isinstance(runtime.last_error, RuntimeError) and runtime.exit_reason == "event_source_error"
    assert alert.calls and alert.calls[0][0] == "event_source_error"
    await runtime.stop()


async def test_event_source_ending_by_itself_is_an_error() -> None:
    rec = Recorder()
    runtime = make_runtime(rec, gateway=FakeGateway(rec, returns=True))
    assert await asyncio.wait_for(runtime.start(), timeout=5) == EXIT_ERROR
    assert runtime.exit_reason == "event_source_ended"
    await runtime.stop()


async def test_stop_before_start_and_double_start() -> None:
    rec = Recorder()
    runtime = make_runtime(rec, gateway=FakeGateway(rec))
    await runtime.stop()
    assert "gateway.stop" not in rec.calls  # never started -> nothing to close
    assert await runtime.start() == EXIT_OK
    assert "gateway.run" not in rec.calls
    with pytest.raises(RuntimeError):
        await runtime.start()


async def test_failing_alert_hook_does_not_change_the_exit_code() -> None:
    rec = Recorder()

    async def broken_alert(kind: str, details: dict) -> None:
        raise RuntimeError("alert transport down")

    runtime = make_runtime(rec, gateway=FakeGateway(rec, fatal_code=4001), alert=broken_alert)
    assert await asyncio.wait_for(runtime.start(), timeout=5) == EXIT_GATEWAY_FATAL
    await runtime.stop()


async def test_failing_shutdown_steps_are_logged_not_raised() -> None:
    rec = Recorder()
    runtime = make_runtime(rec, gateway=FakeGateway(rec))

    async def boom(timeout_s: float = 30.0) -> None:
        raise RuntimeError("drain failed")

    def sync_boom() -> None:  # a synchronous method raising before any awaitable exists
        raise NotImplementedError("dispatcher.close")

    runtime.dispatcher.drain = boom  # type: ignore[method-assign]
    runtime.dispatcher.close = sync_boom  # type: ignore[method-assign]
    task = asyncio.create_task(runtime.start())
    await asyncio.sleep(0.02)
    await runtime.stop()
    assert await asyncio.wait_for(task, timeout=5) == EXIT_OK
    assert "store.close" in rec.calls


async def test_purge_loop_runs_periodically() -> None:
    rec = Recorder()
    runtime = make_runtime(rec, gateway=FakeGateway(rec), purge_interval_s=0.02)
    task = asyncio.create_task(runtime.start())
    await asyncio.sleep(0.2)
    await runtime.stop()
    await asyncio.wait_for(task, timeout=5)
    assert runtime.store.purges >= 2  # type: ignore[attr-defined]


async def test_watch_loop_logs_health_transitions_and_stats(caplog: pytest.LogCaptureFixture) -> None:
    rec = Recorder()
    gateway = FakeGateway(rec, ready=True)
    runtime = make_runtime(rec, gateway=gateway, watch_interval_s=0.01, stats_interval_s=0.03)
    with caplog.at_level(logging.INFO, logger="trusted_action_agent.app"):
        task = asyncio.create_task(runtime.start())
        assert await wait_until(lambda: any(getattr(r, "event", None) == "app.healthy" for r in caplog.records))
        gateway.status.state = GatewayState.RESUMING
        assert await wait_until(lambda: any(getattr(r, "event", None) == "app.unhealthy" for r in caplog.records))
        await asyncio.sleep(0.05)
        await runtime.stop()
        await asyncio.wait_for(task, timeout=5)
    stats = [r for r in caplog.records if getattr(r, "event", None) == "ops.stats"]
    assert stats and stats[0].fields["gateway"]["state"] in ("ready", "resuming")  # type: ignore[attr-defined]
    assert stats[0].fields["dispatcher"]["inflight"] == 0  # type: ignore[attr-defined]


async def test_webhook_mode_serves_http_and_stops_cleanly() -> None:
    from fastapi import FastAPI

    web = FastAPI()

    @web.get("/healthz")
    async def healthz() -> dict:
        return {"ok": True}

    base = load_settings({"TEST_MODE": "1", "EVENT_MODE": "webhook", "WEBHOOK_HOST": "127.0.0.1"}, env_file=None)
    settings = dataclasses.replace(base, webhook=dataclasses.replace(base.webhook, port=0))
    rec = Recorder()
    runtime = make_runtime(rec, settings=settings, webhook_app=web)
    task = asyncio.create_task(runtime.start())
    try:
        assert await wait_until(lambda: runtime._server is not None and runtime._server.started, timeout=10)
        port = runtime._server.servers[0].sockets[0].getsockname()[1]
        async with httpx.AsyncClient() as client:
            response = await client.get(f"http://127.0.0.1:{port}/healthz")
        assert response.status_code == 200 and response.json() == {"ok": True}
        assert runtime._health_source().is_healthy(time.monotonic())
    finally:
        await runtime.stop()
    assert await asyncio.wait_for(task, timeout=10) == EXIT_OK


async def test_webhook_port_in_use_is_a_restartable_error() -> None:
    from fastapi import FastAPI

    blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(1)
    port = blocker.getsockname()[1]
    try:
        base = load_settings({"TEST_MODE": "1", "EVENT_MODE": "webhook", "WEBHOOK_HOST": "127.0.0.1",
                              "WEBHOOK_PORT": str(port)}, env_file=None)
        rec = Recorder()
        runtime = make_runtime(rec, settings=base, webhook_app=FastAPI())
        assert await asyncio.wait_for(runtime.start(), timeout=10) == EXIT_ERROR
        assert isinstance(runtime.last_error, RuntimeError)
        await runtime.stop()
    finally:
        blocker.close()


# ------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------


def test_rewrite_chains_for_test_mode() -> None:
    llm = LLMSettings()
    out = _rewrite_chains_for_test(llm, {"fake": object()})
    assert [m.provider for m in out.main_chain] == ["fake", "fake"] and out.guard_chain[0].provider == "fake"
    assert [m.model for m in out.main_chain] == ["claude-sonnet-5-5", "gpt-6.1-sol"]
    mixed = _rewrite_chains_for_test(llm, {"fake": object(), "anthropic": object()})
    assert [m.provider for m in mixed.main_chain] == ["anthropic", "fake"]
    assert _rewrite_chains_for_test(llm, {"anthropic": object()}) is llm
    assert [m.provider for m in llm.main_chain] == ["anthropic", "openai"]  # input untouched


def test_ensure_parent_dir(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b" / "bot.db"
    _ensure_parent_dir(str(target))
    assert target.parent.is_dir()
    _ensure_parent_dir(":memory:")  # no-op
    _ensure_parent_dir("file:shared?mode=memory")  # URI: no-op


def test_loop_watchdog_seconds_from_env() -> None:
    assert _loop_watchdog_s(load_settings({"TEST_MODE": "1"}, env_file=None)) == 120.0
    assert _loop_watchdog_s(load_settings({"TEST_MODE": "1", "LOOP_WATCHDOG_S": "0"}, env_file=None)) == 0.0
    assert _loop_watchdog_s(load_settings({"TEST_MODE": "1", "LOOP_WATCHDOG_S": "45"}, env_file=None)) == 45.0


def test_loop_watchdog_detects_a_stale_tick_once() -> None:
    now = [100.0]
    fired: list[float] = []
    dog = LoopWatchdog(10.0, clock=lambda: now[0], on_stall=fired.append)
    dog.last_tick = 100.0
    now[0] = 105.0
    assert dog.check() is False
    now[0] = 111.0
    assert dog.check() is True and fired == [11.0]
    now[0] = 200.0
    assert dog.check() is False and len(fired) == 1


async def test_loop_watchdog_is_quiet_on_a_live_loop_and_fires_when_blocked() -> None:
    fired: list[float] = []
    dog = LoopWatchdog(5.0, tick_s=0.01, check_s=0.01, on_stall=fired.append)
    dog.start(asyncio.get_running_loop())
    first = dog.last_tick
    await asyncio.sleep(0.15)
    dog.stop()
    assert fired == [] and dog.last_tick > first

    blocked = LoopWatchdog(0.1, tick_s=0.01, check_s=0.02, on_stall=fired.append)
    blocked.start(asyncio.get_running_loop())
    await asyncio.sleep(0.05)
    time.sleep(0.5)  # block the event loop on purpose
    blocked.stop()
    assert fired and fired[0] > 0.1


def test_state_checks_report_unwritable_directories(tmp_path: Path) -> None:
    ok = load_settings({"TEST_MODE": "1", "DB_PATH": str(tmp_path / "new" / "bot.db"), "LOG_DIR": str(tmp_path / "logs")},
                       env_file=None)
    checks = _state_checks(ok)
    assert checks["db_dir_writable"] is True and checks["log_dir_writable"] is True
    assert checks["db_path"].endswith("bot.db")
    assert _state_checks(load_settings({"TEST_MODE": "1"}, env_file=None))["db_dir_writable"] is True  # :memory:
    a_file = tmp_path / "not-a-dir"
    a_file.write_text("x", encoding="utf-8")
    assert _dir_writable(a_file) is False
    assert _dir_writable(a_file / "child") is False  # nearest existing parent is a file


def test_preflight_settings_never_touch_live_state() -> None:
    settings = load_settings({"TEST_MODE": "1", "DB_PATH": "data/live.db", "LOG_DIR": "/var/log/trusted-action-agent",
                              "HEALTHCHECK_URL": "http://127.0.0.1:9/ping"}, env_file=None)
    pre = _preflight_settings(settings)
    assert pre.store.path == ":memory:" and pre.ops.log_dir == "" and pre.ops.log_stdout is True
    assert pre.ops.healthcheck_url is None and pre.ops.alert_webhook_url is None
    assert settings.store.path == "data/live.db"  # original untouched


def test_main_returns_2_on_configuration_error(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("EVENT_MODE", "both")
    assert main(["--env-file", ""]) == EXIT_CONFIG
    err = capsys.readouterr().err
    assert "EVENT_MODE" in err and "Traceback" not in err


def test_main_returns_2_for_a_missing_env_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--env-file", str(tmp_path / "nope.env")]) == EXIT_CONFIG
    assert "not found" in capsys.readouterr().err


def test_main_production_without_token_fails_fast(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("TEST_MODE", "0")
    monkeypatch.delenv("KAKAO_BOT_TOKEN", raising=False)
    assert main(["--env-file", ""]) == EXIT_CONFIG
    assert "KAKAO_BOT_TOKEN" in capsys.readouterr().err


def test_help_names_the_console_script_and_says_fingerprint_validates_settings(
        monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])
    assert exit_info.value.code == 0
    text = " ".join(capsys.readouterr().out.split())
    assert text.startswith("usage: trusted-action-agent ")
    assert "--fingerprint validate the configuration like a normal start (exit 2 on a configuration error)" in text
    # as the help says: --fingerprint needs a valid configuration
    monkeypatch.setenv("TEST_MODE", "0")
    monkeypatch.delenv("KAKAO_BOT_TOKEN", raising=False)
    assert main(["--fingerprint", "--env-file", ""]) == EXIT_CONFIG
    assert "KAKAO_BOT_TOKEN" in capsys.readouterr().err


# ------------------------------------------------------------------------------------------------
# build_runtime wiring (integration: the real modules end to end)
# ------------------------------------------------------------------------------------------------


def _paths(repo_root: Path) -> dict[str, str]:
    return {
        "TOOLS_SPEC_PATH": str(repo_root / "examples" / "library" / "openapi.yaml"),
        "TOOLS_OVERRIDES_PATH": str(repo_root / "examples" / "library" / "actions.yaml"),
        "DOMAIN_RULES_PATH": str(repo_root / "examples" / "library" / "rules.md"),
    }


def _event(token: str = "local-1", msg_id: int = 891234567890123456) -> KakaoEvent:
    return KakaoEvent(
        type="MESSAGE_CREATE", event_key=f"id:{msg_id}", bot_group_key="bgk_wiring", bot_user_key="buk_wiring_user",
        callback_token=token, content="안녕하세요", message_id=msg_id, is_channel_chatroom=True,
        timestamp=datetime.now(timezone.utc), raw_timestamp=None, seq=None, params={}, received_at=time.monotonic(),
        source="local",
    )


@pytest.mark.integration
async def test_build_runtime_releases_resources_when_a_step_fails(repo_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from trusted_action_agent import app as app_module
    from trusted_action_agent.agent.handler import TurnHandler

    created: list[httpx.AsyncClient] = []
    real_new_http = app_module._new_http

    def tracking_new_http(timeout_s: float, connect_s: float) -> httpx.AsyncClient:
        client = real_new_http(timeout_s, connect_s)
        created.append(client)
        return client

    async def failing_prepare(self: Any) -> None:
        raise RuntimeError("prepare exploded")

    monkeypatch.setattr(app_module, "_new_http", tracking_new_http)
    monkeypatch.setattr(TurnHandler, "prepare", failing_prepare)
    rec = Recorder()
    settings = load_settings({"TEST_MODE": "1", **_paths(repo_root)}, env_file=None)
    with pytest.raises(RuntimeError, match="prepare exploded"):
        await build_runtime(settings, overrides=RuntimeOverrides(store=FakeStore(rec), llm_providers={"fake": object()}))  # type: ignore[dict-item]
    assert rec.calls == ["store.open", "store.close"]
    assert created and all(client.is_closed for client in created)


@pytest.mark.integration
async def test_build_runtime_passes_the_gateway_connect_override(repo_root: Path) -> None:
    def connect(url: str, **kwargs: Any) -> Any:
        raise AssertionError("not called while building")

    settings = load_settings({"TEST_MODE": "1", **_paths(repo_root)}, env_file=None)
    for override, expected in ((RuntimeOverrides(gateway_connect=connect), connect), (None, None)):
        runtime = await build_runtime(settings, overrides=override)
        try:
            assert runtime.gateway is not None and runtime.gateway._connect is expected
        finally:
            await runtime.stop()


@pytest.mark.integration
def test_main_once_preflight_prints_summary(repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                            capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.chdir(repo_root)
    for key, value in {"TEST_MODE": "1", "LOG_DIR": str(tmp_path / "logs"), **_paths(repo_root)}.items():
        monkeypatch.setenv(key, value)

    stats: dict = {}

    async def probe() -> None:  # a runtime built from the same env: its health stats carry the fingerprint
        runtime = await build_runtime(load_settings(env_file=None))
        stats.update(runtime.stats())
        await runtime.stop()

    asyncio.run(probe())
    assert main(["--fingerprint", "--env-file", ""]) == EXIT_OK
    printed = json.loads(capsys.readouterr().out)
    try:
        assert main(["--once", "--env-file", ""]) == EXIT_OK
    finally:
        close_logging()
    out = capsys.readouterr().out
    start = out.index("{\n")
    summary = json.loads(out[start: out.index("\n}", start) + 2])
    assert summary["ok"] is True and summary["test_mode"] is True and summary["event_mode"] == "gateway"
    assert summary["tools"] and summary["system_prompt_chars"] > 0
    assert not (tmp_path / "logs").exists()  # preflight never writes log files
    # one fingerprint everywhere: --fingerprint, --once (computed before the preflight overrides), the
    # app.fingerprint log line, and the health stats of a runtime built from the same env
    fingerprint = summary["fingerprint"]
    assert fingerprint["code_hash"] == printed["code_hash"] and fingerprint["config_hash"] == printed["config_hash"]
    logged = [json.loads(line) for line in out.splitlines() if '"event":"app.fingerprint"' in line]
    assert len(logged) == 1 and logged[0]["code_hash"] == printed["code_hash"]
    assert logged[0]["config_hash"] == printed["config_hash"]
    assert stats["fingerprint"] == {"code_hash": printed["code_hash"], "config_hash": printed["config_hash"]}


def test_health_source_goes_unhealthy_when_turns_mostly_fail() -> None:
    """A READY gateway with every turn ending in T15 must stop the Healthchecks ping."""
    from trusted_action_agent.app import _TurnAwareHealth

    class Base:
        healthy = True

        def is_healthy(self, now: float) -> bool:
            return self.healthy

    class Disp:
        bad = False

        def degraded(self, now: float) -> bool:
            return self.bad

    base, disp = Base(), Disp()
    source = _TurnAwareHealth(base, disp)
    assert source.is_healthy(1.0)
    disp.bad = True
    assert not source.is_healthy(1.0)
    disp.bad, base.healthy = False, False
    assert not source.is_healthy(1.0)
    assert _TurnAwareHealth(Base(), object()).is_healthy(1.0)  # dispatcher without degraded()


@pytest.mark.parametrize("content", ["openapi: [unclosed", None])
async def test_build_failure_from_config_files_exits_with_config_code(tmp_path: Path, content: str | None) -> None:
    """A malformed / missing TOOLS_SPEC_PATH cannot be fixed by a restart -> exit 2
    (RestartPreventExitStatus) instead of a 3-second crash loop."""
    from trusted_action_agent.app import EXIT_CONFIG, _serve

    spec = tmp_path / "spec.yaml"
    if content is not None:
        spec.write_text(content, encoding="utf-8")
    settings = load_settings({"TEST_MODE": "1", "TOOLS_SPEC_PATH": str(spec)}, env_file=None)
    assert await _serve(settings, once=True) == EXIT_CONFIG
