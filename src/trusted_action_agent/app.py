"""Composition root and CLI entry point.

build_runtime(settings, overrides) wires, in this order:
  store = overrides.store or SQLiteStore(settings.store); await store.open()   (parent dir created)
  providers = overrides.llm_providers or llm.build_providers(settings.llm, settings.env,
              test_mode=settings.ops.test_mode, fake_script=overrides.fake_script)
  if test_mode: chain entries whose provider is absent are rewritten to "fake" (idempotent with
              load_settings, which already did it for TEST_MODE=1)
  router = LLMRouter(providers, settings.llm)
  registry = ToolRegistry.load(settings.tools)
  action_http = overrides.action_http or httpx.AsyncClient(timeout=...)   (owned -> closed on stop)
  action_client = ActionClient(settings.tools, action_http)
  classifier = LLMGuardClassifier(router, settings.guard) if settings.guard.classifier_enabled else None
  input_guard = InputGuard(settings.guard, classifier=classifier); rate_limiter = RateLimiter(store, ...)
  prompt_builder = SystemPromptBuilder(settings.agent, settings.guard)   (BOT_SCENARIO role/scope wording;
              templates.use_scenario(settings.agent.scenario) ran first, before anything renders)
  handler = TurnHandler(..., output_guard=<provisional>); await handler.prepare()
  handler.output_guard = OutputGuard(settings.guard, system_prompt=handler.system_prompt,
                 tool_names=registry.tool_names(), template_texts=templates.all_texts(),
                 extra_secrets=<bot token, action key, LLM keys, salt, webhook header values>)
  (assigned after prepare() because it needs the final system prompt)
  pinger = HealthPinger(settings.ops.healthcheck_url, <gateway | webhook server | always>, ...)
  alert = overrides.alert or make_alert_hook(pinger, settings.ops.alert_webhook_url, ops_http)
  callback = overrides.callback or KakaoCallbackClient(settings.callback, overrides.kakao_http or own client)
  dispatcher = Dispatcher(store=..., handler=..., callback=..., settings=settings.agent, alert=alert)
  event_mode gateway -> gateway = GatewayClient(settings.gateway, dispatcher, alert=alert,
                                                  connect=overrides.gateway_connect)
             webhook -> webhook_app = create_webhook_app(settings.webhook, dispatcher)   (never both)
Other modules are imported lazily inside build_runtime so this module (and ``--help``) imports fast
and its own tests do not depend on other modules' import health.

Runtime.start(): serves the event source (gateway.run(), or uvicorn for the webhook app with uvicorn's
own signal capture disabled) plus background tasks: pinger.run(), an hourly store.purge, a watch loop
(logs ``app.healthy`` / ``app.unhealthy`` transitions and ``ops.stats`` every 10 min) and an event-loop
watchdog thread (a loop blocked for LOOP_WATCHDOG_S -> stack dump + exit 1 so systemd restarts us).
Exit codes: 0 normal stop; 3 GatewayStopped (4001/4003/4004: alert("gateway_fatal") first; systemd
RestartPreventExitStatus=3 keeps us down. With GATEWAY_4004_RETRY=1 a 4004 is instead a slow
reconnect inside the gateway client - 120 s / 600 s waits, the process stays up); 1 any other failure of the
event source (systemd restarts). main() returns 2 for configuration errors.
Runtime.stop() (idempotent; SIGTERM/SIGINT): stop intake (gateway close 1000 / uvicorn exit),
dispatcher.drain(20) + close, stop background tasks, close owned HTTP clients, store.close().

main(): --env-file (default .env; "" = none), --mode gateway|webhook, --test-mode, --once (preflight:
build the runtime WITHOUT connecting anywhere - in-memory DB, stdout logs only - print a JSON summary
incl. whether the real DB/log directories are writable; exit 0, or 2 when they are not; safe to run on
the server while the service is up because it never opens the gateway), --fingerprint (load and
validate the configuration like a normal start - exit 2 on a configuration error - then print
code_hash / config_hash and exit; no runtime, no network). Every start logs ``app.fingerprint`` once
(computed before the --once overrides); ``Runtime.stats()`` (app.healthy / ops.stats) repeats both hashes and ``--once``
prints them under "fingerprint" (trusted_action_agent/fingerprint.py).
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import dataclasses
import faulthandler
import json
import logging
import os
import signal
import ssl
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Sequence

import httpx

from trusted_action_agent import __version__, refdate
from trusted_action_agent.config import (
    DEFAULT_LOOP_WATCHDOG_S,
    Settings,
    config_warnings,
    format_chain_entry,
    load_settings,
    secret_values,
    unknown_env_file_keys,
)
from trusted_action_agent.fingerprint import fingerprint as compute_fingerprint
from trusted_action_agent.health import HealthPinger, make_alert_hook
from trusted_action_agent.interfaces import (
    JSON,
    AlertHook,
    CallbackSender,
    FakeScript,
    GatewayStopped,
    LLMProvider,
    LLMSettings,
    Store,
    ToolKind,
)
from trusted_action_agent.logging_setup import log_event, register_secrets, setup_logging

__all__ = [
    "Runtime",
    "RuntimeOverrides",
    "build_runtime",
    "main",
    "LoopWatchdog",
    "EXIT_OK",
    "EXIT_ERROR",
    "EXIT_CONFIG",
    "EXIT_GATEWAY_FATAL",
]

EXIT_OK = 0
EXIT_ERROR = 1  # unexpected failure -> systemd Restart=always restarts us
EXIT_CONFIG = 2  # bad configuration / usage (argparse also exits 2) -> restarting will not help
EXIT_GATEWAY_FATAL = 3  # 4001/4003/4004 (4004 unless GATEWAY_4004_RETRY=1) -> systemd RestartPreventExitStatus keeps us down

logger = logging.getLogger("trusted_action_agent.app")


@dataclass(slots=True)
class RuntimeOverrides:
    """Test/eval injection points. Anything None is built from settings.

    ``store`` must be an UNOPENED Store: build_runtime opens it and Runtime.stop() closes it.
    ``action_http`` / ``kakao_http`` are borrowed (never closed by the runtime); clients the runtime
    creates itself are closed on stop. ``alert`` replaces the Healthchecks/webhook alert hook.
    ``gateway_connect`` replaces the websocket connect factory of GatewayClient (the eval harness opens
    its loopback fake gateway with ``proxy=None``)."""

    store: Store | None = None
    llm_providers: dict[str, LLMProvider] | None = None
    fake_script: FakeScript | None = None
    callback: CallbackSender | None = None
    action_http: httpx.AsyncClient | None = None
    kakao_http: httpx.AsyncClient | None = None
    alert: Any | None = None  # AlertHook
    gateway_connect: Callable[..., Any] | None = None  # GatewayClient(connect=...); None = websockets connect


class _AlwaysHealthy:
    def is_healthy(self, now: float) -> bool:
        return True


class _HealthProxy:
    """HealthSource whose target is bound after construction (the pinger exists before the gateway)."""

    def __init__(self) -> None:
        self.target: Any = None

    def bind(self, target: Any) -> None:
        self.target = target

    def is_healthy(self, now: float) -> bool:
        return bool(self.target is not None and self.target.is_healthy(now))


class _WebhookHealth:
    """Healthy while the embedded uvicorn server is up (webhook mode has no gateway to watch)."""

    def __init__(self, runtime: "Runtime") -> None:
        self.runtime = runtime

    def is_healthy(self, now: float) -> bool:
        server = self.runtime._server
        return bool(server is not None and server.started and not server.should_exit)


class _TurnAwareHealth:
    """Event-source health AND "turns are not mostly failing": a green WebSocket while every user gets
    the T15 error fallback (LLM keys out of credit, hung store) must stop the Healthchecks ping too."""

    def __init__(self, base: Any, dispatcher: Any) -> None:
        self.base = base
        self.dispatcher = dispatcher

    def is_healthy(self, now: float) -> bool:
        if not self.base.is_healthy(now):
            return False
        degraded = getattr(self.dispatcher, "degraded", None)
        if degraded is None:
            return True
        try:
            return not degraded(now)
        except Exception:  # a broken stats source must not hide a healthy gateway
            return True


class LoopWatchdog:
    """Detects a blocked asyncio event loop from a helper thread.

    The loop refreshes ``last_tick`` every ``tick_s``; the thread checks every ``check_s``. When the
    tick is older than ``threshold_s`` it calls ``on_stall(age)``; the default dumps all thread stacks
    to stderr (journald) and exits the process with code 1 so systemd (Restart=always) restarts it.
    A healthy loop can never be blocked that long, so this only fires on a real hang."""

    def __init__(
        self,
        threshold_s: float,
        *,
        tick_s: float = 1.0,
        check_s: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        on_stall: Callable[[float], None] | None = None,
    ) -> None:
        self.threshold_s = threshold_s
        self.tick_s = tick_s
        self.check_s = check_s if check_s is not None else max(0.5, min(10.0, threshold_s / 4))
        self.clock = clock
        self.on_stall = on_stall or _exit_on_stall
        self.last_tick = clock()
        self.fired = False
        self._stop = threading.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._handle: asyncio.TimerHandle | None = None
        self._thread: threading.Thread | None = None

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self.last_tick = self.clock()
        self._handle = loop.call_later(self.tick_s, self._tick)
        self._thread = threading.Thread(target=self._watch, name="runtime-loop-watchdog", daemon=True)
        self._thread.start()

    def _tick(self) -> None:
        self.last_tick = self.clock()
        if not self._stop.is_set() and self._loop is not None:
            self._handle = self._loop.call_later(self.tick_s, self._tick)

    def check(self) -> bool:
        """Return True (and call on_stall once) when the loop has not ticked for threshold_s."""
        age = self.clock() - self.last_tick
        if age > self.threshold_s and not self.fired:
            self.fired = True
            self.on_stall(age)
            return True
        return False

    def _watch(self) -> None:
        while not self._stop.wait(self.check_s):
            if self.check():
                return

    def stop(self) -> None:
        self._stop.set()
        if self._handle is not None:
            self._handle.cancel()


def _exit_on_stall(age: float) -> None:  # pragma: no cover - kills the process by design
    line = json.dumps(
        {"level": "CRITICAL", "logger": "trusted_action_agent.app", "event": "app.loop_stalled",
         "msg": "event loop blocked; dumping stacks and exiting 1 for a systemd restart", "age_s": round(age, 1)}
    )
    try:
        os.write(2, (line + "\n").encode())
        faulthandler.dump_traceback(all_threads=True)
    finally:
        os._exit(EXIT_ERROR)


@dataclass(slots=True)
class Runtime:
    settings: Settings
    store: Store
    router: Any  # LLMRouter
    registry: Any  # ToolRegistry
    action_client: Any  # ActionClient
    handler: Any  # TurnHandler
    dispatcher: Any  # Dispatcher (EventSink)
    callback: CallbackSender
    gateway: Any | None = None  # GatewayClient
    webhook_app: Any | None = None  # FastAPI
    pinger: Any | None = None  # HealthPinger
    alert: AlertHook | None = None
    purge_interval_s: float = 3600.0
    stats_interval_s: float = 600.0
    watch_interval_s: float = 5.0
    loop_watchdog_s: float = DEFAULT_LOOP_WATCHDOG_S  # 0 disables
    drain_timeout_s: float = 20.0
    exit_reason: str | None = None
    last_error: BaseException | None = None
    # code_hash / config_hash (trusted_action_agent/fingerprint.py); main() replaces it with the value it computed
    # BEFORE the --once preflight overrides, so --once and the service report the same config_hash
    fingerprint: JSON | None = None
    _http_clients: list[httpx.AsyncClient] = field(default_factory=list, init=False, repr=False)
    _server: Any = field(default=None, init=False, repr=False)
    _stop_requested: asyncio.Event | None = field(default=None, init=False, repr=False)
    _stop_task: asyncio.Task[None] | None = field(default=None, init=False, repr=False)
    _main_task: asyncio.Task[None] | None = field(default=None, init=False, repr=False)
    _bg_tasks: list[asyncio.Task[Any]] = field(default_factory=list, init=False, repr=False)
    _watchdog: LoopWatchdog | None = field(default=None, init=False, repr=False)
    _started: bool = field(default=False, init=False, repr=False)
    _healthy: bool | None = field(default=None, init=False, repr=False)

    # ---------------------------------------------------------------------------------- serving

    async def start(self) -> int:
        """Serve until stopped; returns the process exit code (0 normal, 3 fatal gateway close,
        1 when the event source failed unexpectedly)."""
        if self._started:
            raise RuntimeError("Runtime.start() may only be called once")
        self._started = True
        stop_event = self._stop_event()
        if stop_event.is_set():
            return EXIT_OK
        self._main_task = asyncio.create_task(self._serve_events(), name="runtime.events")
        self._bg_tasks = [
            asyncio.create_task(self._run_pinger(), name="runtime.health"),
            asyncio.create_task(self._purge_loop(), name="runtime.purge"),
            asyncio.create_task(self._watch_loop(), name="runtime.watch"),
        ]
        if self.loop_watchdog_s > 0:
            self._watchdog = LoopWatchdog(self.loop_watchdog_s)
            self._watchdog.start(asyncio.get_running_loop())
        log_event(logger, "app.serving", mode=self.settings.ops.event_mode, version=self.settings.ops.app_version,
                  test_mode=self.settings.ops.test_mode, pid=os.getpid())

        stop_wait = asyncio.create_task(stop_event.wait(), name="runtime.stop_wait")
        try:
            await asyncio.wait({self._main_task, stop_wait}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            stop_wait.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await stop_wait
        if not self._main_task.done():  # stop requested: stop() closes the event source
            await asyncio.wait({self._main_task}, timeout=30.0)

        code = EXIT_OK
        task = self._main_task
        exc = task.exception() if task.done() and not task.cancelled() else None
        if isinstance(exc, GatewayStopped):
            self.exit_reason, self.last_error = f"gateway_fatal_{exc.code}", exc
            log_event(logger, "app.gateway_fatal", level=logging.CRITICAL, code=exc.code, reason=exc.reason)
            await self._alert("gateway_fatal", {"code": exc.code, "reason": exc.reason, "exit_code": EXIT_GATEWAY_FATAL})
            code = EXIT_GATEWAY_FATAL
        elif exc is not None:
            self.exit_reason, self.last_error = "event_source_error", exc
            log_event(logger, "app.crash", level=logging.CRITICAL, error=f"{type(exc).__name__}: {exc}",
                      exc_info=(type(exc), exc, exc.__traceback__))
            await self._alert("event_source_error", {"error": f"{type(exc).__name__}: {exc}"})
            code = EXIT_ERROR
        elif task.done() and not stop_event.is_set():
            self.exit_reason = "event_source_ended"
            log_event(logger, "app.event_source_ended", level=logging.ERROR)
            code = EXIT_ERROR
        else:
            self.exit_reason = self.exit_reason or "stopped"
        log_event(logger, "app.serve_end", code=code, reason=self.exit_reason)
        return code

    async def stop(self) -> None:
        """Graceful shutdown; safe to call several times and from a signal handler."""
        if self._stop_task is None:
            self._stop_task = asyncio.create_task(self._shutdown(), name="runtime.shutdown")
        await asyncio.shield(self._stop_task)

    def summary(self) -> JSON:
        """What ``--once`` prints: enough to verify the configuration without connecting."""
        s = self.settings

        def attempt(fn: Callable[[], Any], default: Any) -> Any:
            try:
                return fn()
            except Exception:
                return default

        return {
            "ok": True,
            "version": s.ops.app_version,
            "event_mode": s.ops.event_mode,
            "test_mode": s.ops.test_mode,
            "tools": attempt(lambda: list(self.registry.tool_names()), []),
            "write_tools": attempt(lambda: [e.id for e in self.registry.endpoints(kind=ToolKind.WRITE)], []),
            "system_prompt_chars": len(getattr(self.handler, "system_prompt", "") or ""),
            "llm_main_chain": [format_chain_entry(m) for m in s.llm.main_chain],
            "llm_guard_chain": [format_chain_entry(m) for m in s.llm.guard_chain],
            "providers": sorted(attempt(lambda: list(self.router.providers), [])),
            "action_base_url": s.tools.base_url,
            "reference_date": refdate.describe(s.agent),
            **({"reference_today": attempt(lambda: refdate.reference_today(s.agent).isoformat(), None)}
               if refdate.is_auto(s.agent.reference_date) else {}),
            "scenario": s.agent.scenario,
            "menu_quick_replies": list(s.agent.menu_quick_replies),
            "bot_mention_name": s.agent.bot_mention_name,
            "mask_pii": s.guard.mask_pii,
            "gateway_4004_retry": s.gateway.superseded_retry,
            "user_daily_tokens": s.guard.per_user_daily_tokens,
            "global_daily_tokens": s.guard.global_daily_tokens,
            "healthcheck": bool(s.ops.healthcheck_url),
            "alert_webhook": bool(s.ops.alert_webhook_url),
            "fingerprint": self.fingerprint,
        }

    def stats(self, now: float | None = None) -> JSON:
        now = time.monotonic() if now is None else now
        out: JSON = {"mode": self.settings.ops.event_mode}
        if self.fingerprint:
            fp = self.fingerprint
            out["fingerprint"] = {"code_hash": fp.get("code_hash"), "config_hash": fp.get("config_hash")}
        gw = self.gateway
        if gw is not None:
            st = getattr(gw, "status", None)
            if st is not None:
                out["gateway"] = {
                    "state": getattr(getattr(st, "state", None), "value", str(getattr(st, "state", ""))),
                    "reconnects": getattr(st, "reconnects", None),
                    "resumes": getattr(st, "resumes", None),
                    "last_close_code": getattr(st, "last_close_code", None),
                    "superseded": getattr(st, "superseded", None),
                    "ack_age_s": _age(now, getattr(st, "last_ack_at", None)),
                    "dispatch_age_s": _age(now, getattr(st, "last_dispatch_at", None)),
                }
        with contextlib.suppress(Exception):
            out["dispatcher"] = dict(getattr(self.dispatcher, "stats", {}) or {})
        if self.pinger is not None and hasattr(self.pinger, "stats"):
            with contextlib.suppress(Exception):
                out["health"] = self.pinger.stats()
        with contextlib.suppress(Exception):
            out["usage"] = dataclasses.asdict(self.router.usage_totals())
        return out

    # ---------------------------------------------------------------------------------- internals

    def _stop_event(self) -> asyncio.Event:
        if self._stop_requested is None:
            self._stop_requested = asyncio.Event()
        return self._stop_requested

    def _health_source(self) -> Any:
        if self.gateway is not None:
            base: Any = self.gateway
        elif self.webhook_app is not None:
            base = _WebhookHealth(self)
        else:
            return _AlwaysHealthy()
        return _TurnAwareHealth(base, self.dispatcher)

    async def _serve_events(self) -> None:
        if self.gateway is not None:
            await self.gateway.run()
        elif self.webhook_app is not None:
            await self._serve_webhook()
        else:
            await self._stop_event().wait()

    async def _serve_webhook(self) -> None:
        import uvicorn

        class _EmbeddedServer(uvicorn.Server):
            """uvicorn must not steal SIGINT/SIGTERM: main() owns signals and calls Runtime.stop()."""

            @contextlib.contextmanager
            def capture_signals(self):  # type: ignore[override]
                yield

            def install_signal_handlers(self) -> None:  # older uvicorn versions
                return None

        wh = self.settings.webhook
        config = uvicorn.Config(
            self.webhook_app,
            host=wh.host,
            port=wh.port,
            log_config=None,
            access_log=False,
            server_header=False,
            proxy_headers=True,
            timeout_graceful_shutdown=5,
        )
        self._server = _EmbeddedServer(config)
        log_event(logger, "wh.listen", host=wh.host, port=wh.port)
        try:
            await self._server.serve()
        except SystemExit as exc:  # uvicorn calls sys.exit(3) on startup failure (e.g. port in use)
            raise RuntimeError(f"webhook server failed to start (uvicorn exit {exc.code})") from None

    async def _run_pinger(self) -> None:
        if self.pinger is None:
            return
        try:
            await self.pinger.run()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log_event(logger, "health.error", level=logging.WARNING, error=f"{type(exc).__name__}: {exc}")

    async def _purge_loop(self) -> None:
        while True:
            await asyncio.sleep(self.purge_interval_s)
            try:
                deleted = await self.store.purge(now_ts=time.time())
                log_event(logger, "ops.purge", deleted=deleted)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log_event(logger, "ops.purge_error", level=logging.WARNING, error=f"{type(exc).__name__}: {exc}")

    async def _watch_loop(self) -> None:
        source = self._health_source()
        next_stats = time.monotonic() + self.stats_interval_s
        while True:
            await asyncio.sleep(self.watch_interval_s)
            now = time.monotonic()
            try:
                try:
                    healthy = bool(source.is_healthy(now))
                except Exception:
                    healthy = False
                if healthy and self._healthy is not True:
                    log_event(logger, "app.healthy", **self.stats(now))
                elif not healthy and self._healthy is True:
                    log_event(logger, "app.unhealthy", level=logging.WARNING, **self.stats(now))
                self._healthy = healthy
                if now >= next_stats:
                    next_stats = now + self.stats_interval_s
                    log_event(logger, "ops.stats", **self.stats(now))
            except Exception as exc:  # the watcher must outlive any bug in a stats source
                log_event(logger, "app.watch_error", level=logging.WARNING, error=f"{type(exc).__name__}: {exc}")

    async def _alert(self, kind: str, details: JSON) -> None:
        if self.alert is None:
            return
        try:
            await asyncio.wait_for(self.alert(kind, details), timeout=30.0)
        except Exception as exc:
            log_event(logger, "alert.error", level=logging.WARNING, kind=kind, error=type(exc).__name__)

    async def _shutdown(self) -> None:
        log_event(logger, "app.stopping")
        self._stop_event().set()
        # 1. stop intake (a gateway that never ran - e.g. --once - has nothing to close)
        if self.gateway is not None and self._started:
            await _step("gateway.stop", lambda: self.gateway.stop(), 10.0)
        if self._server is not None:
            self._server.should_exit = True
        # 2. finish in-flight turns (they still need the store and HTTP clients)
        await _step("dispatcher.drain", lambda: self.dispatcher.drain(self.drain_timeout_s), self.drain_timeout_s + 5.0)
        await _step("dispatcher.close", lambda: self.dispatcher.close(), 10.0)
        # 3. background work
        if self._watchdog is not None:
            self._watchdog.stop()
        if self.pinger is not None:
            await _step("pinger.stop", lambda: self.pinger.stop(), 5.0)
        for task in self._bg_tasks:
            task.cancel()
        if self._bg_tasks:
            await asyncio.wait(self._bg_tasks, timeout=5.0)
        if self._main_task is not None and not self._main_task.done():
            await asyncio.wait({self._main_task}, timeout=10.0)
            if not self._main_task.done():
                self._main_task.cancel()
                await asyncio.wait({self._main_task}, timeout=2.0)
        for task in [*self._bg_tasks, *([self._main_task] if self._main_task else [])]:
            if not task.done() or task.cancelled():
                continue
            error = task.exception()  # retrieving it avoids "exception was never retrieved" noise
            if error is not None and task is not self._main_task:
                log_event(logger, "app.task_error", level=logging.WARNING, task=task.get_name(), error=repr(error))
        # 4. resources: owned HTTP clients, then the store last
        for client in self._http_clients:
            await _step("http.close", client.aclose, 5.0)
        await _step("store.close", lambda: self.store.close(), 10.0)
        log_event(logger, "app.stopped", reason=self.exit_reason)


async def _step(name: str, call: Callable[[], Awaitable[Any]], timeout: float) -> None:
    """Run one shutdown step; failures (even synchronous ones) and timeouts are logged, never raised."""
    try:
        await asyncio.wait_for(call(), timeout=timeout)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log_event(logger, "app.stop_step_failed", level=logging.WARNING, step=name, error=f"{type(exc).__name__}: {exc}")


def _age(now: float, then: float | None) -> float | None:
    return None if then is None else round(now - then, 1)


def _ensure_parent_dir(db_path: str) -> None:
    if not db_path or db_path == ":memory:" or db_path.startswith("file:"):
        return
    Path(db_path).expanduser().parent.mkdir(parents=True, exist_ok=True)


def _rewrite_chains_for_test(llm: LLMSettings, providers: dict[str, Any]) -> LLMSettings:
    """TEST_MODE: chain entries whose provider is absent are pointed at the "fake" provider."""
    if "fake" not in providers:
        return llm

    def fix(chain: list[Any]) -> list[Any]:
        return [spec if spec.provider in providers else dataclasses.replace(spec, provider="fake") for spec in chain]

    return dataclasses.replace(llm, main_chain=fix(llm.main_chain), guard_chain=fix(llm.guard_chain))


_SSL_CONTEXT: ssl.SSLContext | None = None


def _shared_ssl_context() -> ssl.SSLContext:
    """One verified TLS context for every client we create (loading the CA bundle costs ~0.4 s each)."""
    global _SSL_CONTEXT
    if _SSL_CONTEXT is None:
        _SSL_CONTEXT = httpx.create_ssl_context()
    return _SSL_CONTEXT


def _new_http(timeout_s: float, connect_s: float) -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=connect_s), follow_redirects=False,
                             verify=_shared_ssl_context())


def _loop_watchdog_s(settings: Settings) -> float:
    raw = (settings.env.get("LOOP_WATCHDOG_S") or "").strip()
    try:
        return max(0.0, float(raw)) if raw else DEFAULT_LOOP_WATCHDOG_S
    except ValueError:
        return DEFAULT_LOOP_WATCHDOG_S


async def build_runtime(settings: Settings, *, overrides: RuntimeOverrides | None = None) -> Runtime:
    """Wire every module (order in the module docstring). Resources created here are released if a
    later step fails; on success Runtime.stop() releases them."""
    from trusted_action_agent.agent.dispatcher import Dispatcher
    from trusted_action_agent.agent.handler import TurnHandler
    from trusted_action_agent.agent.media import MediaProcessor
    from trusted_action_agent.agent.prompts import SystemPromptBuilder
    from trusted_action_agent.guard import templates
    from trusted_action_agent.guard.classifier import LLMGuardClassifier
    from trusted_action_agent.guard.input_guard import InputGuard
    from trusted_action_agent.guard.limits import RateLimiter
    from trusted_action_agent.guard.output_guard import OutputGuard
    from trusted_action_agent.kakao.callback import KakaoCallbackClient
    from trusted_action_agent.llm import build_providers
    from trusted_action_agent.llm.router import LLMRouter
    from trusted_action_agent.store.sqlite_store import SQLiteStore
    from trusted_action_agent.tools.http_client import ActionClient
    from trusted_action_agent.tools.registry import ToolRegistry

    ov = overrides or RuntimeOverrides()
    register_secrets(*secret_values(settings))
    # BOT_SCENARIO: the process-wide template set (texts + quick replies) for this audience preset;
    # before anything reads templates (output-guard exclusions, handler, dispatcher fallbacks)
    templates.use_scenario(settings.agent.scenario)
    owned_http: list[httpx.AsyncClient] = []
    store: Store | None = None
    try:
        # 1. store
        if ov.store is not None:
            store = ov.store
        else:
            _ensure_parent_dir(settings.store.path)
            store = SQLiteStore(settings.store)
        await store.open()

        # 2-3. providers + router
        if ov.llm_providers is not None:
            providers: dict[str, Any] = dict(ov.llm_providers)
        else:
            providers = dict(build_providers(settings.llm, settings.env, test_mode=settings.ops.test_mode,
                                             fake_script=ov.fake_script))
        if settings.ops.test_mode:
            settings = dataclasses.replace(settings, llm=_rewrite_chains_for_test(settings.llm, providers))
        router = LLMRouter(providers, settings.llm)

        # 4-5. tools
        registry = ToolRegistry.load(settings.tools)
        action_http = ov.action_http
        if action_http is None:
            action_http = _new_http(settings.tools.timeout_s, settings.tools.connect_timeout_s)
            owned_http.append(action_http)
        action_client = ActionClient(settings.tools, action_http)

        # 6. guards + handler
        classifier = LLMGuardClassifier(router, settings.guard) if settings.guard.classifier_enabled else None
        input_guard = InputGuard(settings.guard, classifier=classifier)
        rate_limiter = RateLimiter(store, settings.guard)
        prompt_builder = SystemPromptBuilder(settings.agent, settings.guard)
        tool_names = list(registry.tool_names())
        template_texts = list(templates.all_texts())
        extra_secrets = secret_values(settings, include_canary=False, include_urls=False)

        def output_guard_for(system_prompt: str) -> Any:
            return OutputGuard(settings.guard, system_prompt=system_prompt, tool_names=tool_names,
                               template_texts=template_texts, extra_secrets=extra_secrets)

        handler = TurnHandler(
            settings=settings.agent,
            tools_settings=settings.tools,
            store=store,
            router=router,
            registry=registry,
            action_client=action_client,
            input_guard=input_guard,
            # provisional (the constructor needs one; prepare() builds the prompt); replaced right after
            output_guard=output_guard_for("(provisional: system prompt not built yet)"),
            rate_limiter=rate_limiter,
            prompt_builder=prompt_builder,
            media_processor=MediaProcessor(
                api_key=settings.env.get("OPENAI_API_KEY", ""),
                model=settings.env.get("AUDIO_TRANSCRIBE_MODEL"),
                host_suffix=settings.env.get("MEDIA_HOST_SUFFIX", ""),
                enabled=not settings.ops.test_mode,
            ),
        )
        await handler.prepare()
        handler.output_guard = output_guard_for(handler.system_prompt)

        # 7. ops: health pinger + alert hook (own short-timeout client)
        ops_http = _new_http(10.0, 5.0)
        owned_http.append(ops_http)
        health = _HealthProxy()
        pinger = HealthPinger(settings.ops.healthcheck_url, health,
                              interval_s=settings.ops.healthcheck_interval_s, http=ops_http)
        alert: AlertHook = ov.alert or make_alert_hook(pinger, settings.ops.alert_webhook_url, ops_http)

        # 8. callback + dispatcher
        if ov.callback is not None:
            callback: CallbackSender = ov.callback
        else:
            kakao_http = ov.kakao_http
            if kakao_http is None:
                kakao_http = _new_http(settings.callback.timeout_s, settings.callback.connect_timeout_s)
                owned_http.append(kakao_http)
            callback = KakaoCallbackClient(settings.callback, kakao_http)
        dispatcher = Dispatcher(store=store, handler=handler, callback=callback, settings=settings.agent, alert=alert)

        # 9. event source (never both)
        gateway = webhook_app = None
        if settings.ops.event_mode == "webhook":
            from trusted_action_agent.kakao.webhook import create_webhook_app

            webhook_app = create_webhook_app(settings.webhook, dispatcher)
        else:
            from trusted_action_agent.kakao.gateway import GatewayClient

            gateway = GatewayClient(settings.gateway, dispatcher, alert=alert, connect=ov.gateway_connect)

        runtime = Runtime(
            settings=settings,
            store=store,
            router=router,
            registry=registry,
            action_client=action_client,
            handler=handler,
            dispatcher=dispatcher,
            callback=callback,
            gateway=gateway,
            webhook_app=webhook_app,
            pinger=pinger,
            alert=alert,
            loop_watchdog_s=_loop_watchdog_s(settings),
        )
        runtime._http_clients = owned_http
        runtime.fingerprint = compute_fingerprint(settings)
        health.bind(runtime._health_source())
        log_event(logger, "app.built", mode=settings.ops.event_mode, test_mode=settings.ops.test_mode,
                  providers=sorted(providers), tools=len(tool_names),
                  system_prompt_chars=len(handler.system_prompt or ""))
        return runtime
    except BaseException:
        for client in owned_http:
            with contextlib.suppress(Exception):
                await client.aclose()
        if store is not None:
            with contextlib.suppress(Exception):
                await store.close()
        raise


# ------------------------------------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------------------------------------


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="trusted-action-agent",
        description="KakaoTalk channel chatbot. Configuration: env vars / .env (see .env.example).",
    )
    parser.add_argument("--env-file", default=None,
                        help='env file layered under the process environment (default: .env if present; "" = none)')
    parser.add_argument("--mode", choices=("gateway", "webhook"), help="override EVENT_MODE")
    parser.add_argument("--test-mode", action="store_true", help="force TEST_MODE=1 (fake LLM, local fakes only)")
    parser.add_argument("--once", action="store_true",
                        help="preflight: build the agent without connecting anywhere, print a JSON summary, exit")
    parser.add_argument("--fingerprint", action="store_true",
                        help="validate the configuration like a normal start (exit 2 on a configuration "
                             "error), then print code_hash / config_hash (same as the app.fingerprint log line) "
                             "and exit; does not start the agent or use the network")
    parser.add_argument("--version", action="version", version=f"trusted-action-agent {__version__}")
    return parser.parse_args(list(argv) if argv is not None else None)


def _preflight_settings(settings: Settings) -> Settings:
    """--once must not touch the live DB/log files or ping the monitor (it may run next to the service)."""
    ops = dataclasses.replace(settings.ops, log_dir="", log_stdout=True, healthcheck_url=None, alert_webhook_url=None)
    store = dataclasses.replace(settings.store, path=":memory:")
    return dataclasses.replace(settings, ops=ops, store=store)


def _dir_writable(path: Path) -> bool:
    """True if ``path`` (or, when it does not exist yet, its nearest existing parent) is a writable dir."""
    current = Path(os.path.abspath(path))
    while not current.exists():
        if current.parent == current:
            return False
        current = current.parent
    return current.is_dir() and os.access(current, os.W_OK | os.X_OK)


def _state_checks(settings: Settings) -> JSON:
    """Where the REAL service would write (checked by --once before the preflight swaps in :memory:)."""
    db = settings.store.path
    in_memory = db == ":memory:" or db.startswith("file:")
    return {
        "db_path": db,
        "db_dir_writable": True if in_memory else _dir_writable(Path(db).expanduser().parent),
        "log_dir": settings.ops.log_dir,
        "log_dir_writable": _dir_writable(Path(settings.ops.log_dir)) if settings.ops.log_dir else True,
    }


async def _serve(settings: Settings, *, once: bool, checks: JSON | None = None,
                 fingerprint: JSON | None = None) -> int:
    try:
        runtime = await build_runtime(settings)
        if fingerprint is not None:
            runtime.fingerprint = fingerprint
    except (ValueError, KeyError, FileNotFoundError) as exc:
        # deterministic configuration faults (malformed TOOLS_SPEC_PATH / overrides, duplicate ids, a
        # missing spec file): a restart cannot fix them -> exit 2, which systemd does not restart
        # (RestartPreventExitStatus); OSError such as a full disk stays exit 1 (it may clear itself)
        log_event(logger, "app.config_error", "agent build failed: configuration", level=logging.CRITICAL,
                  error=f"{type(exc).__name__}: {exc}"[:500])
        return EXIT_CONFIG
    if once:
        summary: JSON = {"ok": False}
        try:
            summary = {**runtime.summary(), **(checks or {})}
            summary["ok"] = bool(summary.get("db_dir_writable", True) and summary.get("log_dir_writable", True))
            print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        finally:
            await runtime.stop()
        return EXIT_OK if summary.get("ok") else EXIT_CONFIG

    loop = asyncio.get_running_loop()
    pending: set[asyncio.Task[None]] = set()

    def on_signal(name: str) -> None:
        log_event(logger, "app.signal", signal=name)
        task = loop.create_task(runtime.stop())
        pending.add(task)
        task.add_done_callback(pending.discard)

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, on_signal, sig.name)
        except (NotImplementedError, RuntimeError, ValueError, AttributeError):
            pass  # Windows: Ctrl+C arrives as KeyboardInterrupt and cancels us; finally still stops
    try:
        return await runtime.start()
    finally:
        await runtime.stop()


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    environ = dict(os.environ)
    if args.mode:
        environ["EVENT_MODE"] = args.mode
    if args.test_mode:
        environ["TEST_MODE"] = "1"
    env_file = ".env" if args.env_file is None else (args.env_file or None)
    if args.env_file and not Path(args.env_file).is_file():
        print(f"trusted_action_agent: env file not found: {args.env_file}", file=sys.stderr)
        return EXIT_CONFIG
    try:
        settings = load_settings(environ, env_file=env_file)
    except ValueError as exc:
        print(f"trusted_action_agent: configuration error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    # before the --once preflight overrides (log dir, DB path), so --once matches the running service
    fingerprint = compute_fingerprint(settings)
    if args.fingerprint:
        print(json.dumps({**fingerprint, "version": settings.ops.app_version, "scenario": settings.agent.scenario},
                         ensure_ascii=False, indent=2), flush=True)
        return EXIT_OK
    checks: JSON | None = None
    if args.once:
        checks = _state_checks(settings)
        settings = _preflight_settings(settings)

    log = setup_logging(settings.ops)
    register_secrets(*secret_values(settings))
    log_event(log, "app.start", version=settings.ops.app_version, package=__version__,
              mode=settings.ops.event_mode, test_mode=settings.ops.test_mode, once=args.once,
              pid=os.getpid(), python=sys.version.split()[0])
    log_event(log, "app.config", config=settings.redacted())
    log_event(log, "app.fingerprint", **fingerprint)
    for problem in config_warnings(settings):
        log_event(log, "config.warning", level=logging.WARNING, problem=problem)
    unknown = unknown_env_file_keys(env_file)
    if unknown:
        log_event(log, "config.warning", level=logging.WARNING, problem="unknown keys in env file (typo?)",
                  keys=unknown)

    code = EXIT_ERROR
    try:
        code = asyncio.run(_serve(settings, once=args.once, checks=checks, fingerprint=fingerprint))
    except KeyboardInterrupt:
        code = EXIT_OK
    except Exception as exc:
        log_event(log, "app.crash", level=logging.CRITICAL, error=f"{type(exc).__name__}: {exc}", exc_info=True)
        code = EXIT_ERROR
    log_event(log, "app.exit", code=code)
    for handler in log.handlers:
        with contextlib.suppress(Exception):
            handler.flush()
    return code
