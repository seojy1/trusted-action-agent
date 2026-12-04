"""Shared pytest configuration.

- asyncio_mode = auto (pyproject): ``async def test_*`` just works.
- TEST_MODE defaults to 1 for code that reads the process environment.
- Proxy variables are removed and NO_PROXY covers loopback, so the local fakes (127.0.0.1) are reached
  directly even when the shell or the OS has a proxy configured.
- Network is forbidden: ``_no_network`` monkeypatches socket.getaddrinfo to raise for any host that is
  not loopback (fake servers bind 127.0.0.1). Tests that legitimately need the network must use the
  ``network`` marker and are deselected by default.
"""
from __future__ import annotations

import os
import socket
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_ALLOWED_HOSTS = {"localhost", "127.0.0.1", "::1"}
_NO_PROXY = "127.0.0.1,localhost,::1"


def _bypass_proxies() -> None:
    """Drop every *_proxy variable (any case) and pin NO_PROXY to loopback. A set NO_PROXY also keeps
    urllib (httpx, websockets) from falling back to the Windows registry proxy."""
    for name in list(os.environ):
        if name.lower().endswith("_proxy"):
            del os.environ[name]
    os.environ["NO_PROXY"] = _NO_PROXY
    os.environ["no_proxy"] = _NO_PROXY  # urllib prefers lower case on POSIX; one variable on Windows


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "integration: cross-module test (real modules wired together)")
    os.environ.setdefault("TEST_MODE", "1")
    _bypass_proxies()


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    marker_expression = config.getoption("-m", default="")
    deselect = [item for item in items if item.get_closest_marker("network") and not marker_expression]
    if deselect:
        config.hook.pytest_deselected(items=deselect)
        items[:] = [i for i in items if i not in deselect]


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest):
    if request.node.get_closest_marker("network"):
        yield
        return
    real = socket.getaddrinfo

    def guarded(host, *args, **kwargs):  # type: ignore[no-untyped-def]
        h = host.decode() if isinstance(host, bytes) else host
        if h in _ALLOWED_HOSTS or h is None:
            return real(host, *args, **kwargs)
        raise RuntimeError(f"network access blocked in tests: {h}")

    monkeypatch.setattr(socket, "getaddrinfo", guarded)
    yield


@pytest.fixture(autouse=True)
def _default_scenario():
    """guard.templates holds a process-wide BOT_SCENARIO preset (set by app.build_runtime); a test that
    builds a runtime with another preset must not leak its wording into the next test."""
    yield
    try:
        from trusted_action_agent.guard import templates
    except Exception:  # pragma: no cover - teardown must not fail on an import error
        return
    templates.use_scenario("customer")


@pytest.fixture
def repo_root() -> Path:
    return ROOT


@pytest.fixture
def sample_openapi_path(repo_root: Path) -> str:
    return str(repo_root / "examples" / "library" / "openapi.yaml")


@pytest.fixture
def sample_message_frame() -> dict:
    """Real-shaped MESSAGE_CREATE gateway frame (ids anonymised; int64 id kept exact)."""
    return {
        "op": 0,
        "s": 1,
        "t": "MESSAGE_CREATE",
        "d": {
            "id": 891234567890123456,
            "content": "안녕하세요",
            "timestamp": "2030-06-01T01:20:22.512392989Z",
            "isChannelChatroom": True,
            "botGroupKey": "bgk_" + "a" * 60,
            "botUserKey": "buk_" + "b" * 60,
            "callbackToken": "cb-test-0001",
        },
    }
