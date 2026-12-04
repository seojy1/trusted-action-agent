"""logging_setup: JSONL logging + secret masking."""
from __future__ import annotations

import io
import json
import logging
import logging.handlers
import re
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from trusted_action_agent.interfaces import GatewayState, OpsSettings, Usage, user_hash
from trusted_action_agent.logging_setup import (
    LOG_BACKUP_COUNT,
    LOG_MAX_BYTES,
    JsonlFormatter,
    clear_registered_secrets,
    close_logging,
    log_event,
    mask_secrets,
    mask_value,
    register_secrets,
    sanitize_fields,
    setup_logging,
)

USER_KEY = "buk_" + "b" * 60
GROUP_KEY = "bgk_" + "a" * 60


@pytest.fixture(autouse=True)
def _clean_logging_state() -> Iterator[None]:
    clear_registered_secrets()
    yield
    close_logging("trusted_action_agent")
    close_logging("runtime_test_setup")
    clear_registered_secrets()


@pytest.fixture
def jlog() -> Iterator[tuple[logging.Logger, Callable[[], list[dict]], io.StringIO]]:
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonlFormatter())
    logger = logging.getLogger("runtime_test.jsonl")
    logger.handlers = [handler]
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    def lines() -> list[dict]:
        return [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]

    yield logger, lines, stream
    logger.handlers = []
    logger.propagate = True
    logger.setLevel(logging.NOTSET)


# ------------------------------------------------------------------------------------------------
# mask_secrets
# ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        ("Authorization: KakaoAK 0123456789abcdef0123456789abcdef", "0123456789abcdef0123456789abcdef"),
        ("headers={'Authorization': 'KakaoAK abc'}", "KakaoAK abc"),
        ("anthropic " + "sk-" + "ant-" + "A" * 20, "A" * 20),
        ("openai " + "sk-" + "B" * 24, "B" * 24),
        ("gemini " + "AIza" + "C" * 30, "C" * 30),
        ("Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig", "eyJhbGciOiJIUzI1NiJ9"),
        ("digest " + "a1" * 32 + " end", "a1" * 32),
        ('{"callbackToken": "cb-test-0001"}', "cb-test-0001"),
        ("X-Bot-Callback-Token: cb-test-0002", "cb-test-0002"),
        ("X-API-Key: local-demo-key", "local-demo-key"),
        ("api_key=abcdef123456&x=1", "abcdef123456"),
        ("password = hunter2hunter2", "hunter2hunter2"),
    ],
)
def test_mask_secrets_scrubs_known_patterns(text: str, secret: str) -> None:
    masked = mask_secrets(text)
    assert secret not in masked
    assert "***" in masked


@pytest.mark.parametrize(
    "text",
    [
        "안녕하세요, 복사용지 2박스 주문할게요",
        "max_tokens=1500 input_tokens=200",
        "token budget 400000 exceeded",
        "event_key=id:891234567890123456",
        "task-0123456789abcdefghij",
        "git sha 3f2a9c1d4e5b6a7f8091a2b3c4d5e6f708192a3b",
        "",
    ],
)
def test_mask_secrets_keeps_normal_text(text: str) -> None:
    assert mask_secrets(text) == text


def test_mask_secrets_hashes_user_keys_in_free_text() -> None:
    masked = mask_secrets(f"frame d={{'botUserKey': '{USER_KEY}', 'botGroupKey': '{GROUP_KEY}'}}")
    assert USER_KEY not in masked and GROUP_KEY not in masked
    assert user_hash(USER_KEY) in masked and user_hash(GROUP_KEY) in masked
    already = user_hash(USER_KEY)
    assert mask_secrets(f"user_key={already}") == f"user_key={already}"


def test_registered_secrets_are_masked_whatever_their_format() -> None:
    register_secrets("weird.token/format+ZZZ999", "", None, "short")
    assert mask_secrets("x weird.token/format+ZZZ999 y") == "x *** y"
    assert mask_secrets("short stays") == "short stays"  # < 6 chars are never registered
    clear_registered_secrets()
    assert "weird.token/format+ZZZ999" in mask_secrets("weird.token/format+ZZZ999")


def test_mask_value_rules() -> None:
    assert mask_value("0123456789abcdef") == "***cdef"
    assert mask_value("short") == "***"
    assert mask_value("***cdef") == "***cdef"
    assert mask_value("") == ""
    assert mask_value(None) is None


def test_sanitize_fields_keeps_non_string_flags_and_hashes() -> None:
    hashed = user_hash(USER_KEY)
    out = sanitize_fields({"secrets_set": {"ANTHROPIC_API_KEY": True}, "user_key": hashed, "max_tokens": 1500,
                           "api_key": {"nested": "x"}, "idempotency_key": "idem-0123456789abcd"})
    assert out == {"secrets_set": {"ANTHROPIC_API_KEY": True}, "user_key": hashed, "max_tokens": 1500,
                   "api_key": "***", "idempotency_key": "***abcd"}


# ------------------------------------------------------------------------------------------------
# formatter
# ------------------------------------------------------------------------------------------------


def test_formatter_emits_valid_json_with_ordered_keys_and_masks_fields(jlog) -> None:  # type: ignore[no-untyped-def]
    logger, lines, stream = jlog
    log_event(
        logger,
        "callback.fail",
        "sent with KakaoAK abcdefgh1234",
        callback_token="cb-token-0123456789",
        token="tok-abcdefghijkl",
        api_key="ak-0123456789xyz",
        botUserKey=USER_KEY,
        bot_group_key=GROUP_KEY,
        event_key="id:891234567890123456",
        message_id=891234567890123456,
        usage=Usage(1, 2, 3, 4),
        state=GatewayState.READY,
        nested={"headers": {"Authorization": "KakaoAK zzzzzzzz", "X-Bot-Callback-Token": "cb-xyz-0123456789"}},
        items={"b", "a"},
        blob=b"\x00\x01",
        ts="collides",
    )
    raw = stream.getvalue()
    assert raw.count("\n") == 1  # exactly one JSONL line
    line = lines()[0]
    assert list(line)[:5] == ["ts", "level", "logger", "event", "msg"]
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z", line["ts"])
    assert line["level"] == "INFO" and line["logger"] == "runtime_test.jsonl" and line["event"] == "callback.fail"
    assert line["msg"] == "sent with KakaoAK ***"
    assert line["callback_token"] == "***6789"
    assert line["token"] == "***ijkl"
    assert line["api_key"] == "***9xyz"
    assert line["botUserKey"] == user_hash(USER_KEY) and line["bot_group_key"] == user_hash(GROUP_KEY)
    assert line["event_key"] == "id:891234567890123456"
    assert line["message_id"] == 891234567890123456 and isinstance(line["message_id"], int)
    assert line["usage"] == {"input_tokens": 1, "output_tokens": 2, "cache_read_tokens": 3, "cache_write_tokens": 4,
                             "reasoning_tokens": 0}
    assert line["state"] == "ready"
    assert line["items"] == ["a", "b"]  # sets are serialised as sorted lists
    assert line["blob"] == "<2 bytes>"
    assert line["field_ts"] == "collides"
    for secret in ("abcdefgh1234", "zzzzzzzz", "cb-xyz-0123456789", "cb-token-0123456789", USER_KEY, GROUP_KEY):
        assert secret not in raw


def test_exceptions_are_serialised_and_masked(jlog) -> None:  # type: ignore[no-untyped-def]
    logger, lines, _ = jlog
    try:
        raise RuntimeError("boom with KakaoAK secretvalue123")
    except RuntimeError:
        log_event(logger, "turn.error", "failed", level=logging.ERROR, exc_info=True, turn_id="t1")
    line = lines()[0]
    assert line["level"] == "ERROR" and line["turn_id"] == "t1"
    assert "RuntimeError" in line["exc"] and "secretvalue123" not in line["exc"]
    assert list(line)[-1] == "exc"


def test_plain_records_and_percent_safety(jlog) -> None:  # type: ignore[no-untyped-def]
    logger, lines, _ = jlog
    logger.warning("plain %s", "arg")
    log_event(logger, "turn.done", "100% done with %s literal")
    first, second = lines()
    assert first["event"] == "log" and first["msg"] == "plain arg" and first["level"] == "WARNING"
    assert second["msg"] == "100% done with %s literal"


def test_long_strings_are_truncated(jlog) -> None:  # type: ignore[no-untyped-def]
    logger, lines, _ = jlog
    log_event(logger, "x", big="a" * 10_000)
    value = lines()[0]["big"]
    assert len(value) < 4_100 and value.endswith("chars]")


def test_log_event_respects_level(jlog) -> None:  # type: ignore[no-untyped-def]
    logger, lines, _ = jlog
    logger.setLevel(logging.WARNING)
    log_event(logger, "quiet", "not emitted")
    log_event(logger, "loud", "emitted", level=logging.ERROR)
    assert [line["event"] for line in lines()] == ["loud"]


def test_log_event_sets_record_attributes_for_other_handlers(caplog: pytest.LogCaptureFixture) -> None:
    logger = logging.getLogger("trusted_action_agent.test_attrs")
    with caplog.at_level(logging.INFO, logger="trusted_action_agent.test_attrs"):
        log_event(logger, "gw.ready", "connected", session_id="s1")
    record = caplog.records[-1]
    assert record.event == "gw.ready" and record.fields == {"session_id": "s1"}  # type: ignore[attr-defined]


def test_registered_secret_masked_in_formatter(jlog) -> None:  # type: ignore[no-untyped-def]
    logger, lines, stream = jlog
    register_secrets("bot-token-xyz-0000-1111")
    log_event(logger, "x", "token is bot-token-xyz-0000-1111", detail="also bot-token-xyz-0000-1111 here")
    assert "bot-token-xyz-0000-1111" not in stream.getvalue()
    assert lines()[0]["msg"] == "token is ***"


# ------------------------------------------------------------------------------------------------
# setup_logging
# ------------------------------------------------------------------------------------------------


def test_setup_logging_writes_rotating_file_and_stdout(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    settings = OpsSettings(log_dir=str(tmp_path / "logs"), log_level="DEBUG", log_stdout=True)
    logger = setup_logging(settings, name="runtime_test_setup")
    assert logger.propagate is False and logger.level == logging.DEBUG
    file_handlers = [h for h in logger.handlers if isinstance(h, logging.handlers.RotatingFileHandler)]
    assert len(file_handlers) == 1
    assert file_handlers[0].maxBytes == LOG_MAX_BYTES == 50 * 1024 * 1024
    assert file_handlers[0].backupCount == LOG_BACKUP_COUNT == 5

    log_event(logger.getChild("mod"), "unit.test", "hello", value=1)
    logging.getLogger("thirdparty.lib").info("third-party info is dropped")
    logging.getLogger("thirdparty.lib").warning("third-party warning is kept")
    for handler in logger.handlers:
        handler.flush()

    content = (tmp_path / "logs" / "runtime_test_setup.jsonl").read_text(encoding="utf-8")
    parsed = [json.loads(line) for line in content.splitlines()]
    assert parsed[0]["event"] == "unit.test" and parsed[0]["logger"] == "runtime_test_setup.mod" and parsed[0]["value"] == 1
    assert any(p["msg"] == "third-party warning is kept" for p in parsed)
    assert not any("third-party info" in p["msg"] for p in parsed)
    assert '"event":"unit.test"' in capsys.readouterr().out

    # idempotent: a second call replaces its own handlers instead of stacking them
    setup_logging(settings, name="runtime_test_setup")
    assert len(logger.handlers) == 2
    close_logging("runtime_test_setup")
    assert logger.handlers == [] and logger.propagate is True
    assert not any(getattr(h, "_runtime_jsonl_handler", False) for h in logging.getLogger().handlers)


def test_empty_log_dir_disables_the_file_handler(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    logger = setup_logging(OpsSettings(log_dir="", log_stdout=False), name="runtime_test_setup")
    assert logger.handlers == []
    assert list(tmp_path.iterdir()) == []
