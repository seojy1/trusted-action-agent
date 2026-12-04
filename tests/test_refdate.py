"""REFERENCE_DATE=auto: the bot's "today" follows the Asia/Seoul calendar per turn (fake clocks only)."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from trusted_action_agent import refdate
from trusted_action_agent.agent.prompts import SystemPromptBuilder
from trusted_action_agent.config import ConfigError, load_settings
from trusted_action_agent.interfaces import AgentSettings, GuardSettings

KST = timezone(timedelta(hours=9))
CANARY = "CANARY-TEST-7Q2"


def kst(*args: int) -> float:
    """time.time() value of a KST wall-clock moment."""
    return datetime(*args, tzinfo=KST).timestamp()


def utc(*args: int) -> float:
    return datetime(*args, tzinfo=timezone.utc).timestamp()


AUTO = AgentSettings(reference_date="auto")


# ---------------------------------------------------------------------------------------------
# refdate.reference_today
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("now_ts", "expected"), [
    (kst(2030, 6, 1, 16, 0), date(2030, 6, 1)),
    (kst(2030, 6, 1, 23, 59, 59), date(2030, 6, 1)),
    (kst(2030, 6, 2, 0, 0, 0), date(2030, 6, 2)),          # midnight KST rolls over
    (kst(2030, 6, 2, 0, 1), date(2030, 6, 2)),
    (kst(2030, 6, 2, 23, 59, 59), date(2030, 6, 2)),
    (kst(2030, 6, 3, 0, 0), date(2030, 6, 3)),
    (utc(2030, 6, 1, 15, 30), date(2030, 6, 2)),
    (utc(2030, 6, 1, 14, 59, 59), date(2030, 6, 1)),     # UTC 14:59:59 = KST 23:59:59
    (utc(2030, 6, 2, 8, 59), date(2030, 6, 2)),            # same date in both zones
])
def test_auto_is_the_kst_calendar_date_of_the_moment(now_ts: float, expected: date) -> None:
    assert refdate.reference_today(AUTO, now_ts=now_ts) == expected


def test_auto_reads_the_wall_clock_when_no_time_is_given(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(refdate.time, "time", lambda: kst(2030, 6, 2, 0, 0, 5))
    assert refdate.reference_today(AUTO) == date(2030, 6, 2)
    monkeypatch.setattr(refdate.time, "time", lambda: kst(2030, 6, 1, 23, 59, 55))
    assert refdate.reference_today(AUTO) == date(2030, 6, 1)  # computed on every call, not cached


@pytest.mark.parametrize("value", ["auto", "AUTO", " Auto "])
def test_auto_marker_is_case_and_space_insensitive(value: str) -> None:
    assert refdate.is_auto(value)
    assert refdate.reference_today(AgentSettings(reference_date=value), now_ts=kst(2030, 6, 2, 9)) == date(2030, 6, 2)


def test_fixed_date_never_reads_the_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom() -> float:
        raise AssertionError("the clock must not be read for a fixed REFERENCE_DATE")

    monkeypatch.setattr(refdate.time, "time", boom)
    fixed = AgentSettings(reference_date=date(2030, 6, 1))
    assert refdate.reference_today(fixed) == date(2030, 6, 1)
    assert refdate.reference_today(fixed, now_ts=kst(2030, 6, 2, 12)) == date(2030, 6, 1)
    assert refdate.reference_today(AgentSettings(reference_date=datetime(2030, 6, 2, 23, 0))) == date(2030, 6, 2)
    assert refdate.describe(fixed) == "2030-06-01" and refdate.describe(AUTO) == "auto"


@pytest.mark.parametrize("bad", ["tomorrow", "", None, 20300601])
def test_unknown_reference_values_raise(bad: object) -> None:
    with pytest.raises(ValueError):
        refdate.reference_today(AgentSettings(reference_date=bad), now_ts=0.0)  # type: ignore[arg-type]


def test_timezone_is_explicit_and_survives_a_missing_tz_database(monkeypatch: pytest.MonkeyPatch) -> None:
    import zoneinfo

    tz = refdate.scenario_tz.__wrapped__("Asia/Seoul")  # real lookup (ZoneInfo, or the fallback on Windows)
    moment = datetime(2030, 6, 1, 15, 30, tzinfo=timezone.utc)
    assert moment.astimezone(tz).utcoffset() == timedelta(hours=9)

    def missing(key: str) -> object:
        raise zoneinfo.ZoneInfoNotFoundError(key)

    monkeypatch.setattr(zoneinfo, "ZoneInfo", missing)
    assert refdate.scenario_tz.__wrapped__("Asia/Seoul") is refdate.KST_FIXED
    assert refdate.scenario_tz.__wrapped__("Nowhere/City") is refdate.KST_FIXED
    refdate.scenario_tz.cache_clear()
    try:
        assert refdate.reference_today(AUTO, now_ts=utc(2030, 6, 1, 15, 30)) == date(2030, 6, 2)
        assert refdate.reference_today(AUTO, now_ts=utc(2030, 6, 1, 14, 59)) == date(2030, 6, 1)
    finally:
        refdate.scenario_tz.cache_clear()


# ---------------------------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["auto", "AUTO", "  auto  "])
def test_config_accepts_auto(value: str) -> None:
    settings = load_settings({"TEST_MODE": "1", "REFERENCE_DATE": value}, env_file=None)
    assert settings.agent.reference_date == "auto"
    assert settings.redacted()["agent"]["reference_date"] == "auto"


def test_config_fixed_and_unset_are_unchanged() -> None:
    assert load_settings({"TEST_MODE": "1"}, env_file=None).agent.reference_date == "auto"
    assert load_settings({"TEST_MODE": "1", "REFERENCE_DATE": ""}, env_file=None).agent.reference_date == "auto"
    fixed = load_settings({"TEST_MODE": "1", "REFERENCE_DATE": "2030-06-02"}, env_file=None)
    assert fixed.agent.reference_date == date(2030, 6, 2)
    assert fixed.redacted()["agent"]["reference_date"] == "2030-06-02"


@pytest.mark.parametrize("value", ["tomorrow", "today", "auto1", "au to", "2030/06/01", "2030-13-01", "30-06-01"])
def test_config_rejects_other_values(value: str) -> None:
    with pytest.raises(ConfigError) as info:
        load_settings({"TEST_MODE": "1", "REFERENCE_DATE": value}, env_file=None)
    assert any(e.startswith("REFERENCE_DATE:") and "YYYY-MM-DD or auto" in e for e in info.value.errors)


def test_config_hash_tells_auto_from_fixed() -> None:
    from trusted_action_agent import fingerprint as fp

    fixed = fp.fingerprint(load_settings({"TEST_MODE": "1", "REFERENCE_DATE": "2030-06-01"}, env_file=None))["config_hash"]
    auto = fp.fingerprint(load_settings({"TEST_MODE": "1", "REFERENCE_DATE": "auto"}, env_file=None))["config_hash"]
    assert fixed != auto


# ---------------------------------------------------------------------------------------------
# system prompt
# ---------------------------------------------------------------------------------------------


def _builder(**agent_kw: object) -> SystemPromptBuilder:
    return SystemPromptBuilder(AgentSettings(**agent_kw), GuardSettings(canary=CANARY))


def test_prompt_date_line_follows_today_and_only_the_last_section_changes() -> None:
    builder = _builder(reference_date="auto")
    before = builder.build(tool_names=["listProducts"], domain_rules="- 규칙",
                           today=builder.reference_today(now_ts=kst(2030, 6, 1, 23, 59)))
    after = builder.build(tool_names=["listProducts"], domain_rules="- 규칙",
                          today=builder.reference_today(now_ts=kst(2030, 6, 2, 0, 0)))
    assert "오늘은 2030-06-01 (토요일) 입니다" in before
    assert "오늘은 2030-06-02 (일요일) 입니다" in after
    head = before.index("## 기준 날짜")
    assert before[:head] == after[:head]  # the cacheable prefix is untouched; the date is the last section
    assert after.index("## 기준 날짜") > after.index("## 업무 규칙과 데이터")  # nothing follows the date
    leak = builder.leak_reference(tool_names=["listProducts"], today=date(2030, 6, 2))
    assert "2030-06-02" in leak


def test_fixed_prompt_is_byte_identical_with_or_without_today() -> None:
    builder = _builder(reference_date=date(2030, 6, 1))
    plain = builder.build(tool_names=["listProducts"], domain_rules="- 규칙")
    assert plain == builder.build(tool_names=["listProducts"], domain_rules="- 규칙", today=date(2030, 6, 1))
    assert "오늘은 2030-06-01 (토요일) 입니다" in plain
    assert builder.leak_reference(tool_names=[]) == builder.leak_reference(tool_names=[], today=date(2030, 6, 1))


def test_auto_prompt_without_today_uses_the_clock_now(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(refdate.time, "time", lambda: utc(2030, 6, 1, 15, 30))
    prompt = _builder(reference_date="auto").build(tool_names=[], domain_rules="")
    assert "오늘은 2030-06-02 (일요일) 입니다" in prompt


# ---------------------------------------------------------------------------------------------
# --once summary
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("env", "shown"), [({"REFERENCE_DATE": "2030-06-01"}, "2030-06-01"), ({}, "auto")])
async def test_summary_shows_the_reference_mode(env: dict[str, str], shown: str) -> None:
    from scripts import HarnessOptions, LocalBot

    bot = await LocalBot.create(HarnessOptions(env=env))
    try:
        assert bot.runtime is not None
        summary = bot.runtime.summary()
        assert summary["reference_date"] == shown
        if shown == "auto":
            around = {refdate.reference_today(AUTO, now_ts=datetime.now(timezone.utc).timestamp() + d).isoformat()
                      for d in (-120, 0, 120)}
            assert summary["reference_today"] in around
        else:
            assert "reference_today" not in summary
    finally:
        await bot.close()


# ---------------------------------------------------------------------------------------------
# scripts harness: the in-process mock action server's "today" = the bot's reference date
# ---------------------------------------------------------------------------------------------
