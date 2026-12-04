"""Scenario reference date ("today" for the bot): a fixed date or ``auto``.

``AgentSettings.reference_date`` is either
  - a ``date`` (REFERENCE_DATE=YYYY-MM-DD): the bot's "today" never changes and the
    system clock is never read, or
  - the string ``"auto"`` (REFERENCE_DATE=auto, case-insensitive): "today" is the calendar date in
    ``AgentSettings.timezone`` (Asia/Seoul) at the moment each turn starts. Nothing is computed once at
    startup, so a server that keeps running past midnight answers with the new date from the first turn
    after 00:00 KST.

The time zone is named explicitly (``zoneinfo``), never the host's local time zone. When the tz database
is missing (Windows without the ``tzdata`` package, a stripped container) ``Asia/Seoul`` falls back to a
fixed UTC+09:00 offset, which is exact: Korea has had no daylight saving time since 1988. Any other zone
name that cannot be loaded also falls back to UTC+09:00 with a warning (``AgentSettings.timezone`` is not
an env setting; it is always Asia/Seoul in this app).
"""
from __future__ import annotations

import functools
import logging
import time
from datetime import date, datetime, timedelta, timezone, tzinfo
from typing import Any

__all__ = ["REFERENCE_DATE_AUTO", "KST_FIXED", "is_auto", "scenario_tz", "reference_today", "describe"]

_log = logging.getLogger(__name__)

#: REFERENCE_DATE value (and AgentSettings.reference_date) meaning "the Asia/Seoul date of each turn"
REFERENCE_DATE_AUTO = "auto"
#: Fallback when the tz database is unavailable (Korea: no DST since 1988 -> exact)
KST_FIXED = timezone(timedelta(hours=9), "KST")


def is_auto(value: Any) -> bool:
    """True for the ``auto`` marker (any case, surrounding spaces ignored)."""
    return isinstance(value, str) and value.strip().lower() == REFERENCE_DATE_AUTO


@functools.lru_cache(maxsize=8)
def scenario_tz(name: str = "Asia/Seoul") -> tzinfo:
    """``ZoneInfo(name)``; UTC+09:00 when the tz database (or the zone) is unavailable."""
    try:
        from zoneinfo import ZoneInfo

        return ZoneInfo(name)
    except Exception as exc:  # noqa: BLE001 - ZoneInfoNotFoundError, ValueError on a bad key, ImportError
        if name != "Asia/Seoul":
            _log.warning("time zone %r unavailable (%s); using fixed UTC+09:00", name, type(exc).__name__)
        return KST_FIXED


def reference_today(settings: Any, *, now_ts: float | None = None) -> date:
    """The bot's "today". Fixed date -> that date (the clock is not read). ``auto`` -> the date in
    ``settings.timezone`` at ``now_ts`` (``time.time()`` when None). A datetime value is tolerated (its
    date part). Anything else raises ValueError (config never produces it)."""
    ref = getattr(settings, "reference_date", None)
    if isinstance(ref, datetime):
        return ref.date()
    if isinstance(ref, date):
        return ref
    if is_auto(ref):
        ts = time.time() if now_ts is None else float(now_ts)
        tz = scenario_tz(str(getattr(settings, "timezone", "") or "Asia/Seoul"))
        return datetime.fromtimestamp(ts, tz).date()
    raise ValueError(f"reference_date must be a date or {REFERENCE_DATE_AUTO!r}, got {ref!r}")


def describe(settings: Any) -> str:
    """For status / logs: "2030-01-01" (fixed) or "auto" (never raises)."""
    ref = getattr(settings, "reference_date", None)
    if is_auto(ref):
        return REFERENCE_DATE_AUTO
    if isinstance(ref, datetime):
        return ref.date().isoformat()
    if isinstance(ref, date):
        return ref.isoformat()
    return str(ref)
