"""DISPATCH payload parsing -> KakaoEvent.

Rules:
- ``frame`` may be the gateway frame {"op":0,"s":n,"t":..,"d":{..}}, the webhook body {"op","t","d"},
  or a bare ``d`` dict that carries a ``type`` field (observed in the wild). All three must parse.
- ``d.id`` is an int64: accept int, or a digit string; NEVER go through float. Preserve exactly.
- ``timestamp``: ISO-8601 string (with Z / offset / nanoseconds), or epoch seconds/milliseconds
  (int/float/str). Unparseable -> ``fallback`` (receipt wall-clock, UTC). Always tz-aware UTC.
- ``bot_user_key``: MESSAGE_CREATE.botUserKey | ENTRANCE.inviter.botUserKey | CHAT_JOIN.user.botUserKey
  | AD_REWARD.viewer.botUserKey | LEAVE -> None.
- ``event_key``: "id:<int>" when ``id`` present, else "<type>:<botGroupKey>:<botUserKey or ->:<raw ts>".
- Unknown ``t`` -> EventParseError. Missing ``d`` -> EventParseError.

Leniency choices (availability first: a malformed optional field must not drop a user's message):
- A float / bool / non-numeric ``id`` raises (dedup keys must be exact); an empty id counts as missing.
- Missing keys become ``""`` (group) or ``None`` (user, token); ``content`` is coerced to ``str``.
- Naive ISO timestamps are taken as UTC. Epoch numbers: < 1e11 s, < 1e14 ms, < 1e17 us, else ns.
- ``seq`` is kept only for ``source="gateway"`` (``None`` for webhook/local, per KakaoEvent).
"""
from __future__ import annotations

import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, get_args

from trusted_action_agent.interfaces import JSON, EventParseError, EventSource, EventType, KakaoEvent

__all__ = ["parse_dispatch", "parse_timestamp", "event_key_for", "EventParseError"]

EVENT_TYPES: frozenset[str] = frozenset(get_args(EventType))
_INT64_MIN, _INT64_MAX = -(2**63), 2**63 - 1
_INT_RE = re.compile(r"[+-]?\d{1,20}")
_NUMBER_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
# Where each event type keeps the acting user (Kakao bot gateway docs, DISPATCH section).
_USER_OBJECT = {"ENTRANCE": "inviter", "CHAT_JOIN": "user", "AD_REWARD": "viewer"}
_TYPES_WITH_PARAMS = frozenset({"ENTRANCE", "AD_REWARD"})


def parse_timestamp(value: Any, *, fallback: datetime | None = None) -> datetime:
    """Lenient timestamp parse; returns tz-aware UTC datetime (see module doc)."""
    parsed = _parse_timestamp(value)
    if parsed is not None:
        return parsed
    return _to_utc(fallback) if fallback is not None else datetime.now(timezone.utc)


def event_key_for(event_type: str, d: JSON) -> str:
    """Dedup key for a DISPATCH ``d`` payload (see module doc)."""
    message_id = _parse_id(d.get("id"))
    if message_id is not None:
        return f"id:{message_id}"
    group = _text_or_none(d.get("botGroupKey")) or ""
    user = _user_key(event_type, d) or "-"
    raw_ts = _raw_timestamp(d.get("timestamp")) or "-"
    return f"{event_type}:{group}:{user}:{raw_ts}"


def parse_dispatch(frame: JSON, *, source: EventSource, received_at: float | None = None) -> KakaoEvent:
    """Normalise a gateway frame / webhook body / bare payload into a KakaoEvent.

    ``received_at`` defaults to ``time.monotonic()`` at call time. Raises EventParseError.
    """
    if received_at is None:
        received_at = time.monotonic()
    if not isinstance(frame, dict):
        raise EventParseError(f"frame must be a JSON object, got {type(frame).__name__}")

    if "d" in frame:
        d = frame["d"]
        if not isinstance(d, dict):
            raise EventParseError("frame.d must be a JSON object")
        op = frame.get("op")
        if op is not None and op != 0:
            raise EventParseError(f"not a DISPATCH frame (op={op!r})")
        raw_type = frame.get("t") or d.get("type")
        seq = _parse_seq(frame.get("s")) if source == "gateway" else None
    elif "type" in frame:  # bare payload (observed: d carries a duplicate "type" field)
        d, raw_type, seq = frame, frame.get("type"), None
    else:
        raise EventParseError("frame has no 'd' payload")

    event_type = raw_type.strip().upper() if isinstance(raw_type, str) else ""
    if event_type not in EVENT_TYPES:
        raise EventParseError(f"unknown event type {raw_type!r}")

    is_message = event_type == "MESSAGE_CREATE"
    raw_ts = _raw_timestamp(d.get("timestamp"))
    params = d.get("params") if event_type in _TYPES_WITH_PARAMS else None
    return KakaoEvent(
        type=event_type,  # type: ignore[arg-type]  # validated against EventType above
        event_key=event_key_for(event_type, d),
        bot_group_key=_text_or_none(d.get("botGroupKey")) or "",
        bot_user_key=_user_key(event_type, d),
        callback_token=None if event_type == "LEAVE" else _text_or_none(d.get("callbackToken")),
        content=_content(d.get("content")) if is_message else "",
        message_id=_parse_id(d.get("id")),
        is_channel_chatroom=_as_bool(d.get("isChannelChatroom")),
        timestamp=parse_timestamp(d.get("timestamp")),
        raw_timestamp=raw_ts,
        seq=seq,
        params=dict(params) if isinstance(params, dict) else {},
        received_at=float(received_at),
        source=source,
    )


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------


def _parse_id(value: Any) -> int | None:
    """Exact int64 from an int or digit string. Floats/bools raise: they may already have lost digits."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, bool):
        raise EventParseError("id must be an int64, got bool")
    if isinstance(value, int):
        number = value
    elif isinstance(value, str) and _INT_RE.fullmatch(value.strip()):
        number = int(value.strip())
    else:
        raise EventParseError(f"id must be an int64 or digit string, got {type(value).__name__}")
    if not _INT64_MIN <= number <= _INT64_MAX:
        raise EventParseError("id is outside the int64 range")
    return number


def _parse_seq(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and _INT_RE.fullmatch(value.strip()):
        return int(value.strip())
    return None


def _user_key(event_type: str, d: JSON) -> str | None:
    if event_type == "LEAVE":
        return None
    holder = d.get(_USER_OBJECT[event_type]) if event_type in _USER_OBJECT else None
    if isinstance(holder, dict) and _text_or_none(holder.get("botUserKey")):
        return _text_or_none(holder.get("botUserKey"))
    return _text_or_none(d.get("botUserKey"))


def _text_or_none(value: Any) -> str | None:
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return None


def _content(value: Any) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else str(value)


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y"}
    return bool(value) if isinstance(value, (bool, int)) else False


def _raw_timestamp(value: Any) -> str | None:
    if value is None or isinstance(value, (dict, list)):
        return None
    text = str(value).strip()
    return text or None


def _to_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _from_epoch(number: float | int) -> datetime | None:
    if number != number or number <= 0:  # NaN, zero or negative -> placeholder / garbage
        return None
    magnitude = abs(number)
    divisor = 1 if magnitude < 1e11 else 1_000 if magnitude < 1e14 else 1_000_000 if magnitude < 1e17 else 1_000_000_000
    try:
        if isinstance(number, int):  # integer math keeps ms/us/ns exact enough without float rounding
            seconds, rest = divmod(number, divisor)
            micros = rest * 1_000_000 // divisor
            return datetime.fromtimestamp(seconds, tz=timezone.utc).replace(microsecond=micros)
        return datetime.fromtimestamp(number / divisor, tz=timezone.utc)
    except (OverflowError, OSError, ValueError):
        return None


def _parse_timestamp(value: Any) -> datetime | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        return _to_utc(value)
    if isinstance(value, (int, float)):
        return _from_epoch(value)
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if _INT_RE.fullmatch(text):
        return _from_epoch(int(text))
    if _NUMBER_RE.fullmatch(text):
        return _from_epoch(float(text))
    iso = text
    if iso[-1] in "zZ":
        iso = iso[:-1] + "+00:00"
    elif iso.upper().endswith(("UTC", "GMT")):
        iso = iso[:-3].rstrip() + "+00:00"
    try:
        return _to_utc(datetime.fromisoformat(iso))
    except ValueError:
        pass
    try:  # RFC 2822, e.g. "Sat, 01 Jun 2030 01:20:22 GMT"
        return _to_utc(parsedate_to_datetime(text))
    except (TypeError, ValueError, IndexError):
        return None
