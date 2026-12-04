"""JSONL logging with secret masking.

Format: one JSON object per line (UTF-8, compact separators), keys in this order:
  ts (ISO-8601 UTC, ms, "Z"), level, logger, event (short code, e.g. "gw.ready", "turn.done",
  "callback.fail"), msg (human text, may be ""), then the caller's fields, then "exc" when an
  exception is attached. Field names that collide with the five header keys are prefixed "field_".

Masking (applied by the formatter, so every handler gets it):
  - Fields named token, authorization, api_key, callback_token, password, secret, canary, salt, or
    ending in ``_key`` / ``token`` / ``secret`` / ``password`` / ``_salt`` (case-insensitive; except
    ``event_key``) are masked to "***" + last 4 chars (values shorter than 12 chars -> "***"; values
    already starting with "***" are kept; bool/int/None values are kept, containers become "***").
  - botUserKey / botGroupKey / bot_user_key / bot_group_key / user_key / group_key values are replaced
    by ``interfaces.user_hash()`` (values that already look like a 12-hex hash are kept).
  - Nested dicts/lists/dataclasses are walked (depth 6) with the same rules.
  - Every string (msg, values, tracebacks) goes through ``mask_secrets``: exact values registered with
    ``register_secrets`` (bot token, API keys, canary...), then the patterns KakaoAK <x>, Bearer <x>,
    sk-ant-..., sk-<16+>, AIza<30+>, 64-hex strings, ``<secret-name>=<value>`` / ``"<secret-name>":
    "<value>"`` pairs, and botUserKey-style pairs (-> user_hash).
  - Strings are truncated to 4000 chars (tracebacks 8000) so one bad record cannot flood the disk.

Handlers (``setup_logging``): rotating file ``<log_dir>/<name>.jsonl`` (50 MB x 5) when ``log_dir`` is
non-empty, plus stdout when ``log_stdout`` (systemd -> journald). Our logger does not propagate; the
same handlers are attached to the root logger behind a filter that lets third-party records through
only at WARNING and above. ``setup_logging`` is idempotent (it replaces the handlers it installed).

``log_event`` is the helper every module uses:
    log_event(log, "gw.ready", session_id=..., **fields)
It also accepts ``exc_info=True`` / ``stack_info=True`` as keyword fields (forwarded to logging).
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import json
import logging
import logging.handlers
import math
import re
import sys
from collections.abc import Mapping
from enum import Enum
from pathlib import Path
from typing import Any

from trusted_action_agent.interfaces import OpsSettings, user_hash

__all__ = [
    "setup_logging",
    "mask_secrets",
    "JsonlFormatter",
    "log_event",
    "register_secrets",
    "clear_registered_secrets",
    "sanitize_fields",
    "mask_value",
    "close_logging",
    "LOG_MAX_BYTES",
    "LOG_BACKUP_COUNT",
]

LOG_MAX_BYTES = 50 * 1024 * 1024
LOG_BACKUP_COUNT = 5
MAX_STR_CHARS = 4000
MAX_EXC_CHARS = 8000
MAX_DEPTH = 6
_HEADER_KEYS = ("ts", "level", "logger", "event", "msg")
_HANDLER_MARK = "_trusted_action_agent_jsonl_handler"

# ------------------------------------------------------------------------------------------------
# Free-text scrubbing
# ------------------------------------------------------------------------------------------------

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)\bKakaoAK\s+[^\s\"',;]+"), "KakaoAK ***"),
    (re.compile(r"(?i)\bBearer\s+[^\s\"',;]+"), "Bearer ***"),
    (re.compile(r"sk-ant-[A-Za-z0-9_\-]+"), "sk-ant-***"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"), "sk-***"),
    (re.compile(r"AIza[0-9A-Za-z_\-]{30,}"), "AIza***"),
    (re.compile(r"(?<![0-9A-Fa-f])[0-9A-Fa-f]{64}(?![0-9A-Fa-f])"), "***"),
)

# "<secret-name>=<value>", "<secret-name>: <value>", '"<secret-name>": "<value>"' (JSON / headers / repr)
_KV_SECRET = re.compile(
    r"(?i)\b(x-bot-callback-token|callback[_-]?token|x-api-key|api[_-]?key|bot[_-]?token|access[_-]?token"
    r"|refresh[_-]?token|client[_-]?secret|secret|password|authorization|token)"
    r"([\"']?\s*[:=]\s*[\"']?)([A-Za-z0-9._~+/=\-]{6,})"
)
_KV_USER = re.compile(
    r"(?i)\b(botUserKey|botGroupKey|bot_user_key|bot_group_key|user_key|group_key)"
    r"([\"']?\s*[:=]\s*[\"']?)([^\s\"',;}\]\)]{4,})"
)
_HASH12 = re.compile(r"^[0-9a-f]{12}$")

_registered: tuple[str, ...] = ()


def register_secrets(*values: str | None) -> None:
    """Remember exact secret values (bot token, API keys, canary, salts, webhook header values...)
    so ``mask_secrets`` replaces them wherever they appear, whatever their format. Values shorter
    than 6 characters are ignored (too likely to collide with normal text). Idempotent."""
    global _registered
    found = set(_registered)
    for value in values:
        if isinstance(value, str):
            v = value.strip()
            if len(v) >= 6:
                found.add(v)
    _registered = tuple(sorted(found, key=len, reverse=True))


def clear_registered_secrets() -> None:
    """Forget every registered secret (tests)."""
    global _registered
    _registered = ()


def _user_repl(match: re.Match[str]) -> str:
    value = match.group(3)
    hashed = value if _HASH12.match(value) else user_hash(value)
    return f"{match.group(1)}{match.group(2)}{hashed}"


def mask_secrets(text: str) -> str:
    """Scrub secrets out of free text (see module docstring). Never raises."""
    if not text:
        return text
    if not isinstance(text, str):
        text = str(text)
    out = text
    for secret in _registered:
        if secret in out:
            out = out.replace(secret, "***")
    for pattern, replacement in _SECRET_PATTERNS:
        out = pattern.sub(replacement, out)
    out = _KV_SECRET.sub(lambda m: f"{m.group(1)}{m.group(2)}***", out)
    out = _KV_USER.sub(_user_repl, out)
    return out


# ------------------------------------------------------------------------------------------------
# Structured-field sanitising
# ------------------------------------------------------------------------------------------------

_SECRET_FIELD_NAMES = frozenset(
    {
        "token", "authorization", "api_key", "apikey", "callback_token", "callbacktoken", "bot_token",
        "password", "passwd", "secret", "client_secret", "canary", "cookie", "set_cookie",
        "x_api_key", "x_bot_callback_token", "customer_ref_salt", "salt",
    }
)
_SAFE_FIELD_NAMES = frozenset({"event_key"})
_USER_FIELD_NAMES = frozenset(
    {"botuserkey", "botgroupkey", "bot_user_key", "bot_group_key", "user_key", "group_key"}
)


def _norm(name: str) -> str:
    return name.lower().replace("-", "_")


def _is_secret_field(name: str) -> bool:
    n = _norm(name)
    if n in _SAFE_FIELD_NAMES or n in _USER_FIELD_NAMES:
        return False
    if n in _SECRET_FIELD_NAMES:
        return True
    return n.endswith(("_key", "token", "secret", "password", "passwd", "_salt"))


def mask_value(value: str | None) -> str | None:
    """'***' + last 4 chars for values >= 12 chars, '***' for shorter ones, '' / None unchanged.
    Values that are already masked (start with '***') are returned as-is."""
    if value is None or value == "":
        return value
    v = str(value)
    if v.startswith("***"):
        return v
    return "***" + v[-4:] if len(v) >= 12 else "***"


def _truncate(text: str, limit: int = MAX_STR_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"...[+{len(text) - limit} chars]"


def _clean_str(text: str, limit: int = MAX_STR_CHARS) -> str:
    # truncate generously first (bounded regex cost), mask, then truncate to the final size
    return _truncate(mask_secrets(_truncate(text, limit * 2)), limit)


def _jsonable(value: Any, depth: int = 0) -> Any:
    """Convert to JSON-safe data, masking secret-named fields and scrubbing every string."""
    if value is None or isinstance(value, bool) or isinstance(value, int):
        return value  # ints stay exact (int64 message ids)
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, str):
        return _clean_str(value)
    if isinstance(value, Enum):
        return _jsonable(value.value, depth + 1)
    if isinstance(value, (_dt.datetime, _dt.date, _dt.time)):
        return value.isoformat()
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<{len(value)} bytes>"
    if isinstance(value, BaseException):
        return _clean_str(f"{type(value).__name__}: {value}")
    if depth >= MAX_DEPTH:
        return _clean_str(repr(value), 200)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return sanitize_fields({f.name: getattr(value, f.name, None) for f in dataclasses.fields(value)}, depth + 1)
    if isinstance(value, Mapping):
        return sanitize_fields(value, depth + 1)
    if isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)
        if isinstance(value, (set, frozenset)):
            items = sorted(items, key=repr)
        return [_jsonable(v, depth + 1) for v in items[:200]]
    return _clean_str(str(value))


def sanitize_fields(fields: Mapping[Any, Any], depth: int = 0) -> dict[str, Any]:
    """Apply the name-based masking rules and ``mask_secrets`` to a mapping (recursively).
    Used by the formatter and by the alert hook before anything leaves the process."""
    out: dict[str, Any] = {}
    for raw_key, value in fields.items():
        key = str(raw_key)
        norm = _norm(key)
        if norm in _USER_FIELD_NAMES and isinstance(value, str) and value:
            out[key] = value if _HASH12.match(value) else user_hash(value)
        elif _is_secret_field(key):
            if value is None or isinstance(value, (bool, int, float)):
                out[key] = value
            elif isinstance(value, str):
                out[key] = mask_value(value)
            else:
                out[key] = "***"
        else:
            out[key] = _jsonable(value, depth)
    return out


# ------------------------------------------------------------------------------------------------
# Formatter / handlers
# ------------------------------------------------------------------------------------------------


def _iso_utc(created: float) -> str:
    return _dt.datetime.fromtimestamp(created, _dt.timezone.utc).isoformat(timespec="milliseconds").replace(
        "+00:00", "Z"
    )


class JsonlFormatter(logging.Formatter):
    """One JSON object per record; header keys first (ts, level, logger, event, msg), then fields."""

    def format(self, record: logging.LogRecord) -> str:  # noqa: D401
        try:
            out: dict[str, Any] = {
                "ts": _iso_utc(record.created),
                "level": record.levelname,
                "logger": record.name,
                "event": str(getattr(record, "event", None) or "log"),
                "msg": _clean_str(record.getMessage()),
            }
            fields = getattr(record, "fields", None)
            if isinstance(fields, Mapping) and fields:
                for key, value in sanitize_fields(fields).items():
                    out[f"field_{key}" if key in _HEADER_KEYS else key] = value
            if record.exc_info:
                out["exc"] = _clean_str(self.formatException(record.exc_info), MAX_EXC_CHARS)
            if record.stack_info:
                out["stack"] = _clean_str(self.formatStack(record.stack_info), MAX_EXC_CHARS)
            return json.dumps(out, ensure_ascii=False, separators=(",", ":"), default=str)
        except Exception as exc:  # logging must never take the bot down
            return json.dumps(
                {
                    "ts": _iso_utc(getattr(record, "created", 0.0) or 0.0),
                    "level": "ERROR",
                    "logger": "trusted_action_agent.logging",
                    "event": "log.format_error",
                    "msg": f"{type(exc).__name__} while formatting a record from {getattr(record, 'name', '?')}",
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )


class _OwnOrWarningFilter(logging.Filter):
    """Pass our own records at any level, third-party records only at WARNING and above."""

    def __init__(self, prefix: str) -> None:
        super().__init__()
        self.prefix = prefix

    def filter(self, record: logging.LogRecord) -> bool:
        name = record.name
        return record.levelno >= logging.WARNING or name == self.prefix or name.startswith(self.prefix + ".")


def _level(name: str) -> int:
    value = logging.getLevelName(str(name).upper())
    return value if isinstance(value, int) else logging.INFO


def _remove_own_handlers(target: logging.Logger) -> None:
    for handler in list(target.handlers):
        if getattr(handler, _HANDLER_MARK, False):
            target.removeHandler(handler)
            try:
                handler.close()
            except Exception:  # pragma: no cover - best effort
                pass


def setup_logging(settings: OpsSettings, *, name: str = "trusted_action_agent") -> logging.Logger:
    """Install the JSONL handlers (file and/or stdout) and return the package logger.

    ``settings.log_dir == ""`` disables the file handler (used by ``--once`` preflight runs so a run
    as another user cannot create root-owned log files)."""
    logger = logging.getLogger(name)
    root = logging.getLogger()
    _remove_own_handlers(logger)
    _remove_own_handlers(root)

    formatter = JsonlFormatter()
    handlers: list[logging.Handler] = []
    if settings.log_dir:
        directory = Path(settings.log_dir)
        directory.mkdir(parents=True, exist_ok=True)
        handlers.append(
            logging.handlers.RotatingFileHandler(
                directory / f"{name}.jsonl",
                maxBytes=LOG_MAX_BYTES,
                backupCount=LOG_BACKUP_COUNT,
                encoding="utf-8",
            )
        )
    if settings.log_stdout:
        handlers.append(logging.StreamHandler(sys.stdout))

    own_filter = _OwnOrWarningFilter(name)
    for handler in handlers:
        handler.setFormatter(formatter)
        handler.addFilter(own_filter)
        setattr(handler, _HANDLER_MARK, True)
        logger.addHandler(handler)
        root.addHandler(handler)  # third-party WARNING+ (httpx, websockets, uvicorn, SDKs) -> same JSONL

    logger.setLevel(_level(settings.log_level))
    logger.propagate = False
    return logger


def close_logging(name: str = "trusted_action_agent") -> None:
    """Flush/close the handlers ``setup_logging`` installed and restore propagation (tests, exit)."""
    logger = logging.getLogger(name)
    _remove_own_handlers(logger)
    _remove_own_handlers(logging.getLogger())
    logger.propagate = True
    logger.setLevel(logging.NOTSET)


def log_event(
    logger: logging.Logger,
    event: str,
    msg: str = "",
    *,
    level: int = logging.INFO,
    **fields: Any,
) -> None:
    """logger.log(level, msg, extra={"event": event, "fields": fields}) - fields are masked by the
    formatter. ``exc_info`` / ``stack_info`` may be passed as keyword fields. Never raises."""
    if not logger.isEnabledFor(level):
        return
    exc_info = fields.pop("exc_info", None)
    stack_info = bool(fields.pop("stack_info", False))
    try:
        logger.log(
            level,
            msg,
            extra={"event": event, "fields": fields},
            exc_info=exc_info,
            stack_info=stack_info,
            stacklevel=2,
        )
    except Exception:  # pragma: no cover - logging must never raise into callers
        pass
