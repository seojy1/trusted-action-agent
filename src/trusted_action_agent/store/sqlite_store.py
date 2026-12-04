"""SQLite (WAL) implementation of interfaces.Store.

Design:
- stdlib ``sqlite3`` driven by ONE dedicated worker thread (``ThreadPoolExecutor(max_workers=1)``)
  that owns ONE connection. Every coroutine submits a small job to that thread, so the event loop
  never blocks on disk I/O and every read/write is serialised in submission (FIFO) order. Each job is
  atomic: single statements autocommit, multi-statement jobs run in ``BEGIN IMMEDIATE .. COMMIT``.
  PRAGMAs: ``journal_mode=WAL`` (file databases; ``:memory:`` reports "memory"), ``synchronous=NORMAL``,
  ``busy_timeout``. A caller that is cancelled while its job runs does not tear a write in half.
- The connection opens lazily on the first job (``open()`` only forces it, so startup fails fast on a
  bad path). A store that was never opened, or was closed, (re)opens itself on next use.
  ``":memory:"`` lives as long as the connection, i.e. until ``close()``. Missing parent directories of
  a file path are created; on POSIX the database file is chmod 600 (the WAL/SHM files inherit it).
- Tables: users, history, pending, processed_events, counters, records, actions, evidence (``_SCHEMA`` below).
- Users: ``touch_user`` upserts, counts ``turns`` (+1 per touch) and keeps ``last_seen_ts`` monotonic.
- History is text only: role "user"/"assistant" and ``str`` content, else ValueError/TypeError before
  anything is written. Blank messages are skipped (LLM APIs reject empty text blocks); one message
  longer than ``history_max_chars`` is clipped to it. Trimming on append: keep the newest
  ``history_max_messages`` rows and at most ``history_max_chars`` characters per user (drop oldest
  first). ``get_history`` returns the newest ``limit`` rows in chronological order, minus leading
  assistant rows, so the window always starts with a user turn.
- Pending: one row per conversation key (``set_pending`` replaces). Args are stored as strict JSON and
  returned exactly. ``expires_at`` is capped at ``max(created_at, updated_at) + pending_ttl_s``.
  ``status`` goes pending -> executing -> (row deleted on done / failed) | unknown and is changed only
  by ``transition_pending`` (compare-and-set on nonce + status, one transaction on the single writer).
  ``get_pending`` deletes and returns None when a pending/unknown row has ``expires_at <= now_ts`` (or
  the row is unreadable). An executing row never expires, but one whose last change is
  ``EXECUTING_STALE_S`` old (the process died or the outcome write was lost mid-call) is turned into
  unknown. Opening the database also turns every executing row into unknown: nothing can be executing
  in a process that has just started.
- Schema migration on open (``PRAGMA user_version``, ``SCHEMA_VERSION``): the pending columns added
  after the original layout (status, attempts, updated_at) are created with ``ALTER TABLE .. ADD
  COLUMN`` in one transaction, so a database file written by an older build keeps its rows (old rows
  read as status "pending").
- ``mark_event_processed``: INSERT .. ON CONFLICT DO NOTHING; True only for a new key (survives
  restarts). Key columns are NOT NULL, so a None key raises instead of being treated as a duplicate.
- ``incr_counter`` is atomic (INSERT .. ON CONFLICT DO UPDATE .. RETURNING) on the single writer.
- ``record`` / ``recent``: append-only JSON rows; ``recent`` returns payloads newest first.
- ``record_action`` / ``recent_actions``: recent WRITE outcomes per conversation key (done / failed /
  unknown), newest first; only the newest ``ACTIONS_PER_KEY`` rows per key are kept. The table is
  created with IF NOT EXISTS, so an older database file simply gains it.
- ``record_evidence`` / ``recent_evidence`` / ``clear_evidence``: READ evidence of answered
  turns per conversation key (a short note + bounded quote/preview JSON), newest first; only the newest
  ``EVIDENCE_PER_KEY`` rows per key are kept; unreadable preview JSON reads as no previews. Same IF NOT
  EXISTS creation as ``actions``.
- ``purge(now_ts)``: processed_events older than ``processed_event_ttl_s``, expired pending rows (never
  an executing one), evidence older than ``EVIDENCE_TTL_S`` (1 day), actions older than 7 days and
  records older than 7 days; returns rows deleted. users/history/counters are bounded and kept.
- The store never reads the system clock for data: every timestamp comes from the caller. The one
  exception is the executing -> unknown recovery when the database opens (wall clock, once).
- Extras beyond ``interfaces.Store`` (for ops/tests; other modules must not depend on them): the
  ``SQLiteStore(":memory:")`` / path shorthand, ``block_user`` and ``stats``.
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import os
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence, TypeVar

from trusted_action_agent.interfaces import (
    JSON,
    PENDING_STATUSES,
    ActionRecord,
    ChatMessage,
    EvidenceRecord,
    PendingAction,
    StoreSettings,
    UserRecord,
    user_hash,
)

__all__ = ["ACTIONS_PER_KEY", "EVIDENCE_PER_KEY", "EVIDENCE_TTL_S", "EXECUTING_STALE_S", "RECORDS_TTL_S", "SCHEMA_VERSION", "SQLiteStore"]

T = TypeVar("T")
Job = Callable[[sqlite3.Connection], T]

RECORDS_TTL_S = 7 * 86400.0  # purge() drops metric/audit rows (and action outcomes) older than this
ACTIONS_PER_KEY = 20  # recent WRITE outcomes kept per conversation key
EVIDENCE_PER_KEY = 5  # READ evidence rows (answered turns) kept per conversation key
EVIDENCE_TTL_S = 86400.0  # purge() drops evidence rows older than this (they hold quote previews)
#: An "executing" pending row whose last change is older than this is reported as "unknown". Longer than
#: any turn (callback token TTL 300 s), so a live call is never reclassified under its own feet.
EXECUTING_STALE_S = 330.0
#: PRAGMA user_version after migrations (0/1 = original layout, 2 = pending status columns).
SCHEMA_VERSION = 2
MIN_SQLITE = (3, 35, 0)  # UPSERT .. RETURNING

_LOG = logging.getLogger("trusted_action_agent.store")
_ROLES = ("user", "assistant")
_TABLES = ("users", "history", "pending", "processed_events", "counters", "records", "actions", "evidence")
_ACTION_COLS = "endpoint_id, status, summary, ts, fingerprint, idempotency_key, nonce, code"
_USER_COLS = "user_key, first_seen_ts, last_seen_ts, turns, blocked_until_ts, meta_json"
_PENDING_COLS = ("nonce, endpoint_id, args_json, summary, idempotency_key, created_at, expires_at, "
                 "status, attempts, updated_at")
#: Columns added to ``pending`` after the original layout: name -> ALTER TABLE column definition.
_PENDING_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("status", "status TEXT NOT NULL DEFAULT 'pending'"),
    ("attempts", "attempts INTEGER NOT NULL DEFAULT 0"),
    ("updated_at", "updated_at REAL NOT NULL DEFAULT 0"),
)
_STATUSES = frozenset(PENDING_STATUSES)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users(
    user_key TEXT NOT NULL PRIMARY KEY,
    first_seen_ts REAL NOT NULL,
    last_seen_ts REAL NOT NULL,
    turns INTEGER NOT NULL DEFAULT 0,
    blocked_until_ts REAL,
    meta_json TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS history(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_key TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_history_user ON history(user_key, id);
CREATE TABLE IF NOT EXISTS pending(
    user_key TEXT NOT NULL PRIMARY KEY,
    nonce TEXT NOT NULL,
    endpoint_id TEXT NOT NULL,
    args_json TEXT NOT NULL,
    summary TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    attempts INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS processed_events(
    event_key TEXT NOT NULL PRIMARY KEY,
    ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_processed_events_ts ON processed_events(ts);
CREATE TABLE IF NOT EXISTS counters(
    key TEXT NOT NULL,
    window INTEGER NOT NULL,
    value INTEGER NOT NULL,
    PRIMARY KEY(key, window)
);
CREATE TABLE IF NOT EXISTS records(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    ts REAL NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_records_kind ON records(kind, id);
CREATE INDEX IF NOT EXISTS idx_records_ts ON records(ts);
CREATE TABLE IF NOT EXISTS actions(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_key TEXT NOT NULL,
    ts REAL NOT NULL,
    endpoint_id TEXT NOT NULL,
    status TEXT NOT NULL,
    summary TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    nonce TEXT NOT NULL,
    code TEXT
);
CREATE INDEX IF NOT EXISTS idx_actions_user ON actions(user_key, id);
CREATE INDEX IF NOT EXISTS idx_actions_ts ON actions(ts);
CREATE TABLE IF NOT EXISTS evidence(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_key TEXT NOT NULL,
    ts REAL NOT NULL,
    note TEXT NOT NULL,
    previews_json TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS idx_evidence_user ON evidence(user_key, id);
CREATE INDEX IF NOT EXISTS idx_evidence_ts ON evidence(ts);
"""


def _log(event: str, msg: str = "", *, level: int = logging.INFO, **fields: Any) -> None:
    """``logging_setup.log_event``, imported lazily so the store depends only on interfaces.
    Logging never breaks a store call; the fallback emits the same record shape log_event documents."""
    try:
        from trusted_action_agent.logging_setup import log_event

        log_event(_LOG, event, msg, level=level, **fields)
    except Exception:
        _LOG.log(level, msg or event, extra={"event": event, "fields": fields})


def _is_memory(path: str) -> bool:
    return path in ("", ":memory:")


@contextmanager
def _transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Explicit write transaction (the connection runs in autocommit mode)."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
        conn.execute("COMMIT")
    finally:
        if conn.in_transaction:  # body or COMMIT failed: never leave the single connection mid-transaction
            conn.execute("ROLLBACK")


def _json_default(obj: Any) -> Any:
    """Lenient encoder for metric payloads (dataclasses such as Usage, enums, datetimes, sets)."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if isinstance(obj, (set, frozenset)):
        return list(obj)
    return str(obj)


def _loads_dict(text: str | None) -> JSON | None:
    try:
        value = json.loads(text) if text else None
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _user(row: Sequence[Any]) -> UserRecord:
    key, first, last, turns, blocked, meta_json = row
    return UserRecord(
        user_key=key, first_seen_ts=first, last_seen_ts=last, turns=turns,
        blocked_until_ts=blocked, meta=_loads_dict(meta_json) or {},
    )


def _trim_history(conn: sqlite3.Connection, user_key: str, max_messages: int, max_chars: int) -> None:
    rows = conn.execute(
        "SELECT id, content FROM history WHERE user_key = ? ORDER BY id DESC", (user_key,)
    ).fetchall()
    total = 0
    for index, (row_id, content) in enumerate(rows):
        total += len(content)
        if index >= max_messages or total > max_chars:  # this row and everything older goes
            conn.execute("DELETE FROM history WHERE user_key = ? AND id <= ?", (user_key, row_id))
            return


def _pending(row: Sequence[Any], args: JSON) -> PendingAction:
    nonce, endpoint_id, _args_json, summary, idempotency_key, created_at, expires_at, status, attempts, updated = row
    return PendingAction(
        nonce=nonce, endpoint_id=endpoint_id, args=args, summary=summary, idempotency_key=idempotency_key,
        created_at=created_at, expires_at=expires_at,
        status=status if status in _STATUSES else "unknown",  # an unreadable status is never "pending"
        attempts=int(attempts or 0), updated_at=float(updated or 0.0),
    )


def _migrate(conn: sqlite3.Connection) -> list[str]:
    """Bring a database file written by an older build up to SCHEMA_VERSION; returns the added columns."""
    have = {row[1] for row in conn.execute("PRAGMA table_info(pending)").fetchall()}
    missing = [(name, ddl) for name, ddl in _PENDING_MIGRATIONS if name not in have]
    version = int(conn.execute("PRAGMA user_version").fetchone()[0])
    if not missing and version >= SCHEMA_VERSION:
        return []
    with _transaction(conn):
        for _name, ddl in missing:
            conn.execute(f"ALTER TABLE pending ADD COLUMN {ddl}")
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    return [name for name, _ in missing]


def _recover_executing(conn: sqlite3.Connection, ttl_s: float, now_ts: float) -> int:
    """executing -> unknown for rows a previous process left behind (it died mid-call)."""
    return conn.execute(
        "UPDATE pending SET status = 'unknown', updated_at = ?, expires_at = max(expires_at, ?) "
        "WHERE status = 'executing'", (now_ts, now_ts + ttl_s),
    ).rowcount


class _Worker:
    """One thread plus the one connection it owns. Every method runs on that thread."""

    def __init__(self, connect: Callable[[], sqlite3.Connection]) -> None:
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="runtime-store")
        self._connect = connect
        self._conn: sqlite3.Connection | None = None
        self._closed = False

    def call(self, job: Job[T]) -> T:
        if self._closed:
            raise RuntimeError("store connection is closed")
        if self._conn is None:
            self._conn = self._connect()
        return job(self._conn)

    def close(self) -> None:
        self._closed = True
        conn, self._conn = self._conn, None
        if conn is not None:
            conn.close()


class SQLiteStore:
    def __init__(self, settings: StoreSettings | str | os.PathLike[str]) -> None:
        if isinstance(settings, (str, os.PathLike)):  # shorthand: SQLiteStore(":memory:")
            settings = StoreSettings(path=os.fspath(settings))
        self.settings = settings
        self._worker: _Worker | None = None

    # -- plumbing ------------------------------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        """Runs on the worker thread."""
        if sqlite3.sqlite_version_info < MIN_SQLITE:
            raise RuntimeError(f"SQLite >= 3.35 required, found {sqlite3.sqlite_version}")
        path = self.settings.path
        memory = _is_memory(path)
        if not memory:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        busy_ms = max(0, int(self.settings.busy_timeout_ms))
        conn = sqlite3.connect(path, timeout=busy_ms / 1000.0, isolation_level=None)
        try:
            if not memory and os.name == "posix":
                with suppress(OSError):
                    os.chmod(path, 0o600)  # before WAL so -wal/-shm are created with the same mode
            conn.execute(f"PRAGMA busy_timeout = {busy_ms}")
            mode = str(conn.execute("PRAGMA journal_mode = WAL").fetchone()[0]).lower()
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.executescript(_SCHEMA)
            added = _migrate(conn)
            recovered = _recover_executing(conn, self._pending_ttl(), time.time())
        except BaseException:
            conn.close()
            raise
        wal_missing = not memory and mode != "wal"
        _log("store.open", level=logging.WARNING if wal_missing else logging.INFO,
             path=path, journal_mode=mode, sqlite=sqlite3.sqlite_version, schema=SCHEMA_VERSION)
        if added:
            _log("store.migrated", "older database layout upgraded", level=logging.WARNING, path=path,
                 table="pending", added=added)
        if recovered:
            _log("store.pending_recovered", "executing actions of a previous process marked unknown",
                 level=logging.WARNING, rows=recovered)
        return conn

    def _pending_ttl(self) -> float:
        ttl = float(self.settings.pending_ttl_s)
        return ttl if ttl > 0 else 600.0

    async def _run(self, job: Job[T]) -> T:
        worker = self._worker
        if worker is None:
            worker = self._worker = _Worker(self._connect)
        return await asyncio.get_running_loop().run_in_executor(worker.executor, worker.call, job)

    async def open(self) -> None:
        await self._run(lambda conn: None)

    async def close(self) -> None:
        worker, self._worker = self._worker, None  # later calls get a fresh worker (reopen)
        if worker is None:
            return
        try:
            await asyncio.get_running_loop().run_in_executor(worker.executor, worker.close)
            _log("store.close", path=self.settings.path)
        finally:
            worker.executor.shutdown(wait=False)

    # -- dedup ---------------------------------------------------------------------------------

    async def mark_event_processed(self, event_key: str, *, now_ts: float) -> bool:
        def job(conn: sqlite3.Connection) -> bool:
            cur = conn.execute(  # not OR IGNORE: that would also swallow a NULL key as "duplicate"
                "INSERT INTO processed_events(event_key, ts) VALUES (?, ?) ON CONFLICT(event_key) DO NOTHING",
                (event_key, float(now_ts)),
            )
            return cur.rowcount == 1

        return await self._run(job)

    # -- users ---------------------------------------------------------------------------------

    async def touch_user(self, user_key: str, *, now_ts: float) -> UserRecord:
        def job(conn: sqlite3.Connection) -> UserRecord:
            rows = conn.execute(
                "INSERT INTO users(user_key, first_seen_ts, last_seen_ts, turns) VALUES (?, ?, ?, 1) "
                "ON CONFLICT(user_key) DO UPDATE SET turns = turns + 1, "
                "last_seen_ts = max(last_seen_ts, excluded.last_seen_ts) "
                f"RETURNING {_USER_COLS}",
                (user_key, float(now_ts), float(now_ts)),
            ).fetchall()
            return _user(rows[0])

        return await self._run(job)

    async def get_user(self, user_key: str) -> UserRecord | None:
        def job(conn: sqlite3.Connection) -> UserRecord | None:
            row = conn.execute(f"SELECT {_USER_COLS} FROM users WHERE user_key = ?", (user_key,)).fetchone()
            return _user(row) if row else None

        return await self._run(job)

    async def block_user(self, user_key: str, *, until_ts: float | None, now_ts: float) -> UserRecord:
        """Extension (not in interfaces.Store): set or clear ``blocked_until_ts``, creating the user row
        if needed. guard.RateLimiter sees it through ``get_user``."""
        until = None if until_ts is None else float(until_ts)

        def job(conn: sqlite3.Connection) -> UserRecord:
            rows = conn.execute(
                "INSERT INTO users(user_key, first_seen_ts, last_seen_ts, turns, blocked_until_ts) "
                "VALUES (?, ?, ?, 0, ?) ON CONFLICT(user_key) DO UPDATE SET "
                f"blocked_until_ts = excluded.blocked_until_ts RETURNING {_USER_COLS}",
                (user_key, float(now_ts), float(now_ts), until),
            ).fetchall()
            return _user(rows[0])

        return await self._run(job)

    # -- history (text only) -------------------------------------------------------------------

    async def get_history(self, user_key: str, *, limit: int | None = None) -> list[ChatMessage]:
        if limit is not None and limit <= 0:
            return []
        sql_limit = -1 if limit is None else int(limit)

        def job(conn: sqlite3.Connection) -> list[Any]:
            return conn.execute(
                "SELECT role, content, ts FROM history WHERE user_key = ? ORDER BY id DESC LIMIT ?",
                (user_key, sql_limit),
            ).fetchall()

        rows = await self._run(job)
        messages = [ChatMessage(role=role, content=content, ts=ts) for role, content, ts in reversed(rows)]
        start = next((i for i, m in enumerate(messages) if m.role == "user"), len(messages))
        return messages[start:]

    async def append_history(self, user_key: str, messages: Sequence[ChatMessage]) -> None:
        cap = int(self.settings.history_max_chars)
        rows: list[tuple[str, str, str, float]] = []
        for message in messages:  # validate everything before writing anything
            if message.role not in _ROLES:
                raise ValueError(f"history role must be 'user' or 'assistant', got {message.role!r}")
            if not isinstance(message.content, str):
                raise TypeError("history content must be str (text only, never provider blocks)")
            content = message.content[: max(cap, 0)]
            if content.strip():
                rows.append((user_key, message.role, content, float(message.ts)))
        if not rows:
            return
        max_messages = int(self.settings.history_max_messages)

        def job(conn: sqlite3.Connection) -> None:
            with _transaction(conn):
                conn.executemany("INSERT INTO history(user_key, role, content, ts) VALUES (?, ?, ?, ?)", rows)
                _trim_history(conn, user_key, max_messages, cap)

        await self._run(job)

    async def clear_history(self, user_key: str) -> None:
        def job(conn: sqlite3.Connection) -> None:
            conn.execute("DELETE FROM history WHERE user_key = ?", (user_key,))

        await self._run(job)

    # -- pending confirmation (one per conversation) ------------------------------------------

    async def get_pending(self, user_key: str, *, now_ts: float) -> PendingAction | None:
        now = float(now_ts)
        ttl = self._pending_ttl()

        def job(conn: sqlite3.Connection) -> PendingAction | None:
            with _transaction(conn):
                row = conn.execute(f"SELECT {_PENDING_COLS} FROM pending WHERE user_key = ?", (user_key,)).fetchone()
                if row is None:
                    return None
                args = _loads_dict(row[2])
                created_at, expires_at, status, updated_at = row[5], row[6], row[7], row[9]
                if args is not None and status == "executing":
                    if max(created_at, updated_at or 0.0) + EXECUTING_STALE_S > now:
                        return _pending(row, args)
                    # the call outlived any turn: its process died or the outcome write was lost
                    expires_at = max(expires_at, now + ttl)
                    conn.execute("UPDATE pending SET status = 'unknown', updated_at = ?, expires_at = ? "
                                 "WHERE user_key = ?", (now, expires_at, user_key))
                    _log("store.pending_recovered", "stale executing action marked unknown",
                         level=logging.WARNING, rows=1, user=user_hash(user_key))
                    return dataclasses.replace(_pending(row, args), status="unknown", updated_at=now,
                                               expires_at=expires_at)
                if args is not None and expires_at > now:
                    return _pending(row, args)
                conn.execute("DELETE FROM pending WHERE user_key = ?", (user_key,))
                if args is None:
                    _log("store.corrupt_row", level=logging.WARNING, table="pending", user=user_hash(user_key))
                return None

        return await self._run(job)

    async def set_pending(self, user_key: str, pending: PendingAction) -> None:
        if not isinstance(pending.args, dict):
            raise TypeError("pending args must be a JSON object")
        if pending.status not in _STATUSES:
            raise ValueError(f"pending status must be one of {PENDING_STATUSES}, got {pending.status!r}")
        args_json = json.dumps(pending.args, ensure_ascii=False, allow_nan=False)  # strict: exact round-trip
        created_at = float(pending.created_at)
        updated_at = float(pending.updated_at or 0.0)
        expires_at = float(pending.expires_at)
        if self.settings.pending_ttl_s > 0:
            expires_at = min(expires_at, max(created_at, updated_at) + float(self.settings.pending_ttl_s))
        params = (user_key, pending.nonce, pending.endpoint_id, args_json, pending.summary,
                  pending.idempotency_key, created_at, expires_at, pending.status, int(pending.attempts), updated_at)

        def job(conn: sqlite3.Connection) -> None:
            conn.execute(
                f"INSERT OR REPLACE INTO pending(user_key, {_PENDING_COLS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                params,
            )

        await self._run(job)

    async def transition_pending(
        self, user_key: str, nonce: str, *, from_status: Sequence[str], to_status: str, now_ts: float,
        expires_at: float | None = None, count_attempt: bool = False,
    ) -> PendingAction | None:
        """Compare-and-set of the status: the row must hold ``nonce`` and one of ``from_status``, and a
        pending/unknown row must be unexpired (an executing row has no expiry). ``expires_at`` (capped at
        ``now_ts + pending_ttl_s``) replaces the expiry; ``count_attempt`` adds 1 to ``attempts``.
        Returns the updated row, or None when nothing matched (expired, replaced, already moved on)."""
        sources = [s for s in from_status if s in _STATUSES]
        if to_status not in _STATUSES or not sources or len(sources) != len(from_status):
            raise ValueError(f"invalid pending transition {list(from_status)} -> {to_status!r}")
        now = float(now_ts)
        new_expiry = None if expires_at is None else min(float(expires_at), now + self._pending_ttl())
        marks = ", ".join("?" for _ in sources)

        def job(conn: sqlite3.Connection) -> PendingAction | None:
            with _transaction(conn):
                cur = conn.execute(
                    "UPDATE pending SET status = ?, updated_at = ?, attempts = attempts + ?, "
                    "expires_at = coalesce(?, expires_at) "
                    f"WHERE user_key = ? AND nonce = ? AND status IN ({marks}) "
                    "AND (status = 'executing' OR expires_at > ?)",
                    (to_status, now, 1 if count_attempt else 0, new_expiry, user_key, nonce, *sources, now),
                )
                if cur.rowcount != 1:
                    return None
                row = conn.execute(f"SELECT {_PENDING_COLS} FROM pending WHERE user_key = ?", (user_key,)).fetchone()
            args = _loads_dict(row[2]) if row is not None else None
            return _pending(row, args) if row is not None and args is not None else None

        return await self._run(job)

    async def clear_pending(self, user_key: str, *, nonce: str | None = None) -> None:
        def job(conn: sqlite3.Connection) -> None:
            if nonce is None:
                conn.execute("DELETE FROM pending WHERE user_key = ?", (user_key,))
            else:
                conn.execute("DELETE FROM pending WHERE user_key = ? AND nonce = ?", (user_key, nonce))

        await self._run(job)

    # -- recent WRITE outcomes (per conversation) ----------------------------------------------

    async def record_action(self, user_key: str, record: ActionRecord) -> None:
        params = (user_key, float(record.ts), record.endpoint_id, record.status, record.summary,
                  record.fingerprint, record.idempotency_key, record.nonce, record.code)

        def job(conn: sqlite3.Connection) -> None:
            with _transaction(conn):
                conn.execute(f"INSERT INTO actions(user_key, ts, endpoint_id, status, summary, fingerprint, "
                             f"idempotency_key, nonce, code) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", params)
                conn.execute(
                    "DELETE FROM actions WHERE user_key = ? AND id NOT IN "
                    "(SELECT id FROM actions WHERE user_key = ? ORDER BY id DESC LIMIT ?)",
                    (user_key, user_key, ACTIONS_PER_KEY),
                )

        await self._run(job)

    async def recent_actions(self, user_key: str, *, limit: int = 5) -> list[ActionRecord]:
        if limit <= 0:
            return []

        def job(conn: sqlite3.Connection) -> list[Any]:
            return conn.execute(
                f"SELECT {_ACTION_COLS} FROM actions WHERE user_key = ? ORDER BY id DESC LIMIT ?",
                (user_key, int(limit)),
            ).fetchall()

        return [ActionRecord(endpoint_id=e, status=st, summary=su, ts=ts, fingerprint=fp, idempotency_key=k,
                             nonce=n, code=c) for e, st, su, ts, fp, k, n, c in await self._run(job)]

    # -- READ evidence of answered turns (per conversation) -------------------------------------

    async def record_evidence(self, user_key: str, record: EvidenceRecord) -> None:
        previews_json = json.dumps(list(record.previews or []), ensure_ascii=False, default=_json_default)
        params = (user_key, float(record.ts), str(record.note or ""), previews_json)

        def job(conn: sqlite3.Connection) -> None:
            with _transaction(conn):
                conn.execute("INSERT INTO evidence(user_key, ts, note, previews_json) VALUES (?, ?, ?, ?)", params)
                conn.execute(
                    "DELETE FROM evidence WHERE user_key = ? AND id NOT IN "
                    "(SELECT id FROM evidence WHERE user_key = ? ORDER BY id DESC LIMIT ?)",
                    (user_key, user_key, EVIDENCE_PER_KEY),
                )

        await self._run(job)

    async def recent_evidence(self, user_key: str, *, limit: int = 3) -> list[EvidenceRecord]:
        if limit <= 0:
            return []

        def job(conn: sqlite3.Connection) -> list[Any]:
            return conn.execute(
                "SELECT ts, note, previews_json FROM evidence WHERE user_key = ? ORDER BY id DESC LIMIT ?",
                (user_key, int(limit)),
            ).fetchall()

        out: list[EvidenceRecord] = []
        for ts, note, previews_json in await self._run(job):
            try:
                previews = json.loads(previews_json)
            except ValueError:
                previews = None
            if not isinstance(previews, list):
                _log("store.corrupt_row", level=logging.WARNING, table="evidence")
                previews = []
            out.append(EvidenceRecord(ts=float(ts), note=str(note), previews=[p for p in previews if isinstance(p, dict)]))
        return out

    async def clear_evidence(self, user_key: str) -> None:
        def job(conn: sqlite3.Connection) -> None:
            conn.execute("DELETE FROM evidence WHERE user_key = ?", (user_key,))

        await self._run(job)

    # -- counters ------------------------------------------------------------------------------

    async def incr_counter(self, key: str, window: int, *, amount: int = 1) -> int:
        def job(conn: sqlite3.Connection) -> int:
            rows = conn.execute(
                "INSERT INTO counters(key, window, value) VALUES (?, ?, ?) "
                "ON CONFLICT(key, window) DO UPDATE SET value = value + excluded.value RETURNING value",
                (key, int(window), int(amount)),
            ).fetchall()
            return int(rows[0][0])

        return await self._run(job)

    async def get_counter(self, key: str, window: int) -> int:
        def job(conn: sqlite3.Connection) -> int:
            row = conn.execute("SELECT value FROM counters WHERE key = ? AND window = ?", (key, int(window))).fetchone()
            return int(row[0]) if row else 0

        return await self._run(job)

    # -- metrics / audit -----------------------------------------------------------------------

    async def record(self, kind: str, payload: JSON, *, ts: float) -> None:
        payload_json = json.dumps(payload, ensure_ascii=False, default=_json_default)

        def job(conn: sqlite3.Connection) -> None:
            conn.execute("INSERT INTO records(kind, ts, payload_json) VALUES (?, ?, ?)", (kind, float(ts), payload_json))

        await self._run(job)

    async def recent(self, kind: str, *, limit: int = 100) -> list[JSON]:
        """Payloads of ``kind``, most recently recorded first."""
        if limit <= 0:
            return []

        def job(conn: sqlite3.Connection) -> list[Any]:
            return conn.execute(
                "SELECT payload_json FROM records WHERE kind = ? ORDER BY id DESC LIMIT ?", (kind, int(limit))
            ).fetchall()

        out: list[JSON] = []
        for (payload_json,) in await self._run(job):
            try:
                out.append(json.loads(payload_json))
            except ValueError:
                _log("store.corrupt_row", level=logging.WARNING, table="records", kind=kind)
        return out

    # -- maintenance ---------------------------------------------------------------------------

    async def purge(self, *, now_ts: float) -> int:
        now = float(now_ts)
        event_cutoff = now - float(self.settings.processed_event_ttl_s)
        record_cutoff = now - RECORDS_TTL_S
        evidence_cutoff = now - EVIDENCE_TTL_S

        def job(conn: sqlite3.Connection) -> dict[str, int]:
            with _transaction(conn):
                return {
                    "processed_events": conn.execute(
                        "DELETE FROM processed_events WHERE ts < ?", (event_cutoff,)).rowcount,
                    "pending": conn.execute(
                        "DELETE FROM pending WHERE expires_at <= ? AND status != 'executing'", (now,)).rowcount,
                    "records": conn.execute("DELETE FROM records WHERE ts < ?", (record_cutoff,)).rowcount,
                    "actions": conn.execute("DELETE FROM actions WHERE ts < ?", (record_cutoff,)).rowcount,
                    "evidence": conn.execute("DELETE FROM evidence WHERE ts < ?", (evidence_cutoff,)).rowcount,
                }

        counts = await self._run(job)
        deleted = sum(counts.values())
        _log("store.purge", deleted=deleted, **counts)
        return deleted

    async def stats(self) -> JSON:
        """Extension (not in interfaces.Store): row count per table + journal mode, for ops/tests."""

        def job(conn: sqlite3.Connection) -> JSON:
            out: JSON = {table: conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] for table in _TABLES}
            out["journal_mode"] = str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
            return out

        out = await self._run(job)
        out["path"] = self.settings.path
        return out
