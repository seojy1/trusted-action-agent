"""Offline tests for the SQLite WAL store."""
from __future__ import annotations

import asyncio
import dataclasses
import logging
import os
import sqlite3
import stat
import threading
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Iterator

import pytest

from trusted_action_agent.interfaces import (
    ActionRecord,
    ChatMessage,
    PendingAction,
    Role,
    Store,
    StoreSettings,
    Usage,
    Verdict,
    user_hash,
)
from trusted_action_agent.store import RECORDS_TTL_S, SQLiteStore
from trusted_action_agent.store.sqlite_store import ACTIONS_PER_KEY, EXECUTING_STALE_S, SCHEMA_VERSION

NOW = 1_793_408_400.0  # 2030-06-01 10:00 KST as fake wall-clock time; the store never reads the clock
ORDER_ARGS: dict[str, Any] = {
    "branch": "main",
    "items": [{"product_id": "P-PAPER-A4", "qty": 2}],
    "memo": "문 앞에 두세요",
    "ref": 891234567890123456,  # int64 must survive exactly
    "weight_kg": 12.5,
}


def msg(role: Role, content: str, ts: float = NOW) -> ChatMessage:
    return ChatMessage(role=role, content=content, ts=ts)


def pending(nonce: str = "a1b2c3d4", *, args: dict[str, Any] | None = None, created: float = NOW,
            ttl: float = 600.0) -> PendingAction:
    return PendingAction(
        nonce=nonce, endpoint_id="createOrder", args=dict(ORDER_ARGS) if args is None else args,
        summary="복사용지 A4 2박스를 주문할까요?", idempotency_key=f"idem-{nonce}",
        created_at=created, expires_at=created + ttl,
    )


async def _opened(path: str, **overrides: Any) -> SQLiteStore:
    store = SQLiteStore(StoreSettings(path=path, **overrides))
    await store.open()
    return store


@pytest.fixture
async def store() -> AsyncIterator[SQLiteStore]:
    s = await _opened(":memory:")
    try:
        yield s
    finally:
        await s.close()


@pytest.fixture
def db_path(tmp_path: Path) -> str:
    return str(tmp_path / "data" / "bot.db")  # parent dir does not exist yet: open() creates it


@pytest.fixture
async def file_store(db_path: str) -> AsyncIterator[SQLiteStore]:
    s = await _opened(db_path)
    try:
        yield s
    finally:
        await s.close()


@pytest.fixture
def store_logs() -> Iterator[list[logging.LogRecord]]:
    """Records of the store logger, captured by a handler on that logger (independent of propagation)."""
    records: list[logging.LogRecord] = []

    class Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    logger, handler = logging.getLogger("trusted_action_agent.store"), Collect(logging.DEBUG)
    old_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        yield records
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)


def events(records: list[logging.LogRecord]) -> list[str]:
    return [getattr(r, "event", None) or r.getMessage() for r in records]


@pytest.fixture(params=["memory", "file"])
async def any_store(request: pytest.FixtureRequest, tmp_path: Path) -> AsyncIterator[SQLiteStore]:
    s = await _opened(":memory:" if request.param == "memory" else str(tmp_path / "bot.db"))
    try:
        yield s
    finally:
        await s.close()


# -- lifecycle ---------------------------------------------------------------------------------


async def test_implements_store_protocol_and_accepts_path_shorthand(tmp_path: Path) -> None:
    mem = SQLiteStore(":memory:")  # shorthand used by other modules' tests
    assert isinstance(mem, Store)
    assert mem.settings.path == ":memory:" and mem.settings.history_max_messages == 24
    assert SQLiteStore(tmp_path / "x.db").settings.path == str(tmp_path / "x.db")
    await mem.close()  # never opened: no-op


async def test_lazy_open_close_idempotent_and_reopen_keeps_file_data(db_path: str) -> None:
    s = SQLiteStore(StoreSettings(path=db_path))
    assert await s.incr_counter("k", 1) == 1  # first call opens lazily
    assert Path(db_path).is_file()
    if os.name == "posix":
        assert stat.S_IMODE(os.stat(db_path).st_mode) == 0o600
    await s.close()
    await s.close()
    assert await s.incr_counter("k", 1) == 2  # reused after close: reopens, data kept
    await s.close()


async def test_sqlite_runs_on_one_worker_thread_without_blocking_the_loop(store: SQLiteStore) -> None:
    names = await asyncio.gather(*(store._run(lambda conn: threading.current_thread().name) for _ in range(5)))
    assert len(set(names)) == 1 and names[0].startswith("runtime-store")
    assert names[0] != threading.current_thread().name

    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0.01)

    def slow_job(conn: sqlite3.Connection) -> int:
        time.sleep(0.3)
        return int(conn.execute("SELECT 1").fetchone()[0])

    task = asyncio.create_task(ticker())
    assert await store._run(slow_job) == 1
    task.cancel()
    assert ticks >= 5  # the loop kept running while SQLite worked


async def test_cancelled_callers_do_not_wedge_the_store(store: SQLiteStore) -> None:
    tasks = [asyncio.create_task(store.incr_counter("k", 1)) for _ in range(20)]
    await asyncio.sleep(0)
    for task in tasks[::2]:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    value = await store.get_counter("k", 1)
    assert 10 <= value <= 20  # a cancelled job either ran completely or not at all
    assert await store.incr_counter("k", 1) == value + 1


# -- dedup -------------------------------------------------------------------------------------


async def test_mark_event_processed_true_then_false(store: SQLiteStore) -> None:
    key = "id:891234567890123456"
    assert await store.mark_event_processed(key, now_ts=NOW) is True
    assert await store.mark_event_processed(key, now_ts=NOW + 1) is False
    assert await store.mark_event_processed("id:891234567890123457", now_ts=NOW) is True


async def test_concurrent_duplicate_event_is_accepted_once(store: SQLiteStore) -> None:
    results = await asyncio.gather(*(store.mark_event_processed("id:7", now_ts=NOW) for _ in range(50)))
    assert results.count(True) == 1


# -- counters ----------------------------------------------------------------------------------


async def test_incr_counter_200_concurrent_calls_is_exact(any_store: SQLiteStore) -> None:
    values = await asyncio.gather(*(any_store.incr_counter("rpm:abc", 100) for _ in range(200)))
    assert sorted(values) == list(range(1, 201))  # every increment observed a distinct value
    assert await any_store.get_counter("rpm:abc", 100) == 200
    assert await any_store.get_counter("rpm:abc", 101) == 0
    assert await any_store.get_counter("rpm:other", 100) == 0
    assert await any_store.incr_counter("tok:abc", 7, amount=1234) == 1234
    assert await any_store.incr_counter("tok:abc", 7, amount=66) == 1300


# -- users -------------------------------------------------------------------------------------


async def test_touch_user_counts_turns_and_keeps_last_seen_monotonic(store: SQLiteStore) -> None:
    assert await store.get_user("u") is None
    first = await store.touch_user("u", now_ts=NOW)
    assert (first.first_seen_ts, first.last_seen_ts, first.turns, first.blocked_until_ts, first.meta) == (
        NOW, NOW, 1, None, {})
    second = await store.touch_user("u", now_ts=NOW + 30)
    assert (second.first_seen_ts, second.last_seen_ts, second.turns) == (NOW, NOW + 30, 2)
    third = await store.touch_user("u", now_ts=NOW + 5)  # clock stepped back
    assert (third.last_seen_ts, third.turns) == (NOW + 30, 3)
    assert await store.get_user("u") == third


async def test_block_user_extension_is_visible_through_get_user(store: SQLiteStore) -> None:
    created = await store.block_user("u", until_ts=NOW + 3600, now_ts=NOW)
    assert (created.blocked_until_ts, created.turns) == (NOW + 3600, 0)
    touched = await store.touch_user("u", now_ts=NOW + 1)
    assert (touched.blocked_until_ts, touched.turns) == (NOW + 3600, 1)
    await store.block_user("u", until_ts=None, now_ts=NOW + 2)
    user = await store.get_user("u")
    assert user is not None and user.blocked_until_ts is None and user.turns == 1


# -- history -----------------------------------------------------------------------------------


async def test_history_keeps_newest_24_of_30(store: SQLiteStore) -> None:
    for i in range(30):
        await store.append_history("u1", [msg("user" if i % 2 == 0 else "assistant", f"m{i}", NOW + i)])
    hist = await store.get_history("u1")
    assert [m.content for m in hist] == [f"m{i}" for i in range(6, 30)]
    assert (hist[0].role, hist[0].ts) == ("user", NOW + 6)
    assert (await store.stats())["history"] == 24  # trimmed in the table, not only on read

    await store.append_history("u2", [msg("user" if i % 2 == 0 else "assistant", f"b{i}") for i in range(30)])
    assert [m.content for m in await store.get_history("u2")] == [f"b{i}" for i in range(6, 30)]


async def test_history_char_cap_drops_oldest_first_and_clips_one_huge_message() -> None:
    s = await _opened(":memory:", history_max_messages=100, history_max_chars=100)
    try:
        for ch in "abcde":
            await s.append_history("u", [msg("user", ch * 30)])
        assert [m.content for m in await s.get_history("u")] == ["c" * 30, "d" * 30, "e" * 30]
        await s.append_history("u", [msg("user", "z" * 250)])  # alone over the cap: clipped, still kept
        assert [m.content for m in await s.get_history("u")] == ["z" * 100]
    finally:
        await s.close()


async def test_get_history_limit_window_starts_with_a_user_turn(store: SQLiteStore) -> None:
    await store.append_history("u", [msg("user", "q1"), msg("assistant", "a1"), msg("user", "q2"),
                                     msg("assistant", "a2"), msg("user", "q3"), msg("assistant", "a3")])
    assert [m.content for m in await store.get_history("u")] == ["q1", "a1", "q2", "a2", "q3", "a3"]
    assert [m.content for m in await store.get_history("u", limit=4)] == ["q2", "a2", "q3", "a3"]
    assert [m.content for m in await store.get_history("u", limit=3)] == ["q3", "a3"]  # leading assistant dropped
    assert await store.get_history("u", limit=0) == []
    assert await store.get_history("nobody") == []


async def test_history_is_text_only_and_validated_before_writing(store: SQLiteStore) -> None:
    with pytest.raises(ValueError):
        await store.append_history("u", [msg("user", "ok"), ChatMessage(role="tool", content="x", ts=NOW)])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        blocks: Any = [{"type": "thinking", "thinking": "..."}]
        await store.append_history("u", [msg("user", "ok"), ChatMessage(role="assistant", content=blocks, ts=NOW)])
    assert await store.get_history("u") == []  # rejected batches wrote nothing
    await store.append_history("u", [msg("user", "안녕하세요"), msg("assistant", "   "), msg("assistant", "")])
    await store.append_history("u", [])
    assert [(m.role, m.content) for m in await store.get_history("u")] == [("user", "안녕하세요")]
    await store.append_history("v", [msg("user", "other user")])
    await store.clear_history("u")
    assert await store.get_history("u") == []
    assert [m.content for m in await store.get_history("v")] == ["other user"]


async def test_concurrent_users_see_only_their_own_history_in_order(any_store: SQLiteStore) -> None:
    users = [f"buk_{i:02d}" for i in range(20)]

    async def converse(user: str) -> None:
        for turn in range(5):
            await any_store.append_history(user, [msg("user", f"{user} q{turn}", NOW + turn),
                                                  msg("assistant", f"{user} a{turn}", NOW + turn)])
            await asyncio.sleep(0)

    await asyncio.gather(*(converse(u) for u in users))
    for user in users:
        hist = await any_store.get_history(user)
        assert [m.content for m in hist] == [f"{user} {kind}{turn}" for turn in range(5) for kind in ("q", "a")]
        assert [m.role for m in hist] == ["user", "assistant"] * 5


# -- pending confirmation ----------------------------------------------------------------------


async def test_pending_set_get_expire_and_clear(store: SQLiteStore) -> None:
    p = pending()
    await store.set_pending("u", p)
    got = await store.get_pending("u", now_ts=NOW + 10)
    assert got == p and got is not None and got.args["ref"] == 891234567890123456
    assert await store.get_pending("u", now_ts=NOW + 11) == p  # reading does not consume it

    assert await store.get_pending("u", now_ts=p.expires_at) is None  # expires_at <= now -> expired
    assert (await store.stats())["pending"] == 0  # and the row is gone
    assert await store.get_pending("u", now_ts=NOW) is None

    await store.set_pending("u", p)
    await store.clear_pending("u")
    assert await store.get_pending("u", now_ts=NOW) is None
    assert await store.get_pending("missing", now_ts=NOW) is None


async def test_pending_is_one_per_user_replaced_and_ttl_capped(store: SQLiteStore) -> None:
    await store.set_pending("u", pending("00000001"))
    await store.set_pending("u", pending("00000002", args={"order_id": "O-1"}))
    await store.set_pending("v", pending("00000003"))
    got_u = await store.get_pending("u", now_ts=NOW)
    got_v = await store.get_pending("v", now_ts=NOW)
    assert got_u is not None and (got_u.nonce, got_u.args, got_u.idempotency_key) == (
        "00000002", {"order_id": "O-1"}, "idem-00000002")
    assert got_v is not None and got_v.nonce == "00000003"
    assert (await store.stats())["pending"] == 2

    await store.set_pending("w", pending("00000004", ttl=86400.0))  # longer than pending_ttl_s=600
    got_w = await store.get_pending("w", now_ts=NOW)
    assert got_w is not None and got_w.expires_at == NOW + 600.0
    assert await store.get_pending("w", now_ts=NOW + 600.0) is None


async def test_pending_status_round_trips_and_bad_status_is_rejected(store: SQLiteStore) -> None:
    p = dataclasses.replace(pending(), status="unknown", attempts=2, updated_at=NOW + 5)
    await store.set_pending("u", p)
    assert await store.get_pending("u", now_ts=NOW + 6) == p
    with pytest.raises(ValueError):
        await store.set_pending("u", dataclasses.replace(pending(), status="done"))


async def test_transition_pending_is_compare_and_set(store: SQLiteStore) -> None:
    await store.set_pending("u", pending("00000001"))
    with pytest.raises(ValueError):
        await store.transition_pending("u", "00000001", from_status=("pending",), to_status="done", now_ts=NOW)
    wrong_nonce = await store.transition_pending("u", "ffffffff", from_status=("pending",), to_status="executing",
                                                 now_ts=NOW)
    wrong_state = await store.transition_pending("u", "00000001", from_status=("unknown",), to_status="executing",
                                                 now_ts=NOW)
    assert wrong_nonce is None and wrong_state is None
    running = await store.transition_pending("u", "00000001", from_status=("pending", "unknown"),
                                             to_status="executing", now_ts=NOW + 1, count_attempt=True)
    assert running is not None and (running.status, running.attempts, running.updated_at) == ("executing", 1, NOW + 1)
    assert running.args == ORDER_ARGS and running.idempotency_key == "idem-00000001"
    # an executing row ignores expiry; the new expiry is capped at now + pending_ttl_s
    unknown = await store.transition_pending("u", "00000001", from_status=("executing",), to_status="unknown",
                                             now_ts=NOW + 900, expires_at=NOW + 99_999)
    assert unknown is not None and unknown.status == "unknown" and unknown.expires_at == NOW + 900 + 600.0
    # an expired pending/unknown row cannot be started
    assert await store.transition_pending("u", "00000001", from_status=("unknown",), to_status="executing",
                                          now_ts=NOW + 1500) is None
    await store.clear_pending("u", nonce="ffffffff")  # other nonce: kept
    assert (await store.stats())["pending"] == 1
    await store.clear_pending("u", nonce="00000001")
    assert (await store.stats())["pending"] == 0


async def test_executing_rows_are_never_purged_and_go_stale_as_unknown(store: SQLiteStore) -> None:
    await store.set_pending("u", pending(created=NOW - 700))  # expired at NOW - 100 ...
    await store.set_pending("v", pending(created=NOW - 700))
    assert await store.transition_pending("u", "a1b2c3d4", from_status=("pending",), to_status="executing",
                                          now_ts=NOW - 200) is not None  # ... but started before that
    assert await store.purge(now_ts=NOW) == 1  # only v
    row = await store.get_pending("u", now_ts=NOW)
    assert row is not None and row.status == "executing"
    later = NOW - 200 + EXECUTING_STALE_S
    stale = await store.get_pending("u", now_ts=later)
    assert stale is not None and stale.status == "unknown" and stale.expires_at == later + 600.0
    assert await store.get_pending("u", now_ts=later + 1) == stale  # persisted, not recomputed


async def test_reopening_marks_executing_rows_unknown(db_path: str, store_logs: list[logging.LogRecord]) -> None:
    first = await _opened(db_path)
    now = time.time()
    await first.set_pending("u", pending(created=now))
    await first.set_pending("v", pending("00000002", created=now))
    assert await first.transition_pending("u", "a1b2c3d4", from_status=("pending",), to_status="executing",
                                          now_ts=now) is not None
    await first.close()  # the process "dies" mid-call
    second = await _opened(db_path)
    try:
        row = await second.get_pending("u", now_ts=now + 1)
        assert row is not None and row.status == "unknown" and row.idempotency_key == "idem-a1b2c3d4"
        assert (await second.get_pending("v", now_ts=now + 1)).status == "pending"  # type: ignore[union-attr]
        assert "store.pending_recovered" in events(store_logs)
    finally:
        await second.close()


#: The pending table as the original build created it (before the status columns).
_OLD_PENDING = """
CREATE TABLE pending(
    user_key TEXT NOT NULL PRIMARY KEY,
    nonce TEXT NOT NULL,
    endpoint_id TEXT NOT NULL,
    args_json TEXT NOT NULL,
    summary TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL
);
"""


async def test_migrates_a_database_written_by_the_old_layout(db_path: str, store_logs: list[logging.LogRecord]) -> None:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as raw:
        raw.executescript(_OLD_PENDING)
        raw.execute("INSERT INTO pending VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    ("buk_old", "0000abcd", "createOrder", '{"quote_id": "Q-1"}', "주문할까요?", "idem-old", NOW, NOW + 600))
        raw.commit()
    store = await _opened(db_path)
    try:
        row = await store.get_pending("buk_old", now_ts=NOW + 1)
        assert row is not None and (row.status, row.attempts, row.updated_at) == ("pending", 0, 0.0)
        assert (row.args, row.idempotency_key, row.expires_at) == ({"quote_id": "Q-1"}, "idem-old", NOW + 600)
        running = await store.transition_pending("buk_old", "0000abcd", from_status=("pending",),
                                                 to_status="executing", now_ts=NOW + 2, count_attempt=True)
        assert running is not None and running.attempts == 1
        migrated = [r for r in store_logs if getattr(r, "event", None) == "store.migrated"]
        assert len(migrated) == 1
    finally:
        await store.close()
    with closing(sqlite3.connect(db_path)) as raw:
        columns = [r[1] for r in raw.execute("PRAGMA table_info(pending)")]
        assert columns[-3:] == ["status", "attempts", "updated_at"]
        assert raw.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    again = await _opened(db_path)  # idempotent: a second open changes nothing
    try:
        assert (await again.get_pending("buk_old", now_ts=NOW + 3)).status == "unknown"  # type: ignore[union-attr]
        assert len([r for r in store_logs if getattr(r, "event", None) == "store.migrated"]) == 1
    finally:
        await again.close()


async def test_set_pending_rejects_args_that_would_not_round_trip(store: SQLiteStore) -> None:
    with pytest.raises(TypeError):
        await store.set_pending("u", pending(args={"bad": {1, 2}}))
    with pytest.raises(ValueError):
        await store.set_pending("u", pending(args={"qty": float("nan")}))
    assert await store.get_pending("u", now_ts=NOW) is None


async def test_unreadable_pending_row_is_dropped_not_executed(
    file_store: SQLiteStore, db_path: str, store_logs: list[logging.LogRecord]
) -> None:
    user = "buk_" + "c" * 60
    await file_store.set_pending(user, pending())
    with closing(sqlite3.connect(db_path)) as raw:  # a second connection works thanks to WAL
        raw.execute("UPDATE pending SET args_json = 'not json'")
        raw.commit()
    assert await file_store.get_pending(user, now_ts=NOW) is None
    assert (await file_store.stats())["pending"] == 0
    warnings = [r for r in store_logs if r.levelno == logging.WARNING]
    assert events(warnings) == ["store.corrupt_row"]
    assert all(user not in repr(vars(r)) for r in store_logs)  # botUserKey never logged raw


async def test_store_logs_through_log_event_when_available(store: SQLiteStore, monkeypatch: pytest.MonkeyPatch) -> None:
    import trusted_action_agent.logging_setup as logging_setup

    calls: list[tuple[str, str, int, dict[str, Any]]] = []

    def fake_log_event(logger: logging.Logger, event: str, msg: str = "", *, level: int = logging.INFO,
                       **fields: Any) -> None:
        calls.append((logger.name, event, level, fields))

    monkeypatch.setattr(logging_setup, "log_event", fake_log_event)
    assert await store.purge(now_ts=NOW) == 0
    assert calls == [("trusted_action_agent.store", "store.purge", logging.INFO,
                      {"deleted": 0, "processed_events": 0, "pending": 0, "records": 0, "actions": 0, "evidence": 0})]


async def test_none_keys_raise_instead_of_corrupting_dedup_or_users(store: SQLiteStore) -> None:
    none: Any = None
    with pytest.raises(sqlite3.IntegrityError):
        await store.mark_event_processed(none, now_ts=NOW)  # never a silent "duplicate"
    with pytest.raises(sqlite3.IntegrityError):
        await store.touch_user(none, now_ts=NOW)
    with pytest.raises(sqlite3.IntegrityError):
        await store.set_pending(none, pending())
    stats = await store.stats()
    assert (stats["processed_events"], stats["users"], stats["pending"]) == (0, 0, 0)
    assert await store.incr_counter("k", 1) == 1  # still healthy afterwards


# -- records / purge ---------------------------------------------------------------------------


async def test_record_and_recent_newest_first(store: SQLiteStore) -> None:
    for i in range(5):
        await store.record("turn", {"i": i, "stage": "answer"}, ts=NOW + i)
    await store.record("callback", {"ok": True}, ts=NOW)
    assert [r["i"] for r in await store.recent("turn")] == [4, 3, 2, 1, 0]
    assert [r["i"] for r in await store.recent("turn", limit=2)] == [4, 3]
    assert await store.recent("callback") == [{"ok": True}]
    assert await store.recent("missing") == []
    assert await store.recent("turn", limit=0) == []


async def test_record_encodes_dataclasses_enums_datetimes_and_sets(store: SQLiteStore) -> None:
    await store.record("llm_call", {
        "usage": Usage(input_tokens=3, output_tokens=4),
        "verdict": Verdict.CAUTION,
        "at": datetime(2030, 6, 1, tzinfo=timezone.utc),
        "tags": {"a"},
        "user": user_hash("buk_x"),
    }, ts=NOW)
    (row,) = await store.recent("llm_call")
    assert row["usage"] == {"input_tokens": 3, "output_tokens": 4, "cache_read_tokens": 0, "cache_write_tokens": 0,
                            "reasoning_tokens": 0}
    assert (row["verdict"], row["at"], row["tags"], row["user"]) == (
        "caution", "2030-06-01T00:00:00+00:00", ["a"], user_hash("buk_x"))


def action(status: str = "done", *, ts: float = NOW, fp: str = "fp-1", nonce: str = "a1b2c3d4") -> ActionRecord:
    return ActionRecord(endpoint_id="createOrder", status=status, summary="복사용지 A4 2박스 주문", ts=ts,
                        fingerprint=fp, idempotency_key=f"idem-{nonce}", nonce=nonce,
                        code=None if status == "done" else "timeout")


async def test_recent_actions_are_per_key_newest_first_and_bounded(store: SQLiteStore) -> None:
    await store.record_action("u", action("unknown", ts=NOW))
    await store.record_action("u", action("done", ts=NOW + 1))
    await store.record_action("v", action("failed", ts=NOW + 2))
    got = await store.recent_actions("u")
    assert [(a.status, a.ts) for a in got] == [("done", NOW + 1), ("unknown", NOW)]
    assert got[1] == action("unknown", ts=NOW)  # exact round trip (key, nonce, code)
    assert [a.status for a in await store.recent_actions("v")] == ["failed"]
    assert await store.recent_actions("u", limit=0) == [] and await store.recent_actions("w") == []
    for i in range(ACTIONS_PER_KEY + 5):
        await store.record_action("u", action(ts=NOW + 10 + i))
    rows = await store.recent_actions("u", limit=100)
    assert len(rows) == ACTIONS_PER_KEY and rows[0].ts == NOW + 10 + ACTIONS_PER_KEY + 4
    assert (await store.stats())["actions"] == ACTIONS_PER_KEY + 1


async def test_purge_drops_old_actions(store: SQLiteStore) -> None:
    await store.record_action("u", action(ts=NOW - RECORDS_TTL_S - 1))
    await store.record_action("u", action(ts=NOW - 60))
    assert await store.purge(now_ts=NOW) == 1
    assert [a.ts for a in await store.recent_actions("u")] == [NOW - 60]


async def test_purge_deletes_only_expired_rows_and_returns_count(
    store: SQLiteStore, store_logs: list[logging.LogRecord]
) -> None:
    ttl = store.settings.processed_event_ttl_s
    await store.mark_event_processed("old", now_ts=NOW - ttl - 1)
    await store.mark_event_processed("fresh", now_ts=NOW - 10)
    await store.set_pending("expired", pending(created=NOW - 700))  # expired at NOW - 100
    await store.set_pending("live", pending(created=NOW))
    await store.record("turn", {"n": "old"}, ts=NOW - RECORDS_TTL_S - 1)
    await store.record("turn", {"n": "new"}, ts=NOW - 60)
    await store.touch_user("u", now_ts=NOW - 10 * ttl)
    await store.append_history("u", [msg("user", "kept", NOW - 10 * ttl)])
    await store.incr_counter("rpd:u", 1)

    assert await store.purge(now_ts=NOW) == 3
    assert "store.purge" in events(store_logs)
    assert await store.purge(now_ts=NOW) == 0
    assert await store.mark_event_processed("old", now_ts=NOW) is True  # forgotten after TTL
    assert await store.mark_event_processed("fresh", now_ts=NOW) is False  # still deduplicated
    assert await store.get_pending("live", now_ts=NOW) is not None
    assert [r["n"] for r in await store.recent("turn")] == ["new"]
    stats = await store.stats()
    assert (stats["users"], stats["history"], stats["counters"]) == (1, 1, 1)  # not purged


# -- persistence -------------------------------------------------------------------------------


async def test_restart_persistence_and_wal_mode(db_path: str) -> None:
    user = "buk_" + "b" * 60
    first = await _opened(db_path)
    await first.touch_user(user, now_ts=NOW)
    await first.append_history(user, [msg("user", "복사용지 A4 두 박스 주문할게요"), msg("assistant", "주문 내용을 확인해 주세요.")])
    await first.set_pending(user, pending())
    await first.incr_counter("rpd:x", 42, amount=3)
    await first.mark_event_processed("id:891234567890123456", now_ts=NOW)
    await first.record("turn", {"stage": "confirm_prompt"}, ts=NOW)
    assert (await first.stats())["journal_mode"] == "wal"
    await first.close()

    with closing(sqlite3.connect(db_path)) as raw:
        assert raw.execute("PRAGMA journal_mode").fetchone()[0] == "wal"  # persisted in the file

    second = await _opened(db_path)
    try:
        record = await second.get_user(user)
        assert record is not None and (record.turns, record.first_seen_ts) == (1, NOW)
        assert [m.content for m in await second.get_history(user)] == [
            "복사용지 A4 두 박스 주문할게요", "주문 내용을 확인해 주세요."]
        assert await second.get_pending(user, now_ts=NOW + 1) == pending()
        assert await second.get_counter("rpd:x", 42) == 3
        assert await second.mark_event_processed("id:891234567890123456", now_ts=NOW + 2) is False
        assert await second.recent("turn") == [{"stage": "confirm_prompt"}]
    finally:
        await second.close()


async def test_acknowledged_writes_survive_a_crash_without_close(db_path: str) -> None:
    """A killed process never calls close(): every awaited write must already be committed."""
    crashed = await _opened(db_path)
    restarted = await _opened(db_path)
    try:
        await crashed.set_pending("u", pending())
        await crashed.incr_counter("rpm:u", 1)
        await crashed.mark_event_processed("id:1", now_ts=NOW)
        assert await restarted.get_pending("u", now_ts=NOW) == pending()
        assert await restarted.get_counter("rpm:u", 1) == 1
        assert await restarted.mark_event_processed("id:1", now_ts=NOW) is False
    finally:
        await crashed.close()
        await restarted.close()
