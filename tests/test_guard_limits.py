"""guard/limits.py with a real SQLiteStore(":memory:")."""
from __future__ import annotations

from typing import AsyncIterator

import pytest

from datetime import datetime, timedelta, timezone

from trusted_action_agent.guard.limits import GLOBAL_TOKENS_KEY, RateLimiter, kst_day
from trusted_action_agent.interfaces import GuardSettings, Usage, user_hash
from trusted_action_agent.store import SQLiteStore

T0 = 1_761_955_200.0 + 10.0  # 10 s into a UTC day (and into a minute) = 09:00:10 KST
KST = timezone(timedelta(hours=9))


def kst_ts(y: int, mo: int, d: int, h: int = 0, mi: int = 0, s: int = 0) -> float:
    return datetime(y, mo, d, h, mi, s, tzinfo=KST).timestamp()


class FakeTime:
    def __init__(self, now: float = T0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


@pytest.fixture
async def store() -> AsyncIterator[SQLiteStore]:
    s = SQLiteStore(":memory:")
    await s.open()
    try:
        yield s
    finally:
        await s.close()


async def test_21st_request_in_a_minute_is_denied(store: SQLiteStore) -> None:
    clock = FakeTime()
    limiter = RateLimiter(store, GuardSettings(), clock_ts=clock)
    for _ in range(20):
        assert (await limiter.check("user-a")).allowed
    decision = await limiter.check("user-a")
    assert not decision.allowed
    assert decision.reason == "per_minute"
    assert decision.retry_after_s == pytest.approx(50.0)
    # Other users are independent.
    assert (await limiter.check("user-b")).allowed
    # The next minute window allows again.
    clock.now += 60
    assert (await limiter.check("user-a")).allowed


async def test_per_day_limit(store: SQLiteStore) -> None:
    clock = FakeTime()
    limiter = RateLimiter(store, GuardSettings(per_user_per_minute=1000, per_user_per_day=5), clock_ts=clock)
    for _ in range(5):
        assert (await limiter.check("u")).allowed
    decision = await limiter.check("u")
    assert (decision.allowed, decision.reason) == (False, "per_day")
    assert decision.retry_after_s == pytest.approx(15 * 3600 - 10)  # until 00:00 KST


async def test_daily_token_budget_after_add_usage(store: SQLiteStore) -> None:
    clock = FakeTime()
    limiter = RateLimiter(store, GuardSettings(per_user_daily_tokens=1000), clock_ts=clock)
    assert (await limiter.check("u")).allowed
    await limiter.add_usage("u", Usage(input_tokens=600, output_tokens=300))
    assert (await limiter.check("u")).allowed  # 900 < 1000
    await limiter.add_usage("u", Usage(output_tokens=100, cache_read_tokens=0))
    decision = await limiter.check("u")
    assert (decision.allowed, decision.reason) == (False, "token_budget")
    assert decision.retry_after_s > 0
    assert (await limiter.check("someone-else")).allowed
    clock.now += 86400  # next KST day
    assert (await limiter.check("u")).allowed


async def test_global_token_budget(store: SQLiteStore) -> None:
    limiter = RateLimiter(store, GuardSettings(global_daily_tokens=500), clock_ts=FakeTime())
    await limiter.add_usage("a", Usage(input_tokens=500))
    decision = await limiter.check("b")
    assert (decision.allowed, decision.reason) == (False, "token_budget")


async def test_zero_usage_is_ignored(store: SQLiteStore) -> None:
    clock = FakeTime()
    limiter = RateLimiter(store, GuardSettings(), clock_ts=clock)
    await limiter.add_usage("u", Usage())
    day = kst_day(clock.now)
    assert await store.get_counter(GLOBAL_TOKENS_KEY, day) == 0


async def test_blocked_user_denied_without_touching_counters(store: SQLiteStore) -> None:
    clock = FakeTime()
    limiter = RateLimiter(store, GuardSettings(), clock_ts=clock)
    await store.block_user("bad", until_ts=clock.now + 3600, now_ts=clock.now)
    decision = await limiter.check("bad")
    assert (decision.allowed, decision.reason) == (False, "blocked_user")
    assert decision.retry_after_s == pytest.approx(3600)
    assert await store.get_counter(RateLimiter.keys("bad")["rpm"], int(clock.now // 60)) == 0
    clock.now += 3601  # block expired
    assert (await limiter.check("bad")).allowed


def test_counter_keys_never_contain_raw_user_key() -> None:
    keys = RateLimiter.keys("raw-bot-user-key-123")
    assert all("raw-bot-user-key-123" not in k for k in keys.values())
    assert keys["rpm"] == f"rpm:{user_hash('raw-bot-user-key-123')}"


class BrokenStore:
    async def get_user(self, user_key: str):  # noqa: ANN201
        raise RuntimeError("db gone")

    async def incr_counter(self, key: str, window: int, *, amount: int = 1) -> int:
        raise RuntimeError("db gone")

    async def get_counter(self, key: str, window: int) -> int:
        raise RuntimeError("db gone")


async def test_store_failure_fails_open_and_never_raises() -> None:
    limiter = RateLimiter(BrokenStore(), GuardSettings(), clock_ts=FakeTime())  # type: ignore[arg-type]
    assert (await limiter.check("u")).allowed
    await limiter.add_usage("u", Usage(input_tokens=10))  # no exception


# -- day windows roll over at 00:00 KST (not 09:00 KST = UTC midnight) -------------------------------------


def test_kst_day_boundaries() -> None:
    assert kst_day(kst_ts(2030, 6, 1, 23, 59, 59)) + 1 == kst_day(kst_ts(2030, 6, 2, 0, 0, 0))
    # 09:00 KST is UTC midnight: same KST day on both sides
    assert kst_day(kst_ts(2030, 6, 1, 8, 59, 59)) == kst_day(kst_ts(2030, 6, 1, 9, 0, 0))
    assert kst_day(kst_ts(2030, 6, 1, 0, 0, 0)) == kst_day(kst_ts(2030, 6, 1, 23, 59, 59))


async def test_per_day_resets_at_kst_midnight(store: SQLiteStore) -> None:
    clock = FakeTime(kst_ts(2030, 6, 1, 23, 59, 0))
    limiter = RateLimiter(store, GuardSettings(per_user_per_minute=1000, per_user_per_day=2), clock_ts=clock)
    assert (await limiter.check("u")).allowed
    assert (await limiter.check("u")).allowed
    decision = await limiter.check("u")
    assert (decision.allowed, decision.reason) == (False, "per_day")
    assert decision.retry_after_s == pytest.approx(60.0)
    clock.now = kst_ts(2030, 6, 2, 0, 0, 0)
    assert (await limiter.check("u")).allowed


async def test_tokens_reset_at_kst_midnight(store: SQLiteStore) -> None:
    clock = FakeTime(kst_ts(2030, 6, 1, 23, 59, 0))
    limiter = RateLimiter(store, GuardSettings(per_user_daily_tokens=100, global_daily_tokens=150), clock_ts=clock)
    await limiter.add_usage("u", Usage(input_tokens=100))
    await limiter.add_usage("v", Usage(input_tokens=50))
    assert (await limiter.check("u")).reason == "token_budget"
    assert (await limiter.check("w")).reason == "token_budget"  # global
    clock.now = kst_ts(2030, 6, 2, 0, 0, 0)
    assert (await limiter.check("u")).allowed
    assert (await limiter.check("w")).allowed


async def test_utc_midnight_does_not_reset(store: SQLiteStore) -> None:
    clock = FakeTime(kst_ts(2030, 6, 1, 8, 59, 30))
    limiter = RateLimiter(
        store,
        GuardSettings(per_user_per_minute=1000, per_user_per_day=1, per_user_daily_tokens=100),
        clock_ts=clock,
    )
    assert (await limiter.check("u")).allowed
    await limiter.add_usage("t", Usage(input_tokens=100))
    clock.now = kst_ts(2030, 6, 1, 9, 0, 30)  # UTC day changed, KST day did not
    decision = await limiter.check("u")
    assert (decision.allowed, decision.reason) == (False, "per_day")
    assert decision.retry_after_s == pytest.approx(15 * 3600 - 30)
    assert (await limiter.check("t")).reason == "token_budget"


def cached_turn() -> Usage:
    """A cache-heavy turn: 2k uncached input, 200 output, 10k cache reads = 3,200 toward the caps (total 12,200)."""
    return Usage(input_tokens=2000, output_tokens=200, cache_read_tokens=10_000)


def test_budget_tokens_counts_cache_reads_at_one_tenth() -> None:
    from trusted_action_agent.guard.limits import budget_tokens

    assert budget_tokens(cached_turn()) == 3200
    assert cached_turn().total == 12_200  # logs and reports keep the full figure
    assert budget_tokens(Usage(input_tokens=5, output_tokens=300, cache_write_tokens=1000)) == 1305  # 1:1
    assert budget_tokens(Usage(output_tokens=300, reasoning_tokens=200)) == 300  # reasoning is inside output

    assert budget_tokens(Usage(input_tokens=6, output_tokens=287, cache_read_tokens=18_815,
                               cache_write_tokens=649)) == 2824
    assert budget_tokens(Usage(cache_read_tokens=5)) == 1  # rounded up per turn
    assert budget_tokens(Usage()) == 0


async def test_cached_turn_adds_weighted_tokens_to_user_and_global_counters(store: SQLiteStore) -> None:
    clock = FakeTime()
    limiter = RateLimiter(store, GuardSettings(), clock_ts=clock)
    await limiter.add_usage("u", cached_turn())
    day = kst_day(clock.now)
    assert await store.get_counter(RateLimiter.keys("u")["tok"], day) == 3200
    assert await store.get_counter(GLOBAL_TOKENS_KEY, day) == 3200


async def test_weighted_token_caps_still_deny_and_reset_at_kst_midnight(store: SQLiteStore) -> None:
    clock = FakeTime(kst_ts(2030, 6, 1, 23, 0, 0))
    limiter = RateLimiter(store, GuardSettings(per_user_daily_tokens=5000, global_daily_tokens=9000),
                          clock_ts=clock)
    await limiter.add_usage("u", cached_turn())
    assert (await limiter.check("u")).allowed  # 3,200 < 5,000 (at full weight 12,200 would deny)
    await limiter.add_usage("u", cached_turn())
    decision = await limiter.check("u")  # 6,400 >= 5,000
    assert (decision.allowed, decision.reason) == (False, "token_budget")
    assert decision.retry_after_s == pytest.approx(3600.0)  # until 00:00 KST
    assert (await limiter.check("v")).allowed  # global 6,400 < 9,000
    await limiter.add_usage("v", cached_turn())
    assert (await limiter.check("w")).reason == "token_budget"  # global 9,600 >= 9,000
    clock.now = kst_ts(2030, 6, 2, 0, 0, 0)
    assert (await limiter.check("u")).allowed
    assert (await limiter.check("w")).allowed
