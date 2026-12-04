"""Per-user rate limit and token budgets on top of Store counters.

Counter keys: "rpm:<user_hash>" window = int(now_ts // 60); "rpd:<user_hash>" window = kst_day(now_ts);
"tok:<user_hash>" daily tokens; "tok:_global" daily tokens for everyone. check() increments the request
counters (so a denied request still counts) and returns RateDecision with retry_after_s (seconds to the
next window). add_usage() adds budget_tokens(usage) to the token counters after each turn (its main-chain
LLM calls; guard classifier calls are not counted). blocked_user: UserRecord.blocked_until_ts in the future
(checked first; counters are not touched).

Token budgets count budget_tokens = input + output + cache writes + cache reads x 1/10
(CACHE_READ_WEIGHT), not Usage.total (logs and reports keep Usage.total).

Order in check(): blocked_user -> per_minute -> per_day -> token_budget (user, then global).
Day windows are Asia/Seoul calendar days: kst_day(ts) = (ts + 9 h) // 86400, so they roll over at 00:00 KST
(fixed +09:00 offset; Korea has no DST).
Availability first: if the store fails, check() allows the request and add_usage() drops the update
(both log "guard.limits_error"); neither ever raises.
"""
from __future__ import annotations

import logging
import math
import time
from fractions import Fraction
from typing import Callable

from trusted_action_agent.interfaces import GuardSettings, RateDecision, Store, Usage, user_hash
from trusted_action_agent.logging_setup import log_event

__all__ = ["RateLimiter", "GLOBAL_TOKENS_KEY", "CACHE_READ_WEIGHT", "budget_tokens", "kst_day"]

_LOG = logging.getLogger("trusted_action_agent.guard")

MINUTE_S = 60
DAY_S = 86400
GLOBAL_TOKENS_KEY = "tok:_global"
KST_OFFSET_S = 9 * 3600
# A cache-read token counts 1/10 toward the daily token budgets. Cache reads (the system prompt, tool
# definitions and earlier history re-sent with every LLM call) are most of a turn's input tokens but are
# typically billed at a small fraction of the input price; counted at full weight they would use up the default
# budgets after a few hundred turns. Input, output and cache writes (the new prompt text under automatic
# caching) still count 1:1, so the ceiling on fresh tokens (long inputs and outputs) is unchanged.
CACHE_READ_WEIGHT = Fraction(1, 10)


def kst_day(ts: float) -> int:
    """Day window number: the Asia/Seoul calendar day of ``ts`` (rolls over at 00:00 KST)."""
    return int((ts + KST_OFFSET_S) // DAY_S)


def budget_tokens(usage: Usage) -> int:
    """Tokens one turn adds to the daily budgets: input + output + cache writes + cache reads x CACHE_READ_WEIGHT,
    rounded up. Usage.total (everything at full weight) is unchanged and stays the figure in logs and reports."""
    def count(name: str) -> int:
        return max(0, int(getattr(usage, name, 0) or 0))

    reads = math.ceil(count("cache_read_tokens") * CACHE_READ_WEIGHT)
    return count("input_tokens") + count("output_tokens") + count("cache_write_tokens") + reads


class RateLimiter:
    def __init__(self, store: Store, settings: GuardSettings, *, clock_ts: Callable[[], float] = time.time) -> None:
        self.store = store
        self.settings = settings
        self.clock_ts = clock_ts

    @staticmethod
    def keys(user_key: str) -> dict[str, str]:
        """Counter keys for one user (raw botUserKey never stored in counters)."""
        h = user_hash(user_key or "_anon")
        return {"rpm": f"rpm:{h}", "rpd": f"rpd:{h}", "tok": f"tok:{h}", "global": GLOBAL_TOKENS_KEY}

    async def check(self, user_key: str) -> RateDecision:
        now = self.clock_ts()
        try:
            return await self._check(user_key, now)
        except Exception as exc:  # store trouble must not silence the bot
            log_event(_LOG, "guard.limits_error", level=logging.ERROR, error=type(exc).__name__, op="check")
            return RateDecision(True)

    async def _check(self, user_key: str, now: float) -> RateDecision:
        record = await self.store.get_user(user_key)
        if record is not None and record.blocked_until_ts is not None and record.blocked_until_ts > now:
            return RateDecision(False, "blocked_user", round(record.blocked_until_ts - now, 3))

        keys = self.keys(user_key)
        minute, day = int(now // MINUTE_S), kst_day(now)
        per_minute = await self.store.incr_counter(keys["rpm"], minute)
        per_day = await self.store.incr_counter(keys["rpd"], day)
        to_next_minute = round((minute + 1) * MINUTE_S - now, 3)
        to_next_day = round((day + 1) * DAY_S - KST_OFFSET_S - now, 3)
        if per_minute > self.settings.per_user_per_minute:
            return RateDecision(False, "per_minute", to_next_minute)
        if per_day > self.settings.per_user_per_day:
            return RateDecision(False, "per_day", to_next_day)
        if await self.store.get_counter(keys["tok"], day) >= self.settings.per_user_daily_tokens:
            return RateDecision(False, "token_budget", to_next_day)
        if await self.store.get_counter(keys["global"], day) >= self.settings.global_daily_tokens:
            return RateDecision(False, "token_budget", to_next_day)
        return RateDecision(True)

    async def add_usage(self, user_key: str, usage: Usage) -> None:
        amount = budget_tokens(usage)
        if amount <= 0:
            return
        keys = self.keys(user_key)
        day = kst_day(self.clock_ts())
        try:
            await self.store.incr_counter(keys["tok"], day, amount=amount)
            await self.store.incr_counter(keys["global"], day, amount=amount)
        except Exception as exc:
            log_event(_LOG, "guard.limits_error", level=logging.ERROR, error=type(exc).__name__, op="add_usage")
