"""The confirmation-guidance checks (agent/handler.py) run on model text, on every answer given while nothing waits for
[확정], before the reply goes out: their run time must grow linearly with the answer. Nested whitespace patterns once
made "[확정]" + 4,000 spaces take minutes, which would hold up every conversation on the same event loop.

Each check runs on texts of N and 4N characters built from long runs that used to cost super-linear time (spaces, tabs
and U+3000 between the parts of a guidance phrase, brackets, quotes, confirm tokens, digits, stars, short lines). A
linear check takes about 4x as long on the longer text, a quadratic one 16x: the bound allows 10x (timings below
20 ms are not compared, they are mostly noise) and 0.5 s at most in absolute terms, while the checks need a few ms.
"""
from __future__ import annotations

import time
from typing import Callable

import pytest

from trusted_action_agent.agent.handler import (
    _confirm_guidance,
    _drop_confirm_guidance,
    _drop_go_ahead,
    _drop_trailing_promises,
)

N = 5_000
GUIDE = "진행하려면 [확정]이라고 보내 주세요."
SHAPES: dict[str, Callable[[int], str]] = {
    "spaces after a tag": lambda n: "[확정]" + " " * n + "x",
    "tabs and U+3000 after a tag": lambda n: "[확정]" + " \t\u3000" * (n // 3) + "x",
    "spaces after a tag and an abort word": lambda n: "[확정] 또는 [취소]" + " " * n + "x",
    "spaces after a confirm phrase": lambda n: "진행해 주세요" + " " * n + "라고 x",
    "spaces inside a promise": lambda n: "예약" + " " * n + "을" + " " * n + "할게요 x",
    "spaces after guidance": lambda n: f"{GUIDE} [확정]" + " " * n + "x",
    "brackets": lambda n: "[" * n,
    "quotes": lambda n: "'“" * (n // 2),
    "open tags": lambda n: "[확정" * (n // 3),
    "quoted tags": lambda n: "'확정'" * (n // 4),
    "confirm tokens": lambda n: "확정 " * (n // 3),
    "tags": lambda n: "[확정] " * (n // 5),
    "pairs": lambda n: "(확정/" * (n // 4),
    "digits after guidance": lambda n: f"{GUIDE}\n" + "1" * n,
    "stars": lambda n: "*" * n,
    "exclamation marks after a promise": lambda n: "예약할게요" + "!" * n,
    "short guidance lines": lambda n: "[확정]\n" * (n // 5),
}
CHECKS: dict[str, Callable[[str], object]] = {
    "confirm_guidance": _confirm_guidance,
    "drop_confirm_guidance": _drop_confirm_guidance,
    "drop_go_ahead": _drop_go_ahead,
    "drop_trailing_promises": _drop_trailing_promises,
}


def _seconds(check: Callable[[str], object], text: str) -> float:
    best = float("inf")
    for _ in range(3):
        start = time.perf_counter()
        check(text)
        best = min(best, time.perf_counter() - start)
    return best


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("check", list(CHECKS))
def test_checks_stay_linear_on_long_runs(check: str, shape: str) -> None:
    make, run = SHAPES[shape], CHECKS[check]
    short, long = _seconds(run, make(N)), _seconds(run, make(4 * N))
    assert long < 0.5, f"{check} on {shape}: {long:.3f} s for {4 * N} characters"
    assert long < max(10 * short, 0.02), f"{check} on {shape}: {short:.4f} s -> {long:.4f} s for 4x the text"


def test_guidance_after_a_long_run_is_still_found() -> None:
    """The bound does not cost the match: guidance after a long run in the same sentence or line is still found."""
    assert _confirm_guidance("[" * 20_000 + " 진행하려면 [확정]이라고 보내 주세요.")
    assert _confirm_guidance(" " * 20_000 + "[확정]이라고" + "\t" * 20_000 + "보내 주세요.")
    assert _drop_confirm_guidance("A2 좌석은 비어 있어요." + " " * 20_000 + GUIDE) == ("A2 좌석은 비어 있어요.", 1)
