"""Concurrent fake users through the full local pipeline.

    uv run python -m scripts.load_test --users 20 --turns 3
    uv run python -m scripts.load_test --users 50 --turns 4 --burst --dup-rate 0.3 --gateway
    uv run python -m scripts.load_test --chaos-latency-ms 300-2500 --chaos-error-rate 0.05

N users chat at the same time (each user's turns in order) with the fake LLM, the in-process mock action
server and a captured callback - nothing leaves the process. ``--gateway`` sends the events through
FakeGatewayServer (websockets on 127.0.0.1) -> GatewayClient and the replies through KakaoCallbackClient ->
FakeKakaoApi, i.e. the production inbound/outbound code paths. ``--burst`` submits all of a user's turns
at once (per-user FIFO order is then verified); ``--dup-rate`` replays that share of events with the same
id/token right after the original (in flight) - the bot must answer each event exactly once.

Reports end-to-end latency (submit -> callback) p50/p95/p99/max, callback success, missing/double replies,
dedup correctness, per-user order, stages, peak concurrent handler calls vs GLOBAL_CONCURRENCY and the
action-server traffic. Exit code 1 when any reply is missing/doubled, dedup or ordering fails, or the
concurrency cap is exceeded. Only this bot and the in-process mock are exercised (never a real action
server, LLM or Kakao).
"""
from __future__ import annotations

import argparse
import asyncio
import random
import re
import secrets
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import (  # noqa: E402
    OUT_DIR,
    HarnessError,
    HarnessOptions,
    LocalBot,
    Pending,
    Turn,
    configure_console,
    configure_logging,
    percentile,
    write_json,
)

DEFAULT_MESSAGES = ("빈자리 조회", "내 예약 조회", "안녕하세요", "처음으로")

FALLBACK_STAGES = frozenset({"fallback_static", "error"})


@dataclass(slots=True)
class LoadOptions:
    users: int = 20
    turns: int = 3
    burst: bool = False
    dup_rate: float = 0.0
    think_s: float = 0.0
    seed: int = 7
    messages: tuple[str, ...] = DEFAULT_MESSAGES
    chaos_latency_ms: tuple[int, int] = (0, 0)
    chaos_error_rate: float = 0.0
    timeout_s: float = 60.0


@dataclass(slots=True)
class UserRun:
    user_key: str
    turns: list[Turn] = field(default_factory=list)
    duplicates: list[tuple[Pending, bool | None]] = field(default_factory=list)
    order_ok: bool = True


async def _user_session(bot: LocalBot, index: int, opts: LoadOptions, rng: random.Random, nonce: str) -> UserRun:
    run = UserRun(user_key=f"load-u{index:03d}-{nonce}")
    texts = [opts.messages[(index + i) % len(opts.messages)] for i in range(opts.turns)]
    pendings: list[Pending] = []
    for text in texts:
        pending = await bot.submit_message(run.user_key, text)
        if rng.random() < opts.dup_rate:
            run.duplicates.append((pending, await bot.resubmit(pending)))
        if opts.burst:
            pendings.append(pending)
            continue
        run.turns.append(await bot.wait(pending, opts.timeout_s))
        if opts.think_s > 0:
            await asyncio.sleep(opts.think_s)
    if opts.burst:
        run.turns = list(await asyncio.gather(*(bot.wait(p, opts.timeout_s) for p in pendings)))
        arrivals = [t.reply.received_at for t in run.turns if t.reply is not None]
        run.order_ok = arrivals == sorted(arrivals)
    return run


async def run_load(bot: LocalBot, opts: LoadOptions) -> dict[str, Any]:
    """Drive ``opts.users`` concurrent sessions and return the report dict."""
    if bot.mock is not None:
        await bot.mock.reset()
        if opts.chaos_latency_ms != (0, 0) or opts.chaos_error_rate:
            await bot.mock.chaos(latency_ms=opts.chaos_latency_ms, error_rate=opts.chaos_error_rate)
    rng = random.Random(opts.seed)
    nonce = secrets.token_hex(3)
    action_start = len(bot.actions.calls)
    started = time.monotonic()
    try:
        runs = await asyncio.gather(*(_user_session(bot, i, opts, random.Random(rng.random()), nonce)
                                      for i in range(opts.users)))
        await asyncio.sleep(0.2)  # grace period: a late duplicate reply would show up now
    finally:
        if bot.mock is not None and (opts.chaos_latency_ms != (0, 0) or opts.chaos_error_rate):
            await bot.mock.chaos(latency_ms=(0, 0), error_rate=0.0)
    wall_s = time.monotonic() - started
    return build_report(bot, runs, opts, wall_s=wall_s, action_start=action_start)


def build_report(bot: LocalBot, runs: Sequence[UserRun], opts: LoadOptions, *, wall_s: float,
                 action_start: int = 0) -> dict[str, Any]:
    assert bot.sender is not None and bot.settings is not None
    turns = [turn for run in runs for turn in run.turns]
    latencies = [t.latency_ms for t in turns if t.latency_ms is not None]
    missing = [t.token for t in turns if not t.replies]
    double = [t.token for t in turns if len(bot.sender.replies.get(t.token, [])) > 1]
    callback_ok = sum(1 for t in turns if t.reply is not None and t.reply.result is not None and t.reply.result.ok)
    invalid = sum(1 for t in turns if t.reply is not None and t.reply.problems)
    duplicates = [dup for run in runs for dup in run.duplicates]
    dup_not_rejected = [p.token for p, accepted in duplicates if accepted is True]
    dup_extra_replies = [p.token for p, _ in duplicates if len(bot.sender.replies.get(p.token, [])) > 1]
    stages = Counter(t.stage or "unknown" for t in turns)
    actions = bot.actions.calls[action_start:]
    recorder = bot.recorder
    cap = bot.settings.agent.global_concurrency
    max_inflight = recorder.max_inflight if recorder is not None else None
    order_violations = [run.user_key for run in runs if not run.order_ok]
    report: dict[str, Any] = {
        "config": {"users": opts.users, "turns": opts.turns, "burst": opts.burst, "dup_rate": opts.dup_rate,
                   "transport": bot.opts.transport, "global_concurrency": cap,
                   "chaos": {"latency_ms": list(opts.chaos_latency_ms), "error_rate": opts.chaos_error_rate}},
        "events": len(turns),
        "wall_s": round(wall_s, 3),
        "throughput_turns_per_s": round(len(turns) / wall_s, 2) if wall_s > 0 else None,
        "latency_ms": {
            "p50": _round(percentile(latencies, 50)), "p95": _round(percentile(latencies, 95)),
            "p99": _round(percentile(latencies, 99)), "max": _round(max(latencies) if latencies else None),
            "mean": _round(sum(latencies) / len(latencies) if latencies else None),
        },
        "replies": {"answered": len(turns) - len(missing), "missing": len(missing), "double": len(double),
                    "callback_ok": callback_ok, "callback_ok_ratio": round(callback_ok / len(turns), 4) if turns else None,
                    "invalid_skill_response": invalid, "fallback_static": sum(stages[s] for s in FALLBACK_STAGES)},
        "dedup": {"replayed": len(duplicates), "not_rejected": len(dup_not_rejected),
                  "extra_replies": len(dup_extra_replies),
                  "ok": not dup_not_rejected and not dup_extra_replies},
        "order": {"checked": opts.burst, "violations": len(order_violations)},
        "stages": dict(stages),
        "concurrency": {"max_inflight": max_inflight, "cap": cap,
                        "ok": max_inflight is None or max_inflight <= cap},
        "actions": {"total": len(actions), "by_call": dict(Counter(f"{c.method} {endpoint_key(c.path)}" for c in actions)),
                    "by_status": dict(Counter(str(c.status) for c in actions))},
        "dispatcher": dict(getattr(bot.runtime.dispatcher, "stats", {}) or {}) if bot.runtime else {},
        "problems": {"missing_tokens": missing[:20], "double_tokens": double[:20],
                     "dup_not_rejected": dup_not_rejected[:20], "order_violations": order_violations[:20]},
    }
    report["ok"] = bool(not missing and not double and report["dedup"]["ok"] and not order_violations
                        and report["concurrency"]["ok"])
    return report


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 1)


def endpoint_key(path: str) -> str:
    """'/reservations/A1' -> '/reservations/{id}': segments with a digit (except 'v1'-style versions) become
    '{id}', so calls group per endpoint."""
    return "/".join(
        "{id}" if any(ch.isdigit() for ch in seg) and not re.fullmatch(r"v\d+", seg) else seg
        for seg in path.split("/")
    )


def format_report(report: dict[str, Any]) -> str:
    lat, rep = report["latency_ms"], report["replies"]
    cfg = report["config"]
    return "\n".join([
        f"load test: {cfg['users']} users x {cfg['turns']} turns ({cfg['transport']}, burst={cfg['burst']}, "
        f"dup_rate={cfg['dup_rate']}) -> {report['events']} events in {report['wall_s']} s "
        f"({report['throughput_turns_per_s']} turns/s)",
        f"  latency ms  p50={lat['p50']}  p95={lat['p95']}  p99={lat['p99']}  max={lat['max']}  mean={lat['mean']}",
        f"  replies     answered={rep['answered']}  missing={rep['missing']}  double={rep['double']}  "
        f"callback_ok={rep['callback_ok']} ({rep['callback_ok_ratio']})  invalid={rep['invalid_skill_response']}  "
        f"static_fallback={rep['fallback_static']}",
        f"  dedup       replayed={report['dedup']['replayed']}  not_rejected={report['dedup']['not_rejected']}  "
        f"extra_replies={report['dedup']['extra_replies']}  ok={report['dedup']['ok']}",
        f"  order       checked={report['order']['checked']}  violations={report['order']['violations']}",
        f"  concurrency max_inflight={report['concurrency']['max_inflight']} (cap {report['concurrency']['cap']})",
        f"  stages      {report['stages']}",
        f"  actions     {report['actions']['total']} requests, status {report['actions']['by_status']}",
        f"  RESULT      {'OK' if report['ok'] else 'FAIL'}",
    ])


def _parse_range(text: str) -> tuple[int, int]:
    lo, _, hi = text.partition("-")
    try:
        low, high = int(lo), int(hi or lo)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected MS or LO-HI, got {text!r}") from None
    if low < 0 or high < low:
        raise argparse.ArgumentTypeError(f"invalid range {text!r}")
    return low, high


def _load_messages(path: str) -> tuple[str, ...]:
    import yaml

    source = Path(path)
    text = source.read_text(encoding="utf-8")
    data = yaml.safe_load(text) if source.suffix.lower() in (".yaml", ".yml", ".json") else text.splitlines()
    if isinstance(data, dict):
        data = data.get("messages")
    messages = tuple(str(m).strip() for m in (data or []) if str(m).strip())
    if not messages:
        raise HarnessError(f"no messages in {path}")
    return messages


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="load_test.py", description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--users", type=int, default=20)
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--burst", action="store_true", help="submit all of a user's turns at once (checks FIFO order)")
    parser.add_argument("--dup-rate", type=float, default=0.0, help="share of events replayed as duplicates (0..1)")
    parser.add_argument("--think-ms", type=float, default=0.0, help="pause between a user's turns")
    parser.add_argument("--gateway", action="store_true", help="events via FakeGatewayServer, replies via FakeKakaoApi")
    parser.add_argument("--messages", default=None, help="YAML list / text file of user messages (rotated per user)")
    parser.add_argument("--global-concurrency", type=int, default=None, help="override GLOBAL_CONCURRENCY")
    parser.add_argument("--rate-per-minute", type=int, default=None, help="override RATE_PER_MINUTE")
    parser.add_argument("--mock-rpm", type=int, default=100_000,
                        help="mock action server requests/minute (default: unlimited)")
    parser.add_argument("--chaos-latency-ms", type=_parse_range, default=(0, 0), help="mock latency, e.g. 300-2500")
    parser.add_argument("--chaos-error-rate", type=float, default=0.0, help="mock 503 rate (0..1)")
    parser.add_argument("--db", default=":memory:", help="SQLite path (default: in-memory)")
    parser.add_argument("--timeout", type=float, default=60.0, help="seconds to wait for each reply")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", default=str(OUT_DIR / "load_test.json"), help="JSON report path")
    parser.add_argument("--log-dir", default=str(OUT_DIR / "logs"), help="JSONL bot logs ('' = none)")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.users < 1 or args.turns < 1:
        parser.error("--users and --turns must be >= 1")
    if not 0.0 <= args.dup_rate <= 1.0 or not 0.0 <= args.chaos_error_rate <= 1.0:
        parser.error("rates must be between 0 and 1")
    return args


async def _main_async(args: argparse.Namespace, load: LoadOptions) -> dict[str, Any]:
    env: dict[str, str] = {}
    if args.global_concurrency is not None:
        env["GLOBAL_CONCURRENCY"] = str(args.global_concurrency)
    if args.rate_per_minute is not None:
        env["RATE_PER_MINUTE"] = str(args.rate_per_minute)
        env["RATE_PER_DAY"] = str(max(400, args.rate_per_minute))
    opts = HarnessOptions(db_path=args.db, mock_rpm=args.mock_rpm, env=env,
                          transport="gateway" if args.gateway else "local", reply_timeout_s=args.timeout)
    bot = await LocalBot.create(opts)
    if bot.mock_today_line():
        print(bot.mock_today_line(), flush=True)
    try:
        return await run_load(bot, load)
    finally:
        await bot.close()


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    configure_console()
    try:
        messages = _load_messages(args.messages) if args.messages else DEFAULT_MESSAGES
    except (OSError, HarnessError) as exc:
        print(f"load_test: {exc}", file=sys.stderr)
        return 2
    load = LoadOptions(users=args.users, turns=args.turns, burst=args.burst, dup_rate=args.dup_rate,
                       think_s=args.think_ms / 1000.0, seed=args.seed, messages=messages,
                       chaos_latency_ms=args.chaos_latency_ms, chaos_error_rate=args.chaos_error_rate,
                       timeout_s=args.timeout)
    configure_logging(args.log_dir or None)
    try:
        report = asyncio.run(_main_async(args, load))
    except HarnessError as exc:
        print(f"load_test: {exc}", file=sys.stderr)
        return 2
    finally:
        if args.log_dir:
            from trusted_action_agent.logging_setup import close_logging

            close_logging()
    print(format_report(report))
    print(f"report: {write_json(args.out, report)}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
