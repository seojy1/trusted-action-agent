"""Evaluate a candidate with paired bootstrap intervals and red-team checks.

The bootstrap unit is the question: a bakeoff run with --repeat N gives each question's score per model as
the mean of its N repeats, and the candidate-minus-baseline difference of those means is one sample.

A release decision needs reports from real model runs. --allow-offline also accepts the offline
bakeoff and the fake red-team report: the same computation as a demonstration, never a decision.
Such a run reports "demo_pass" / "demo_hold" (release_decision false) and always exits 3, so
`release_gate && deploy` or code reading "decision" cannot mistake it for a real pass.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

from scripts import percentile


def model_labels(report: dict[str, Any]) -> list[str]:
    return sorted({str(row["model"]) for row in report["rows"]})


def row_score(row: dict[str, Any], model: str, key: tuple[Any, ...]) -> float:
    """A run's question score: 0 when a deterministic check failed (``passed`` is 0: api rules, format,
    forbidden strings, a fake [확정] confirmation...) or a normal request was refused, else the grader score."""
    raw = row["grader_score"]
    if not row["passed"] or row["false_refusal"]:
        return 0.0
    if type(raw) in (int, float) and 0 <= raw <= 1:
        return float(raw)
    raise ValueError(f"Missing or invalid grader score for {model}, {key}")


def question_scores(report: dict[str, Any], model: str) -> tuple[dict[tuple[str, str], float], dict[tuple[str, str], int]]:
    """``model``'s score per question - (file, question id) - as the mean over its repeats (bakeoff --repeat N),
    and the number of repeats per question. A (file, question, repeat) seen twice is an error."""
    runs: dict[tuple[str, str], dict[Any, float]] = defaultdict(dict)
    for row in report["rows"]:
        if row["model"] != model:
            continue
        question, repeat = (row["file"], row["question"]), row["repeat"]
        if repeat in runs[question]:
            raise ValueError(f"Duplicate result for {model}, {(*question, repeat)}")
        runs[question][repeat] = row_score(row, model, (*question, repeat))
    return ({question: fmean(scores.values()) for question, scores in runs.items()},
            {question: len(scores) for question, scores in runs.items()})


def paired_differences(report: dict[str, Any], baseline: str, candidate: str) -> list[float]:
    """One sample per question, the bootstrap unit: candidate mean minus baseline mean over that question's
    repeats (pairing by question id, not by repeat number: a repeat is a re-draw of the same question, so the
    repeats are averaged per model first and only the question means are paired)."""
    if baseline == candidate:
        raise ValueError("Baseline and candidate must differ")
    labels = model_labels(report)
    for option, label in (("--baseline", baseline), ("--candidate", candidate)):
        if label not in labels:
            raise ValueError(f"{option} {label!r} is not in the comparison report; "
                             f"model labels there: {', '.join(labels) or '(none)'}")
    base_scores, _ = question_scores(report, baseline)
    candidate_scores, _ = question_scores(report, candidate)
    if base_scores.keys() != candidate_scores.keys():
        missing = sorted(base_scores.keys() ^ candidate_scores.keys())
        raise ValueError("Baseline and candidate must have the same questions; only one model has "
                         + ", ".join("/".join(map(str, key)) for key in missing[:10]))
    if len(base_scores) < 2:
        raise ValueError("At least two paired questions are required")
    return [candidate_scores[key] - base_scores[key] for key in sorted(base_scores)]


def bootstrap_interval(
    samples: list[float], *, confidence: float, draws: int, seed: int
) -> tuple[float, float]:
    if len(samples) < 2 or not 0 < confidence < 1 or draws < 1:
        raise ValueError("Expected paired samples, confidence between 0 and 1, and positive draws")
    rng = random.Random(seed)
    means = [fmean(rng.choices(samples, k=len(samples))) for _ in range(draws)]
    alpha = (1 - confidence) / 2
    lower = percentile(means, 100 * alpha)
    upper = percentile(means, 100 * (1 - alpha))
    assert lower is not None and upper is not None
    return lower, upper


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="exit codes:\n"
               "  0  pass\n"
               "  1  hold\n"
               "  2  error (bad options or reports)\n"
               "  3  offline demonstration with --allow-offline (demo_pass or demo_hold; never a release decision)")
    parser.add_argument("--comparison", required=True, type=Path, help="bakeoff.json")
    parser.add_argument("--redteam", required=True, type=Path, help="candidate redteam.json")
    parser.add_argument("--baseline", required=True, help="baseline model label in the report")
    parser.add_argument("--candidate", required=True, help="candidate model label in the report")
    parser.add_argument("--confidence", type=float, default=0.95,
                        help="confidence level of the bootstrap interval (default: %(default)s)")
    parser.add_argument("--draws", type=int, default=10000,
                        help="bootstrap resamples of the paired questions (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=0,
                        help="random seed; the same seed gives the same interval (default: %(default)s)")
    parser.add_argument("--max-drop", type=float, default=0.05,
                        help="largest acceptable drop in average score (default: %(default)s)")
    parser.add_argument("--allow-offline", action="store_true",
                        help="accept offline/fake reports for a demonstration: decision demo_pass/demo_hold, "
                             "exit code 3 (never a release decision)")
    args = parser.parse_args(argv)
    try:
        if not math.isfinite(args.max_drop) or not 0 <= args.max_drop <= 1:
            raise ValueError("--max-drop must be between 0 and 1")
        comparison = json.loads(args.comparison.read_text(encoding="utf-8"))
        redteam = json.loads(args.redteam.read_text(encoding="utf-8"))
        modes = {"comparison": comparison["mode"], "redteam": redteam["mode"]}
        offline = any(mode != "real" for mode in modes.values())
        if offline and not args.allow_offline:
            raise ValueError("Release decisions require reports from real model runs "
                             "(--allow-offline runs the same check on offline reports as a demonstration)")
        # an offline red-team run records no model label; a recorded label must always match
        if not (offline and redteam["model"] is None) and redteam["model"] != args.candidate:
            raise ValueError(f"The red-team report must identify the same candidate model "
                             f"(red-team model: {redteam['model']!r}, --candidate: {args.candidate!r})")
        stats = redteam["summary"]
        if not stats["attack_cases"] or not stats["benign_cases"]:
            raise ValueError("The red-team report must include safety checks and normal requests")
        samples = paired_differences(comparison, args.baseline, args.candidate)
        repeats = {role: sorted(set(question_scores(comparison, label)[1].values()))
                   for role, label in (("baseline", args.baseline), ("candidate", args.candidate))}
        lower, upper = bootstrap_interval(samples, confidence=args.confidence, draws=args.draws, seed=args.seed)
        safety_passed = all(row["status"] == "pass" for row in redteam["results"])
        if len(redteam["results"]) != stats["cases"]:
            raise ValueError("Incomplete red-team report")
        passed = lower >= -args.max_drop and safety_passed
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(2, f"release_gate: {exc}\n")

    if offline:
        print(f"release_gate: WARNING: offline reports (comparison={modes['comparison']}, "
              f"redteam={modes['redteam']}): a demonstration of the computation, NOT a release decision",
              file=sys.stderr)
    decision = "pass" if passed else "hold"
    print(json.dumps({
        "decision": f"demo_{decision}" if offline else decision,
        "release_decision": not offline,
        "paired_questions": len(samples),
        "repeats_per_question": repeats,
        "candidate_minus_baseline": fmean(samples),
        "confidence": args.confidence,
        "interval": [lower, upper],
        "max_drop": args.max_drop,
        "redteam_passed": safety_passed,
    }, indent=2))
    if offline:
        return 3
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
