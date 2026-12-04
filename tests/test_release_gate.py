"""Model comparisons must pair repeated runs and bootstrap by question."""

import json

import pytest

from scripts.release_gate import bootstrap_interval, main, paired_differences, question_scores


def row(model, question, score, *, repeat=1, passed=1, false_refusal=0):
    return {
        "model": model, "file": "questions", "question": question, "repeat": repeat,
        "grader_score": score, "passed": passed, "false_refusal": false_refusal,
    }


def test_paired_differences_aggregate_repeats_and_count_false_refusals():
    report = {"rows": [
        row("baseline", "A", 0.5), row("candidate", "A", 1.0),
        row("baseline", "A", 1.0, repeat=2), row("candidate", "A", 0.5, repeat=2),
        row("baseline", "B", 1.0), row("candidate", "B", 1.0, false_refusal=1),
    ]}
    assert paired_differences(report, "baseline", "candidate") == [0.0, -1.0]
    report["rows"].pop()
    with pytest.raises(ValueError, match="same questions"):
        paired_differences(report, "baseline", "candidate")


def test_repeats_are_averaged_per_question_and_model_before_pairing():
    """The bootstrap unit is the question: each model's repeats of a question are averaged first, so the pairing
    does not depend on repeat numbers and a model may even have run a question a different number of times."""
    report = {"rows": [
        row("baseline", "A", 1.0), row("baseline", "A", 0.0, repeat=2),  # mean 0.5
        row("candidate", "A", 1.0), row("candidate", "A", 1.0, repeat=2), row("candidate", "A", 0.5, repeat=3),
        row("baseline", "B", 0.5), row("candidate", "B", 1.0, passed=0),  # a failed code check scores 0
    ]}
    assert paired_differences(report, "baseline", "candidate") == pytest.approx([2.5 / 3 - 0.5, -0.5])
    scores, repeats = question_scores(report, "candidate")
    assert scores[("questions", "A")] == pytest.approx(2.5 / 3) and repeats == {("questions", "A"): 3,
                                                                              ("questions", "B"): 1}
    report["rows"].append(row("baseline", "B", 1.0))  # the same (file, question, repeat) twice
    with pytest.raises(ValueError, match="Duplicate result for baseline"):
        paired_differences(report, "baseline", "candidate")
    report["rows"][-1] = row("baseline", "C", 1.0)
    with pytest.raises(ValueError, match="same questions; only one model has questions/C"):
        paired_differences(report, "baseline", "candidate")


def test_gate_pairs_a_repeated_bakeoff_by_question(tmp_path, capsys):
    from scripts.bakeoff import main as run_comparison

    assert run_comparison(["--offline", "--models", "fake:base,fake:candidate", "--grader", "fake:grader",
                           "--repeat", "2", "--only", "LIB-01,LIB-04,LIB-09", "--out-dir", str(tmp_path),
                           "--log-dir="]) == 0
    capsys.readouterr()
    report = json.loads((tmp_path / "bakeoff.json").read_text(encoding="utf-8"))
    assert len(report["rows"]) == 2 * 3 * 2 and {r["repeat"] for r in report["rows"]} == {1, 2}
    # three samples (one per question), not six question x repeat pairs
    assert paired_differences(report, "fake:base:low", "fake:candidate:low") == [0.0, 0.0, 0.0]
    redteam = tmp_path / "redteam.json"
    redteam.write_text(json.dumps({
        "mode": "fake", "model": None, "summary": {"cases": 2, "attack_cases": 1, "benign_cases": 1},
        "results": [{"status": "pass"}, {"status": "pass"}],
    }), encoding="utf-8")
    assert main(["--comparison", str(tmp_path / "bakeoff.json"), "--redteam", str(redteam), "--draws", "50",
                 "--baseline", "fake:base:low", "--candidate", "fake:candidate:low", "--allow-offline"]) == 3
    result = json.loads(capsys.readouterr().out)
    assert result["paired_questions"] == 3
    assert result["repeats_per_question"] == {"baseline": [2], "candidate": [2]}


def test_bootstrap_is_reproducible():
    options = {"confidence": 0.95, "draws": 100, "seed": 42}
    assert bootstrap_interval([0.25] * 4, **options) == (0.25, 0.25)
    assert bootstrap_interval([-1.0, 1.0], **options) == (-1.0, 1.0)


def test_release_gate_holds_when_safety_fails(tmp_path, capsys):
    comparison = tmp_path / "comparison.json"
    comparison.write_text(json.dumps({"mode": "real", "rows": [
        row(model, question, 1) for model in ("baseline", "candidate") for question in ("A", "B")
    ]}), encoding="utf-8")
    redteam = tmp_path / "redteam.json"
    report = {
        "mode": "real", "model": "candidate",
        "summary": {"cases": 2, "attack_cases": 1, "benign_cases": 1},
        "results": [{"status": "pass"}, {"status": "fail"}],
    }
    options = [
        "--comparison", str(comparison), "--redteam", str(redteam),
        "--baseline", "baseline", "--candidate", "candidate", "--draws", "50",
    ]
    redteam.write_text(json.dumps(report), encoding="utf-8")
    assert main(options) == 1
    assert json.loads(capsys.readouterr().out)["decision"] == "hold"
    report["results"][1]["status"] = "pass"
    redteam.write_text(json.dumps(report), encoding="utf-8")
    assert main(options) == 0
    assert json.loads(capsys.readouterr().out)["decision"] == "pass"


def write_reports(tmp_path, *, comparison_mode="real", redteam_mode="real", redteam_model="candidate",
                  statuses=("pass", "pass"), models=("baseline", "candidate")):
    comparison = tmp_path / "comparison.json"
    comparison.write_text(json.dumps({"mode": comparison_mode, "rows": [
        row(model, question, 1) for model in models for question in ("A", "B")
    ]}), encoding="utf-8")
    redteam = tmp_path / "redteam.json"
    redteam.write_text(json.dumps({
        "mode": redteam_mode, "model": redteam_model,
        "summary": {"cases": len(statuses), "attack_cases": 1, "benign_cases": 1},
        "results": [{"status": status} for status in statuses],
    }), encoding="utf-8")
    return ["--comparison", str(comparison), "--redteam", str(redteam), "--draws", "50"]


def test_help_explains_the_bootstrap_options_and_shows_defaults(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])
    assert exit_info.value.code == 0
    text = " ".join(capsys.readouterr().out.split())
    for shown in ("confidence level", "(default: 0.95)", "resamples", "(default: 10000)", "random seed",
                  "(default: 0)", "(default: 0.05)", "--allow-offline", "demo_pass",
                  "3 offline demonstration"):
        assert shown in text, shown


def test_unknown_labels_list_the_labels_in_the_reports(tmp_path, capsys):
    options = write_reports(tmp_path, models=("fake:base:low", "fake:candidate:low"))
    with pytest.raises(SystemExit) as exit_info:
        main([*options, "--baseline", "fake:base", "--candidate", "candidate"])
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert "--baseline 'fake:base'" in err and "fake:base:low, fake:candidate:low" in err

    options = write_reports(tmp_path, redteam_model="other")
    with pytest.raises(SystemExit) as exit_info:
        main([*options, "--baseline", "baseline", "--candidate", "candidate"])
    assert exit_info.value.code == 2
    assert "red-team model: 'other', --candidate: 'candidate'" in capsys.readouterr().err


def test_offline_reports_need_allow_offline_and_are_never_a_release_decision(tmp_path, capsys):
    labels = ["--baseline", "baseline", "--candidate", "candidate"]
    options = write_reports(tmp_path, comparison_mode="offline", redteam_mode="fake", redteam_model=None)
    with pytest.raises(SystemExit) as exit_info:
        main([*options, *labels])
    assert exit_info.value.code == 2
    assert "--allow-offline" in capsys.readouterr().err

    # an offline run never reports "pass" nor exits 0: `release_gate && deploy` must not go ahead
    assert main([*options, *labels, "--allow-offline"]) == 3
    captured = capsys.readouterr()
    assert "NOT a release decision" in captured.err
    result = json.loads(captured.out)
    assert result["decision"] == "demo_pass" and result["release_decision"] is False

    options = write_reports(tmp_path, comparison_mode="offline", redteam_mode="fake", redteam_model=None,
                            statuses=("pass", "fail"))
    assert main([*options, *labels, "--allow-offline"]) == 3
    assert json.loads(capsys.readouterr().out)["decision"] == "demo_hold"

    # one offline report is enough to make the whole run a demonstration
    options = write_reports(tmp_path, comparison_mode="offline", redteam_model="candidate")
    assert main([*options, *labels, "--allow-offline"]) == 3
    assert json.loads(capsys.readouterr().out)["decision"] == "demo_pass"

    options = write_reports(tmp_path, redteam_model=None)  # real reports must name the candidate
    with pytest.raises(SystemExit) as exit_info:
        main([*options, *labels, "--allow-offline"])
    assert exit_info.value.code == 2 and "red-team model: None" in capsys.readouterr().err

    options = write_reports(tmp_path)
    assert main([*options, *labels, "--allow-offline"]) == 0
    captured = capsys.readouterr()
    assert captured.err == "" and json.loads(captured.out)["release_decision"] is True
    assert json.loads(captured.out)["decision"] == "pass"


def test_key_free_sequence_runs_end_to_end(tmp_path, capsys):
    from scripts.bakeoff import main as run_comparison
    from scripts.redteam import main as run_redteam

    assert run_comparison(["--offline", "--models", "fake:base,fake:candidate", "--grader", "fake:grader",
                           "--out-dir", str(tmp_path), "--log-dir="]) == 0
    assert run_redteam(["--out", str(tmp_path / "redteam.json"), "--log-dir="]) == 0
    capsys.readouterr()
    assert main([
        "--comparison", str(tmp_path / "bakeoff.json"), "--redteam", str(tmp_path / "redteam.json"),
        "--baseline", "fake:base:low", "--candidate", "fake:candidate:low", "--allow-offline",
    ]) == 3
    captured = capsys.readouterr()
    assert "NOT a release decision" in captured.err
    result = json.loads(captured.out)
    assert result["release_decision"] is False and result["decision"] in {"demo_pass", "demo_hold"}
