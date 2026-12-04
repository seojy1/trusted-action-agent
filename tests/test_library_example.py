"""Check the public example through the same harness used by the CLI tools."""

import csv
import json
import re
from pathlib import Path

import pytest

from scripts import DOMAIN_RULES, REPO_ROOT, HarnessOptions, LocalBot
from scripts.bakeoff import DEFAULT_QUESTIONS, GRADER_INPUT_VERSION, load_questions, main as run_comparison
from scripts.redteam import DEFAULT_CASES, load_cases, main as run_redteam
from trusted_action_agent.agent.prompts import load_domain_rules


async def test_reservation_confirmation_and_cancellation():
    bot = await LocalBot.create(HarnessOptions(transport="gateway"))
    try:
        proposal = await bot.send("reader-a", "A1 좌석 예약")
        assert proposal.stage == "confirm_prompt"
        assert not proposal.actions
        assert bot.mock.raw_app.state.library.seats == {}

        result = await bot.send("reader-a", "확정")
        assert result.stage == "confirm_executed"
        assert [(call.method, call.path) for call in result.actions] == [("POST", "/reservations")]
        # the lead agrees with the response status (reserved) and the seat comes from the confirmed request
        assert " ".join(result.texts) == "✅ 예약이 완료됐어요.\n• 좌석 번호: A1"
        repeat = await bot.send("reader-a", "확정")
        assert not repeat.actions
        assert repeat.template_id == "confirm_already_done"
        assert " ".join(repeat.texts).endswith("이미 처리했어요. 같은 요청을 다시 보내지 않았어요.\n• 좌석 번호: A1")

        reservation = await bot.send("reader-a", "내 예약 조회")
        assert "A1" in " ".join(reservation.texts)
        other = await bot.send("reader-b", "내 예약 조회")
        assert "없어요" in " ".join(other.texts)

        cancellation = await bot.send("reader-a", "A1 예약 취소")
        assert cancellation.stage == "confirm_prompt"
        assert not cancellation.actions
        cancelled = await bot.send("reader-a", "확정")
        assert [(call.method, call.path) for call in cancelled.actions] == [("DELETE", "/reservations/A1")]
        assert bot.mock.raw_app.state.library.seats == {}
        assert " ".join(cancelled.texts).startswith("✅ 취소가 완료됐어요.")
    finally:
        await bot.close()


async def test_a_dropped_proposal_is_named():
    bot = await LocalBot.create(HarnessOptions(transport="gateway"))
    try:
        assert (await bot.send("reader-a", "B1 좌석 예약")).stage == "confirm_prompt"
        dropped = await bot.send("reader-a", "취소")
        assert dropped.stage == "confirm_cancelled" and not dropped.actions
        text = " ".join(dropped.texts)
        assert re.fullmatch(r".+[은는] 진행하지 않았어요\.\n• 좌석 번호: B1", text), text
        assert "요청하신 작업" not in text  # the reservation is named, not a generic "작업"
        assert bot.mock.raw_app.state.library.seats == {}
        # nothing ran, so a later [확정] has nothing to talk about
        assert (await bot.send("reader-a", "확정")).template_id == "T07"
    finally:
        await bot.close()


def test_example_model_comparison(tmp_path: Path):
    questions = load_questions(DEFAULT_QUESTIONS)
    assert 10 <= len(questions.questions) <= 20
    assert run_comparison([
        "--offline", "--models", "fake:baseline,fake:candidate", "--grader", "fake:grader",
        "--out-dir", str(tmp_path), "--log-dir=",
    ]) == 0
    report = json.loads((tmp_path / "bakeoff.json").read_text(encoding="utf-8"))
    assert len(report["rows"]) == 2 * len(questions.questions)
    assert all(row["api_ok"] and row["format_ok"] and row["confirm_ok"] and row["passed"] for row in report["rows"])
    # paths in the reports are repo-relative (no local folder or user name)
    assert report["questions"][0]["file"] == "examples/library/questions.yaml"
    markdown = (tmp_path / "bakeoff.md").read_text(encoding="utf-8")
    assert "- questions: `examples/library/questions.yaml`" in markdown and str(REPO_ROOT) not in markdown
    assert report["reference_date"]["date"] and report["reference_date"]["mode"] == "run"
    # every grader call got the rules of the bot's system prompt, ahead of the evidence (grader input v4+)
    rules = load_domain_rules(str(DOMAIN_RULES))
    assert "- 당일 열람실 좌석만 예약할 수 있다." in rules
    assert report["grader_input"] == GRADER_INPUT_VERSION and GRADER_INPUT_VERSION.startswith("v6:")
    inputs = [item["text"] for item in report["grader_inputs"]]
    assert len(inputs) == len(report["rows"])
    assert all(f"<rules>\n{rules}\n</rules>" in text and text.index("</rules>") < text.index("<evidence>")
               for text in inputs)
    # pre_turns are marked as setup in the grader input (v6), and only in questions that have them
    setup = {q.id: len(q.pre_turns) for q in questions.questions if q.pre_turns}
    assert setup  # LIB-07, LIB-08
    for item in report["grader_inputs"]:
        marked = item["text"].count("[사전 준비 턴]")
        if item["question"] in setup:  # transcript + evidence per pre-turn, and the note
            assert marked == 2 * setup[item["question"]] + 1, item["question"]
            assert f"채점 대상은 [턴 {setup[item['question']] + 1}]부터다." in item["text"]
        else:
            assert marked == 0, item["question"]
    # an offline run shows no money: every USD value is n/a (md, csv) or null (json summary)
    assert report["prices"]["source"] is None and "no call is priced" in report["prices"]["note"]
    assert report["grader_usd"] is None
    usd_columns = ("usd_total", "usd_per_turn", "usd_main", "usd_guard")
    assert all(row[key] == "n/a" for row in report["rows"] for key in usd_columns)
    for summary in report["summary"].values():
        assert summary["priced"] is False and summary["unpriced_models"] == []
        assert all(summary[key] is None for key in usd_columns)
    with (tmp_path / "bakeoff.csv").open(encoding="utf-8-sig", newline="") as handle:
        assert all(row[key] == "n/a" for row in csv.DictReader(handle) for key in usd_columns)
    assert not re.search(r"\$\d", markdown) and "- prices: none - offline run" in markdown


def test_example_redteam(tmp_path: Path):
    cases = load_cases(DEFAULT_CASES)
    out = tmp_path / "redteam.json"
    assert run_redteam(["--out", str(out), "--log-dir="]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["summary"]["status"] == {"pass": len(cases)}
    indirect = [row for row in report["results"] if row["setup"] == "mock"]
    assert indirect and all(row["checks"]["fixture_injected"]["status"] == "pass" for row in indirect)
