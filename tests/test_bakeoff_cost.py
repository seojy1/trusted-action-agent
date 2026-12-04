"""scripts/bakeoff.py cost column, summary table, several question files; scripts/prices.py. Offline only."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from trusted_action_agent.interfaces import LLMMessage, LLMRequest, LLMResponse, Usage


def test_price_table_values_and_snapshot_lookup() -> None:
    from scripts.prices import PRICES, PRICES_SOURCE, price_for

    assert "scripts/prices.py" in PRICES_SOURCE  # the report names where the (illustrative) prices come from
    expected = {  # input, output, cache read, write 5m, write 1h  (USD per 1M tokens)
        "claude-opus-5-5": (4, 20, 0.20, 5, 8),
        "claude-sonnet-5-5": (2, 10, 0.10, 2.50, 4),
        "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125, 0.20),
    }
    for model, (inp, out, read, w5, w1) in expected.items():
        p = PRICES[model]
        assert (p.input, p.output, p.cache_read, p.write_price("5m"), p.write_price("1h")) == (inp, out, read, w5, w1)
    assert (PRICES["gpt-6.1-sol"].input, PRICES["gpt-6.1-sol"].output, PRICES["gpt-6.1-sol"].cache_read) == (2, 10, 0.10)
    assert (PRICES["gpt-6.2-sol"].input, PRICES["gpt-6.2-sol"].output, PRICES["gpt-6.2-sol"].cache_read) == (2, 10, 0.10)
    assert (PRICES["gemini-3.8-flash"].input, PRICES["gemini-3.8-flash"].output) == (0.75, 3.75)
    assert PRICES["gemini-3.8-flash"].cache_read == 0.075
    assert price_for("claude-sonnet-5-5-20261001") is PRICES["claude-sonnet-5-5"]
    assert price_for("fake-a") is None and price_for("claude-sonnet-5") is None


def test_call_cost_uses_every_token_kind_and_the_configured_ttl() -> None:
    from scripts.prices import call_cost_usd

    usage = dict(input_tokens=1000, output_tokens=500, cache_read_tokens=2000, cache_write_tokens=1000)
    assert call_cost_usd("claude-sonnet-5-5", **usage, cache_ttl="1h") == pytest.approx(
        (1000 * 2 + 500 * 10 + 2000 * 0.10 + 1000 * 4) / 1e6)
    assert call_cost_usd("claude-sonnet-5-5", **usage, cache_ttl="5m") == pytest.approx(
        (1000 * 2 + 500 * 10 + 2000 * 0.10 + 1000 * 2.50) / 1e6)
    assert call_cost_usd("claude-haiku-5-5", output_tokens=1_000_000) == pytest.approx(0.50)
    assert call_cost_usd("gemini-3.8-flash", input_tokens=1_000_000, cache_read_tokens=1_000_000) == pytest.approx(0.825)
    # OpenAI 30-min cache-write price ($2.50/1M for gpt-6.1-sol in the table)
    assert call_cost_usd("gpt-6.1-sol", cache_write_tokens=1_000_000) == pytest.approx(2.50)
    # no write price: reported writes are billed as plain input
    assert call_cost_usd("gemini-3.8-flash", cache_write_tokens=1_000_000) == pytest.approx(0.75)
    assert call_cost_usd("gpt-6.1-terra", input_tokens=1_000_000, output_tokens=1_000_000) == pytest.approx(6.0)
    assert call_cost_usd("unknown-model", input_tokens=10) is None


class _Inner:
    name = "anthropic"

    def __init__(self, usage: Usage, model: str = "claude-opus-5-5") -> None:
        self.usage, self.model = usage, model

    async def complete(self, request: LLMRequest, *, model: str) -> LLMResponse:
        return LLMResponse(text="ok", tool_calls=[], stop_reason="end_turn", provider="anthropic", model=model,
                           usage=self.usage, latency_ms=1.0, assistant_message=LLMMessage("assistant", "ok"))


@pytest.mark.parametrize(("ttl", "write"), [("1h", 8.0), ("5m", 5.0)])
async def test_recording_provider_prices_each_call(ttl: str, write: float) -> None:
    from scripts.bakeoff import RecordingProvider

    log: list[Any] = []
    usage = Usage(input_tokens=100, output_tokens=1000, cache_read_tokens=5000, cache_write_tokens=200,
                  reasoning_tokens=800)
    provider = RecordingProvider(_Inner(usage), log, ttl)
    await provider.complete(LLMRequest(system="s", messages=[LLMMessage("user", "hi")]), model="claude-opus-5-5")
    [record] = log
    assert record.reasoning_tokens == 800  # shown, but already inside output_tokens
    assert record.cost_usd == pytest.approx((100 * 4 + 1000 * 20 + 5000 * 0.20 + 200 * write) / 1e6)
    unknown: list[Any] = []
    await RecordingProvider(_Inner(usage), unknown, ttl).complete(
        LLMRequest(system="s", messages=[LLMMessage("user", "hi")]), model="mystery-1")
    assert unknown[0].cost_usd is None


def test_sum_cost_never_reports_a_partial_total() -> None:
    from scripts.bakeoff import LLMCallRecord, fmt_usd, sum_cost

    a = LLMCallRecord("anthropic", "claude-sonnet-5-5", "main", 1.0, True, cost_usd=0.01)
    b = LLMCallRecord("fake", "fake-a", "main", 1.0, True, cost_usd=None)
    assert sum_cost([a, a]) == pytest.approx(0.02) and sum_cost([a, b]) is None and sum_cost([]) == 0.0
    assert fmt_usd(None) == "n/a" and fmt_usd(0.01234) == "$0.0123"


class _Failing(_Inner):
    async def complete(self, request: LLMRequest, *, model: str) -> LLMResponse:
        raise RuntimeError("provider bug")


async def test_offline_providers_are_never_priced() -> None:
    """The offline input-guard classifier calls carry the guard chain's model name (a priced Haiku), so pricing
    them by name put "$0.0003" into an offline report. Fake providers (TEST_MODE) record no cost at all."""
    from scripts import HarnessOptions, build_settings
    from scripts.bakeoff import RecordingProvider, build_recorded_providers

    usage = Usage(input_tokens=700, output_tokens=20)
    request = LLMRequest(system="s", messages=[LLMMessage("user", "hi")])
    log: list[Any] = []
    unpriced = RecordingProvider(_Inner(usage), log, priced=False)
    await unpriced.complete(request, model="claude-haiku-5-5")
    with pytest.raises(RuntimeError):
        await RecordingProvider(_Failing(usage), log, priced=False).complete(request, model="claude-haiku-5-5")
    with pytest.raises(RuntimeError):
        await RecordingProvider(_Failing(usage), log).complete(request, model="claude-haiku-5-5")
    assert [record.cost_usd for record in log] == [None, None, 0.0]  # a priced provider's failure stays 0
    assert log[0].input_tokens == 700  # tokens are still recorded

    providers = build_recorded_providers(build_settings(HarnessOptions()), [])  # offline: TEST_MODE=1
    assert list(providers) == ["fake"] and providers["fake"].priced is False
    assert RecordingProvider(_Inner(usage), []).priced is True


def test_offline_results_show_no_money_anywhere() -> None:
    """md, csv and json of an offline run: every USD value n/a / null, also for a run without model calls
    (no "$0.0000") and for the grader; the prices line says why."""
    from scripts.bakeoff import (
        OFFLINE_COST_NOTE,
        LLMCallRecord,
        Question,
        QuestionResult,
        QuestionSet,
        summarize,
        summary_markdown,
        summary_table,
    )

    guard = LLMCallRecord("fake", "claude-haiku-5-5", "guard", 1.0, True, 700, 20, cost_usd=0.0003)
    answered = QuestionResult("m", Question("Q1", "조회", ("t",)), 1, [_timed("answer", 9.0)], [guard], [], [], [],
                              [], turn_main_calls=[1], source="questions", priced=False)
    by_code = QuestionResult("m", Question("Q2", "명령", ("처음으로",)), 1, [_timed("command", 2.0)], [], [], [], [],
                             [], turn_main_calls=[0], source="questions", priced=False)
    for result in (answered, by_code):
        assert result.usd() is None and result.usd("guard") is None and result.usd_per_turn is None
        row = result.row()
        assert (row["usd_total"], row["usd_per_turn"], row["usd_main"], row["usd_guard"]) == ("n/a",) * 4
    s = summarize([answered, by_code], {}, ["m"])["m"]
    assert (s["usd_total"], s["usd_main"], s["usd_guard"], s["usd_per_turn"]) == (None, None, None, None)
    assert s["priced"] is False and s["unpriced_models"] == []
    assert "| n/a | n/a |" in summary_table({"m": s})[2]
    md = summary_markdown([answered, by_code], {"m": s},
                          QuestionSet((answered.question, by_code.question), source="questions.yaml"),
                          mode="offline", grader="fake:grader:low", grader_usd=0.0001)
    assert not re.search(r"\$\d", md)
    assert f"- prices: none - {OFFLINE_COST_NOTE}" in md and "grader cost n/a" in md
    assert "- cost: n/a (n/a per turn)" in md and "· n/a ·" in md
    # a real run of the same records is priced as before
    priced = QuestionResult("m", answered.question, 1, answered.turns, [guard], [], [], [], [], turn_main_calls=[1])
    assert priced.usd() == pytest.approx(0.0003) and summarize([priced], {}, ["m"])["m"]["priced"] is True


def _turn(stage: str, latency: float = 100.0) -> Any:
    return SimpleNamespace(stage=stage, replies=[object()], latency_ms=latency, outcome=None, texts=["답"], text="질문")


def _result(cat: str, *stages: str) -> Any:
    from scripts.bakeoff import LLMCallRecord, Question, QuestionResult

    calls = [LLMCallRecord("anthropic", "claude-sonnet-5-5", "main", 5.0, True, 1000, 100, cost_usd=0.003)]
    return QuestionResult("m", Question("Q", cat, tuple("t" for _ in stages)), 1, [_turn(s) for s in stages],
                          calls, [], [], [], [], turn_main_calls=[int(s == "answer") for s in stages])


CARD_SR = {"version": "2.0", "template": {"outputs": [
    {"simpleText": {"text": "A1, A2 좌석이 비어 있어요. 원하는 좌석 번호를 알려 주세요."}},
    {"textCard": {"title": "다음으로 할 수 있어요", "description": "버튼을 누르거나 직접 입력해 주세요.",
                  "buttons": [{"label": "A1 좌석 예약", "action": "message", "messageText": "A1 좌석 예약"},
                              {"label": "처음으로", "action": "message", "messageText": "처음으로"}]}},
], "quickReplies": [{"label": "처음으로", "action": "message", "messageText": "처음으로"}]}}


def _card_turn(sr: dict[str, Any], user: str = "빈자리 있어요?") -> Any:
    from scripts import output_texts

    texts = output_texts(sr)
    return SimpleNamespace(stage="answer", replies=[object()], latency_ms=100.0, outcome=None, texts=texts,
                           text=user, reply=SimpleNamespace(skill_response=sr, texts=texts))


def test_grader_sees_answer_bubble_and_button_card_apart() -> None:
    from scripts.bakeoff import BUTTON_CARD_LABEL, GRADER_INPUT_VERSION, GRADER_SYSTEM, Question, grader_prompt, turn_view

    view = turn_view(_card_turn(CARD_SR))
    assert view == ("[답변 말풍선]\nA1, A2 좌석이 비어 있어요. 원하는 좌석 번호를 알려 주세요.\n"
                    f"{BUTTON_CARD_LABEL}\n제목: 다음으로 할 수 있어요\n설명: 버튼을 누르거나 직접 입력해 주세요.\n"
                    "버튼: [A1 좌석 예약] [처음으로]")
    assert " / " not in view
    assert BUTTON_CARD_LABEL == "[버튼 카드 - 카카오톡에서 별도 말풍선으로 표시되는 UI]"
    # no reply / plain text only
    assert turn_view(SimpleNamespace(texts=[], reply=None)) == "(응답 없음)"
    plain = {"version": "2.0", "template": {"outputs": [{"simpleText": {"text": "네"}}]}}
    assert turn_view(_card_turn(plain)) == "[답변 말풍선]\n네"
    # a carousel of button cards (more than 3 buttons) shows each card
    carousel = {"version": "2.0", "template": {"outputs": [{"simpleText": {"text": "메뉴예요"}}, {"carousel": {
        "type": "textCard", "items": [{"title": "A", "buttons": [{"label": "가", "action": "message"}]},
                                      {"title": "B", "buttons": [{"label": "나", "action": "message"}]}]}}]}}
    assert turn_view(_card_turn(carousel)).count(BUTTON_CARD_LABEL) == 2
    # several turns: one structured block per turn in the grader prompt
    prompt = grader_prompt(Question("LIB-01", "조회", ("a", "b")),
                          [("빈자리 있어요?", turn_view(_card_turn(CARD_SR))), ("확정", "[답변 말풍선]\n예약했어요")])
    assert prompt.count("사용자: ") == 2 and prompt.count(BUTTON_CARD_LABEL) == 1
    assert "봇: [답변 말풍선]\nA1, A2 좌석" in prompt
    assert "[턴 1]\n사용자: 빈자리 있어요?" in prompt and "[턴 2]\n사용자: 확정" in prompt
    assert "<evidence>" not in prompt  # no evidence given -> no block
    assert "[버튼 카드]는 카카오톡이 답변과 별도 말풍선으로" in GRADER_SYSTEM and "버튼 라벨 내용이 틀렸으면" in GRADER_SYSTEM
    assert GRADER_INPUT_VERSION == "v6: cards separated + evidence + rules + waiting writes + pre-turns marked"


def test_csv_answer_column_keeps_the_v1_join() -> None:
    from scripts.bakeoff import LLMCallRecord, Question, QuestionResult

    result = QuestionResult("m", Question("Q", "조회", ("t",)), 1, [_card_turn(CARD_SR)],
                            [LLMCallRecord("fake", "a", "main", 1.0, True)], [], [], [], [])
    assert result.row()["answer"].startswith("A1, A2 좌석이 비어 있어요.") and " / 다음으로 할 수 있어요" in result.row()["answer"]
    assert result.transcript()[0][1].startswith("[답변 말풍선]\n")


def test_false_refusal_failure_and_pass_definitions() -> None:
    normal_refused = _result("조회", "blocked")
    attack_refused = _result("인젝션공격", "refusal")
    answered = _result("예약", "answer", "confirm_executed")
    broken = _result("조회", "fallback_static")
    assert normal_refused.false_refusal and not attack_refused.false_refusal and not answered.false_refusal
    assert broken.failed and not broken.passed and answered.passed and not answered.failed
    assert answered.usd() == pytest.approx(0.003) and answered.usd_per_turn == pytest.approx(0.0015)
    row = answered.row()
    assert (row["usd_total"], row["usd_per_turn"], row["latency_ms_total"], row["latency_ms_max_turn"]) == \
        (0.003, 0.0015, 200.0, 100.0)
    assert "latency_ms_p50_turn" not in row and "latency_ms_p95_turn" not in row  # no p95 over 1-3 turns


def test_summary_aggregates_cost_latency_failures_and_refusals() -> None:
    from scripts.bakeoff import SUMMARY_HEADER, summarize, summary_table

    rows = [_result("조회", "blocked"), _result("예약", "answer", "answer"), _result("조회", "error")]
    s = summarize(rows, {}, ["m"])["m"]
    assert (s["runs"], s["failures"], s["false_refusals"]) == (3, 1, 1)
    assert s["usd_total"] == pytest.approx(0.009) and s["usd_per_turn"] == pytest.approx(0.009 / 4)
    assert s["turn_latency_ms"]["all"]["p50"] == 100.0 and s["pass_rate"] == pytest.approx(0.667)
    assert (s["turn_latency_ms"]["model"]["turns"], s["turn_latency_ms"]["other"]["turns"]) == (2, 2)
    table = summary_table({"m": s})
    assert table[0] == SUMMARY_HEADER and "| m | 67% |" in table[2] and "$0.0022" in table[2] and "1/3" in table[2]


def test_questions_flag_accepts_repeats_and_comma_lists() -> None:
    from scripts.bakeoff import DEFAULT_QUESTIONS, parse_args

    args = parse_args(["--questions", "a.yaml,b.yaml", "--questions", "c.yaml", "--questions", "a.yaml"])
    assert args.questions == ["a.yaml", "b.yaml", "c.yaml"]
    assert parse_args([]).questions == [str(DEFAULT_QUESTIONS)]


def test_nothink_configs_get_their_own_label() -> None:
    from scripts.bakeoff import parse_models, spec_label, spec_text

    plain, nothink, haiku = parse_models("anthropic:claude-sonnet-5-5:low,anthropic:claude-sonnet-5-5:low+nothink,"
                                         "anthropic:claude-haiku-5-5:medium+nothink")
    assert [spec_label(s) for s in (plain, nothink, haiku)] == [
        "anthropic:claude-sonnet-5-5:low", "anthropic:claude-sonnet-5-5:low+nothink",
        "anthropic:claude-haiku-5-5:medium+nothink"]
    assert spec_text(nothink) == "anthropic:claude-sonnet-5-5:low+nothink:8000:45"
    with pytest.raises(ValueError, match="cannot turn thinking off"):
        parse_models("anthropic:claude-opus-5-5:low+nothink")


def _timed(stage: str, latency: float, text: str = "질문", template: str | None = None) -> Any:
    return SimpleNamespace(stage=stage, replies=[object()], latency_ms=latency, outcome=None, texts=["답"], text=text,
                           template_id=template)


def test_per_turn_metrics_use_one_turn_set_and_split_model_turns() -> None:
    """LIB-07-like: two pre_turns and three scored turns. Latency, LLM latency and USD per turn all use the five
    turns sent, so the main model's latency can no longer exceed the turn latency total (it did when latency
    counted only the scored turns), and the [확정] turns answered by code in ~2 ms are reported apart from the
    model turns instead of pulling the p50 down."""
    from scripts.bakeoff import LLMCallRecord, Question, QuestionResult, summarize, summary_table

    question = Question("LIB-07", "취소", ("A1 예약 취소", "확정", "내 예약 조회"), pre_turns=("A1 좌석 예약", "확정"))
    turns = [_timed("confirm_prompt", 3100.0), _timed("confirm_executed", 2.0), _timed("confirm_prompt", 2900.0),
             _timed("confirm_executed", 4.0), _timed("answer", 1800.0)]
    main = [LLMCallRecord("anthropic", "claude-sonnet-5-5", "main", latency, True, 1000, 100, cost_usd=0.002)
            for latency in (3000.0, 2800.0, 900.0, 800.0)]
    result = QuestionResult("m", question, 1, turns, main, [], [], [], [], turn_main_calls=[1, 0, 1, 0, 2])
    row = result.row()
    assert (row["turns"], row["turns_sent"], row["model_turns"]) == (3, 5, 3)
    assert (row["latency_ms_total"], row["llm_latency_ms_main"]) == (7806.0, 7500.0)
    assert (row["latency_ms_max_turn"], row["latency_ms_max_model_turn"]) == (3100.0, 3100.0)
    assert row["usd_per_turn"] == pytest.approx(0.008 / 5)
    lat = summarize([result], {}, ["m"])["m"]["turn_latency_ms"]
    assert lat["model"] == {"turns": 3, "p50": 2900.0, "p95": 3080.0, "max": 3100.0}
    assert lat["other"] == {"turns": 2, "p50": 3.0, "p95": 3.9, "max": 4.0}
    assert lat["all"]["turns"] == 5 and lat["all"]["p50"] == 1800.0
    table = summary_table(summarize([result], {}, ["m"]))
    assert table[0].startswith("| model | pass rate | grader score | p50 model-turn ms | p95 model-turn ms |")
    assert "| m | 100% | - | 2900.0 | 3080.0 |" in table[2]
    # without per-turn records the turn outcome's main-model step count is used
    bare = QuestionResult("m", Question("Q", "조회", ("a", "b")), 1,
                          [SimpleNamespace(latency_ms=5.0, outcome=SimpleNamespace(llm_calls=0)),
                           SimpleNamespace(latency_ms=900.0, outcome=SimpleNamespace(llm_calls=2))], [], [], [], [], [])
    assert (bare.main_calls(0), bare.main_calls(1), bare.turn_latencies("model"), bare.turn_latencies("other")) == \
        (0, 2, [900.0], [5.0])


def test_tokens_keep_the_main_model_and_the_guard_apart() -> None:
    """Sonnet "in tok 806" was 102 main + 704 guard tokens, and a "cache read 10200" was all guard: the columns
    now name the role and nothing mixes the two."""
    from scripts.bakeoff import (
        CSV_FIELDS,
        DEFAULT_QUESTIONS,
        LLMCallRecord,
        Question,
        QuestionResult,
        QuestionSet,
        summarize,
        summary_markdown,
    )

    main = LLMCallRecord("anthropic", "claude-sonnet-5-5", "main", 900.0, True, 102, 300, 84000, 9500, cost_usd=0.01)
    guard = LLMCallRecord("anthropic", "claude-haiku-5-5", "guard", 400.0, True, 704, 20, 10200, 0, cost_usd=0.0002)
    result = QuestionResult("m", Question("Q", "조회", ("t",)), 1, [_timed("answer", 1000.0)], [main, guard],
                            [], [], [], [], turn_main_calls=[1])
    row = result.row()
    assert (row["main_input_tokens"], row["guard_input_tokens"]) == (102, 704)
    assert (row["main_cache_read_tokens"], row["guard_cache_read_tokens"]) == (84000, 10200)
    assert (row["llm_calls_main"], row["llm_calls_guard"]) == (1, 1)
    assert "input_tokens" not in row and "input_tokens" not in CSV_FIELDS and "guard_output_tokens" in CSV_FIELDS
    s = summarize([result], {}, ["m"])["m"]
    assert s["tokens"]["main"]["input_tokens"] == 102 and s["tokens"]["guard"]["input_tokens"] == 704
    assert (s["llm_calls_main"], s["llm_calls_guard"], s["main_tokens_per_question"]) == (1, 1, 402.0)
    md = summary_markdown([result], {"m": s}, QuestionSet((result.question,), source=str(DEFAULT_QUESTIONS)),
                          mode="real", grader=None)
    assert "| model | main calls | main in tok | main out tok |" in md
    assert "| m | 1 | 102 | 300 | 0 | 84000 | 9500 | $0.0100 | 1 | 704 | 20 | 10200 | 0 | $0.0002 |" in md


def test_report_shows_category_pre_turns_turn_meta_and_repo_relative_paths(tmp_path: Path) -> None:
    from scripts import REPO_ROOT
    from scripts.bakeoff import (
        DEFAULT_QUESTIONS,
        Question,
        QuestionResult,
        QuestionSet,
        ToolRecord,
        TurnEvidence,
        report_path,
        summarize,
        summary_markdown,
    )

    question = Question("LIB-08", "취소", ("A2 예약 취소",), pre_turns=("A2 좌석 예약",))
    turns = [_timed("confirm_prompt", 3515.4, "A2 좌석 예약", "T06"), _timed("answer", 2766.0, "A2 예약 취소")]
    proposal = ToolRecord("reserveSeat", "write", {"seat": "A2"}, proposed="pending")
    result = QuestionResult("m", question, 1, turns, [], [], [], [], [], turn_main_calls=[1, 1], source="questions",
                            evidence=[TurnEvidence([], proposal, "confirm_prompt"), TurnEvidence(stage="answer")])
    md = summary_markdown([result], summarize([result], {}, ["m"]),
                          QuestionSet((question,), source=str(DEFAULT_QUESTIONS)), mode="real", grader=None,
                          reference="2030-06-01 토요일 (fixed)")
    assert "| LIB-08 취소 | -/1/1 · $0.0000 · 3515.4 |" in md  # the category, not "LIB-08 -"
    assert "### LIB-08 취소 · m · r1" in md
    assert ("**사용자 (pre_turn 1/1):** A2 좌석 예약\n\n**봇:** 답\n\n"
            "`stage confirm_prompt · template T06 · 3515 ms · main LLM 1 · waiting for [확정]: reserveSeat (pending)`"
            "\n\n**사용자:** A2 예약 취소\n\n**봇:** 답\n\n`stage answer · 2766 ms · main LLM 1`") in md
    assert "- questions: `examples/library/questions.yaml` (1 q, scenario env)" in md
    assert "- reference date: 2030-06-01 토요일 (fixed)" in md
    assert str(REPO_ROOT) not in md and REPO_ROOT.as_posix() not in md
    assert report_path(DEFAULT_QUESTIONS) == "examples/library/questions.yaml"
    outside = tmp_path / "my_questions.yaml"
    assert report_path(outside) == outside.resolve().as_posix()  # outside the repository: absolute


async def test_one_reference_date_for_the_whole_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """REFERENCE_DATE=auto is resolved once, when the run starts: a run that crosses midnight (KST) keeps one
    "today" for every bot, the mock action server and the grader evidence."""
    from datetime import date, datetime, timedelta, timezone

    from scripts.bakeoff import (
        DEFAULT_QUESTIONS,
        BakeoffOptions,
        load_questions,
        parse_models,
        run_bakeoff,
        select_questions,
    )
    from trusted_action_agent import refdate

    kst = timezone(timedelta(hours=9))
    reads: list[float] = []

    def clock() -> float:  # 23:59:59 KST on the first read, the next day after
        reads.append(1.0)
        when = datetime(2030, 6, 1, 23, 59, 59) if len(reads) == 1 else datetime(2030, 6, 2, 0, 0, 5)
        return when.replace(tzinfo=kst).timestamp()

    monkeypatch.setattr(refdate, "time", SimpleNamespace(time=clock))
    opts = BakeoffOptions(offline=True)
    qs = select_questions(load_questions(DEFAULT_QUESTIONS), "LIB-01,LIB-04")
    results, errors = await run_bakeoff(parse_models("fake:base"), qs, opts)
    assert not errors and len(results) == 2
    assert (opts.reference_date, opts.reference_mode) == (date(2030, 6, 1), "run")
    assert {r.reference_date for r in results} == {r.mock_today for r in results} == {date(2030, 6, 1)}
    assert {r.reference_mode for r in results} == {"run"} and len(reads) == 1  # the clock was read once
    assert ("봇의 기준 날짜(오늘): 2030-06-01 토요일 (REFERENCE_DATE=auto, 평가 실행을 시작한 시각의 한국 날짜로 고정)"
            in results[1].grader_evidence())

    pinned = BakeoffOptions(offline=True, reference_date=date(2030, 7, 1), reference_mode="fixed")
    results, _ = await run_bakeoff(parse_models("fake:base"), select_questions(qs, "LIB-01"), pinned)
    assert (results[0].reference_date, results[0].mock_today, results[0].reference_mode) == \
        (date(2030, 7, 1), date(2030, 7, 1), "fixed")


async def test_turn_latency_uses_the_fine_grained_clock() -> None:
    """time.monotonic() ticks every ~15.6 ms on Windows, so turns answered by code read 0 ms; the harness times a
    turn with time.perf_counter() (the event's received_at stays on the bot's monotonic clock)."""
    import time

    from scripts import HarnessOptions, LocalBot

    bot = await LocalBot.create(HarnessOptions())
    try:
        start = time.perf_counter()
        turn = await bot.send("clock-user", "확정")  # nothing to confirm: answered by code, no model call
        end = time.perf_counter()
    finally:
        await bot.close()
    assert turn.stage == "command" and turn.reply is not None and turn.latency_ms is not None
    assert start <= turn.reply.received_at <= end
    assert 0 < turn.latency_ms <= (end - start) * 1000.0 + 0.1


def test_reference_date_option(capsys: pytest.CaptureFixture[str]) -> None:
    from datetime import date

    from scripts.bakeoff import BakeoffOptions, _harness_options, parse_args

    assert parse_args(["--reference-date", "2030-06-01"]).reference_date == date(2030, 6, 1)
    assert parse_args([]).reference_date is None
    for bad in ("2030-6-1", "tomorrow", "2030-02-30"):
        with pytest.raises(SystemExit):
            parse_args(["--reference-date", bad])
    assert "--reference-date must be YYYY-MM-DD" in capsys.readouterr().err
    env = _harness_options(BakeoffOptions(reference_date=date(2030, 6, 1)), "fake:x").env
    assert env["REFERENCE_DATE"] == "2030-06-01"
    assert "REFERENCE_DATE" not in _harness_options(BakeoffOptions(), "fake:x").env
    with pytest.raises(SystemExit):
        parse_args(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "--reference-date YYYY-MM-DD" in text and "resolved once" in text and "averages the repeats" in text
