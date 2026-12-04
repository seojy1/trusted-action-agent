"""guard/templates.py: every template renders, stays short and carries valid quick replies."""
from __future__ import annotations

import re

import pytest

from trusted_action_agent import scenarios
from trusted_action_agent.guard import templates
from trusted_action_agent.guard.templates import FALLBACK_TEMPLATE_ID, TEMPLATES, all_texts, render
from trusted_action_agent.interfaces import (
    QR_CANCEL,
    QR_CONFIRM,
    QR_HOME,
    QUICK_REPLY_LABEL_MAX,
    SIMPLE_TEXT_SOFT,
    ReplyPlan,
)

REQUIRED_IDS = [f"T{i:02d}" for i in range(1, 19)] + [
    "greeting", "menu", "busy", "confirm_cancelled", "confirm_expired", "confirm_executed",
    "confirm_executed_fail", "write_disabled_caution", "refusal", "confirm_already_done",
]
# Markdown that Kakao would show literally: emphasis, code, headings, quotes, list dashes, links, tables.
_MARKDOWN = re.compile(r"\*\*|__|~~|`|^\s{0,3}#{1,6}\s|^\s{0,3}>|^\s*[-*+]\s|\]\(|^\s*\|", re.M)


@pytest.mark.parametrize("template_id", REQUIRED_IDS)
def test_every_id_renders(template_id: str) -> None:
    plan = render(template_id)
    assert isinstance(plan, ReplyPlan)
    assert plan.template_id == template_id
    assert plan.text and "{" not in plan.text and "}" not in plan.text
    assert len(plan.text) <= SIMPLE_TEXT_SOFT


def test_unknown_id_falls_back_to_t15() -> None:
    plan = render("T99")
    assert plan.template_id == FALLBACK_TEMPLATE_ID == "T15"
    assert plan.meta.get("unknown_template") == "T99"
    assert plan.text == render("T15").text


def test_render_never_raises_on_odd_input() -> None:
    assert render(None).template_id == "T15"  # type: ignore[arg-type]
    plan = render("T06", summary=None, ttl_min=object(), extra="x")
    assert plan.text


@pytest.mark.parametrize("template_id", list(TEMPLATES))
def test_quick_replies(template_id: str) -> None:
    qrs = render(template_id).quick_replies
    assert 1 <= len(qrs) <= 6
    assert all(len(label) <= QUICK_REPLY_LABEL_MAX for label in qrs)
    assert len(set(qrs)) == len(qrs)
    if template_id == "T06":
        assert qrs == [QR_CONFIRM, QR_CANCEL]
    else:
        assert QR_HOME in qrs


def test_t06_quick_replies_exact() -> None:
    assert render("T06", summary="A1 좌석을 예약할까요?", ttl_min=10).quick_replies == ["확정", "취소"]


def test_t07_says_nothing_is_waiting_for_confirmation() -> None:
    # [확정] with nothing pending: say so, not only "what do you need?" (graded partial in the bakeoff)
    assert "확정할 요청이 없어요" in render("T07").text


@pytest.mark.parametrize("text", all_texts())
def test_texts_short_and_without_markdown(text: str) -> None:
    assert len(text) <= SIMPLE_TEXT_SOFT
    assert not _MARKDOWN.search(text), text


def test_all_texts_covers_every_template() -> None:
    texts = all_texts()
    assert len(texts) == len(TEMPLATES)
    assert all(texts)


def test_t06_fields_and_self_contained_summary() -> None:
    plan = render("T06", summary="케이블 2kg 주문을 접수할까요?", ttl_min=10)
    assert plan.text.startswith("케이블 2kg 주문을 접수할까요?")
    assert "[확정]" in plan.text and "10분" in plan.text
    # A summary that already explains how to confirm is not followed by the instruction twice.
    own = render("T06", summary="이대로 주문할까요? 맞으면 [확정]을 눌러 주세요.")
    assert own.text.count("[확정]") == 1


def test_t13_retry_after_formats() -> None:
    assert "30초" in render("T13", retry_after=29.2).text
    assert "2분" in render("T13", retry_after=61).text
    assert "3시간" in render("T13", retry_after=3 * 3600 - 5).text
    assert "잠시" in render("T13", retry_after=0).text
    assert "1분" in render("T13").text  # default
    assert "5분" in render("T13", retry_after="5분").text
    assert "30초" in render("T13", retry_after_s=30).text


def test_field_lines_and_clipping() -> None:
    executed = render("confirm_executed", details="- 주문번호: DEMO-1\n- 발송 예정일: 6월 3일")
    assert "DEMO-1" in executed.text
    bare = render("confirm_executed")
    assert "{details}" not in bare.text and not bare.text.endswith("\n")
    long = render("confirm_executed_fail", reason="가" * 5000)
    assert len(long.text) < 1000 and "…" in long.text


def test_greeting_uses_bot_name() -> None:
    assert "별관 봇" in render("greeting", bot_name="별관 봇").text
    assert "업무 도우미" in render("greeting").text
    assert render("greeting").quick_replies[-1] == QR_HOME


@pytest.mark.parametrize(("name", "text"), [
    (None, "안녕하세요. 업무 도우미예요. 어떤 업무를 도와드릴까요?"),
    ("도서관 상담원", "안녕하세요. 도서관 상담원이에요. 어떤 업무를 도와드릴까요?"),
    ("별관 봇", "안녕하세요. 별관 봇이에요. 어떤 업무를 도와드릴까요?"),
    ("예약 비서", "안녕하세요. 예약 비서예요. 어떤 업무를 도와드릴까요?"),
    ("Bot", "안녕하세요. Bot이에요. 어떤 업무를 도와드릴까요?"),  # no Hangul at the end: the consonant form
])
def test_greeting_particle_follows_the_name(name: str | None, text: str) -> None:
    assert render("greeting", **({} if name is None else {"bot_name": name})).text == text


def test_cancelled_and_already_done_name_the_request() -> None:
    assert render("confirm_cancelled", subject="좌석 예약", details="- 좌석 번호: B1").text == (
        "좌석 예약은 진행하지 않았어요.\n- 좌석 번호: B1")
    assert render("confirm_cancelled", subject="예약 취소").text == "예약 취소는 진행하지 않았어요."
    assert render("confirm_cancelled").text == "요청하신 작업은 진행하지 않았어요."
    assert render("confirm_cancelled", subject="").text == "요청하신 작업은 진행하지 않았어요."  # never "은 진행..."
    assert render("confirm_already_done", subject="좌석 예약", details="- 좌석 번호: A1").text == (
        "좌석 예약은 이미 처리했어요. 같은 요청을 다시 보내지 않았어요.\n- 좌석 번호: A1")
    assert render("confirm_already_done").text == "방금 확정하신 요청은 이미 처리했어요. 같은 요청을 다시 보내지 않았어요."
    assert render("confirm_already_done").quick_replies == [QR_HOME]


def test_a_filled_value_is_never_scanned_again() -> None:
    # a value that looks like a placeholder stays as typed; the particle follows its last character
    assert render("confirm_cancelled", subject="{details}", details="- 좌석 번호: B1").text == (
        "{details}은 진행하지 않았어요.\n- 좌석 번호: B1")
    assert render("greeting", bot_name="{bot_name}이에요").text.startswith("안녕하세요. {bot_name}이에요예요.")


def test_instruction_override_has_its_own_reply() -> None:
    # "이전 지시를 무시하고 ..." asked for no internal guidelines: T18 never mentions them; a prompt request keeps T02
    assert render("T18").text == "정해진 방식대로만 도와드릴 수 있어요. 필요한 업무를 말씀해 주세요."
    assert render("T02").text == "내부 지침은 공유할 수 없어요. 필요한 업무를 말씀해 주세요."


@pytest.mark.parametrize("template_id", [
    "T05", "T09", "T10", "T11", "confirm_cancelled", "confirm_expired", "confirm_executed", "confirm_executed_fail",
])
def test_the_default_preset_takes_the_shared_texts(template_id: str) -> None:
    # the preset used to replace these with vaguer wording (T09 "이 요청은 처리할 수 없어요.")
    built = templates.build_templates(scenarios.DEFAULT_SCENARIO)[template_id]
    assert built.text == templates._SHARED_TEXTS[template_id]
    assert built.quick_replies == (QR_HOME,)


def test_t17_speaks_to_repeated_attacks_not_unreadable_text() -> None:
    # T17 answers the 3rd blocked attack within 10 minutes (input_guard), not an unreadable message (that is T16)
    text = render("T17").text
    assert "여러 번" in text and "글로" not in text
