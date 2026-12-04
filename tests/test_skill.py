"""kakao.skill: SkillResponse builder + validator."""
from __future__ import annotations

import json
import logging
import re

import pytest

from trusted_action_agent.interfaces import (
    MAX_OUTPUTS,
    MAX_QUICK_REPLIES,
    QR_CANCEL,
    QR_CONFIRM,
    QR_HOME,
    QUICK_REPLY_LABEL_MAX,
    SIMPLE_TEXT_HARD,
    SIMPLE_TEXT_SOFT,
    ReplyPlan,
)
from trusted_action_agent.kakao.skill import (
    EMPTY_TEXT,
    MAX_PAYLOAD_BYTES,
    OVERFLOW_MARKER,
    SIMPLE_TEXT_FOLD,
    basic_card,
    build_skill_response,
    button_link,
    button_message,
    carousel,
    list_card,
    plain_fallback,
    quick_replies,
    simple_text,
    split_text,
    strip_markdown,
    text_card,
    ulen,
    validate_skill_response,
)

IMG = "https://img.example.com/seat.jpg"

# A realistic 40-line LLM answer full of Markdown (~820 chars once stripped -> 2 bubbles).
MARKDOWN_40 = "\n".join(
    ["## 동네 도서관 오늘의 좌석 안내", "", "**열람실 현황**을 정리했어요. 자세한 건 `빈자리 조회`를 눌러 주세요.", ""]
    + [f"- **{name}** {spec}: *{seats}석* (안내 데스크에서 바로 자리 잡아 드려요)" for name, spec, seats in [
        ("제1열람실", "1층 창가", "24"), ("제1열람실", "1층 안쪽", "30"), ("제2열람실", "2층", "40"),
        ("노트북석", "2층 콘센트", "16"), ("스터디룸", "4인실", "4"), ("스터디룸", "6인실", "6"),
        ("그룹 토론실", "3층", "8"), ("멀티미디어석", "3층 PC", "12"), ("어린이 열람실", "1층", "20"),
        ("정기간행물실", "3층", "18"), ("휴게 라운지", "4층", "10"), ("야간 열람실", "지하 1층", "28"),
    ]]
    + ["", "### 이용 안내", "1. 당일 예약은 오전 11시까지 받아요.", "2. 스터디룸은 **월~목**에만 열어요.",
       "3. 시험 기간에는 이용 시간이 바뀔 수 있어요.", "", "| 구분 | 마감 |", "|---|---:|", "| 일반 | 11시 |",
       "| 스터디룸 | 전날 17시 |", "", "> 참고: 빈자리는 수시로 바뀌어요.", "---",
       "예약 방법은 [예약 안내](https://library.example.com/reserve) 페이지를 보세요.",
       "```", "예약 예시: A1 좌석 2시간", "```", "", "더 궁금한 점이 있으면 말씀해 주세요!",
       "전화 상담은 *오전 9시*부터 받아요.", "", "", "", "감사합니다."]
)


def texts_of(sr: dict) -> list[str]:
    return [o["simpleText"]["text"] for o in sr["template"]["outputs"] if "simpleText" in o]


def payload_bytes(sr: dict) -> int:
    return len(json.dumps(sr, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


# --- Markdown + splitting ---------------------------------------------------------------------------


def test_40_line_markdown_becomes_at_most_3_clean_bubbles_under_soft_limit() -> None:
    assert len(MARKDOWN_40.splitlines()) == 40
    sr = simple_text(MARKDOWN_40, quick=["빈자리 조회", QR_HOME])
    bubbles = texts_of(sr)
    assert 1 <= len(bubbles) <= MAX_OUTPUTS
    assert all(len(b) <= SIMPLE_TEXT_SOFT for b in bubbles)
    joined = "\n".join(bubbles)
    assert "**" not in joined and "#" not in joined and "`" not in joined
    assert not re.search(r"\[[^\]]*\]\([^)]*\)", joined)
    assert "예약 안내 (https://library.example.com/reserve)" in joined
    assert "• 제1열람실 1층 창가: 24석 (안내 데스크에서" in joined  # bullet + bold + italics stripped
    assert "• 스터디룸 · 전날 17시" in joined  # table row flattened
    assert "오전 9시부터" in joined and "감사합니다." in joined  # nothing lost
    assert len(bubbles) >= 2  # long enough to need splitting
    assert validate_skill_response(sr) == []


def test_long_markdown_never_exceeds_hard_limit_and_marks_clipping() -> None:
    long_md = "## 제목\n" + "\n".join(f"- **항목 {i}**: " + "가" * 120 for i in range(40))
    sr = simple_text(long_md)
    bubbles = texts_of(sr)
    assert len(bubbles) == MAX_OUTPUTS
    assert all(len(b) <= SIMPLE_TEXT_HARD for b in bubbles)
    assert bubbles[-1].endswith(OVERFLOW_MARKER)
    assert "• 항목 0: " in bubbles[0]
    assert validate_skill_response(sr) == []


def test_text_between_soft_budget_and_hard_capacity_is_not_truncated() -> None:
    # Three lines fit each hard-limit bubble, but exceed the soft target together.
    line_units = SIMPLE_TEXT_HARD // 3 - 1
    text = "\n".join(f"{i:02d}번째 줄입니다. ".ljust(line_units, "가") for i in range(9))
    assert MAX_OUTPUTS * SIMPLE_TEXT_SOFT < ulen(text) <= MAX_OUTPUTS * SIMPLE_TEXT_HARD
    parts = split_text(text)
    assert len(parts) == MAX_OUTPUTS
    assert all(len(p) <= SIMPLE_TEXT_HARD for p in parts)
    assert OVERFLOW_MARKER not in parts[-1]
    assert "\n".join(parts) == text  # every line survives


def test_last_bubble_absorbs_small_overflow_and_first_bubbles_stay_unfolded() -> None:
    text = "\n\n".join(["가" * 400, "나" * 400, "다" * 400, "라" * 90])  # last two fit 500, not 480
    parts = split_text(text)
    assert [len(p) for p in parts[:2]] == [400, 400]
    assert parts[2] == "다" * 400 + "\n\n" + "라" * 90


@pytest.mark.parametrize("n", [SIMPLE_TEXT_HARD, SIMPLE_TEXT_HARD + 1, 1000, 1001])
def test_single_paragraph_at_hard_boundary_and_across_three_bubbles(n: int) -> None:
    paragraph = "가" * n
    # Default: bubbles of <= soft, nothing lost for these within-capacity inputs.
    parts = split_text(paragraph)
    assert [len(p) for p in parts] == [min(SIMPLE_TEXT_SOFT, n - start)
                                      for start in range(0, n, SIMPLE_TEXT_SOFT)]
    # One bubble only (e.g. two cards took the other slots): clip at hard with a marker.
    single = split_text(paragraph, max_parts=1)
    assert len(single) == 1 and len(single[0]) <= SIMPLE_TEXT_HARD
    if n <= SIMPLE_TEXT_HARD:
        assert single == [paragraph]
    else:
        assert single[0].endswith(OVERFLOW_MARKER) and len(single[0]) == SIMPLE_TEXT_HARD


def test_hard_clip_through_the_builder_when_cards_take_two_slots() -> None:
    cards = [text_card("A", "a"), text_card("B", "b")]
    sr = build_skill_response(ReplyPlan(text="가" * (SIMPLE_TEXT_HARD + 1), cards=cards))
    outputs = sr["template"]["outputs"]
    assert [next(iter(o)) for o in outputs] == ["textCard", "textCard", "simpleText"]
    assert len(outputs[2]["simpleText"]["text"]) == SIMPLE_TEXT_HARD
    assert outputs[2]["simpleText"]["text"].endswith(OVERFLOW_MARKER)
    assert validate_skill_response(sr) == []


def test_split_prefers_paragraph_line_sentence_then_space_boundaries() -> None:
    sentences = " ".join(f"문장 {i}번은 이렇게 끝나요." for i in range(60))  # one long line, ~1.1k chars
    parts = split_text(sentences)
    assert len(parts) == MAX_OUTPUTS and all(len(p) <= SIMPLE_TEXT_SOFT for p in parts)
    assert all(p.endswith("끝나요.") for p in parts)  # cut after a sentence end, never mid-word


def test_split_hard_cuts_one_unbroken_token_and_counts_utf16_units() -> None:
    token = "a" * 1200
    assert [len(p) for p in split_text(token)] == [SIMPLE_TEXT_SOFT, SIMPLE_TEXT_SOFT,
                                                 len(token) - 2 * SIMPLE_TEXT_SOFT]
    emoji = "📚" * 300  # each emoji is 2 UTF-16 units -> 600 units
    parts = split_text(emoji)
    assert all(ulen(p) <= SIMPLE_TEXT_SOFT for p in parts) and "".join(parts) == emoji


def test_split_blank_input_returns_empty_list() -> None:
    assert split_text("") == [] and split_text(" \n\n ") == []


def test_split_tries_the_500_fold_threshold_before_a_bubble_would_fold() -> None:
    """Kakao shows a SimpleText whole up to 500 chars (Kakao skill response docs). Three 480-char paragraphs used to
    become 450 + 30 + a folded 962-char bubble."""
    assert SIMPLE_TEXT_FOLD == 500
    text = "\n\n".join(ch * 480 for ch in "가나다")
    assert split_text(text) == ["가" * 480, "나" * 480, "다" * 480]
    # Five whole lines fit the new soft target; the remaining three use the last bubble.
    lines = "\n".join(f"{i:02d}" + "가" * 88 for i in range(13))  # 13 lines of 90 chars
    assert [ulen(p) for p in split_text(lines)] == [454, 454, 272]


@pytest.mark.parametrize("paragraph", ["가" * 300, "📚" * 150], ids=["hangul", "utf16-emoji"])
def test_paragraph_boundaries_do_not_clip_text_within_total_capacity(paragraph: str) -> None:
    text = "\n\n".join(f"{i} {paragraph}" for i in range(4))
    assert ulen(text) <= MAX_OUTPUTS * SIMPLE_TEXT_HARD
    parts = split_text(text)
    assert len(parts) <= MAX_OUTPUTS and all(ulen(part) <= SIMPLE_TEXT_HARD for part in parts)
    assert OVERFLOW_MARKER not in "".join(parts)
    assert _squash("".join(parts)) == _squash(text)


def test_strip_markdown_details() -> None:
    assert strip_markdown("# 제목 #\n본문") == "제목\n본문"
    assert strip_markdown("가격은 *35,000원*이에요") == "가격은 35,000원이에요"
    assert strip_markdown("***굵은 기울임***, __굵게__, ~~취소~~") == "굵은 기울임, 굵게, 취소"
    assert strip_markdown("[링크]() 와 <https://a.example.com/x>") == "링크 와 https://a.example.com/x"
    assert strip_markdown("![사진](https://img.example.com/a.png)") == "사진 (https://img.example.com/a.png)"
    assert strip_markdown("```python\nprint(1)\n```") == "print(1)"
    assert strip_markdown("- [x] 완료\n- [ ] 미완료\n+ 더하기") == "• 완료\n• 미완료\n• 더하기"
    assert strip_markdown("줄1<br>줄2") == "줄1\n줄2"
    assert strip_markdown("a\n\n\n\n\nb") == "a\n\nb"
    assert strip_markdown("\\*별표\\* 그대로") == "*별표* 그대로"
    # masked PII and arithmetic must survive untouched
    assert strip_markdown("연락처 010-****-1234, 주민번호 ******-*******") == "연락처 010-****-1234, 주민번호 ******-*******"
    assert strip_markdown("5*3*2 = 30") == "5*3*2 = 30"
    assert strip_markdown("") == ""


def test_strip_markdown_is_idempotent() -> None:
    once = strip_markdown(MARKDOWN_40)
    assert strip_markdown(once) == once


# Masked names, amounts, addresses and accounts contain stars; two such stars on one line used to be read
# as *italic* / **bold**.
MASKED_LINES = [
    "• 보내는 분 김*수 → 받는 분 가*인",
    "받는 분: 가*인 / 보내는 분: 김*수, 가*인 님께 보내요",
    "예약자: 김** 님",
    "받는 분: 남**수",
    "예약자 김**님, 받는 분 박**님",
    "• 1001 김** / 1002 이** 고객님",
    "계산: 24,000원*3 + 52,000원*2 = 176,000원",
    "연락처 010-****-1234, 주소 가상시 예시구 열람로 ***",
    "도로 *** / 우동 ***로 보내요",
    "계좌 ***-***-**6789, 예금주 김**",  # the output guard's mask of a 3-3-6 account number
    "신한은행 ***-***-**6789 / 국민은행 ***-**-**8901",
    "창가*, 안쪽* 표시는 예약된 좌석이에요",
]


@pytest.mark.parametrize("line", MASKED_LINES)
def test_strip_markdown_keeps_stars_inside_words_and_masks(line: str) -> None:
    assert strip_markdown(line) == line


def test_strip_markdown_still_strips_emphasis_at_the_start_of_a_word() -> None:
    assert strip_markdown("이건 **중요**해요") == "이건 중요해요"
    assert strip_markdown("*강조* 문장") == "강조 문장"
    assert strip_markdown("총 **200,000원**이에요 (*6/1 기준*)") == "총 200,000원이에요 (6/1 기준)"
    assert strip_markdown("(**참고**) 받는 분 가*인, 보내는 분 김*수") == "(참고) 받는 분 가*인, 보내는 분 김*수"
    assert strip_markdown("*안내*: 24,000원*3, ***꼭*** 확인하세요") == "안내: 24,000원*3, 꼭 확인하세요"


def test_masked_values_reach_the_user_intact_through_guard_and_builder() -> None:
    from trusted_action_agent.guard import OutputGuard
    from trusted_action_agent.interfaces import GuardSettings

    guard = OutputGuard(GuardSettings(), system_prompt="역할: 도우미", tool_names=["createReservation"], template_texts=[])
    for line in MASKED_LINES:
        shown = guard.filter(line)
        assert texts_of(build_skill_response(ReplyPlan(text=shown.text))) == [line], line
    # masks the guard makes itself survive the builder's Markdown pass too
    raw = "**예약 확인**\n• 받는 분 가*인 / 010-0000-5678\n• 입금 계좌 110-123-456789, 예금주 김**"
    sent = "\n".join(texts_of(build_skill_response(ReplyPlan(text=guard.filter(raw).text))))
    assert sent == "예약 확인\n• 받는 분 가*인 / 010-****-5678\n• 입금 계좌 ***-***-**6789, 예금주 김**"


# --- quick replies & buttons -------------------------------------------------------------------------


def test_sixteen_quick_replies_with_duplicates_and_a_long_label() -> None:
    long_label = "아주아주긴라벨이라서열네자를넘어요라벨임"  # 20 chars
    assert len(long_label) == 20
    labels = ["빈자리 조회", "좌석 예약", "빈자리 조회", "  내 예약 ", "", "이용 안내", long_label, "좌석 예약",
              "운영 시간", "분실물 신고", "취소", "확정", "자주 묻는 질문", "상담 연결", "행사 안내", QR_HOME]
    assert len(labels) == 16
    qrs = quick_replies(labels)
    assert len(qrs) == MAX_QUICK_REPLIES
    assert len({q["label"] for q in qrs}) == len(qrs)
    for q in qrs:
        assert q["action"] == "message" and q["label"] == q["messageText"]
        assert len(q["label"]) <= QUICK_REPLY_LABEL_MAX and "…" not in q["label"]
    assert qrs[0]["label"] == "빈자리 조회" and qrs[2]["label"] == "내 예약"
    assert {"label": long_label[:14], "action": "message", "messageText": long_label[:14]} in qrs


def test_routing_labels_are_kept_exact() -> None:
    qrs = quick_replies([QR_CONFIRM, QR_CANCEL, QR_HOME])
    assert [q["label"] for q in qrs] == [QR_CONFIRM, QR_CANCEL, QR_HOME]
    assert quick_replies(["🛒" * 10]) == [{"label": "🛒" * 7, "action": "message", "messageText": "🛒" * 7}]


def test_buttons_clip_without_ellipsis() -> None:
    b = button_message("열네자를넘는아주긴버튼라벨입니다")  # 16 chars -> first 14, no "…"
    assert b == {"label": "열네자를넘는아주긴버튼라벨입", "action": "message", "messageText": "열네자를넘는아주긴버튼라벨입"}
    pair = button_message("가로두개버튼이라길어요", horizontal_pair=True)
    assert len(pair["label"]) == 8 and pair["label"] == pair["messageText"]
    link = button_link("예약 페이지", " https://library.example.com/reserve ")
    assert link == {"label": "예약 페이지", "action": "webLink", "webLinkUrl": "https://library.example.com/reserve"}


# --- cards -------------------------------------------------------------------------------------------


def test_card_first_then_text_and_valid() -> None:
    card = text_card("A1 좌석", "**창가 자리** 콘센트 2구", [button_message("좌석 예약"), button_message(QR_HOME)])
    sr = build_skill_response(ReplyPlan(text="이 좌석을 추천해요.", quick_replies=["좌석 예약", QR_HOME], cards=[card]))
    outputs = sr["template"]["outputs"]
    assert len(outputs) <= MAX_OUTPUTS
    assert list(outputs[0]) == ["textCard"] and list(outputs[1]) == ["simpleText"]
    assert outputs[0]["textCard"]["description"] == "창가 자리 콘센트 2구"
    assert outputs[1]["simpleText"]["text"] == "이 좌석을 추천해요."
    assert validate_skill_response(sr) == []


def test_text_card_without_buttons_gets_home_button_and_limits() -> None:
    card = text_card("제" * 60, "설" * 500)["textCard"]
    assert card["buttons"] == [{"label": QR_HOME, "action": "message", "messageText": QR_HOME}]
    assert len(card["title"]) == 50 and card["title"].endswith("…")
    assert len(card["title"]) + len(card["description"]) == 400
    in_car = text_card("제목", "설" * 500, in_carousel=True)["textCard"]
    assert len(in_car["description"]) == 128
    # a hand-built textCard without buttons is repaired by the builder, not dropped
    sr = build_skill_response(ReplyPlan(text="", cards=[{"textCard": {"title": "안내", "description": "내용"}}]))
    assert sr["template"]["outputs"][0]["textCard"]["buttons"][0]["label"] == QR_HOME
    assert validate_skill_response(sr) == []


def test_horizontal_buttons_are_capped_and_clipped_to_8() -> None:
    card = text_card("제목", "설명", [button_message("첫번째가로버튼입니다"), button_message("두번째가로버튼"),
                                   button_message("세번째")], layout="horizontal")["textCard"]
    assert card["buttonLayout"] == "horizontal" and len(card["buttons"]) == 2
    assert all(len(b["label"]) <= 8 and b["label"] == b["messageText"] for b in card["buttons"])


def test_basic_card_without_thumbnail_is_dropped_logged_and_its_text_kept(caplog: pytest.LogCaptureFixture) -> None:
    broken = {"basicCard": {"title": "제2열람실", "description": "오늘 빈자리 현황 반영", "buttons": [button_message("예약")]}}
    with caplog.at_level(logging.WARNING, logger="trusted_action_agent.kakao.skill"):
        sr = build_skill_response(ReplyPlan(text="참고하세요.", cards=[broken]))
    kinds = [next(iter(o)) for o in sr["template"]["outputs"]]
    assert "basicCard" not in kinds
    assert any(getattr(r, "event", "") == "skill.card_dropped" for r in caplog.records)
    joined = "\n".join(texts_of(sr))
    assert "제2열람실" in joined and "오늘 빈자리 현황 반영" in joined and "참고하세요." in joined
    assert validate_skill_response(sr) == []


def test_basic_card_helper_is_valid() -> None:
    card = basic_card("A1 좌석", "설" * 300, IMG, [button_message("좌석 예약")])
    assert len(card["basicCard"]["description"]) == 230
    sr = build_skill_response(ReplyPlan(text="", cards=[card]))
    assert list(sr["template"]["outputs"][0]) == ["basicCard"] and validate_skill_response(sr) == []


def test_carousel_of_basic_cards_without_header_is_a_violation() -> None:
    car = carousel("basicCard", [basic_card(f"좌석{i}", "설명", IMG) for i in range(3)])
    sr = {"version": "2.0", "template": {"outputs": [car]}}
    problems = validate_skill_response(sr)
    assert any("header: required" in p for p in problems)
    header = {"title": "별관 안내", "description": "오늘 열린 좌석", "thumbnail": {"imageUrl": IMG}}
    ok = {"version": "2.0", "template": {"outputs": [carousel("basicCard", [basic_card("A1 좌석", "설명", IMG)], header=header)]}}
    assert validate_skill_response(ok) == []


def test_list_card_with_six_items_is_a_violation_but_helper_caps() -> None:
    items = [{"title": f"열람실 {i}", "description": f"빈자리 {i}석"} for i in range(6)]
    raw = {"listCard": {"header": {"title": "빈자리"}, "items": items, "buttons": [button_message(QR_HOME)]}}
    assert any("items: 6 > 5" in p for p in validate_skill_response({"version": "2.0", "template": {"outputs": [raw]}}))
    helper = list_card("빈자리", items)["listCard"]
    assert len(helper["items"]) == 5
    assert all(i["action"] == "message" and i["messageText"] == i["title"] for i in helper["items"])
    # the builder never loses the sixth item: an invalid card becomes text
    sr = build_skill_response(ReplyPlan(text="", cards=[raw]))
    assert "열람실 5 - 빈자리 5석" in "\n".join(texts_of(sr))


def test_carousel_helper_unwraps_caps_and_refits() -> None:
    cards = [text_card(f"좌석 {i}", "설" * 300) for i in range(12)]
    car = carousel("textCard", cards, header={"title": "무시됨"})["carousel"]
    assert car["type"] == "textCard" and len(car["items"]) == 10 and "header" not in car
    assert all("textCard" not in item and len(item["description"]) <= 128 for item in car["items"])
    lists = carousel("listCard", [list_card(f"묶음{i}", [{"title": f"t{j}"} for j in range(5)]) for i in range(7)])
    assert len(lists["carousel"]["items"]) == 5
    assert all(len(item["items"]) == 4 for item in lists["carousel"]["items"])
    sr = build_skill_response(ReplyPlan(text="목록이에요.", cards=[lists]))
    assert list(sr["template"]["outputs"][0]) == ["carousel"] and validate_skill_response(sr) == []


def test_more_cards_than_slots_keep_one_slot_for_text() -> None:
    cards = [text_card(f"카드{i}", f"내용{i}") for i in range(4)]
    sr = build_skill_response(ReplyPlan(text="마지막 안내", cards=cards))
    outputs = sr["template"]["outputs"]
    assert [next(iter(o)) for o in outputs] == ["textCard", "textCard", "simpleText"]
    tail = outputs[2]["simpleText"]["text"]
    assert "카드2" in tail and "카드3" in tail and "마지막 안내" in tail
    three = build_skill_response(ReplyPlan(text="", cards=cards[:3]))
    assert [next(iter(o)) for o in three["template"]["outputs"]] == ["textCard"] * 3


def test_validate_reports_card_field_and_button_problems() -> None:
    sr = {
        "version": "2.0",
        "template": {
            "outputs": [
                {"textCard": {"description": "제목 없음", "buttons": [{"label": "가", "action": "message"}]}},
                {"listCard": {"items": [{"title": "a"}], "buttons": [{"label": "전화", "action": "phone"}]}},
                {"simpleText": {"text": "x" * (SIMPLE_TEXT_HARD + 1)}},
                {"simpleText": {"text": "4번째"}},
            ],
            "quickReplies": [{"label": "열다섯자가넘는빠른답장라벨입니다", "action": "block"}],
        },
    }
    problems = "\n".join(validate_skill_response(sr))
    for expected in ["outputs: 4 given", "textCard.title: required", "buttons[0].messageText: required",
                     "listCard.header: required", "buttons[0].phoneNumber: required",
                     f"{SIMPLE_TEXT_HARD + 1} > {SIMPLE_TEXT_HARD}",
                     "quickReplies[0].label", "quickReplies[0].action", "quickReplies[0].messageText: required"]:
        assert expected in problems
    assert validate_skill_response({"version": "1.0", "template": {"outputs": [{"unknown": {}}]}}) != []
    assert validate_skill_response("nope") == ["skillResponse: must be an object"]  # type: ignore[arg-type]


def test_validate_item_and_commerce_cards() -> None:
    item = {"itemCard": {"title": "예약 확인", "description": "내역", "head": {"title": "예약"},
                         "itemList": [{"title": "좌석", "description": "A1 창가"}],
                         "buttons": [button_message(QR_HOME)]}}
    assert validate_skill_response({"version": "2.0", "template": {"outputs": [item]}}) == []
    bad_item = {"itemCard": {"itemList": [{"title": "일곱글자제목임"}], "buttons": [button_message(QR_HOME)]}}
    problems = "\n".join(validate_skill_response({"version": "2.0", "template": {"outputs": [bad_item]}}))
    assert "itemList[0].title: 7 > 6" in problems and "itemCard.title: required" in problems
    commerce = {"commerceCard": {"price": 24000, "currency": "won", "thumbnails": [{"imageUrl": IMG}],
                                 "buttons": [button_message("구매")]}}
    assert validate_skill_response({"version": "2.0", "template": {"outputs": [commerce]}}) == []
    bad = {"commerceCard": {"price": "24000", "currency": "usd", "thumbnails": [], "buttons": [button_message("x")]}}
    problems = "\n".join(validate_skill_response({"version": "2.0", "template": {"outputs": [bad]}}))
    assert "price" in problems and "currency" in problems and "thumbnails" in problems


# --- plain fallback & empty ----------------------------------------------------------------------------


def test_plain_fallback_of_list_card_keeps_header_and_every_item() -> None:
    items = [{"title": "A1", "description": "1층 창가"}, {"title": "A2", "description": "1층 안쪽"},
             {"title": "B1"}]
    sr = {"version": "2.0", "template": {
        "outputs": [list_card("오늘 빈자리", items, [button_message("좌석 예약")])],
        "quickReplies": quick_replies(["빈자리 조회", QR_HOME]),
    }}
    fb = plain_fallback(sr)
    assert all(list(o) == ["simpleText"] for o in fb["template"]["outputs"])
    text = "\n".join(texts_of(fb))
    for fragment in ["오늘 빈자리", "A1 - 1층 창가", "A2 - 1층 안쪽", "B1"]:
        assert fragment in text
    labels = [q["label"] for q in fb["template"]["quickReplies"]]
    assert labels == ["빈자리 조회", QR_HOME, "좌석 예약"]  # card button survives as a quick reply
    assert validate_skill_response(fb) == []
    assert plain_fallback(sr, quick_replies=[])["template"].get("quickReplies") is None


def test_plain_fallback_flattens_carousels_item_cards_and_links() -> None:
    header = {"title": "별관 안내", "description": "오늘 개방", "thumbnail": {"imageUrl": IMG}}
    car = carousel("basicCard", [basic_card("A1 좌석", "창가", IMG, [button_link("상세", "https://library.example.com/1")])],
                   header=header)
    item = {"itemCard": {"head": {"title": "예약 내역"}, "itemList": [{"title": "좌석", "description": "B1 열람실"}],
                         "itemListSummary": {"title": "이용 시간", "description": "3시간"}}}
    fb = plain_fallback({"version": "2.0", "template": {"outputs": [car, item]}})
    text = "\n".join(texts_of(fb))
    for fragment in ["별관 안내", "오늘 개방", "A1 좌석", "창가", "상세: https://library.example.com/1", "예약 내역",
                     "• 좌석: B1 열람실", "이용 시간: 3시간"]:
        assert fragment in text
    assert validate_skill_response(fb) == []


def test_empty_plan_yields_one_placeholder_bubble() -> None:
    sr = build_skill_response(ReplyPlan(text="  "))
    assert sr == {"version": "2.0", "template": {"outputs": [{"simpleText": {"text": EMPTY_TEXT}}]}}
    with_qr = build_skill_response(ReplyPlan(text="", quick_replies=[QR_HOME]))
    assert texts_of(with_qr) == [EMPTY_TEXT] and with_qr["template"]["quickReplies"][0]["label"] == QR_HOME
    assert plain_fallback({})["template"]["outputs"] == [{"simpleText": {"text": EMPTY_TEXT}}]


def test_payload_size_limit_is_checked_and_builder_output_stays_below_it() -> None:
    huge = {"version": "2.0", "template": {"outputs": [
        {"textCard": {"title": "t", "description": "d",
                      "buttons": [{"label": "링크", "action": "webLink", "webLinkUrl": "https://a.example.com/" + "x" * 31000}]}}
    ]}}
    assert any(p.startswith("payload:") for p in validate_skill_response(huge))
    header = {"title": "헤더", "description": "설명", "thumbnail": {"imageUrl": IMG}}
    worst = ReplyPlan(
        text="가" * 5000,
        quick_replies=[f"라벨{i}" * 5 for i in range(20)],
        cards=[carousel("basicCard", [basic_card("제" * 50, "설" * 230, IMG, [button_message("버튼" * 7)] * 3)
                                      for _ in range(10)], header=header)] * 2,
    )
    sr = build_skill_response(worst)
    assert validate_skill_response(sr) == []
    assert payload_bytes(sr) <= MAX_PAYLOAD_BYTES


@pytest.mark.parametrize(
    "plan",
    [
        ReplyPlan(text=MARKDOWN_40 * 3, quick_replies=["a"] * 30),
        ReplyPlan(text="", cards=[{"bogus": {}}, "not a dict", {"carousel": {"type": "nope"}}]),  # type: ignore[list-item]
        ReplyPlan(text="x", cards=[{"simpleText": {"text": "가" * 3000}}]),
        ReplyPlan(text="📚" * 2000, cards=[{"simpleImage": {"imageUrl": IMG, "altText": "좌석" * 40}}]),
    ],
)
def test_builder_output_always_validates(plan: ReplyPlan) -> None:
    sr = build_skill_response(plan)
    assert validate_skill_response(sr) == []
    assert 1 <= len(sr["template"]["outputs"]) <= MAX_OUTPUTS


def test_cards_after_text_puts_the_button_card_last_and_fallback_keeps_its_labels() -> None:
    card = text_card("확인해 주세요", "요청하신 분이 눌러 주세요.",
                     [button_message("확정", horizontal_pair=True), button_message("취소", horizontal_pair=True)],
                     layout="horizontal")
    plan = ReplyPlan(text="A1 좌석 예약을 확정할까요?", quick_replies=["확정", "취소"], cards=[card],
                     meta={"cards_after_text": True})
    sr = build_skill_response(plan)
    outputs = sr["template"]["outputs"]
    assert [list(o)[0] for o in outputs] == ["simpleText", "textCard"]
    assert validate_skill_response(sr) == []
    plain = plain_fallback(sr)  # -878 downgrade: the buttons survive as quick replies
    assert [q["label"] for q in plain["template"]["quickReplies"]] == ["확정", "취소"]
    assert all("simpleText" in o for o in plain["template"]["outputs"])


# ---------------------------------------------------------------------------------------------
# button cards (BUTTON_STYLE). In clients with limited button support in KakaoTalk 1:1 channel chat: template.quickReplies are
# accepted but not rendered; textCard message buttons are rendered and send their messageText.
# ---------------------------------------------------------------------------------------------

MENU5 = ["빈자리 조회", "좌석 예약", "내 예약", "이용 안내", QR_HOME]
PARA = "가" * 400  # one paragraph = one bubble at the soft limit


def _plan(text: str, labels: list[str], style: str = "both", *, channel: bool = True) -> ReplyPlan:
    from trusted_action_agent.agent.handler import attach_buttons
    from trusted_action_agent.interfaces import AgentSettings

    plan = ReplyPlan(text=text, quick_replies=list(labels))
    attach_buttons(plan, AgentSettings(button_style=style), channel_chat=channel)
    return plan


def _cards(sr: dict) -> list[dict]:
    return [o["textCard"] for o in sr["template"]["outputs"] if "textCard" in o]


def _buttons(sr: dict) -> list[list[str]]:
    return [[b["label"] for b in card["buttons"]] for card in _cards(sr)]


def _qrs(sr: dict) -> list[str]:
    return [q["label"] for q in sr["template"].get("quickReplies", [])]


def _kinds(sr: dict) -> list[str]:
    return [next(iter(o)) for o in sr["template"]["outputs"]]


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text)


@pytest.mark.parametrize("style, cards, qrs", [
    ("both", [MENU5[:3], MENU5[3:]], MENU5),
    ("card", [MENU5[:3], MENU5[3:]], []),
    ("quick", [], MENU5),
])
def test_button_styles_for_a_plain_answer_with_menu(style: str, cards: list, qrs: list) -> None:
    sr = build_skill_response(_plan("무엇을 도와드릴까요?", MENU5, style))
    assert validate_skill_response(sr) == []
    assert _kinds(sr) == ["simpleText"] + ["textCard"] * len(cards)  # answer first, buttons after
    assert _buttons(sr) == cards and _qrs(sr) == qrs
    for card in _cards(sr):
        assert card["buttonLayout"] == "vertical" and len(card["buttons"]) <= 3
        assert all(b["action"] == "message" and b["messageText"] == b["label"] for b in card["buttons"])


def test_menu_cards_use_the_editable_wording() -> None:
    from trusted_action_agent.agent import prompts

    first, second = _cards(build_skill_response(_plan("메뉴예요.", MENU5)))
    assert (first["title"], first["description"]) == (prompts.BUTTON_CARD_TITLE, prompts.BUTTON_CARD_DESC)
    assert (second["title"], second["description"]) == (prompts.BUTTON_CARD_MORE_TITLE, prompts.BUTTON_CARD_MORE_DESC)


def test_button_card_wording_is_short_plain_and_audience_neutral() -> None:
    from trusted_action_agent.agent import prompts
    from trusted_action_agent.interfaces import CARD_TITLE_MAX, TEXT_CARD_DESC_MAX_CAROUSEL

    for title in (prompts.CONFIRM_CARD_TITLE, prompts.BUTTON_CARD_TITLE, prompts.BUTTON_CARD_MORE_TITLE):
        assert 0 < ulen(title) <= CARD_TITLE_MAX and strip_markdown(title) == title
    for desc in (prompts.CONFIRM_CARD_DESC, prompts.CONFIRM_CARD_DESC_GROUP, prompts.BUTTON_CARD_DESC,
                 prompts.BUTTON_CARD_MORE_DESC):
        assert 0 < ulen(desc) <= TEXT_CARD_DESC_MAX_CAROUSEL and strip_markdown(desc) == desc
        assert not any(word in desc for word in ("고객", "회원", "이용자"))  # audience-neutral wording


@pytest.mark.parametrize(("name", "expected"), [
    ("업무도우미", "버튼을 누르거나 @업무도우미와 함께 입력해 주세요."),
    ("별관봇", "버튼을 누르거나 @별관봇과 함께 입력해 주세요."),
    ("@본관", "버튼을 누르거나 @본관과 함께 입력해 주세요."),
    ("runtime", "버튼을 누르거나 @runtime과 함께 입력해 주세요."),
    ("", "버튼을 누르거나 직접 입력해 주세요."),
    (None, "버튼을 누르거나 직접 입력해 주세요."),
])
def test_group_button_card_desc_names_the_bot_with_the_right_particle(name: str | None, expected: str) -> None:
    from trusted_action_agent.agent import prompts

    assert prompts.button_card_desc(name, group=True) == expected
    assert prompts.button_card_desc(name, group=False) == prompts.BUTTON_CARD_DESC  # 1:1 never changes


def test_group_button_card_desc_fits_the_card_even_with_the_longest_name() -> None:
    from trusted_action_agent.agent import prompts
    from trusted_action_agent.interfaces import TEXT_CARD_DESC_MAX_CAROUSEL

    desc = prompts.button_card_desc("가" * 20, group=True)  # BOT_MENTION_NAME is at most 20 chars
    assert ulen(desc) <= TEXT_CARD_DESC_MAX_CAROUSEL and strip_markdown(desc) == desc
    assert not any(word in desc for word in ("고객", "회원", "이용자"))


@pytest.mark.parametrize("channel", [True, False])
def test_group_room_menu_card_description_reaches_the_skill_response(channel: bool) -> None:
    from trusted_action_agent.agent import prompts
    from trusted_action_agent.agent.handler import attach_buttons
    from trusted_action_agent.interfaces import AgentSettings

    plan = ReplyPlan(text="메뉴예요.", quick_replies=list(MENU5))
    attach_buttons(plan, AgentSettings(button_style="both", bot_mention_name="업무도우미"), channel_chat=channel,
                   group=not channel)
    first, second = _cards(build_skill_response(plan))
    assert first["description"] == (prompts.BUTTON_CARD_DESC if channel
                                    else "버튼을 누르거나 @업무도우미와 함께 입력해 주세요.")
    assert second["description"] == prompts.BUTTON_CARD_MORE_DESC


@pytest.mark.parametrize("channel", [True, False])
@pytest.mark.parametrize("style", ["both", "card"])
def test_confirm_prompt_gets_one_horizontal_card_in_every_chat_type(style: str, channel: bool) -> None:
    from trusted_action_agent.agent import prompts

    summary = "A1 좌석, 오늘 14시부터 2시간, 제1열람실\n\n진행하려면 [확정], 그만두려면 [취소]를 눌러 주세요."
    sr = build_skill_response(_plan(summary, [QR_CONFIRM, QR_CANCEL], style, channel=channel))
    assert validate_skill_response(sr) == []
    assert _kinds(sr) == ["simpleText", "textCard"]
    (card,) = _cards(sr)
    assert card["buttonLayout"] == "horizontal" and _buttons(sr) == [[QR_CONFIRM, QR_CANCEL]]
    assert all(ulen(b["label"]) <= 8 for b in card["buttons"])
    assert card["title"] == prompts.CONFIRM_CARD_TITLE
    assert card["description"] == (prompts.CONFIRM_CARD_DESC if channel else prompts.CONFIRM_CARD_DESC_GROUP)
    assert "A1 좌석" in texts_of(sr)[0]
    assert "A1" not in card["title"] + card["description"]  # the summary is not repeated on the card
    assert _qrs(sr) == ([] if style == "card" else [QR_CONFIRM, QR_CANCEL])


def test_unknown_prompt_has_the_confirm_card_but_no_lone_home_card() -> None:
    sr = build_skill_response(_plan("처리됐는지 확인하지 못했어요.", [QR_CONFIRM, QR_CANCEL, QR_HOME]))
    assert _buttons(sr) == [[QR_CONFIRM, QR_CANCEL]] and _qrs(sr) == [QR_CONFIRM, QR_CANCEL, QR_HOME]


def test_answer_while_pending_gets_confirm_card_then_suggestions() -> None:
    labels = [QR_CONFIRM, QR_CANCEL, "이용 안내", "빈자리 조회", "운영 시간", QR_HOME]
    sr = build_skill_response(_plan("네, 예약은 두 시간 동안 유지돼요.", labels))
    # 1 text + the confirm card leave one slot: 3 suggestions, 처음으로 is dropped first
    assert _kinds(sr) == ["simpleText", "textCard", "textCard"]
    assert _buttons(sr) == [[QR_CONFIRM, QR_CANCEL], ["이용 안내", "빈자리 조회", "운영 시간"]]


@pytest.mark.parametrize("labels, layout", [
    (["a1", "a2", "a3", "a4", QR_HOME], [["a1", "a2", "a3"], ["a4", QR_HOME]]),
    (["a1", "a2", "a3", "a4", "a5", QR_HOME], [["a1", "a2", "a3"], ["a4", "a5", QR_HOME]]),
    (["a1", "a2", "a3", QR_HOME], [["a1", "a2", "a3"]]),  # a lone 처음으로 never opens a second card
    (["a1", "a2", "a3", "a4", "a5", "a6", QR_HOME], [["a1", "a2", "a3"], ["a4", "a5", "a6"]]),
    (["a1", "a2", QR_HOME], [["a1", "a2", QR_HOME]]),
])
def test_more_than_three_labels_use_a_second_card(labels: list[str], layout: list[list[str]]) -> None:
    sr = build_skill_response(_plan("짧은 답이에요.", labels))
    assert validate_skill_response(sr) == [] and _buttons(sr) == layout
    assert len(sr["template"]["outputs"]) <= MAX_OUTPUTS


def test_three_suggestions_get_one_card_and_home_stays_a_quick_reply() -> None:
    """3 [QR:] labels + 처음으로 used to render as 2+2 cards, i.e. two titles and two
    instruction lines under every answer (read as a duplicated footer)."""
    from trusted_action_agent.agent import prompts

    sr = build_skill_response(_plan("짧은 답이에요.", ["a1", "a2", "a3", QR_HOME]))
    assert len(_cards(sr)) == 1 and prompts.BUTTON_CARD_MORE_TITLE not in json.dumps(sr, ensure_ascii=False)
    assert QR_HOME in _qrs(sr)  # still one tap away where quick replies render, and it can be typed


def test_answer_with_five_suggested_labels() -> None:
    labels = ["1층 보기", "2층 보기", "빈자리 조회", "이용 안내", "좌석 예약", QR_HOME]
    sr = build_skill_response(_plan("열람실 층을 골라 주세요.", labels))
    assert _kinds(sr) == ["simpleText", "textCard", "textCard"]
    assert _buttons(sr) == [labels[:3], labels[3:]]
    assert _qrs(sr) == labels


def test_more_labels_than_two_cards_hold_drop_home_then_the_tail() -> None:
    labels = [f"선택{i}" for i in range(1, 9)] + [QR_HOME]
    sr = build_skill_response(_plan("골라 주세요.", labels))
    assert _buttons(sr) == [["선택1", "선택2", "선택3"], ["선택4", "선택5", "선택6"]]


def test_labels_over_the_button_limit_are_dropped_not_clipped() -> None:
    long_label = "아주아주긴라벨이라서열네자를넘어요"
    fits = "열네자딱맞는라벨이에요요요요"
    assert ulen(long_label) > 14 and ulen(fits) == 14
    sr = build_skill_response(_plan("골라 주세요.", ["빈자리 조회", long_label, fits, QR_HOME]))
    flat = [label for row in _buttons(sr) for label in row]
    assert flat == ["빈자리 조회", fits, QR_HOME]
    assert not any(label.startswith("아주아주") for label in flat)  # never a clipped routing key
    assert validate_skill_response(sr) == []


def test_horizontal_group_drops_labels_over_eight() -> None:
    from trusted_action_agent.kakao.skill import button_cards

    group = {"labels": [QR_CONFIRM, "아홉글자짜리라벨임"], "layout": "horizontal", "title": "t", "description": "d"}
    (card,) = button_cards(group, 1)
    assert [b["label"] for b in card["textCard"]["buttons"]] == [QR_CONFIRM]
    assert button_cards(group, 0) == []


def test_broken_wording_skips_the_card_but_never_the_text() -> None:
    plan = ReplyPlan(text="답이에요.", quick_replies=MENU5,
                     meta={"button_style": "card", "button_cards": [{"labels": MENU5, "title": "", "description": ""}]})
    sr = build_skill_response(plan)
    assert validate_skill_response(sr) == [] and _kinds(sr) == ["simpleText"] and texts_of(sr) == ["답이에요."]


@pytest.mark.parametrize("paragraphs, layout, line", [
    (1, [MENU5[:3], MENU5[3:]], ""),    # 1 bubble + 2 cards
    (2, [MENU5[:3]], ""),               # 2 bubbles + 1 card; 이용 안내 and 처음으로 dropped
    # 3 bubbles even at 500: no room for a card, the labels (not 처음으로) become a typeable text line
    (3, [], "[빈자리 조회] [좌석 예약] [내 예약] [이용 안내]"),
])
def test_outputs_budget_never_drops_answer_text(paragraphs: int, layout: list[list[str]], line: str) -> None:
    text = "\n\n".join(f"{i}번째 문단 " + PARA for i in range(paragraphs))
    sr = build_skill_response(_plan(text, MENU5))
    assert validate_skill_response(sr) == []
    assert len(sr["template"]["outputs"]) <= MAX_OUTPUTS
    assert _buttons(sr) == layout
    texts = texts_of(sr)
    assert len(texts) == paragraphs and all(ulen(t) <= SIMPLE_TEXT_SOFT for t in texts)  # nothing folded
    assert _squash("".join(texts)) == _squash(text + line)  # nothing lost
    assert texts[-1].endswith(f"\n\n{line}" if line else PARA)
    assert _qrs(sr) == MENU5  # both: the quick replies stay


def test_required_confirm_card_squeezes_text_into_fewer_bubbles_without_loss() -> None:
    text = "가" * (2 * SIMPLE_TEXT_SOFT + 10)  # 3 bubbles at soft, 2 at hard
    assert len(split_text(text, max_parts=99)) == 3
    assert len(split_text(text, soft=SIMPLE_TEXT_HARD, max_parts=99)) == 2
    sr = build_skill_response(_plan(text, [QR_CONFIRM, QR_CANCEL, "빈자리 조회", QR_HOME]))
    assert validate_skill_response(sr) == []
    assert _kinds(sr) == ["simpleText", "simpleText", "textCard"]
    assert _buttons(sr) == [[QR_CONFIRM, QR_CANCEL]]  # the optional suggestions yield (to a text line)
    joined = "".join(texts_of(sr))
    assert _squash(joined) == _squash(text + "[빈자리 조회]") and OVERFLOW_MARKER not in joined
    assert texts_of(sr)[-1].endswith("\n\n[빈자리 조회]")


@pytest.mark.parametrize("style", ["both", "card"])
def test_confirm_card_yields_to_a_very_long_answer_and_quick_replies_stay(style: str) -> None:
    text = "\n\n".join(f"{i}번 " + PARA for i in range(3))  # needs all 3 bubbles at hard
    assert 2 * SIMPLE_TEXT_HARD < ulen(text) <= MAX_OUTPUTS * SIMPLE_TEXT_HARD
    sr = build_skill_response(_plan(text, [QR_CONFIRM, QR_CANCEL], style))
    assert validate_skill_response(sr) == []
    assert _kinds(sr) == ["simpleText"] * 3 and _cards(sr) == []
    assert _qrs(sr) == [QR_CONFIRM, QR_CANCEL]  # even with card style: the only way left to answer
    assert OVERFLOW_MARKER not in "".join(texts_of(sr))


def _long_analysis() -> str:
    """Preserve paragraphs when packing the response."""
    intro = "열람실 좌석을 조회했어요. 목록에는 앞의 항목부터 보여 드려요."
    rooms = [(f"{floor}층 {wing} 열람실", count, total) for (floor, wing, count, total) in (
        (1, "동쪽", 4, 12), (1, "서쪽", 3, 18), (2, "동쪽", 7, 15), (2, "서쪽", 5, 24),
        (3, "동쪽", 2, 16), (3, "서쪽", 8, 20), (4, "동쪽", 1, 14), (4, "서쪽", 6, 19),
    )]
    status = "현황\n" + "\n".join(
        f"• {name}: 전체 {total}석 중 {count}석을 예약할 수 있어요. 좌석 상태를 다시 확인해 주세요."
        for name, count, total in rooms
    )
    plan = "이용 안내\n" + "\n".join(
        f"• {name}에서 좌석을 골라 주세요. 내역에는 좌석 번호와 이용 시간, 예약 상태를 확인할 수 있어요."
        for name, _, _ in rooms[:7]
    )
    return "\n\n".join([intro, status, plan + "\n\n문의 사항\n• 좌석 이용 시간\n• 예약 변경 절차"])


@pytest.mark.parametrize("style", ["both", "card"])
def test_long_answer_is_resplit_at_500_so_the_menu_card_keeps_its_slot(style: str) -> None:
    """now 3 bubbles at 480, so resplit to keep the menu card,
    the only visible buttons in 1:1 chat (quick replies are not rendered there)."""
    text = _long_analysis()
    assert len(split_text(text, soft=SIMPLE_TEXT_SOFT, max_parts=99)) == 3
    assert len(split_text(text, soft=SIMPLE_TEXT_FOLD, max_parts=99)) == 2
    labels = ["나머지 보기", "내 예약 조회", "좌석 목록", QR_HOME]
    sr = build_skill_response(_plan(text, labels, style))
    assert validate_skill_response(sr) == []
    assert _kinds(sr) == ["simpleText", "simpleText", "textCard"]
    assert _buttons(sr) == [labels[:3]]
    texts = texts_of(sr)
    assert all(ulen(t) <= SIMPLE_TEXT_FOLD for t in texts)  # shown whole, nothing behind "전체 보기"
    assert _squash("".join(texts)) == _squash(text)
    assert _qrs(sr) == ([] if style == "card" else labels)


@pytest.mark.parametrize("style", ["both", "card"])
def test_answer_too_long_for_any_card_keeps_the_choices_as_a_text_line(style: str) -> None:
    text = "\n\n".join(f"{i}번째 문단 " + PARA for i in range(3))  # 3 bubbles even at 500
    labels = ["나머지 보기", "운영 일정 보기", "이용 안내", QR_HOME]
    sr = build_skill_response(_plan(text, labels, style))
    assert validate_skill_response(sr) == [] and _cards(sr) == []
    texts = texts_of(sr)
    line = "[나머지 보기] [운영 일정 보기] [이용 안내]"  # 처음으로 can always be typed
    assert len(texts) == 3 and texts[-1].endswith("\n\n" + line)
    assert all(ulen(t) <= SIMPLE_TEXT_SOFT for t in texts)
    assert _squash("".join(texts)) == _squash(text + line)
    assert _qrs(sr) == ([] if style == "card" else labels)
    # A clipped answer has no room left: the line never pushes a bubble past hard.
    huge = build_skill_response(_plan("가" * 5000, labels, style))
    assert validate_skill_response(huge) == [] and texts_of(huge)[-1].endswith(OVERFLOW_MARKER)


@pytest.mark.parametrize("last, line", [
    (480, "[나머지 보기]"),  # only the labels that still fit before the 500 fold
    (498, ""),  # not even one fits within hard; keep the body intact and omit optional labels
])
def test_label_line_stays_before_the_fold_when_it_can(last: int, line: str) -> None:
    text = "\n\n".join([f"0번째 문단 {PARA}", f"1번째 문단 {PARA}", "나" * last])
    sr = build_skill_response(_plan(text, ["나머지 보기", "운영 일정 보기", "이용 안내", QR_HOME]))
    texts = texts_of(sr)
    assert validate_skill_response(sr) == [] and _cards(sr) == [] and len(texts) == 3
    assert texts[-1] == "나" * last + ("\n\n" + line if line else "")


def test_label_line_drops_labels_from_the_end_to_fit() -> None:
    from trusted_action_agent.kakao.skill import _labels_line

    labels = ["좌석 보기", "예약하기", "예약 조회"]
    assert _labels_line(labels, 100) == "[좌석 보기] [예약하기] [예약 조회]"
    assert _labels_line(labels, 14) == "[좌석 보기] [예약하기]"
    assert _labels_line(labels, 6) == "" and _labels_line([], 100) == ""


def test_card_style_without_buttons_sends_no_quick_replies() -> None:
    sr = build_skill_response(_plan("잠시 뒤 다시 시도해 주세요.", [QR_HOME], "card"))
    assert _kinds(sr) == ["simpleText"] and "quickReplies" not in sr["template"]


def test_plan_without_button_meta_keeps_the_old_shape() -> None:
    sr = build_skill_response(ReplyPlan(text="안녕하세요.", quick_replies=MENU5))
    assert _kinds(sr) == ["simpleText"] and _qrs(sr) == MENU5


def test_attach_buttons_is_idempotent() -> None:
    from trusted_action_agent.agent.handler import attach_buttons
    from trusted_action_agent.interfaces import AgentSettings

    plan = _plan("안녕하세요.", MENU5, "card")
    before = json.dumps(plan.meta, ensure_ascii=False)
    attach_buttons(plan, AgentSettings(button_style="both"), channel_chat=True)  # e.g. the dispatcher again
    assert json.dumps(plan.meta, ensure_ascii=False) == before


@pytest.mark.parametrize("labels", [MENU5, [QR_CONFIRM, QR_CANCEL], [QR_CONFIRM, QR_CANCEL, "이용 안내", QR_HOME]])
@pytest.mark.parametrize("style", ["both", "card"])
def test_plain_fallback_of_button_cards_keeps_every_choice_visible(style: str, labels: list[str]) -> None:
    """-878 downgrade: SimpleText only, the button labels as quick replies AND as a typeable text line
    (quick replies are not rendered in 1:1 channel chat)."""
    sr = build_skill_response(_plan("확인해 주세요.", labels, style))
    plain = plain_fallback(sr)
    assert validate_skill_response(plain) == []
    assert all(set(o) == {"simpleText"} for o in plain["template"]["outputs"])
    text = "\n".join(texts_of(plain))
    assert text.startswith("확인해 주세요.")
    for row in _buttons(sr):
        assert " ".join(f"[{label}]" for label in row) in text
    assert set(_qrs(plain)) >= {label for row in _buttons(sr) for label in row}
