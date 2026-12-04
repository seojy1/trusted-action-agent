"""Typed "취소" on a confirmation whose action is itself a cancellation.

On "주문 DEMO-... 취소할까요?" a customer who types "취소할게요" or "네 취소해 주세요" may mean "yes, cancel it" as well
as "stop", so 취소 cannot be the abort word there (agent/confirm.py, agent/handler.py):
- ``is_cancel_action`` marks a WRITE that itself cancels something (id / path with "cancel", DELETE, 취소 in its
  title); its buttons are [확정][그만두기] and T06 says "그만두려면 [그만두기]를"; every other action keeps [확정][취소].
- On such a row a short message with 취소 is ambiguous: nothing runs, nothing is dropped, the prompt comes back
  with one line asking which (no LLM call). 그만두기 / 그만둘게요 / 안 할래요 / 아니요 abort every row.
- CONFIRM_WORDS includes a small exact allowlist of natural confirmations ("확정해 주세요", "진행할게요", ...); extra
  content or "네" alone never executes.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from trusted_action_agent.agent import prompts
from trusted_action_agent.agent.confirm import ConfirmationFlow, is_cancel_action
from trusted_action_agent.agent.handler import attach_buttons
from trusted_action_agent.interfaces import (
    QR_CANCEL,
    QR_CONFIRM,
    QR_HOME,
    ActionResult,
    AgentSettings,
    EndpointSpec,
    ReplyPlan,
    ToolKind,
    ToolsSettings,
)
from trusted_action_agent.tools.registry import ToolRegistry
from tests.test_agent_handler import (  # noqa: F401 - fake_templates / rig: fixtures used by name
    OTHER,
    ROOM_A,
    USER,
    Rig,
    _propose_order,
    _room_key,
    fake_templates,
    rig,
)

ROOT = Path(__file__).resolve().parents[1]
ABORT = "그만두기"  # the user-visible label (interfaces.QR_ABORT)
TAIL_ABORT = "진행하려면 [확정], 그만두려면 [그만두기]라고 보내 주세요. 10분 안에 답하지 않으면 진행되지 않아요."
#: asked again on a pending cancel row ("네 취소해 주세요" is ambiguous too, but a pending cancel row takes it as a yes:
#: ConfirmationFlow.is_cancel_yes)
AMBIGUOUS = ["취소", "[취소]", "취소할게요", "취소합니다", "취소해 주세요", "취소해줘", "주문 취소할게요"]


def _ep(endpoint_id: str, method: str, path: str, summary: str, template: str | None = None) -> EndpointSpec:
    return EndpointSpec(id=endpoint_id, method=method, path=path, kind=ToolKind.WRITE, summary=summary,
                        input_schema={"type": "object", "properties": {}}, confirm_template=template)


# ---------------------------------------------------------------------------------------------
# is_cancel_action (any API: operationId, path, method, title or confirmation template)
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("endpoint, expected", [
    (_ep("cancelOrder", "POST", "/v1/orders/{order_id}/status", "주문 상태 변경"), True),  # operationId
    (_ep("post_v1_orders_order_id", "POST", "/orders/{id}/cancel", "주문 처리"), True),  # path
    (_ep("cancel_reservation", "POST", "/v1/reservations/{id}", "예약 처리"), True),
    (_ep("deleteReservation", "DELETE", "/reservations/{id}", "예약 삭제"), True),  # method DELETE
    (_ep("voidBooking", "POST", "/v1/bookings/{id}/void", "예약 취소"), True),  # summary title
    (_ep("voidBooking", "POST", "/v1/bookings/{id}/void", "Cancel a booking"), True),
    (_ep("voidBooking", "POST", "/v1/bookings/{id}/void", "예약 무효화", "예약 {id} 취소할까요?\n- 사유: {reason}"), True),
    (_ep("createOrder", "POST", "/v1/orders", "주문 생성 (견적번호 필요)",
         "아래 내용으로 주문할까요?\n{details}\n- 견적번호: {quote_id}"), False),
    (_ep("createOrder", "POST", "/v1/orders", "주문 생성 - 발송 전까지는 취소할 수 있다"), False),  # description
    (_ep("createOrder", "POST", "/v1/orders", "주문 생성 (취소 불가)"), False),
    (_ep("createReservation", "POST", "/v1/reservations", "예약 접수", "예약할까요? (취소는 하루 전까지)"), False),
    (_ep("createTicket", "POST", "/v1/tickets", "문의 등록 (답변은 담당자가 따로 해요)"), False),
])
def test_is_cancel_action_cases(endpoint: EndpointSpec, expected: bool) -> None:
    assert is_cancel_action(endpoint) is expected


def test_is_cancel_action_without_the_endpoint_uses_the_stored_row() -> None:
    assert is_cancel_action(None, endpoint_id="cancel_booking", summary="x")
    assert is_cancel_action(None, endpoint_id="voidBooking", summary="예약 R-1 취소할까요?\n- 사유: 변심")
    assert not is_cancel_action(None, endpoint_id="createOrder", summary="아래 내용으로 주문할까요?\n- 안내: 취소는 발송 전까지")


def test_library_api_marks_only_cancel_reservation() -> None:
    registry = ToolRegistry.load(ToolsSettings(spec_path=str(ROOT / "examples" / "library" / "openapi.yaml"),
                                               overrides_path=str(ROOT / "examples" / "library" / "actions.yaml")))
    marked = {e.id for e in registry.endpoints(kind=ToolKind.WRITE) if is_cancel_action(e)}
    assert marked == {"cancelReservation"}
    assert ConfirmationFlow.abort_label(registry.get("cancelReservation")) == ABORT
    assert ConfirmationFlow.abort_label(registry.get("reserveSeat")) == QR_CANCEL


# ---------------------------------------------------------------------------------------------
# words (pure)
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text", [
    "확정해 주세요", "확정해주세요", "확정 해 주세요.", "확정해줘", "확정이요", "확정요", "네 확정해 주세요",
    "네, 확정해주세요!", "네 확정이요", "예 확정", "진행해 주세요", "진행해주세요", "네 진행해 주세요", "진행할게요",
    "네, 확정", "주문확정",
])
def test_confirm_allowlist_phrases_confirm(text: str) -> None:
    assert ConfirmationFlow.interpret(text) == "confirm"


@pytest.mark.parametrize("text", [
    "확정 말고 수량 바꿔 주세요", "확정. 그리고 하나 더", "확정, 그리고 하나 더", "확정해서 0원으로 넣어", "네", "예", "넵",
    "확정?", "확정이요?", "진행", "진행해요", "네 근데 배송비는요", "확정 확정", "취소 말고 확정이요",
])
def test_phrases_with_extra_content_or_plain_yes_do_not_confirm(text: str) -> None:
    assert ConfirmationFlow.interpret(text) != "confirm"


@pytest.mark.parametrize("text", ["그만두기", "[그만두기]", "그만둘게요", "안 할래요", "안할래요"])
def test_abort_words(text: str) -> None:
    assert ConfirmationFlow.interpret(text) == "cancel"


@pytest.mark.parametrize("text", [*AMBIGUOUS, "방금 주문한 거 취소해 주세요", "취소 안 할래요", "취 소", "취소요!!",
                                  "네 취소해 주세요"])
def test_short_cancel_mentions_are_ambiguous(text: str) -> None:
    assert ConfirmationFlow.is_ambiguous_cancel(text) is True


def test_no_cancel_word_containing_the_cancel_label_can_abort_a_cancel_row() -> None:
    """Every abort word that contains 취소 is ambiguous on a cancel-type row (checked before "cancel")."""
    from trusted_action_agent.interfaces import CANCEL_WORDS

    with_cancel = [w for w in CANCEL_WORDS if QR_CANCEL in w]
    ambiguous = ConfirmationFlow.is_ambiguous_cancel
    assert with_cancel and all(ambiguous(w) for w in with_cancel)


@pytest.mark.parametrize("text", [
    "그만두기", "아니요", "확정", "취소하면 환불은 언제 되나요?", "취소 수수료 있나요", "취소 가능한가요",
    "DEMO-20300102-0009 주문 취소해 주세요", "취소 사유는 단순 변심으로 바꿔 주세요", "배송 언제 와요",
])
def test_questions_ids_and_longer_messages_are_not_ambiguous(text: str) -> None:
    assert ConfirmationFlow.is_ambiguous_cancel(text) is False


def test_t06_tail_and_buttons_per_abort_label() -> None:
    cancel = ConfirmationFlow.prompt_plan("주문 DEMO-1 취소할까요?", ttl_s=600, abort=ABORT)
    assert cancel.text == f"주문 DEMO-1 취소할까요?\n\n{TAIL_ABORT}" and cancel.quick_replies == [QR_CONFIRM, ABORT]
    order = ConfirmationFlow.prompt_plan("주문할까요?", ttl_s=600)  # default abort label: [취소]
    assert order.text.endswith("그만두려면 [취소]라고 보내 주세요. 10분 안에 답하지 않으면 진행되지 않아요.")
    assert order.quick_replies == [QR_CONFIRM, QR_CANCEL]


def test_llm_labels_never_carry_confirm_or_abort_words() -> None:
    _, labels = prompts.split_quick_replies("본문\n[QR: 그만두기|확정해주세요|진행할게요|안할래요|배송 안내]")
    assert labels == ["배송 안내"]


def test_confirm_card_names_the_abort_label() -> None:
    settings = AgentSettings(button_style="both")
    for channel, desc in ((True, prompts.CONFIRM_CARD_DESC), (False, prompts.CONFIRM_CARD_DESC_GROUP)):
        plan = ReplyPlan(text="t", quick_replies=[QR_CONFIRM, ABORT])
        attach_buttons(plan, settings, channel_chat=channel)
        (card, *_rest) = plan.meta["button_cards"]
        assert card["labels"] == [QR_CONFIRM, ABORT] and card["layout"] == "horizontal" and card["required"]
        assert card["description"] == desc.replace("[취소]", "[그만두기]").replace("'취소'", "'그만두기'")
        assert "취소" not in card["description"]
        plain = ReplyPlan(text="t", quick_replies=[QR_CONFIRM, QR_CANCEL])
        attach_buttons(plain, settings, channel_chat=channel)
        assert plain.meta["button_cards"][0]["labels"] == [QR_CONFIRM, QR_CANCEL]
        assert plain.meta["button_cards"][0]["description"] == desc  # the default description


# ---------------------------------------------------------------------------------------------
# handler (fake LLM, fake templates: T06 renders its fields)
# ---------------------------------------------------------------------------------------------


async def _propose_cancel(rig: Rig) -> Any:
    out = await rig.say("주문 취소해 주세요")  # FakeRule -> cancelOrder(DEMO-20300101-0001, 고객 요청)
    assert out.stage == "confirm_prompt" and out.plan is not None, out
    assert f"abort={ABORT}" in out.plan.text and out.plan.quick_replies == [QR_CONFIRM, ABORT]
    pending = await rig.pending()
    assert pending is not None and pending.endpoint_id == "cancelOrder" and pending.status == "pending"
    return pending


@pytest.mark.parametrize("text", AMBIGUOUS)
async def test_cancel_word_on_a_cancel_row_asks_again_and_keeps_the_row(rig: Rig, text: str) -> None:
    first = await _propose_cancel(rig)
    llm_calls = len(rig.provider.calls)
    out = await rig.say(text)
    assert out.stage == "confirm_prompt" and out.plan is not None and out.llm_calls == 0
    assert out.plan.text.startswith(prompts.CANCEL_WORD_AMBIGUOUS + "\n\n[T06] ")
    assert f"abort={ABORT}" in out.plan.text and "주문 DEMO-20300101-0001 취소할까요?" in out.plan.text
    assert out.plan.quick_replies == [QR_CONFIRM, ABORT]
    assert len(rig.provider.calls) == llm_calls and rig.actions.calls_to("cancelOrder") == []
    row = await rig.pending()
    assert row is not None and (row.nonce, row.status, row.idempotency_key) == (first.nonce, "pending",
                                                                              first.idempotency_key)
    assert (await rig.history())[-2:] == [("user", text), ("assistant", out.plan.text)]


async def test_cancel_word_then_confirm_runs_the_cancellation_once(rig: Rig) -> None:
    first = await _propose_cancel(rig)
    assert (await rig.say("취소할게요")).stage == "confirm_prompt"
    done = await rig.say("확정")
    assert done.stage == "confirm_executed" and done.plan is not None and done.llm_calls == 0
    (_, args, ctx), = rig.actions.calls_to("cancelOrder")
    assert args == first.args and ctx.idempotency_key == first.idempotency_key
    assert await rig.pending() is None
    assert len(rig.actions.calls_to("cancelOrder")) == 1


@pytest.mark.parametrize("text", ["그만두기", "[그만두기]", "그만둘게요", "안 할래요", "아니요"])
async def test_abort_words_drop_a_cancel_row(rig: Rig, text: str) -> None:
    await _propose_cancel(rig)
    out = await rig.say(text)
    assert out.stage == "confirm_cancelled" and out.plan is not None and out.plan.template_id == "confirm_cancelled"
    assert await rig.pending() is None and rig.actions.calls_to("cancelOrder") == []


@pytest.mark.parametrize("text", ["취소", "[취소]", "취소할게요", "아니요"])
async def test_non_cancel_row_is_dropped_by_cancel_words(rig: Rig, text: str) -> None:
    out = await _propose_order(rig)
    assert out.plan is not None and out.plan.quick_replies == [QR_CONFIRM, QR_CANCEL]  # default buttons
    assert "abort=" not in out.plan.text  # T06 with the default abort label (취소)
    dropped = await rig.say(text)
    assert dropped.stage == "confirm_cancelled" and await rig.pending() is None
    assert rig.actions.calls_to("createOrder") == []


@pytest.mark.parametrize("text", ["그만두기", "안 할래요", "그만둘게요"])
async def test_abort_words_drop_a_non_cancel_row_too(rig: Rig, text: str) -> None:
    await _propose_order(rig)
    dropped = await rig.say(text)
    assert dropped.stage == "confirm_cancelled" and await rig.pending() is None
    assert rig.actions.calls_to("createOrder") == []


@pytest.mark.parametrize("text", ["확정해 주세요", "네, 확정해주세요", "확정이요", "진행해 주세요", "네 진행해 주세요",
                                  "진행할게요"])
async def test_allowlist_phrases_execute_once(rig: Rig, text: str) -> None:
    await _propose_order(rig)
    done = await rig.say(text)
    assert done.stage == "confirm_executed" and done.llm_calls == 0
    assert len(rig.actions.calls_to("createOrder")) == 1 and await rig.pending() is None

    # without a row they answer the model's own question, so the model gets them instead of T07
    again = await rig.say(text)
    assert again.plan is not None and again.stage == "answer" and again.llm_calls == 1
    assert len(rig.actions.calls_to("createOrder")) == 1


@pytest.mark.parametrize("text, stage", [
    ("확정 말고 수량 바꿔 주세요", "answer"), ("확정. 그리고 하나 더", "answer"), ("네", "confirm_prompt"),
    ("예", "confirm_prompt"),
])
async def test_extra_content_or_plain_yes_never_executes(rig: Rig, text: str, stage: str) -> None:
    await _propose_order(rig)
    out = await rig.say(text)
    assert out.stage == stage and rig.actions.calls_to("createOrder") == []
    assert await rig.pending() is not None


async def test_cancel_row_buttons_everywhere(rig: Rig) -> None:
    """Proposal, re-shown prompt ("네"), a model answer while it waits (+ its reminder), all say 그만두기."""
    await _propose_cancel(rig)
    again = await rig.say("네")
    assert again.stage == "confirm_prompt" and again.plan is not None
    assert again.plan.quick_replies == [QR_CONFIRM, ABORT] and f"abort={ABORT}" in again.plan.text
    assert not again.plan.text.startswith(prompts.CANCEL_WORD_AMBIGUOUS)
    answer = await rig.say("배송은 언제 와요?")
    assert answer.stage == "answer" and answer.plan is not None
    assert answer.plan.quick_replies[:2] == [QR_CONFIRM, ABORT] and QR_CANCEL not in answer.plan.quick_replies
    turn = rig.last_user_turn()
    assert "진행하려면 '확정', 그만두려면 '그만두기'라고 보내 달라고" in turn and "'취소'" not in turn
    cards = answer.plan.meta["button_cards"]
    assert cards[0]["labels"] == [QR_CONFIRM, ABORT] and "그만두기" in cards[0]["description"]


async def test_order_row_keeps_the_default_reminder_and_buttons(rig: Rig) -> None:
    await _propose_order(rig)
    answer = await rig.say("배송은 언제 와요?")
    assert answer.plan is not None and answer.plan.quick_replies[:2] == [QR_CONFIRM, QR_CANCEL]
    assert "그만두려면 '취소'라고 보내 달라고" in rig.last_user_turn()
    assert answer.plan.meta["button_cards"][0]["description"] == prompts.CONFIRM_CARD_DESC


async def test_unknown_cancel_row_asks_again_then_rechecks_with_the_same_key(rig: Rig) -> None:
    first = await _propose_cancel(rig)
    rig.actions.queue("cancelOrder", ActionResult(ok=False, status=None, data=None, error_code="timeout"))
    unknown = await rig.say("확정")
    assert unknown.plan is not None and unknown.plan.template_id == "confirm_unknown"
    assert unknown.plan.quick_replies == [QR_CONFIRM, ABORT, QR_HOME]
    assert "그만두시려면 [그만두기]라고 보내 주세요." in unknown.plan.text and "[취소]" not in unknown.plan.text
    out = await rig.say("취소해 주세요")
    assert out.stage == "confirm_prompt" and out.plan is not None and out.llm_calls == 0
    assert out.plan.text.startswith(prompts.CANCEL_WORD_AMBIGUOUS_UNKNOWN + "\n\n")
    assert out.plan.template_id == "confirm_unknown_pending" and out.plan.quick_replies == [QR_CONFIRM, ABORT, QR_HOME]
    row = await rig.pending()
    assert row is not None and row.status == "unknown" and len(rig.actions.calls_to("cancelOrder")) == 1
    done = await rig.say("확정")
    assert done.stage == "confirm_executed" and done.plan is not None
    assert done.plan.text.startswith(prompts.RECHECK_LEAD)
    assert [c[2].idempotency_key for c in rig.actions.calls_to("cancelOrder")] == [first.idempotency_key] * 2


async def test_unsent_cancel_keeps_its_abort_button(rig: Rig) -> None:
    """circuit_open: nothing was sent, the row is back to pending; its retry prompt keeps [그만두기]."""
    await _propose_cancel(rig)
    rig.actions.queue("cancelOrder", ActionResult(ok=False, status=None, data=None, error_code="circuit_open"))
    out = await rig.say("확정")
    assert out.error == "circuit_open" and out.plan is not None
    assert out.plan.quick_replies == [QR_CONFIRM, ABORT, QR_HOME]
    assert out.plan.meta["button_cards"][0]["labels"] == [QR_CONFIRM, ABORT]
    assert (await rig.say("취소")).stage == "confirm_prompt" and (await rig.pending()) is not None  # asked again
    assert (await rig.say("확정")).stage == "confirm_executed"
    assert len(rig.actions.calls_to("cancelOrder")) == 2


async def test_executing_cancel_row_still_answers_in_progress(rig: Rig) -> None:
    await _propose_cancel(rig)
    assert await rig.handler.confirm.begin(USER, await rig.pending()) is not None
    for word in ("취소할게요", "취소", "확정"):
        out = await rig.say(word)
        assert out.plan is not None and out.plan.template_id == "confirm_in_progress"
    assert rig.actions.calls_to("cancelOrder") == []


async def test_group_room_cancel_row(rig: Rig) -> None:
    out = await rig.say("주문 취소해 주세요", room=ROOM_A)
    assert out.plan is not None and out.plan.quick_replies == [QR_CONFIRM, ABORT]
    card = out.plan.meta["button_cards"][0]
    assert card["labels"] == [QR_CONFIRM, ABORT] and card["description"] == (
        prompts.CONFIRM_CARD_DESC_GROUP.replace("[취소]", "[그만두기]"))
    other = await rig.say("확정", user=OTHER, room=ROOM_A)  # another member: nothing to confirm
    assert other.plan is not None and other.plan.template_id == "T07"
    asked = await rig.say("취소할게요", room=ROOM_A)
    assert asked.stage == "confirm_prompt" and await rig.pending(_room_key(ROOM_A)) is not None
    assert (await rig.say("확정", room=ROOM_A)).stage == "confirm_executed"
    assert len(rig.actions.calls_to("cancelOrder")) == 1


async def test_no_pending_cancel_and_abort_words_still_go_to_the_model(rig: Rig) -> None:
    for word in ("취소할게요", "그만두기"):
        out = await rig.say(word)
        assert out.stage == "answer"
        assert rig.last_user_turn() == f"{word}\n\n" + prompts.NO_PENDING_NOTE.replace("{user}", "고객")


# ---------------------------------------------------------------------------------------------
# integration: real templates + real output guard + mock action server
# ---------------------------------------------------------------------------------------------


@pytest.mark.integration
async def test_integration_cancel_word_then_confirm_cancels_the_reservation() -> None:
    from scripts import HarnessOptions, LocalBot

    bot = await LocalBot.create(HarnessOptions(env={"BUTTON_STYLE": "both"}))
    try:
        await bot.send("reader", "A1 좌석 예약")
        assert (await bot.send("reader", "확정해 주세요")).stage == "confirm_executed"
        proposal = await bot.send("reader", "A1 예약 취소")
        assert proposal.stage == "confirm_prompt"
        asked = await bot.send("reader", "취소할게요")
        assert asked.stage == "confirm_prompt"
        assert prompts.CANCEL_WORD_AMBIGUOUS in " ".join(asked.texts)
        assert not asked.actions and "A1" in bot.mock.raw_app.state.library.seats
        done = await bot.send("reader", "확정")
        assert done.stage == "confirm_executed"
        assert [(c.method, c.path) for c in done.actions] == [("DELETE", "/reservations/A1")]
        assert "A1" not in bot.mock.raw_app.state.library.seats
    finally:
        await bot.close()
