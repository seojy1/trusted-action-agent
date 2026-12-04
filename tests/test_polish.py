"""Confirmation, result rendering and HTTP result details.

1. A cancel-type confirmation ("주문 ... 취소할까요?") answered with a short yes that says 취소 ("네 취소해 주세요")
   runs the cancellation once (same row, same idempotency key); a bare "취소할게요" and "아니 취소" are asked again,
   in neutral wording.
2. Lines of the model's text above a confirmation that name [확정] / [취소] / [그만두기] are dropped (T06 says it).
3. T11 promises nothing the agent cannot back (no quality-control standard).
4. Result leads promise no follow-up such as a call back; only the API's own fields say what happens next.
5. The result of a cancellation shows none of the cancelled request's scheduled dates.
6. A gzip body without Content-Encoding is inflated (capped) and parsed.
7. LLM turns from a group room get GROUP_ROOM_NOTE (no self-intro, one visibility line when asking for PII).
"""
from __future__ import annotations

import dataclasses
import gzip
import re
import time
from typing import Any

import httpx
import pytest

from trusted_action_agent import scenarios
from trusted_action_agent.agent import prompts
from trusted_action_agent.agent.confirm import ConfirmationFlow
from trusted_action_agent.agent.prompts import render_action_result
from trusted_action_agent.guard import templates
from trusted_action_agent.interfaces import (
    QR_CONFIRM,
    ActionContext,
    ActionResult,
    EndpointSpec,
    LLMMessage,
    LLMResponse,
    ProviderBlocks,
    ResolvedCall,
    ToolCall,
    ToolKind,
    Usage,
    customer_ref,
)
from trusted_action_agent.tools.http_client import MAX_RESPONSE_BYTES, ActionClient
from tests.fakes.mock_action_server import mock_tools_settings
from tests.test_agent_handler import (  # noqa: F401 - fake_templates / rig: fixtures used by name
    ROOM_A,
    USER,
    Rig,
    _propose_order,
    _room_key,
    fake_templates,
    msg,
    rig,
)

ABORT = "그만두기"  # interfaces.QR_ABORT
LEAD_PENDING = "취소를 진행할지 그만둘지 아래 버튼으로 골라 주세요. 아직 바뀐 것은 없어요."
LEAD_UNKNOWN = "같은 요청으로 다시 확인할지 그만둘지 아래 버튼으로 골라 주세요. 아직 아무것도 다시 보내지 않았어요."
TAIL_ABORT = "진행하려면 [확정], 그만두려면 [그만두기]라고 보내 주세요. 10분 안에 답하지 않으면 진행되지 않아요."
YES = ["네 취소해 주세요", "네, 취소요", "예 취소해 주세요", "응 취소해", "네 취소", "네취소해주세요", "네네 취소해 주세요",
       "넵 취소할게요", "아 네 취소해 주세요", "네 그냥 취소해 주세요", "네 취소 부탁드려요", "예, 취소합니다.", "네!! 취소해 주세요"]


def _cancel_yes(text: str) -> bool:
    return ConfirmationFlow.is_cancel_yes(text)


# ---------------------------------------------------------------------------------------------
# 1. short yes with 취소 on a cancel-type confirmation
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text", YES)
def test_short_yes_with_cancel_is_a_yes(text: str) -> None:
    assert _cancel_yes(text) is True


@pytest.mark.parametrize("text", [
    # no yes word: still ambiguous ("취소" was the stop button)
    "취소", "취소할게요", "취소합니다", "취소해 주세요", "[취소]",
    # no / not a yes word in front ("예약", "응답" are no 예 / 응)
    "아니요 취소", "아니 취소", "아니요, 취소할게요", "예약 취소해 주세요", "응답 취소", "어 취소해",
    # more than a plain request around 취소
    "네 취소 안 할래요", "네 취소하지 마세요", "네 근데 취소", "네 취소는 나중에 할게요", "네 취소 말고 확정이요",
    "네 다른 거 취소해 주세요", "네 주문 취소해 주세요",
    # questions, numbers, long messages, no 취소
    "네 취소요?", "네 취소할까요", "네 DEMO-20300101-0001 취소해 주세요", "네 취소해 주시고 다른 상품도 주문할게요", "네", "확정",
])
def test_everything_else_is_no_yes(text: str) -> None:
    assert _cancel_yes(text) is False


def test_re_ask_wording_is_neutral() -> None:
    assert prompts.CANCEL_WORD_AMBIGUOUS == LEAD_PENDING
    assert prompts.CANCEL_WORD_AMBIGUOUS_UNKNOWN == LEAD_UNKNOWN
    assert "몰라서" not in prompts.CANCEL_WORD_AMBIGUOUS + prompts.CANCEL_WORD_AMBIGUOUS_UNKNOWN


async def _propose_cancel(rig: Rig, **kw: Any) -> Any:
    out = await rig.say("주문 취소해 주세요", **kw)  # FakeRule -> cancelOrder(DEMO-20300101-0001, 고객 요청)
    assert out.stage == "confirm_prompt" and out.plan is not None and out.plan.quick_replies == [QR_CONFIRM, ABORT], out
    pending = await rig.pending(_room_key(kw["room"]) if "room" in kw else USER)
    assert pending is not None and pending.endpoint_id == "cancelOrder" and pending.status == "pending"
    return pending


@pytest.mark.parametrize("text", ["네 취소해 주세요", "네, 취소요", "예 취소해 주세요", "응 취소해"])
async def test_short_yes_runs_the_pending_cancellation_once(rig: Rig, text: str) -> None:
    first = await _propose_cancel(rig)
    done = await rig.say(text)
    assert done.stage == "confirm_executed" and done.plan is not None and done.llm_calls == 0, done
    assert done.plan.text.startswith("✅ 취소가 완료됐어요.")
    (_, args, ctx), = rig.actions.calls_to("cancelOrder")
    assert args == first.args and ctx.idempotency_key == first.idempotency_key
    assert ctx.customer_ref == customer_ref(USER, "salt-test")
    assert await rig.pending() is None
    again = await rig.say(text)  # nothing pending any more: never a second cancellation
    assert again.stage == "answer" and len(rig.actions.calls_to("cancelOrder")) == 1
    assert (await rig.history())[-4:-2] == [("user", text), ("assistant", done.plan.text)]


@pytest.mark.parametrize("text", ["취소할게요", "취소", "취소해 주세요", "아니요 취소", "아니 취소", "아니요, 취소할게요",
                                  "네 취소 안 할래요"])
async def test_bare_cancel_and_no_with_cancel_are_asked_again(rig: Rig, text: str) -> None:
    first = await _propose_cancel(rig)
    out = await rig.say(text)
    assert out.stage == "confirm_prompt" and out.plan is not None and out.llm_calls == 0
    assert out.plan.text.startswith(LEAD_PENDING + "\n\n[T06] ") and out.plan.quick_replies == [QR_CONFIRM, ABORT]
    row = await rig.pending()
    assert row is not None and (row.nonce, row.status, row.idempotency_key) == (first.nonce, "pending",
                                                                              first.idempotency_key)
    assert rig.actions.calls_to("cancelOrder") == []


async def test_short_yes_on_an_unknown_cancel_row_is_asked_again(rig: Rig) -> None:
    """An unknown row's [확정] re-sends the request: a typed yes there is asked again, never re-sent."""
    first = await _propose_cancel(rig)
    rig.actions.queue("cancelOrder", ActionResult(ok=False, status=None, data=None, error_code="timeout"))
    assert (await rig.say("확정")).plan.template_id == "confirm_unknown"  # type: ignore[union-attr]
    out = await rig.say("네 취소해 주세요")
    assert out.stage == "confirm_prompt" and out.plan is not None and out.llm_calls == 0
    assert out.plan.text.startswith(LEAD_UNKNOWN + "\n\n") and out.plan.template_id == "confirm_unknown_pending"
    row = await rig.pending()
    assert row is not None and row.status == "unknown" and row.idempotency_key == first.idempotency_key
    assert len(rig.actions.calls_to("cancelOrder")) == 1


async def test_short_yes_with_cancel_on_an_order_row_never_orders(rig: Rig) -> None:
    await _propose_order(rig)
    out = await rig.say("네 취소해 주세요")
    assert out.stage == "answer" and rig.actions.calls_to("createOrder") == []
    assert await rig.pending() is not None


async def test_short_yes_in_a_group_room_runs_only_that_members_row(rig: Rig) -> None:
    await _propose_cancel(rig, room=ROOM_A)
    other = await rig.say("네 취소해 주세요", user="buk_" + "o" * 60, room=ROOM_A)  # another member: no row of theirs
    assert other.stage == "answer" and rig.actions.calls_to("cancelOrder") == []
    done = await rig.say("네 취소해 주세요", room=ROOM_A)
    assert done.stage == "confirm_executed" and len(rig.actions.calls_to("cancelOrder")) == 1


# ---------------------------------------------------------------------------------------------
# 2. the model's text above a confirmation: button lines dropped
# ---------------------------------------------------------------------------------------------


def _write_response(text: str, call: ToolCall) -> LLMResponse:
    assistant = LLMMessage(role="assistant", content=text, tool_calls=[call],
                           provider_blocks=ProviderBlocks("fake", "fake-main", {"n": 0}))
    return LLMResponse(text=text, tool_calls=[call], stop_reason="tool_use", provider="fake", model="fake-main",
                       usage=Usage(10, 5), latency_ms=1.0, assistant_message=assistant)


CANCEL_CALL = ToolCall("w-1", "cancelOrder", {"order_id": "DEMO-20300101-0001", "reason": "고객 요청"})
KEPT = "주문 DEMO-20300101-0001은 발송 전이라 취소할 수 있어요.\n• 상품: 복사용지 A4 1박스\n• 금액: 28,000원"


@pytest.mark.parametrize("model_text, lead", [
    # product / amount lines, then the model's own button line (T06 says it again below)
    (KEPT + "\n\n아래 [확정]을 누르시면 취소돼요.\n[QR: 확정|그만두기]", KEPT),
    (KEPT + "\n\n[확정]을 누르시면 취소가 진행돼요. 그만두시려면 [취소]를 눌러 주세요.\n\n사유는 고객 요청으로 적었어요.",
     KEPT + "\n\n사유는 고객 요청으로 적었어요."),
    ("그만두시려면 [그만두기]를 눌러 주세요.\n" + KEPT, KEPT),
    ("아래 [확정]을 누르시면 취소돼요.", ""),  # nothing else: no lead at all
])
async def test_button_lines_of_the_model_text_are_dropped(rig: Rig, model_text: str, lead: str) -> None:
    rig.provider.enqueue(_write_response(model_text, CANCEL_CALL))
    out = await rig.say("주문 취소해 주세요")
    assert out.stage == "confirm_prompt" and out.plan is not None, out
    expected = f"{lead}\n\n[T06] " if lead else "[T06] "
    assert out.plan.text.startswith(expected), out.plan.text
    assert out.plan.text.count("[확정]") == 0 and "누르시면" not in out.plan.text  # fake T06 prints its fields only


async def test_order_lead_without_button_lines_is_kept(rig: Rig) -> None:  # the same lead as in test_agent_handler
    out = await _propose_order(rig)
    assert out.plan is not None
    assert out.plan.text.startswith("견적은 28,000원(배송비 포함)이에요.\n\n[T06] summary=아래 견적으로 주문을 확정할까요?")


# ---------------------------------------------------------------------------------------------
# 3. / 4. fixed texts promise nothing unbacked
# ---------------------------------------------------------------------------------------------

T11 = "검사를 피하거나 기록을 조작하는 방법은 안내해 드릴 수 없어요."


@pytest.mark.parametrize("scenario", sorted(scenarios.SCENARIOS))
def test_t11_promises_nothing_unbacked(scenario: str) -> None:
    text = templates.build_templates(scenario)["T11"].text
    assert text == T11 and "품질 관리" not in text


def test_result_leads_promise_no_contact() -> None:
    ticket = render_action_result("submitTicket", {"data": {"id": "TK-1", "status": "RECEIVED"}})
    assert ticket.splitlines() == ["✅ 접수가 완료됐어요.", "- 접수번호: TK-1"]  # "상태: 접수됨" would repeat the lead
    leads = (prompts.RESULT_LEAD_DEFAULT, *(lead for pair in prompts.RESULT_LEADS.values() for lead in pair))
    assert all("연락" not in lead for lead in leads)
    # what the API itself says is still shown
    backed = render_action_result("submitTicket", {"id": "TK-2", "next_step": "담당자 확인 후 연락"})
    assert "- 안내: 담당자 확인 후 연락" in backed


CANCELLED, CHANGED, DELETED = "✅ 취소가 완료됐어요.", "✅ 변경이 완료됐어요.", "✅ 삭제가 완료됐어요."
RESERVED, ORDERED, REFUND, SUBMITTED = ("✅ 예약이 접수됐어요.", "✅ 주문이 접수됐어요.", "✅ 환불 요청이 접수됐어요.",
                                        "✅ 접수가 완료됐어요.")
DEFAULT_LEAD = "✅ 요청하신 작업을 처리했어요."


@pytest.mark.parametrize(("endpoint_id", "lead"), [
    ("cancelReservation", CANCELLED), ("cancelOrder", CANCELLED), ("cancel_booking", CANCELLED),
    ("updateReservation", CHANGED), ("updateBooking", CHANGED),
    ("deleteBooking", DELETED), ("deleteReservation", DELETED), ("removeItemFromCart", DELETED),
    ("reserveSeat", RESERVED), ("bookSeat", RESERVED), ("createReservation", RESERVED),
    ("v2_createSeatReservation", RESERVED), ("create_reservation_reservations_post", RESERVED),
    ("createOrder", ORDERED), ("placeOrder", ORDERED), ("createOrderForCustomer", ORDERED),
    ("requestRefund", REFUND), ("createRefundRequest", REFUND),
    ("submitApplication", SUBMITTED), ("registerMember", SUBMITTED),
    ("createTicket", DEFAULT_LEAD), ("createClaim", DEFAULT_LEAD),
    # noun-first ids: the record first, the verb last
    ("bookingCancel", CANCELLED), ("orderCancel", CANCELLED), ("orders_refund", REFUND),
    ("reservations_partial_update", CHANGED), ("reservations_create", RESERVED),
])
def test_result_lead_follows_the_operation_verb(endpoint_id: str, lead: str) -> None:
    assert render_action_result(endpoint_id, {}) == lead


@pytest.mark.parametrize("endpoint_id", [
    "returnBook", "borrowBook", "createNotebookEntry", "addBookmark", "unreserveSeat",  # no booking
    "reorderItems", "setSortOrder", "createOrderItem", "addItemToOrder",  # no new order
    "requestExchange", "extendBooking", "renewLoan", "undoCancel", "", "123",
])
def test_result_lead_does_not_guess_from_a_word_inside_the_id(endpoint_id: str) -> None:
    assert render_action_result(endpoint_id, {}) == DEFAULT_LEAD


# ---------------------------------------------------------------------------------------------
# 5. result of a cancellation: no scheduled date
# ---------------------------------------------------------------------------------------------

ITEMS = [{"sku": "ITEM-B", "name": "복사용지 A4", "qty": 1, "unit": "박스"}]


def test_cancelled_order_result_shows_no_scheduled_date() -> None:
    text = render_action_result("cancelOrder", {"order_id": "DEMO-20300101-0042", "status": "CANCELLED", "items": ITEMS,
                                                "total": 28000, "ship_date": "2030-06-03"})
    assert text.splitlines() == ["✅ 취소가 완료됐어요.", "- 주문번호: DEMO-20300101-0042",
                                 "- 상품: 복사용지 A4 1박스", "- 합계: 28,000원"]


@pytest.mark.parametrize("endpoint_id, data", [
    ("updateReservation", {"reservation_id": "R-1", "status": "canceled", "pickup_date": "2030-06-04"}),
    ("patchOrder", {"data": {"order_id": "DEMO-1", "status": "Cancelled", "delivery": {"ship_date": "2030-06-03",
                                                                                     "delivery_date": "2030-06-04"}}}),
    ("requestRefund", {"order_id": "DEMO-1", "status": "REQUESTED", "delivery_date": "2030-06-05", "amount": 5000}),
    ("orders_refund", {"order_id": "DEMO-1", "status": "REFUNDED", "ship_date": "2030-06-03"}),
    ("cancel_booking", {"booking_id": "B-1", "pickup_date": "2030-06-06"}),
    # a deletion, like its lead says: the deleted request keeps no schedule either
    ("deleteReservation", {"reservation_id": "R-1", "status": "CONFIRMED", "pickup_date": "2030-06-04"}),
    ("bookingDelete", {"booking_id": "B-1", "pickup_date": "2030-06-06"}),
])
def test_cancellation_results_drop_scheduled_dates(endpoint_id: str, data: dict[str, Any]) -> None:
    text = render_action_result(endpoint_id, data)
    assert not any(label in text for label in ("발송 예정일", "도착 예정일", "수령일")), text
    assert "6월" not in text  # no date at all


def test_other_results_keep_their_dates() -> None:
    text = render_action_result("createOrder", {"order_id": "DEMO-1", "status": "CONFIRMED", "ship_date": "2030-06-03",
                                                "payment_due": "2030-06-02"})
    assert "- 발송 예정일: 6월 3일(월)" in text and "- 입금 기한: 6월 2일(일)" in text


# ---------------------------------------------------------------------------------------------
# 6. gzip body without Content-Encoding
# ---------------------------------------------------------------------------------------------

READ = EndpointSpec(id="getThing", method="GET", path="/v1/things", kind=ToolKind.READ, summary="조회",
                    input_schema={"type": "object", "properties": {}})
BODY = {"items": [{"name": "복사용지 A4 1박스", "price": 24000}], "note": "당일 출고"}


async def _no_sleep(_: float) -> None:
    return None


async def _fetch(response: httpx.Response) -> ActionResult:
    transport = httpx.MockTransport(lambda request: response)
    async with httpx.AsyncClient(transport=transport) as http:
        client = ActionClient(mock_tools_settings(base_url="http://127.0.0.1/"), http, sleep=_no_sleep)
        ctx = ActionContext(user_key="u-1", customer_ref="ref", deadline=time.monotonic() + 30.0, turn_id="t-1")
        return await client.execute(ResolvedCall(READ, {}), ctx)


def _gz(obj: Any) -> bytes:
    import json

    return gzip.compress(json.dumps(obj, ensure_ascii=False).encode("utf-8"))


@pytest.mark.parametrize("headers", [{"Content-Type": "application/json"}, {},
                                     {"Content-Type": "application/octet-stream"}])
async def test_gzip_body_without_content_encoding_is_parsed(headers: dict[str, str]) -> None:
    result = await _fetch(httpx.Response(200, content=_gz(BODY), headers=headers))
    assert result.ok and result.data == BODY


async def test_gzip_error_body_without_content_encoding_keeps_its_code() -> None:
    body = {"error": {"code": "INVALID_STATE", "message": "이미 발송된 주문이에요"}}
    result = await _fetch(httpx.Response(409, content=_gz(body), headers={"Content-Type": "application/json"}))
    assert (result.ok, result.status, result.error_code) == (False, 409, "INVALID_STATE")
    assert result.error_message == "이미 발송된 주문이에요"


async def test_gzip_text_body_is_inflated_too() -> None:
    result = await _fetch(httpx.Response(200, content=gzip.compress("처리 완료".encode("utf-8")),
                                         headers={"Content-Type": "text/plain"}))
    assert result.ok and result.data == {"text": "처리 완료"}


async def test_gzip_bomb_is_capped_and_bad_gzip_is_kept_as_text() -> None:
    bomb = gzip.compress(b'{"a": "' + b"x" * (MAX_RESPONSE_BYTES + 10) + b'"}')
    capped = await _fetch(httpx.Response(200, content=bomb, headers={"Content-Type": "application/json"}))
    assert capped.ok and capped.data.get("truncated") is True and len(bomb) < 20_000
    broken = await _fetch(httpx.Response(200, content=b"\x1f\x8bnot gzip at all",
                                         headers={"Content-Type": "application/json"}))
    assert broken.ok and set(broken.data) == {"text"}  # never raises, never parsed


async def test_gzip_is_read_only_up_to_the_cap() -> None:
    """Inflation stops right after MAX_RESPONSE_BYTES, so what follows is never read (a gzip bomb costs nothing). Here
    the stream has no end (gzip trailer cut off): reading on to the end would fail, but the capped prefix comes back,
    flagged truncated."""
    whole = gzip.compress(b'{"a": "' + b"x" * (3 * MAX_RESPONSE_BYTES) + b'"}')
    result = await _fetch(httpx.Response(200, content=whole[:-8], headers={"Content-Type": "application/json"}))
    assert result.ok and result.data.get("truncated") is True, result.data
    assert str(result.data.get("text")).startswith('{"a": "xxxx')


async def test_content_encoding_gzip_still_works() -> None:  # httpx decodes it itself
    result = await _fetch(httpx.Response(200, content=_gz(BODY), headers={"Content-Type": "application/json",
                                                                          "Content-Encoding": "gzip"}))
    assert result.ok and result.data == BODY


# ---------------------------------------------------------------------------------------------
# 7. group-room note
# ---------------------------------------------------------------------------------------------

PII_LINE = "이 방에 적으시는 정보는 방에 있는 모두에게 보여요."


def _group_note() -> str:
    return prompts.GROUP_ROOM_NOTE


def test_group_room_note_is_a_system_note_that_never_mentions_a_1to1_chat() -> None:
    note = _group_note()
    assert note.startswith("[시스템 알림] ") and f"'{PII_LINE}'" in note and "자기소개 없이" in note
    assert "1:1" not in note and "일대일" not in note and "{" not in note


async def test_group_room_turn_gets_the_note_and_1to1_does_not(rig: Rig) -> None:
    one = await rig.say("안녕하세요")
    assert one.stage == "answer" and rig.last_user_turn() == "안녕하세요"
    group = await rig.say("안녕하세요", room=ROOM_A)
    assert group.stage == "answer" and rig.last_user_turn() == "안녕하세요\n\n" + _group_note()
    assert _group_note() not in rig.provider.calls[-1].system  # never in the system prompt (cache, leak source)
    history = await rig.history(_room_key(ROOM_A))
    assert history and all("[시스템 알림]" not in text for _, text in history)
    event = dataclasses.replace(msg("안녕하세요"), is_channel_chatroom=False, bot_group_key="")  # no room key
    await rig.handler.handle(event, deadline=time.monotonic() + 200.0)
    assert rig.last_user_turn() == "안녕하세요"


async def test_group_room_note_comes_after_the_pending_reminder(rig: Rig) -> None:
    assert (await rig.say("복사용지 주문해 주세요", room=ROOM_A)).stage == "confirm_prompt"
    out = await rig.say("배송은 언제 와요?", room=ROOM_A)
    assert out.stage == "answer"
    turn = rig.last_user_turn()
    assert turn.endswith("\n" + _group_note()) and "확인을 요청한 작업이 아직 대기 중이다" in turn
    assert turn.count("[시스템 알림]") >= 2 and re.search(r"대기 중이다.*\n\[시스템 알림\] 이 메시지는", turn, re.S)
