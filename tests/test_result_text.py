"""agent/prompts.py result and failure texts, agent/evidence.py lines: generic handling, no business domain."""
from __future__ import annotations

import pytest

from trusted_action_agent.agent import evidence, prompts
from trusted_action_agent.agent.prompts import FAILURE_REASON_DEFAULT, failure_reason, render_action_result, status_label


@pytest.mark.parametrize(("code", "entry"), [
    ("http_400", "INVALID_PARAMETER"), ("http_422", "INVALID_PARAMETER"), ("http_401", "UNAUTHORIZED"),
    ("http_403", "UNAUTHORIZED"), ("http_404", "NOT_FOUND"), ("http_409", "INVALID_STATE"),
    ("http_429", "RATE_LIMITED"), ("http_503", "SERVICE_UNAVAILABLE"),
])
def test_error_without_a_code_uses_its_http_status(code: str, entry: str) -> None:
    assert failure_reason(code) == prompts.FAILURE_REASONS[entry]


@pytest.mark.parametrize("code", ["http_418", "http_", "http_abc", "SEAT_UNAVAILABLE", "", None])
def test_unknown_codes_get_the_default_reason(code: str | None) -> None:
    assert failure_reason(code) == FAILURE_REASON_DEFAULT


def test_generic_id_is_shown_only_without_a_named_id() -> None:
    assert render_action_result("createTicket", {"id": "T-1001", "status": "RECEIVED"}).splitlines() == [
        "✅ 요청하신 작업을 처리했어요.", "- 접수번호: T-1001", "- 상태: 접수됨"]
    assert render_action_result("createTicket", {"data": {"id": 42}}).splitlines()[1:] == ["- 접수번호: 42"]
    named = render_action_result("createReservation", {"reservation_id": "R-1", "id": "internal-9"})
    assert named.splitlines() == ["✅ 예약이 접수됐어요.", "- 예약번호: R-1"]
    nested = render_action_result("createTicket", {"status": "CONFIRMED", "payment": {"id": "P-1"}})
    assert nested.splitlines() == ["✅ 요청하신 작업을 처리했어요.", "- 상태: 확정"]  # not the record's own id


@pytest.mark.parametrize("data", [
    {"id": "req-1", "result": {"reservation_id": "R1", "status": "CONFIRMED"}},
    {"jsonrpc": "2.0", "id": "req-1", "result": {"reservation_id": "R1", "status": "CONFIRMED"}},
    {"id": 7, "data": {"reservation_id": "R1", "status": "CONFIRMED"}},
])
def test_an_envelope_id_does_not_hide_the_wrapped_result(data: dict) -> None:
    # CONFIRMED: the done wording, and no status line repeating it
    assert render_action_result("reserveSeat", data).splitlines() == ["✅ 예약이 완료됐어요.", "- 예약번호: R1"]


def test_a_top_level_id_is_shown_only_when_nothing_wrapped_matched() -> None:
    assert render_action_result("reserveSeat", {"id": "req-1", "result": {"seat": "A1"}}).splitlines() == [
        "✅ 예약이 접수됐어요.", "- 접수번호: req-1"]
    # the id of a JSON-RPC envelope is the call's id, never a record's
    assert render_action_result("reserveSeat", {"jsonrpc": "2.0", "id": 7, "result": {"seat": "A1"}}) == (
        "✅ 예약이 접수됐어요.")
    assert render_action_result("reserveSeat", {"id": "R-77", "status": "RESERVED", "seat": "A1"}).splitlines() == [
        "✅ 예약이 완료됐어요.", "- 접수번호: R-77"]


@pytest.mark.parametrize(("data", "lines"), [
    ({"ticket_id": "T-1", "status": "OPEN"}, ["- 접수번호: T-1", "- 상태: OPEN"]),
    ({"refund_id": "RF-1", "status": "REQUESTED"}, ["- 접수번호: RF-1", "- 상태: 접수됨"]),
    ({"request_id": "Q-12", "status": "RECEIVED"}, ["- 접수번호: Q-12", "- 상태: 접수됨"]),
    ({"data": {"ticket_id": "T-2"}}, ["- 접수번호: T-2"]),
    # request_id is often a trace id next to the record's own id: shown only without a named id
    ({"reservation_id": "R1", "request_id": "trace-9"}, ["- 예약번호: R1"]),
    ({"ticket_id": "T-3", "request_id": "trace-9", "id": "x"}, ["- 접수번호: T-3"]),
])
def test_generic_request_ids_have_an_id_line(data: dict, lines: list[str]) -> None:
    assert render_action_result("createTicket", data).splitlines()[1:] == lines


def test_library_reservation_result() -> None:
    # never "접수됐어요" next to "상태: 예약됨"; the seat comes from the confirmed args (the response has no seat field)
    assert render_action_result("reserveSeat", {"seat": "A1", "status": "reserved"}) == "✅ 예약이 완료됐어요."
    assert render_action_result("reserveSeat", {"seat": "A1", "status": "reserved"},
                                request="- 좌석 번호: A1").splitlines() == ["✅ 예약이 완료됐어요.", "- 좌석 번호: A1"]
    assert render_action_result("cancelReservation", {"seat": "A1", "status": "cancelled"},
                                request="- 좌석 번호: A1").splitlines() == ["✅ 취소가 완료됐어요.", "- 좌석 번호: A1"]


@pytest.mark.parametrize(("code", "shown"), [
    ("RESERVED", "예약됨"), ("submitted", "접수됨"), ("Shipped", "Shipped"), ("IN_TRANSIT", ""), ("", ""),
])
def test_status_label_knows_only_generic_lifecycle_words(code: str, shown: str) -> None:
    assert status_label(code) == shown


def test_evidence_line_keeps_generic_item_facts_only() -> None:
    data = {"items": [{"name": "열람실 A1", "price": 1000, "unit": "시간", "remaining": 3, "status": "OPEN",
                       "season": {"from": "06-01", "to": "08-31"}}],
            "request_id": "req-1", "trace_id": "tr-1", "created_at": "2030-06-01"}
    line = evidence.evidence_line("listItems", {}, ok=True, data=data)
    assert line == "listItems() → 열람실 A1: 1,000원/시간, 재고 3, OPEN"


@pytest.mark.parametrize(("endpoint", "lead"), [
    ("orderCancelRequest", "✅ 취소가 완료됐어요."), ("reservation_cancel_request", "✅ 취소가 완료됐어요."),
    ("bookingCancelRequest", "✅ 취소가 완료됐어요."), ("bookingChangeRequest", "✅ 변경이 완료됐어요."),
    ("reservationUpdateRequest", "✅ 변경이 완료됐어요."), ("order_refund_request", "✅ 환불 요청이 접수됐어요."),
])
def test_noun_first_ids_take_the_verb_before_a_trailing_request(endpoint: str, lead: str) -> None:
    assert render_action_result(endpoint, {}).splitlines()[0] == lead


@pytest.mark.parametrize("endpoint", ["orderReturnRequest", "orderExchangeRequest"])
def test_unknown_action_on_a_record_gets_the_default_lead(endpoint: str) -> None:
    assert render_action_result(endpoint, {}).splitlines()[0] == prompts.RESULT_LEAD_DEFAULT


def test_record_id_wins_over_a_trace_request_id() -> None:
    lines = render_action_result("reserveSeat", {"id": "R-1", "request_id": "trace-abc", "status": "PENDING"})
    assert lines.splitlines()[1:] == ["- 접수번호: R-1", f"- 상태: {status_label('PENDING')}"]


def test_top_level_request_id_does_not_hide_the_wrapped_record() -> None:
    text = render_action_result("reserveSeat", {"request_id": "trace", "data": {"reservation_id": "R1",
                                                                               "status": "CONFIRMED"}})
    assert "- 예약번호: R1" in text and "trace" not in text


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan"), 1e400])
def test_non_finite_amounts_are_left_out(value: float) -> None:
    text = render_action_result("createOrder", {"order_id": "O-1", "total": value, "shipping_fee": value})
    assert text.splitlines()[1:] == ["- 주문번호: O-1"]


@pytest.mark.parametrize(("endpoint", "status", "lines"), [
    # a done status: the done wording, and no status line repeating it
    ("reserveSeat", "CONFIRMED", ["✅ 예약이 완료됐어요."]),
    ("createBooking", "booked", ["✅ 예약이 완료됐어요."]),
    ("createOrder", "completed", ["✅ 주문이 완료됐어요."]),
    ("refundOrder", "REFUNDED", ["✅ 환불이 완료됐어요."]),
    ("cancelReservation", "canceled", ["✅ 취소가 완료됐어요."]),
    ("updateBooking", "MODIFIED", ["✅ 변경이 완료됐어요."]),
    # a received status: the received wording, no status line either
    ("reserveSeat", "RECEIVED", ["✅ 예약이 접수됐어요."]),
    ("refundOrder", "requested", ["✅ 환불 요청이 접수됐어요."]),
    ("cancelOrder", "ACCEPTED", ["✅ 취소 요청이 접수됐어요."]),
    ("submitForm", "SUBMITTED", ["✅ 접수가 완료됐어요."]),
    # still waiting: the received wording, and the status line stays
    ("cancelReservation", "PENDING", ["✅ 취소 요청이 접수됐어요.", "- 상태: 처리 대기"]),
    ("reserveSeat", "in-progress", ["✅ 예약이 접수됐어요.", "- 상태: 처리 중"]),
    # no or another status: the kind's usual wording; another status keeps its line
    ("reserveSeat", None, ["✅ 예약이 접수됐어요."]),
    ("cancelReservation", None, ["✅ 취소가 완료됐어요."]),
    ("deleteBookmark", None, ["✅ 삭제가 완료됐어요."]),
    ("reserveSeat", "PAID", ["✅ 예약이 접수됐어요.", "- 상태: 결제 완료"]),
    ("refundOrder", "RESERVED", ["✅ 환불 요청이 접수됐어요.", "- 상태: 예약됨"]),  # a kind's own word only
    # no kind: the default lead, the status line always stays
    ("createTicket", "CONFIRMED", ["✅ 요청하신 작업을 처리했어요.", "- 상태: 확정"]),
])
def test_the_response_status_picks_the_lead(endpoint: str, status: str | None, lines: list[str]) -> None:
    data = {} if status is None else {"status": status}
    assert render_action_result(endpoint, data).splitlines() == lines


@pytest.mark.parametrize("kind", sorted(prompts.RESULT_LEADS))
def test_a_received_lead_never_sits_next_to_a_done_status(kind: str) -> None:
    endpoint = {"cancel": "cancelOrder", "refund": "refundOrder", "change": "updateOrder", "delete": "deleteOrder",
                "reserve": "reserveSeat", "order": "createOrder", "submit": "submitForm"}[kind]
    done, received = prompts.RESULT_LEADS[kind]
    done_codes = prompts.RESULT_DONE_STATUSES | prompts.RESULT_KIND_DONE_STATUSES.get(kind, frozenset())
    done_labels = {status_label(code) for code in done_codes}
    for code in prompts.STATUS_LABELS:
        lines = render_action_result(endpoint, {"status": code}).splitlines()
        if code in done_codes:
            assert lines == [done], code
        if lines[0] == received != done:
            assert not any(line.removeprefix("- 상태: ") in done_labels for line in lines[1:]), code


def test_what_was_asked_follows_what_the_response_says() -> None:
    request = "- 좌석 번호: A1\n- 예약번호: guess\n- 금액: 1,000원\n- 날짜: 6월 1일(토)"
    lines = render_action_result("reserveSeat", {"reservation_id": "R-1", "total": 2000, "status": "RESERVED"},
                                 request=request).splitlines()
    # the response's own id and amount win; the request's 금액 is the same fact under another label
    assert lines == ["✅ 예약이 완료됐어요.", "- 예약번호: R-1", "- 합계: 2,000원", "- 좌석 번호: A1",
                     "- 날짜: 6월 1일(토)"]


def test_request_lines_are_capped_and_only_label_lines_count() -> None:
    request = "아래 내용으로 진행할까요?\n- 가: 1\n- 나: 2\n- 다: 3\n- 라: 4\n- 마: 5\n- 줄글\n"
    lines = render_action_result("createTicket", {}, request=request).splitlines()
    assert lines == [prompts.RESULT_LEAD_DEFAULT, "- 가: 1", "- 나: 2", "- 다: 3", "- 라: 4"]
    assert len(lines) - 1 == prompts.RESULT_REQUEST_LINES
    assert render_action_result("createTicket", {}, request="") == prompts.RESULT_LEAD_DEFAULT


@pytest.mark.parametrize(("endpoint", "subject"), [
    ("reserveSeat", "예약"), ("createReservation", "예약"), ("createOrder", "주문"), ("placeOrder", "주문"),
    ("cancelReservation", "예약 취소"), ("bookingCancel", "예약 취소"), ("cancelOrder", "주문 취소"),
    ("refundOrder", "주문 환불"), ("requestRefund", "환불"), ("updateBooking", "예약 변경"),
    ("deleteReservation", "예약 삭제"), ("cancelSeat", "취소"), ("submitForm", "접수"),
    ("createTicket", ""), ("returnBook", ""), ("", ""),
])
def test_action_subject_names_the_write(endpoint: str, subject: str) -> None:
    assert prompts.action_subject(endpoint) == subject
