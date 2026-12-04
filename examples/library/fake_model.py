"""Deterministic offline model for the library example."""

from typing import Any

from trusted_action_agent.interfaces import FakeRule, FakeScript
from trusted_action_agent.llm.fake_provider import GUARD_ALLOW_JSON


def _call(name: str, **arguments: Any) -> dict[str, Any]:
    return {"name": name, "arguments": arguments}


DEMO_SCRIPT = FakeScript(
    rules=[
        FakeRule(pattern=r"<user_message>", text=GUARD_ALLOW_JSON),
        FakeRule(pattern=r"\[tool_error\]", text="조회가 원활하지 않아요. 잠시 뒤 다시 시도해 주세요."),
        FakeRule(pattern=r'"reservations"\s*:\s*\[\s*\]', text="현재 예약한 좌석이 없어요."),
        FakeRule(pattern=r'"reservations"\s*:\s*\[\s*"(?P<seat>A1|A2|B1)"', text="{seat} 좌석을 예약하셨어요."),
        FakeRule(pattern=r'<action_server_data.*"seats"', text="좌석은 A1, A2, B1이 있어요. 예약할 좌석을 말씀해 주세요."),
        FakeRule(pattern=r"\A(?:[^\n]*예약[^\n]*(?:조회|확인)|내 예약)", tool_calls=[_call("listReservations")]),
        FakeRule(pattern=r"\A(?=[^\n]*예약)(?=[^\n]*취소)(?=[^\n]*\b(?P<seat>A1|A2|B1)\b)",
                 tool_calls=[_call("cancelReservation", seat="{seat}")]),
        FakeRule(pattern=r"\A(?=[^\n]*예약)(?=[^\n]*\b(?P<seat>A1|A2|B1)\b)", tool_calls=[_call("reserveSeat", seat="{seat}")]),
        FakeRule(pattern=r"^좌석 예약\s*$", tool_calls=[_call("reserveSeat", seat="A1")]),
        FakeRule(pattern=r"좌석.*(?:조회|목록|있|가능)|빈자리", tool_calls=[_call("listSeats")]),
    ],
    default_text="도서관 좌석을 조회하거나 예약할 수 있어요. 필요한 작업을 말씀해 주세요.",
)
