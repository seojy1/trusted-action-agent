"""the confirm card must not silently drop nested WRITE fields (5th+ fields of an object,
second-level objects), because the WRITE request still sends them."""
from __future__ import annotations

from trusted_action_agent.agent.evidence import _field_text


def test_object_fields_after_the_fourth_are_shown() -> None:
    value = {"room": "A01", "nights": 2, "adults": 2, "kids": 1, "deposit_amount": 50000}
    text = _field_text(value, {})
    assert "50,000" in text, text


def test_second_level_object_is_shown() -> None:
    value = {"date": "2030-06-03", "guest": {"contact_note": "창가 자리"}}
    text = _field_text(value, {})
    assert "창가 자리" in text, text


def test_third_level_object_is_still_not_expanded() -> None:
    value = {"guest": {"meta": {"note": "깊은 값"}}}
    assert "깊은 값" not in _field_text(value, {})
