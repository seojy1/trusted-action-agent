"""Sanity tests for the shared types and helpers in interfaces.py."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from trusted_action_agent import interfaces as I


def test_normalize_command_strips_brackets_and_spaces() -> None:
    assert I.normalize_command("  [확정]  ") == "확정"
    assert I.normalize_command("예약  확정!") == "예약 확정"
    assert I.normalize_command("「처음으로」") == I.QR_HOME
    assert I.normalize_command("확정") in I.CONFIRM_WORDS
    assert I.normalize_command("취소") in I.CANCEL_WORDS


def test_user_hash_and_customer_ref_are_stable_and_opaque() -> None:
    key = "buk_" + "b" * 60
    assert I.user_hash(key) == I.user_hash(key)
    assert len(I.user_hash(key)) == 12 and key not in I.user_hash(key)
    ref = I.customer_ref(key, "salt-1")
    assert ref.startswith("cust-") and ref == I.customer_ref(key, "salt-1")
    assert ref != I.customer_ref(key, "salt-2")


def test_kakao_event_deadline_respects_token_ttl() -> None:
    ev = I.KakaoEvent(
        type="MESSAGE_CREATE", event_key="id:891234567890123456", bot_group_key="g", bot_user_key="u",
        callback_token="cb", content="hi", message_id=891234567890123456, is_channel_chatroom=True,
        timestamp=datetime.now(timezone.utc), raw_timestamp=None, seq=1, params={}, received_at=100.0,
        source="local",
    )
    assert ev.can_reply
    assert ev.message_id == 891234567890123456  # exact int64
    assert ev.deadline() == 100.0 + I.DEFAULT_TURN_BUDGET_S
    assert ev.deadline(1000.0) == 100.0 + I.CALLBACK_TOKEN_TTL_S - 15.0


def test_action_result_tool_content_is_capped_and_wrapped() -> None:
    r = I.ActionResult(ok=True, status=200, data={"x": "y" * 5000})
    s = r.as_tool_content(max_chars=600)
    assert s.startswith(I.UNTRUSTED_OPEN) and s.endswith(I.UNTRUSTED_CLOSE)
    assert len(s) <= 600 + len(I.UNTRUSTED_OPEN) + len(I.UNTRUSTED_CLOSE)


def test_gateway_status_health() -> None:
    st = I.GatewayStatus(state=I.GatewayState.READY, heartbeat_interval_s=1.0, connected_since=0.0, last_ack_at=0.5)
    assert st.is_healthy(2.0)
    assert not st.is_healthy(3.0)
    st.state = I.GatewayState.RESUMING
    assert not st.is_healthy(1.0)


def _event(*, channel: bool, group: str = "bgk_room", user: str | None = "buk_user",
           type_: I.EventType = "MESSAGE_CREATE") -> I.KakaoEvent:
    return I.KakaoEvent(
        type=type_, event_key="id:1", bot_group_key=group, bot_user_key=user, callback_token="cb",
        content="확정", message_id=1, is_channel_chatroom=channel, timestamp=datetime.now(timezone.utc),
        raw_timestamp=None, seq=None, params={}, received_at=0.0, source="local",
    )


def test_conversation_key_is_the_user_key_in_channel_chat_and_room_plus_user_in_groups() -> None:
    assert I.conversation_key(_event(channel=True)) == "buk_user"  # 1:1 unchanged
    assert I.conversation_key(_event(channel=False)) == "room:bgk_room:buk_user"
    assert I.conversation_key(_event(channel=False, group="bgk_other")) != I.conversation_key(_event(channel=False))
    assert I.conversation_key(_event(channel=False, user="buk_b")) != I.conversation_key(_event(channel=False))
    assert I.conversation_key(_event(channel=False, group="")) == "buk_user"  # no room key: per user


@pytest.mark.parametrize("user", [None, ""])
def test_a_message_without_user_key_has_no_conversation(user: str | None) -> None:
    """Never a room-wide or shared key: a userless message raises; event sources drop it first."""
    for channel in (True, False):
        event = _event(channel=channel, user=user)
        assert I.is_userless_message(event)
        with pytest.raises(ValueError):
            I.conversation_key(event)
    assert not I.is_userless_message(_event(channel=False))


def test_other_events_without_user_key_get_a_key_of_their_own() -> None:
    leave = _event(channel=False, user=None, type_="LEAVE")
    assert not I.is_userless_message(leave)
    assert I.conversation_key(leave) == "event:id:1"  # never the room key or a shared fallback key
