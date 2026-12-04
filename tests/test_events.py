"""kakao.events: DISPATCH parsing."""
from __future__ import annotations

import copy
import time
from datetime import datetime, timedelta, timezone

import pytest

from trusted_action_agent.interfaces import EventParseError, KakaoEvent, is_userless_message
from trusted_action_agent.kakao.events import event_key_for, parse_dispatch, parse_timestamp

BIG_ID = 891234567890123456
GROUP = "bgk_" + "a" * 60
USER = "buk_" + "b" * 60
TS = "2030-06-01T01:20:22.512392989Z"
TS_UTC = datetime(2030, 6, 1, 1, 20, 22, 512392, tzinfo=timezone.utc)


def dispatch(t: str, d: dict, *, s: int = 7) -> dict:
    return {"op": 0, "s": s, "t": t, "d": d}


def message_d(**overrides: object) -> dict:
    d = {
        "id": BIG_ID,
        "content": "안녕하세요",
        "timestamp": TS,
        "isChannelChatroom": True,
        "botGroupKey": GROUP,
        "botUserKey": USER,
        "callbackToken": "cb-1",
    }
    d.update(overrides)
    return d


def assert_utc(dt: datetime) -> None:
    assert dt.tzinfo is not None and dt.utcoffset() == timedelta(0)


# --- MESSAGE_CREATE / int64 ids ------------------------------------------------------------------


def test_message_create_from_conftest_gateway_frame(sample_message_frame: dict) -> None:
    ev = parse_dispatch(sample_message_frame, source="gateway", received_at=12.5)
    assert isinstance(ev, KakaoEvent)
    assert ev.type == "MESSAGE_CREATE"
    assert ev.message_id == BIG_ID and type(ev.message_id) is int
    assert ev.event_key == f"id:{BIG_ID}"
    assert ev.content == "안녕하세요"
    assert ev.callback_token == "cb-test-0001" and ev.can_reply
    assert ev.bot_user_key == USER and ev.bot_group_key == GROUP
    assert ev.is_channel_chatroom is True
    assert ev.seq == 1 and ev.received_at == 12.5 and ev.source == "gateway"
    assert ev.raw_timestamp == TS and ev.timestamp == TS_UTC
    assert ev.params == {}


def test_int64_id_is_exact_as_int_and_as_digit_string() -> None:
    neighbour = BIG_ID + 1
    assert float(BIG_ID) == float(neighbour)  # the trap: a float/JS Number cannot tell them apart
    from_int = parse_dispatch(dispatch("MESSAGE_CREATE", message_d(id=BIG_ID)), source="gateway")
    from_str = parse_dispatch(dispatch("MESSAGE_CREATE", message_d(id=str(BIG_ID))), source="gateway")
    other = parse_dispatch(dispatch("MESSAGE_CREATE", message_d(id=neighbour)), source="gateway")
    assert from_int.message_id == from_str.message_id == BIG_ID
    assert from_int.event_key == from_str.event_key == "id:891234567890123456"
    assert other.event_key == f"id:{neighbour}" != from_int.event_key


@pytest.mark.parametrize("bad_id", [float(BIG_ID), 1.0, True, "12a", "1.5", [1], {"v": 1}, 2**63, "9" * 25])
def test_non_integer_or_out_of_range_id_raises(bad_id: object) -> None:
    with pytest.raises(EventParseError):
        parse_dispatch(dispatch("MESSAGE_CREATE", message_d(id=bad_id)), source="gateway")


def test_missing_or_empty_id_uses_composite_key() -> None:
    for d in (message_d(id=""), {k: v for k, v in message_d().items() if k != "id"}):
        ev = parse_dispatch(dispatch("MESSAGE_CREATE", d), source="gateway")
        assert ev.message_id is None
        assert ev.event_key == f"MESSAGE_CREATE:{GROUP}:{USER}:{TS}"


def test_content_is_raw_and_not_truncated() -> None:
    long_text = "가나다 " * 2000
    ev = parse_dispatch(dispatch("MESSAGE_CREATE", message_d(content=long_text)), source="gateway")
    assert ev.content == long_text
    ev = parse_dispatch(dispatch("MESSAGE_CREATE", message_d(content=None)), source="gateway")
    assert ev.content == ""


def test_missing_callback_token_means_no_reply() -> None:
    d = message_d()
    del d["callbackToken"]
    ev = parse_dispatch(dispatch("MESSAGE_CREATE", d), source="gateway")
    assert ev.callback_token is None and not ev.can_reply


@pytest.mark.parametrize("user", [None, "", "   ", {"x": 1}])
def test_message_without_user_key_parses_and_is_flagged_for_dropping(user: object) -> None:
    """Parsing stays lenient; the gateway and webhook drop the event (is_userless_message)."""
    d = message_d(botUserKey=user)
    if user is None:
        del d["botUserKey"]
    ev = parse_dispatch(dispatch("MESSAGE_CREATE", d), source="gateway")
    assert ev.bot_user_key is None and ev.bot_group_key == GROUP
    assert is_userless_message(ev)
    assert not is_userless_message(parse_dispatch(dispatch("MESSAGE_CREATE", message_d()), source="gateway"))


# --- timestamps ---------------------------------------------------------------------------------


def test_timestamp_iso_with_nanoseconds_and_z() -> None:
    dt = parse_timestamp(TS)
    assert dt == TS_UTC
    assert_utc(dt)


def test_timestamp_with_offset_is_converted_to_utc() -> None:
    dt = parse_timestamp("2030-06-01T10:20:22.512392+09:00")
    assert dt == TS_UTC and dt.tzinfo == timezone.utc


@pytest.mark.parametrize(
    "value",
    [
        int(TS_UTC.replace(microsecond=0).timestamp()),  # epoch seconds (int)
        str(int(TS_UTC.replace(microsecond=0).timestamp())),  # epoch seconds (str)
        int(TS_UTC.replace(microsecond=0).timestamp()) * 1000,  # epoch ms (int)
        str(int(TS_UTC.replace(microsecond=0).timestamp()) * 1000),  # epoch ms (str)
        float(TS_UTC.replace(microsecond=0).timestamp()),  # epoch seconds (float)
        "2030-06-01 01:20:22",  # naive -> UTC
        "2030-06-01T01:20:22z",
        "2030-06-01T01:20:22 UTC",
        "Sat, 01 Jun 2030 01:20:22 GMT",
    ],
)
def test_timestamp_epoch_and_other_forms(value: object) -> None:
    dt = parse_timestamp(value)
    assert dt == TS_UTC.replace(microsecond=0)
    assert dt.tzinfo == timezone.utc


def test_timestamp_epoch_ms_keeps_milliseconds() -> None:
    ms = int(TS_UTC.replace(microsecond=0).timestamp()) * 1000 + 512
    assert parse_timestamp(ms) == TS_UTC.replace(microsecond=512000)


@pytest.mark.parametrize("garbage", ["not a date", "", "   ", None, True, 0, -5, {"x": 1}, [1], "2026-13-45T99:99:99Z"])
def test_timestamp_garbage_uses_fallback(garbage: object) -> None:
    fallback = datetime(2030, 6, 1, 0, 0, tzinfo=timezone.utc)
    assert parse_timestamp(garbage, fallback=fallback) == fallback


def test_timestamp_garbage_without_fallback_is_now_utc_and_naive_fallback_is_made_utc() -> None:
    before = datetime.now(timezone.utc)
    dt = parse_timestamp("??")
    assert before - timedelta(seconds=1) <= dt <= datetime.now(timezone.utc) + timedelta(seconds=1)
    assert_utc(dt)
    naive = datetime(2030, 6, 1, 9, 0)
    assert parse_timestamp("??", fallback=naive) == naive.replace(tzinfo=timezone.utc)


def test_unparseable_event_timestamp_falls_back_to_receipt_time() -> None:
    ev = parse_dispatch(dispatch("MESSAGE_CREATE", message_d(timestamp="garbage")), source="gateway")
    assert ev.raw_timestamp == "garbage"
    assert_utc(ev.timestamp)
    assert abs((datetime.now(timezone.utc) - ev.timestamp).total_seconds()) < 5


# --- all event types ------------------------------------------------------------------------------


def test_entrance() -> None:
    d = {"botGroupKey": GROUP, "inviter": {"botUserKey": USER}, "params": {"from": "card"}, "timestamp": TS,
         "callbackToken": "cb-e"}
    ev = parse_dispatch(dispatch("ENTRANCE", d), source="gateway")
    assert (ev.type, ev.bot_user_key, ev.callback_token, ev.content, ev.message_id) == ("ENTRANCE", USER, "cb-e", "", None)
    assert ev.params == {"from": "card"} and ev.params is not d["params"]
    assert ev.event_key == f"ENTRANCE:{GROUP}:{USER}:{TS}"


def test_chat_join() -> None:
    d = {"botGroupKey": GROUP, "user": {"botUserKey": USER}, "timestamp": TS, "callbackToken": "cb-j"}
    ev = parse_dispatch(dispatch("CHAT_JOIN", d), source="webhook")
    assert (ev.type, ev.bot_user_key, ev.callback_token, ev.params) == ("CHAT_JOIN", USER, "cb-j", {})
    assert ev.event_key == f"CHAT_JOIN:{GROUP}:{USER}:{TS}"


def test_leave_has_no_user_and_no_token() -> None:
    d = {"botGroupKey": GROUP, "timestamp": TS, "callbackToken": "should-be-ignored", "botUserKey": USER}
    ev = parse_dispatch(dispatch("LEAVE", d), source="gateway")
    assert ev.type == "LEAVE"
    assert ev.bot_user_key is None and ev.callback_token is None and not ev.can_reply
    assert ev.event_key == f"LEAVE:{GROUP}:-:{TS}"


def test_ad_reward() -> None:
    d = {"botGroupKey": GROUP, "viewer": {"botUserKey": USER}, "params": {"reward": 1}, "timestamp": TS,
         "callbackToken": "cb-a"}
    ev = parse_dispatch(dispatch("AD_REWARD", d), source="gateway")
    assert (ev.type, ev.bot_user_key, ev.callback_token, ev.params) == ("AD_REWARD", USER, "cb-a", {"reward": 1})


def test_bare_d_with_type_field_parses() -> None:
    bare = {**message_d(), "type": "MESSAGE_CREATE"}
    ev = parse_dispatch(bare, source="webhook", received_at=3.0)
    assert ev.type == "MESSAGE_CREATE" and ev.message_id == BIG_ID and ev.seq is None and ev.source == "webhook"
    leave = parse_dispatch({"botGroupKey": GROUP, "timestamp": TS, "type": "LEAVE"}, source="webhook")
    assert leave.type == "LEAVE" and leave.bot_user_key is None


def test_webhook_body_without_s_and_duplicate_type_field() -> None:
    body = {"op": 0, "t": "MESSAGE_CREATE", "d": {**message_d(), "type": "MESSAGE_CREATE"}}
    ev = parse_dispatch(body, source="webhook")
    assert ev.seq is None and ev.event_key == f"id:{BIG_ID}"
    no_t = {"op": 0, "d": {**message_d(), "type": "MESSAGE_CREATE"}}  # t missing: d.type is used
    assert parse_dispatch(no_t, source="webhook").type == "MESSAGE_CREATE"


def test_seq_only_kept_for_gateway_and_received_at_defaults_to_monotonic() -> None:
    frame = dispatch("MESSAGE_CREATE", message_d(), s=42)
    assert parse_dispatch(frame, source="gateway").seq == 42
    assert parse_dispatch(frame, source="webhook").seq is None
    assert parse_dispatch(frame, source="local").seq is None
    before = time.monotonic()
    ev = parse_dispatch(frame, source="gateway")
    assert before <= ev.received_at <= time.monotonic()


def test_lenient_field_types() -> None:
    d = message_d(isChannelChatroom="false", botGroupKey=None)
    ev = parse_dispatch(dispatch("message_create", d), source="gateway")  # case-insensitive type
    assert ev.type == "MESSAGE_CREATE" and ev.is_channel_chatroom is False and ev.bot_group_key == ""


def test_parse_does_not_mutate_the_frame(sample_message_frame: dict) -> None:
    snapshot = copy.deepcopy(sample_message_frame)
    parse_dispatch(sample_message_frame, source="gateway")
    assert sample_message_frame == snapshot


# --- event keys & errors ---------------------------------------------------------------------------


def test_event_key_for_formats() -> None:
    assert event_key_for("MESSAGE_CREATE", message_d()) == f"id:{BIG_ID}"
    assert event_key_for("MESSAGE_CREATE", message_d(id=str(BIG_ID))) == f"id:{BIG_ID}"
    assert event_key_for("ENTRANCE", {"botGroupKey": "g", "inviter": {"botUserKey": "u"}, "timestamp": "t1"}) == "ENTRANCE:g:u:t1"
    assert event_key_for("CHAT_JOIN", {"botGroupKey": "g", "user": {"botUserKey": "u"}, "timestamp": 1906507222512}) == "CHAT_JOIN:g:u:1906507222512"
    assert event_key_for("AD_REWARD", {"botGroupKey": "g", "viewer": {"botUserKey": "u"}, "timestamp": "t"}) == "AD_REWARD:g:u:t"
    assert event_key_for("LEAVE", {"botGroupKey": "g", "timestamp": "t2"}) == "LEAVE:g:-:t2"
    assert event_key_for("LEAVE", {"botGroupKey": "g"}) == "LEAVE:g:-:-"
    with pytest.raises(EventParseError):
        event_key_for("MESSAGE_CREATE", {"id": 1.5})


@pytest.mark.parametrize("t", ["MESSAGE_DELETE", "", None, 0, "HELLO"])
def test_unknown_event_type_raises(t: object) -> None:
    with pytest.raises(EventParseError):
        parse_dispatch({"op": 0, "s": 1, "t": t, "d": message_d()}, source="gateway")


@pytest.mark.parametrize(
    "frame",
    [
        {"op": 0, "s": 1, "t": "MESSAGE_CREATE"},  # missing d
        {"op": 0, "t": "MESSAGE_CREATE", "d": None},
        {"op": 0, "t": "MESSAGE_CREATE", "d": "text"},
        {"op": 11},  # HEARTBEAT_ACK, no d
        {"op": 10, "d": {"heartbeat_interval": 41250}},  # HELLO is not a DISPATCH
        {"id": 1, "content": "x"},  # bare payload without type
        ["not", "a", "dict"],
        "string",
    ],
)
def test_unusable_frames_raise(frame: object) -> None:
    with pytest.raises(EventParseError):
        parse_dispatch(frame, source="gateway")  # type: ignore[arg-type]


def test_event_parse_error_is_a_value_error() -> None:
    assert issubclass(EventParseError, ValueError)
