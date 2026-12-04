"""kakao.callback: message callback client against the fake Kakao API."""
from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest

from trusted_action_agent.interfaces import CALLBACK_RETRYABLE, CallbackResult, CallbackSender, CallbackSettings, ReplyPlan
from trusted_action_agent.kakao.callback import KakaoCallbackClient, classify_callback_response
from trusted_action_agent.kakao.events import parse_dispatch
from trusted_action_agent.kakao.skill import build_skill_response, button_message, simple_text, text_card
from tests.fakes.fake_kakao_api import FakeCallbackSender, FakeKakaoApi

BOT_TOKEN = "test-bot-token"
BASE = "http://127.0.0.1"


class FakeTime:
    """Monotonic clock + sleep that only advances virtual time and records the delays."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def api() -> FakeKakaoApi:
    return FakeKakaoApi(bot_token=BOT_TOKEN)


@pytest.fixture
async def http(api: FakeKakaoApi) -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url=BASE) as client:
        yield client


@pytest.fixture
def ft() -> FakeTime:
    return FakeTime()


def make_client(http: httpx.AsyncClient, ft: FakeTime, **overrides: Any) -> KakaoCallbackClient:
    settings = CallbackSettings(api_base=BASE, bot_token=BOT_TOKEN, **overrides)
    return KakaoCallbackClient(settings, http, clock=ft, sleep=ft.sleep)


def sr_text(text: str = "안녕하세요. 무엇을 도와드릴까요?") -> dict:
    return simple_text(text, quick=["빈자리 조회", "처음으로"])


def sr_card() -> dict:
    card = text_card("A1 좌석", "창가 자리 콘센트 2구", [button_message("좌석 예약")])
    return build_skill_response(ReplyPlan(text="추천 좌석이에요.", quick_replies=["처음으로"], cards=[card]))


def mock_client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url=BASE)


# --- request shape & success ------------------------------------------------------------------------


async def test_request_headers_and_body(api: FakeKakaoApi, http: httpx.AsyncClient, ft: FakeTime) -> None:
    sr = sr_text()
    result = await make_client(http, ft).send("cb-token-1", sr, deadline=ft.now + 240)
    assert result.ok and result.error_class == "ok" and result.attempts == 1 and result.http_status == 200
    assert (result.total_count, result.send_count, result.error_count) == (1, 1, 0)
    assert not result.degraded and result.latency_ms >= 0
    call = api.calls[0]
    assert call["headers"]["authorization"] == f"KakaoAK {BOT_TOKEN}"
    assert call["headers"]["x-bot-callback-token"] == "cb-token-1"
    assert call["headers"]["content-type"].startswith("application/json")
    assert call["body"] == {"skillResponse": sr}
    assert api.delivered == [sr]


async def test_client_implements_the_sender_protocol(http: httpx.AsyncClient, ft: FakeTime) -> None:
    assert isinstance(make_client(http, ft), CallbackSender)
    assert isinstance(FakeCallbackSender(), CallbackSender)


async def test_partial_error_is_not_resent(api: FakeKakaoApi, http: httpx.AsyncClient, ft: FakeTime) -> None:
    api.partial_error = True
    result = await make_client(http, ft).send("cb-partial", sr_card(), deadline=ft.now + 240)
    assert not result.ok and result.error_class == "partial" and result.attempts == 1
    assert (result.total_count, result.send_count, result.error_count) == (2, 1, 1)
    assert len(api.calls) == 1 and ft.sleeps == []


# --- retries ----------------------------------------------------------------------------------------


async def test_server_errors_are_retried_with_backoff(api: FakeKakaoApi, http: httpx.AsyncClient, ft: FakeTime) -> None:
    api.fail_first = 2
    result = await make_client(http, ft).send("cb-retry", sr_text(), deadline=ft.now + 240)
    assert result.ok and result.attempts == 3
    assert ft.sleeps == [1.0, 2.0]
    assert [c["token"] for c in api.calls] == ["cb-retry"] * 3  # same token every time


async def test_retries_stop_at_max_attempts(api: FakeKakaoApi, http: httpx.AsyncClient, ft: FakeTime) -> None:
    api.fail_first = 5
    result = await make_client(http, ft, max_attempts=3).send("cb-5xx", sr_text(), deadline=ft.now + 240)
    assert not result.ok and result.error_class == "server_error" and result.http_status == 500
    assert result.attempts == 3 and len(api.calls) == 3


async def test_retries_never_cross_the_deadline(api: FakeKakaoApi, http: httpx.AsyncClient, ft: FakeTime) -> None:
    api.fail_first = 5
    result = await make_client(http, ft).send("cb-late", sr_text(), deadline=ft.now + 1.5)
    assert result.error_class == "server_error"
    assert result.attempts == 2 and ft.sleeps == [1.0]  # the 2 s backoff would end past the deadline


async def test_backoff_reuses_the_last_delay(api: FakeKakaoApi, http: httpx.AsyncClient, ft: FakeTime) -> None:
    api.fail_first = 4
    result = await make_client(http, ft, max_attempts=5).send("cb-many", sr_text(), deadline=ft.now + 240)
    assert result.ok and result.attempts == 5 and ft.sleeps == [1.0, 2.0, 2.0, 2.0]


async def test_slow_response_times_out_and_is_retried(api: FakeKakaoApi, http: httpx.AsyncClient, ft: FakeTime) -> None:
    api.delays = [5.0]  # first call hangs, the retry is fast
    result = await make_client(http, ft, timeout_s=0.2).send("cb-slow", sr_text(), deadline=ft.now + 240)
    assert result.ok and result.attempts == 2 and ft.sleeps == [1.0]
    assert "timeout" in CALLBACK_RETRYABLE


async def test_transport_errors_are_retried_and_never_raise(ft: FakeTime) -> None:
    seen: list[httpx.Request] = []

    def boom(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        raise httpx.ConnectError("connection refused", request=request)

    async with mock_client(boom) as client:
        result = await make_client(client, ft).send("cb-net", sr_text(), deadline=ft.now + 240)
    assert not result.ok and result.error_class == "network" and result.http_status is None
    assert result.attempts == 3 and len(seen) == 3 and ft.sleeps == [1.0, 2.0]


async def test_read_timeout_then_success(ft: FakeTime) -> None:
    calls = 0

    def flaky(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ReadTimeout("read timed out", request=request)
        return httpx.Response(200, json={"totalCount": 1, "sendCount": 1, "errorCount": 0})

    async with mock_client(flaky) as client:
        result = await make_client(client, ft).send("cb-rt", sr_text(), deadline=ft.now + 240)
    assert result.ok and result.attempts == 2


async def test_expired_token_after_an_ambiguous_attempt_is_flagged(ft: FakeTime, caplog: pytest.LogCaptureFixture) -> None:
    calls = 0

    def landed_then_used(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ReadTimeout("response lost", request=request)
        return httpx.Response(400, json={"code": -881, "msg": "already used"})

    async with mock_client(landed_then_used) as client:
        with caplog.at_level(logging.WARNING, logger="trusted_action_agent.kakao.callback"):
            result = await make_client(client, ft).send("cb-amb", sr_text(), deadline=ft.now + 240)
    assert result.error_class == "expired_token" and result.attempts == 2
    assert any(getattr(r, "event", "") == "callback.maybe_delivered" for r in caplog.records)


async def test_unexpected_errors_never_raise(ft: FakeTime) -> None:
    def crash(request: httpx.Request) -> httpx.Response:
        raise RuntimeError("bug in transport")

    async with mock_client(crash) as client:
        result = await make_client(client, ft).send("cb-x", sr_text(), deadline=ft.now + 240)
    assert result.error_class == "client_error" and result.attempts == 1
    closed = mock_client(crash)
    await closed.aclose()
    result = await make_client(closed, ft).send("cb-y", sr_text(), deadline=ft.now + 240)
    assert result.error_class == "client_error" and not result.ok


# --- Kakao error codes ----------------------------------------------------------------------------------


async def test_not_friend_is_final(api: FakeKakaoApi, http: httpx.AsyncClient, ft: FakeTime) -> None:
    api.not_friend_tokens = {"cb-nf"}
    result = await make_client(http, ft).send("cb-nf", sr_card(), deadline=ft.now + 240)
    assert result.error_class == "not_friend" and result.kakao_code == -877 and result.http_status == 400
    assert result.attempts == 1 and len(api.calls) == 1 and not result.degraded


async def test_used_token_gets_expired_and_is_not_retried(api: FakeKakaoApi, http: httpx.AsyncClient, ft: FakeTime) -> None:
    client = make_client(http, ft)
    first = await client.send("cb-once", sr_text(), deadline=ft.now + 240)
    second = await client.send("cb-once", sr_text("두 번째"), deadline=ft.now + 240)
    assert first.ok
    assert second.error_class == "expired_token" and second.kakao_code == -881 and second.attempts == 1
    assert len(api.calls) == 2 and len(api.delivered) == 1


async def test_ip_mismatch(api: FakeKakaoApi, http: httpx.AsyncClient, ft: FakeTime) -> None:
    api.ip_mismatch = True
    result = await make_client(http, ft).send("cb-ip", sr_text(), deadline=ft.now + 240)
    assert result.error_class == "ip_mismatch" and result.kakao_code == -401 and result.http_status == 401
    assert "ip mismatched" in (result.kakao_msg or "") and result.attempts == 1 and len(api.calls) == 1


async def test_wrong_bot_token_is_a_client_error_without_downgrade(api: FakeKakaoApi, http: httpx.AsyncClient, ft: FakeTime) -> None:
    client = KakaoCallbackClient(CallbackSettings(api_base=BASE, bot_token="wrong"), http, clock=ft, sleep=ft.sleep)
    result = await client.send("cb-auth", sr_card(), deadline=ft.now + 240)
    assert result.error_class == "client_error" and result.kakao_code == -401 and result.attempts == 1


@pytest.mark.parametrize(
    ("token", "status", "body", "expected"),
    [
        ("cb-880", 400, {"code": -880, "msg": "bot is not in the chat room"}, "bot_not_in_room"),
        ("cb-876", 400, {"code": -876, "msg": "invalid key"}, "key_error"),
        ("cb-870", 400, {"code": -870, "msg": "TalkBotMessageCommonException",
                         "extras": {"code": "10001", "message": "유효하지 않은 앱입니다."}}, "message_api_error"),
    ],
)
async def test_other_kakao_codes_are_final(
    api: FakeKakaoApi, http: httpx.AsyncClient, ft: FakeTime, token: str, status: int, body: dict, expected: str
) -> None:
    api.token_errors[token] = (status, body)
    result = await make_client(http, ft).send(token, sr_card(), deadline=ft.now + 240)
    assert result.error_class == expected and result.kakao_code == body["code"]
    assert result.attempts == 1 and len(api.calls) == 1
    assert result.extras == body.get("extras")


@pytest.mark.parametrize(
    ("code", "expected"),
    [(-873, "invalid_bot"), (-879, "notifications_off"), (-874, "bot_api_error"), (-875, "bot_api_error"),
     (-2, "bot_api_error"), (None, "client_error")],
)
async def test_non_bubble_errors_are_final_without_plain_text_resend(
    api: FakeKakaoApi, http: httpx.AsyncClient, ft: FakeTime, code: int | None, expected: str
) -> None:
    """Only -878 (bubble format) can be fixed by a plain-text body; -873 (invalid bot), -879 (room
    notifications off), command/help API codes and a code-less 400 must not trigger a second request."""
    token = f"cb-final-{code}"
    api.token_errors[token] = (400, {"code": code, "msg": "x"} if code is not None else {"msg": "bad request"})
    result = await make_client(http, ft).send(token, sr_card(), deadline=ft.now + 240)
    assert (result.error_class, result.kakao_code, result.http_status) == (expected, code, 400)
    assert not result.ok and not result.degraded and result.attempts == 1 and len(api.calls) == 1
    assert ft.sleeps == []


async def test_invalid_bot_is_logged_at_alert_level(
    api: FakeKakaoApi, http: httpx.AsyncClient, ft: FakeTime, caplog: pytest.LogCaptureFixture
) -> None:
    api.token_errors["cb-873"] = (400, {"code": -873, "msg": "유효하지 않은 봇입니다."})
    with caplog.at_level(logging.INFO, logger="trusted_action_agent.kakao.callback"):
        await make_client(http, ft).send("cb-873", sr_text(), deadline=ft.now + 240)
    fails = [r for r in caplog.records if getattr(r, "event", "") == "callback.fail"]
    assert fails and fails[-1].levelno == logging.ERROR


@pytest.mark.parametrize("body", [{}, {"result": "ok"}, {"totalCount": 1, "sendCount": 1}])
async def test_2xx_without_counts_is_unverified_not_resent(
    api: FakeKakaoApi, http: httpx.AsyncClient, ft: FakeTime, caplog: pytest.LogCaptureFixture, body: dict
) -> None:
    api.token_errors["cb-200"] = (200, body)
    with caplog.at_level(logging.INFO, logger="trusted_action_agent.kakao.callback"):
        result = await make_client(http, ft).send("cb-200", sr_card(), deadline=ft.now + 240)
    assert result.ok and result.error_class == "unverified" and result.http_status == 200
    assert result.attempts == 1 and len(api.calls) == 1 and not result.degraded
    events = [(getattr(r, "event", ""), r.levelno) for r in caplog.records]
    assert ("callback.unverified", logging.WARNING) in events
    assert not any(name == "callback.ok" for name, _ in events)


async def test_invalid_bubble_downgrades_once_to_plain_text(api: FakeKakaoApi, http: httpx.AsyncClient, ft: FakeTime) -> None:
    api.invalid_bubble = True
    result = await make_client(http, ft).send("cb-878", sr_card(), deadline=ft.now + 240)
    assert result.ok and result.degraded and result.attempts == 2
    first, second = (c["body"]["skillResponse"] for c in api.calls)
    assert any("textCard" in o for o in first["template"]["outputs"])
    assert all(set(o) == {"simpleText"} for o in second["template"]["outputs"])
    text = "\n".join(o["simpleText"]["text"] for o in second["template"]["outputs"])
    assert "A1 좌석" in text and "추천 좌석이에요." in text  # card content survived the downgrade
    assert "좌석 예약" in [q["label"] for q in second["template"]["quickReplies"]]


@pytest.mark.parametrize("style", ["both", "card"])
@pytest.mark.parametrize("labels", [["확정", "취소"], ["빈자리 조회", "좌석 예약", "내 예약", "이용 안내", "처음으로"]])
async def test_invalid_bubble_downgrade_of_button_cards(api: FakeKakaoApi, http: httpx.AsyncClient, ft: FakeTime,
                                                        style: str, labels: list[str]) -> None:
    """BUTTON_STYLE cards rejected with -878: the one plain resend is valid SimpleText, keeps the answer,
    and keeps every choice (as quick replies and as a "[라벨]" text line the user can type)."""
    from trusted_action_agent.agent.handler import attach_buttons
    from trusted_action_agent.interfaces import AgentSettings
    from trusted_action_agent.kakao.skill import validate_skill_response

    plan = ReplyPlan(text="A1 좌석은 오늘 14시부터 비어 있어요.", quick_replies=list(labels))
    attach_buttons(plan, AgentSettings(button_style=style), channel_chat=True)
    sr = build_skill_response(plan)
    assert any("textCard" in o for o in sr["template"]["outputs"])
    api.invalid_bubble = True
    result = await make_client(http, ft).send("cb-878-cards", sr, deadline=ft.now + 240)
    assert result.ok and result.degraded and result.attempts == 2
    _, second = (c["body"]["skillResponse"] for c in api.calls)
    assert validate_skill_response(second) == []
    assert all(set(o) == {"simpleText"} for o in second["template"]["outputs"])
    text = "\n".join(o["simpleText"]["text"] for o in second["template"]["outputs"])
    assert text.startswith("A1 좌석은 오늘 14시부터 비어 있어요.")
    assert all(f"[{label}]" in text for label in labels)
    assert [q["label"] for q in second["template"]["quickReplies"]] == labels


async def test_invalid_bubble_downgrade_happens_only_once(api: FakeKakaoApi, http: httpx.AsyncClient, ft: FakeTime) -> None:
    api.token_errors["cb-878x"] = (400, {"code": -878, "msg": "invalid bubble"})
    result = await make_client(http, ft).send("cb-878x", sr_card(), deadline=ft.now + 240)
    assert result.error_class == "invalid_bubble" and result.attempts == 2 and not result.degraded
    plain = await make_client(http, ft).send("cb-878x", sr_text(), deadline=ft.now + 240)
    assert plain.attempts == 1  # already plain text: nothing to downgrade


async def test_downgrade_can_be_disabled(api: FakeKakaoApi, http: httpx.AsyncClient, ft: FakeTime) -> None:
    api.invalid_bubble = True
    client = make_client(http, ft, degrade_on_invalid_bubble=False)
    result = await client.send("cb-nodeg", sr_card(), deadline=ft.now + 240)
    assert result.error_class == "invalid_bubble" and result.attempts == 1


async def test_invalid_skill_response_is_downgraded_before_sending(api: FakeKakaoApi, http: httpx.AsyncClient, ft: FakeTime) -> None:
    bad = {"version": "2.0", "template": {"outputs": [{"simpleText": {"text": f"말풍선 {i}"}} for i in range(5)]}}
    result = await make_client(http, ft).send("cb-pre", bad, deadline=ft.now + 240)
    assert result.ok and result.degraded and result.attempts == 1
    sent = api.calls[0]["body"]["skillResponse"]
    assert len(sent["template"]["outputs"]) <= 3
    assert "말풍선 4" in "\n".join(o["simpleText"]["text"] for o in sent["template"]["outputs"])


# --- not attempted ---------------------------------------------------------------------------------------


async def test_deadline_already_passed_makes_no_call(api: FakeKakaoApi, http: httpx.AsyncClient, ft: FakeTime) -> None:
    result = await make_client(http, ft).send("cb-dead", sr_text(), deadline=ft.now - 1)
    assert result.error_class == "deadline" and result.attempts == 0 and not result.ok
    assert api.calls == []


async def test_missing_token_makes_no_call(api: FakeKakaoApi, http: httpx.AsyncClient, ft: FakeTime) -> None:
    for token in ("", "   "):
        result = await make_client(http, ft).send(token, sr_text(), deadline=ft.now + 240)
        assert result.error_class == "no_token" and result.attempts == 0
    assert api.calls == []


# --- classification table ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "body", "expected", "code"),
    [
        (200, {"totalCount": 1, "sendCount": 1, "errorCount": 0}, "ok", None),
        (200, {"totalCount": 2, "sendCount": 1, "errorCount": 1}, "partial", None),
        (200, {"totalCount": 2, "sendCount": 1}, "partial", None),
        (200, "not json", "unverified", None),
        (204, None, "unverified", None),
        (200, {}, "unverified", None),
        (200, {"totalCount": 1, "sendCount": 1}, "unverified", None),
        (200, {"totalCount": 1, "sendCount": "1", "errorCount": 0}, "ok", None),
        (200, {"totalCount": None, "sendCount": 1, "errorCount": 0}, "unverified", None),
        (400, {"code": -877, "msg": "x"}, "not_friend", -877),
        (400, {"code": "-881", "msg": "x"}, "expired_token", -881),
        (400, {"code": -878}, "invalid_bubble", -878),
        (400, {"code": -876}, "key_error", -876),
        (400, {"code": -880}, "bot_not_in_room", -880),
        (400, {"code": -870, "extras": {"code": "10001"}}, "message_api_error", -870),
        (401, {"code": -401, "msg": "ip mismatched! callerIp=192.0.2.10. check out registered ips."}, "ip_mismatch", -401),
        (401, {"code": -401, "msg": "wrong appKey"}, "client_error", -401),
        (401, "IP Mismatched", "ip_mismatch", None),
        (400, {"code": -879}, "notifications_off", -879),
        (400, {"code": -873, "msg": "유효하지 않은 봇입니다."}, "invalid_bot", -873),
        (400, {"code": -874}, "bot_api_error", -874),
        (400, {"code": -875}, "bot_api_error", -875),
        (400, {"code": -2}, "bot_api_error", -2),
        (400, {"code": -871}, "bot_api_error", -871),
        (400, {"code": -872}, "bot_api_error", -872),
        (400, {"msg": "bad request"}, "client_error", None),
        (400, {"code": -1, "msg": "bot meta server error"}, "server_error", -1),
        (429, None, "server_error", None),
        (500, "<html>oops</html>", "server_error", None),
        (503, {}, "server_error", None),
        (404, None, "client_error", None),
    ],
)
def test_classify_callback_response(status: int, body: Any, expected: str, code: int | None) -> None:
    error_class, kakao_code, _msg, _extras = classify_callback_response(status, body)
    assert (error_class, kakao_code) == (expected, code)


def test_classify_keeps_message_and_extras() -> None:
    body = {"code": -870, "msg": "TalkBotMessageCommonException", "extras": {"code": "10001", "message": "앱 오류"}}
    assert classify_callback_response(400, body) == ("message_api_error", -870, "TalkBotMessageCommonException",
                                                     {"code": "10001", "message": "앱 오류"})
    assert classify_callback_response(500, "x" * 1000)[2] == "x" * 300


# --- FakeCallbackSender ----------------------------------------------------------------------------------------


async def test_fake_sender_records_and_simulates_failures() -> None:
    sender = FakeCallbackSender()
    ok = await sender.send("t1", sr_text(), deadline=0.0)  # no clock -> deadline not checked
    assert ok.ok and ok.attempts == 1 and ok.total_count == 1
    again = await sender.send("t1", sr_text(), deadline=0.0)
    assert again.error_class == "expired_token" and again.kakao_code == -881  # single-use tokens
    sender.fail_classes = {"t2": "not_friend", "t3": "partial", "t4": "network"}
    assert (await sender.send("t2", sr_text(), deadline=0.0)).kakao_code == -877
    partial = await sender.send("t3", sr_card(), deadline=0.0)
    assert partial.error_class == "partial" and partial.error_count == 1 and not partial.ok
    assert (await sender.send("t4", sr_text(), deadline=0.0)).http_status is None
    assert (await sender.send("", sr_text(), deadline=0.0)).error_class == "no_token"
    assert [t for t, _ in sender.sent] == ["t1", "t1", "t2", "t3", "t4"]
    assert [t for t, _ in sender.delivered] == ["t1"]


async def test_fake_sender_optional_clock_and_validation(ft: FakeTime) -> None:
    sender = FakeCallbackSender(clock=ft, validate=True)
    late = await sender.send("t1", sr_text(), deadline=ft.now - 1)
    assert late.error_class == "deadline" and late.attempts == 0 and sender.sent == []
    bad = await sender.send("t2", {"version": "2.0", "template": {"outputs": []}}, deadline=ft.now + 1)
    assert bad.error_class == "invalid_bubble"


# --- end to end (offline): DISPATCH frame -> SkillResponse -> callback ------------------------------------------


async def test_dispatch_to_callback_round_trip(
    sample_message_frame: dict, api: FakeKakaoApi, http: httpx.AsyncClient, ft: FakeTime
) -> None:
    event = parse_dispatch(sample_message_frame, source="gateway", received_at=ft.now)
    plan = ReplyPlan(text=f"**{event.content}**! 무엇을 도와드릴까요?", quick_replies=["빈자리 조회", "처음으로"])
    result: CallbackResult = await make_client(http, ft).send(
        event.callback_token or "", build_skill_response(plan), deadline=event.deadline()
    )
    assert result.ok
    [delivered] = api.delivered
    assert delivered["template"]["outputs"] == [{"simpleText": {"text": "안녕하세요! 무엇을 도와드릴까요?"}}]
    assert api.calls[0]["token"] == "cb-test-0001"
