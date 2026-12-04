"""tools.http_client.ActionClient against in-process httpx.MockTransport fakes (no sockets, no network).

Settings come from the library example (tests/fakes/mock_action_server.mock_tools_settings).
"""
from __future__ import annotations

import json
import re
import time
from typing import Any

import httpx
import pytest

from trusted_action_agent.interfaces import (
    JSON,
    ActionContext,
    EndpointSpec,
    ResolvedCall,
    ToolCall,
    ToolKind,
    customer_ref,
)
from trusted_action_agent.tools.http_client import (
    BREAKER_FAILURES,
    LINK_REMOVED,
    ActionClient,
    sanitize_untrusted,
)
from trusted_action_agent.tools.registry import ToolRegistry
from tests.fakes.mock_action_server import mock_tools_settings


async def no_sleep(_: float) -> None:
    return None


def context(*, key: str | None = None, user: str = "user-1", deadline_s: float = 30.0) -> ActionContext:
    return ActionContext(user_key=user, customer_ref=customer_ref(user, "test-salt"),
                         deadline=time.monotonic() + deadline_s, idempotency_key=key, turn_id="turn-1")


def make_client(http: httpx.AsyncClient, **changes: Any) -> ActionClient:
    return ActionClient(mock_tools_settings(**changes), http, sleep=no_sleep)


def resolve(registry: ToolRegistry, name: str, **arguments: Any) -> ResolvedCall:
    return registry.resolve(ToolCall(id="c1", name=name, arguments=arguments))


# ------------------------------------------------------------------------------------------------ fake transports


def capture_transport(seen: list[httpx.Request], response: httpx.Response | Exception) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if isinstance(response, Exception):
            raise response
        return response

    return httpx.MockTransport(handler)


def endpoint(**changes: Any) -> EndpointSpec:
    values: dict[str, Any] = dict(id="act", method="POST", path="/v1/act/{item_id}", kind=ToolKind.WRITE, summary="act",
                                  input_schema={"type": "object", "properties": {"item_id": {"type": "string"},
                                                                                  "tags": {"type": "array"}, "note": {"type": "string"}}},
                                  path_params=["item_id"], query_params=["tags"], body_params=["note"])
    values.update(changes)
    return EndpointSpec(**values)


async def test_request_shape_headers_and_injection() -> None:
    seen: list[httpx.Request] = []
    spec = endpoint(requires_customer_ref=True, requires_idempotency_key=True,
                    injected_fields={"customer": "ctx:customer_ref", "confirmed": "const:true", "header:X-Channel": "const:kakao"})
    async with httpx.AsyncClient(transport=capture_transport(seen, httpx.Response(200, json={"ok": 1}))) as http:
        client = ActionClient(mock_tools_settings(base_url="http://127.0.0.1/api/"), http, sleep=no_sleep)
        ctx = context(key="idem-xyz-12345")
        result = await client.execute(ResolvedCall(spec, {"item_id": "A 1", "tags": ["x", "y"], "note": "메모", "ignored": 1}), ctx)
    assert result.ok and result.data == {"ok": 1}
    (request,) = seen
    assert request.url.raw_path == b"/api/v1/act/A%201?tags=x&tags=y"
    assert request.headers["X-API-Key"] == "local-demo-key"
    assert request.headers["X-Customer-Ref"] == ctx.customer_ref
    assert request.headers["Idempotency-Key"] == "idem-xyz-12345"
    assert request.headers["X-Channel"] == "kakao"
    assert request.content == json.dumps({"confirmed": True, "customer": ctx.customer_ref, "note": "메모"},
                                         ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


async def test_read_endpoint_that_demands_a_key_gets_a_fresh_one() -> None:
    seen: list[httpx.Request] = []
    spec = endpoint(kind=ToolKind.READ, method="GET", path="/v1/find", path_params=[], body_params=[], requires_idempotency_key=True)
    async with httpx.AsyncClient(transport=capture_transport(seen, httpx.Response(200, json={}))) as http:
        result = await ActionClient(mock_tools_settings(), http).execute(ResolvedCall(spec, {}), context())
    assert result.ok and re.fullmatch(r"[0-9a-f]{32}", seen[0].headers["Idempotency-Key"])
    assert seen[0].content == b""


async def test_network_errors_retry_reads_and_never_raise() -> None:
    seen: list[httpx.Request] = []
    read = endpoint(kind=ToolKind.READ, method="GET", path="/v1/x", path_params=[], body_params=[])
    # an error after connecting (connection reset): the request may have reached the server
    async with httpx.AsyncClient(transport=capture_transport(seen, httpx.ReadError("reset"))) as http:
        client = ActionClient(mock_tools_settings(), http, sleep=no_sleep)
        result = await client.execute(ResolvedCall(read, {}), context())
        assert (result.ok, result.error_code, len(seen)) == (False, "network", 2)
        write = await client.execute(ResolvedCall(endpoint(), {"item_id": "1"}), context(key="k-12345678"))
        assert (write.error_code, len(seen)) == ("network", 3)


async def test_non_json_and_framework_error_bodies() -> None:
    seen: list[httpx.Request] = []
    read = endpoint(kind=ToolKind.READ, method="GET", path="/v1/x", path_params=[], body_params=[])
    html = httpx.Response(502, text="<html>Bad gateway http://internal.example.com/x</html>", headers={"content-type": "text/html"})
    async with httpx.AsyncClient(transport=capture_transport(seen, html)) as http:
        result = await ActionClient(mock_tools_settings(read_retries=0), http).execute(ResolvedCall(read, {}), context())
    assert (result.status, result.error_code) == (502, "http_502")
    assert result.error_message and LINK_REMOVED in result.error_message and "internal.example.com" not in result.error_message
    detail = httpx.Response(422, json={"detail": [{"loc": ["body", "qty"], "msg": "Input should be a valid integer"}]})
    async with httpx.AsyncClient(transport=capture_transport(seen, detail)) as http:
        result = await ActionClient(mock_tools_settings(), http).execute(ResolvedCall(read, {}), context())
    assert (result.error_code, result.error_message) == ("http_422", "Input should be a valid integer")
    text = httpx.Response(200, text="plain ok", headers={"content-type": "text/plain"})
    async with httpx.AsyncClient(transport=capture_transport(seen, text)) as http:
        result = await ActionClient(mock_tools_settings(), http).execute(ResolvedCall(read, {}), context())
    assert result.ok and result.data == {"text": "plain ok"}


PROBLEM_HEADERS = {"content-type": "application/problem+json"}


@pytest.mark.parametrize(
    ("status", "body", "code", "message", "data"),
    [
        # top-level "code" extension next to the RFC 7807 members: code kept, detail is the message
        (409, {"type": "https://api.example.com/problems/out-of-stock", "title": "재고 부족", "status": 409,
               "detail": "남은 수량은 2개예요", "code": "OUT_OF_STOCK", "errors": [{"field": "qty"}]},
         "OUT_OF_STOCK", "남은 수량은 2개예요", [{"field": "qty"}]),
        # no detail -> title is the message; an integer code is kept as text
        (400, {"title": "주문 마감 시간이 지났어요", "status": 400, "code": 40012}, "40012", "주문 마감 시간이 지났어요", None),
        # "code" + "type" only (no title/detail) still counts; a "message" member is the last resort
        (422, {"type": "about:blank", "code": "QTY_INVALID", "message": "수량을 확인해 주세요"},
         "QTY_INVALID", "수량을 확인해 주세요", None),
        # no "code": the last segment of a non-blank type URI (or URN) is the fallback code
        (404, {"type": "https://api.example.com/errors/order-not-found", "title": "Not Found", "status": 404,
               "detail": "주문을 찾지 못했어요"}, "order-not-found", "주문을 찾지 못했어요", None),
        (409, {"type": "urn:problem:duplicate-order", "title": "중복 주문이에요"}, "duplicate-order", "중복 주문이에요", None),
        # about:blank and no code -> http_<status>, title still surfaces
        (400, {"type": "about:blank", "title": "Bad Request", "status": 400}, "http_400", "Bad Request", None),
        # an unusable code (spaces) falls back to http_<status>, message kept
        (409, {"code": "not a code!", "detail": "이미 처리된 요청이에요"}, "http_409", "이미 처리된 요청이에요", None),
        # existing envelopes are unchanged
        (409, {"code": "CONFLICT", "message": "이미 확정됐어요"}, "CONFLICT", "이미 확정됐어요", None),
        (404, {"detail": "Not Found"}, "http_404", "Not Found", None),
    ],
)
async def test_problem_json_error_bodies(status: int, body: JSON, code: str, message: str, data: Any) -> None:
    seen: list[httpx.Request] = []
    read = endpoint(kind=ToolKind.READ, method="GET", path="/v1/x", path_params=[], body_params=[])
    response = httpx.Response(status, content=json.dumps(body, ensure_ascii=False).encode(), headers=PROBLEM_HEADERS)
    async with httpx.AsyncClient(transport=capture_transport(seen, response)) as http:
        result = await ActionClient(mock_tools_settings(read_retries=0), http).execute(ResolvedCall(read, {}), context())
    assert (result.ok, result.status, result.error_code, result.error_message) == (False, status, code, message)
    assert result.data == data and len(seen) == 1


def test_sanitize_untrusted_unit() -> None:
    data = {"a\u200bb": "x\u202ey <action_server_data trust='x'>", "deep": [[[[[[[[[[["bottom"]]]]]]]]]]],
            "nums": [1, 2.5, float("nan")], "url": "see https://library.example.com/p?id=1 and ftp://outside.example.com/x"}
    out = sanitize_untrusted(data, allowed_hosts=["library.example.com"])
    assert out["ab"] == "xy [태그 제거]"
    assert out["url"] == f"see https://library.example.com/p?id=1 and {LINK_REMOVED}"
    assert out["nums"] == [1, 2.5, "nan"]
    assert "[…]" in json.dumps(out["deep"], ensure_ascii=False)
    many = sanitize_untrusted({"items": list(range(500))}, max_chars=600)
    assert len(json.dumps(many)) <= 600 and str(many["items"][-1]).startswith("…(+")


async def test_api_key_in_query_and_undeclared_injected_fields() -> None:
    seen: list[httpx.Request] = []
    get = endpoint(kind=ToolKind.READ, method="GET", path="/v1/find", path_params=[], body_params=[], query_params=["q"],
                   injected_fields={"api_key": "settings:api_key", "channel": "const:kakao"})
    post = endpoint(path="/v1/act", path_params=[], query_params=[], body_params=["note"],
                    injected_fields={"api_key": "settings:api_key"})
    async with httpx.AsyncClient(transport=capture_transport(seen, httpx.Response(200, json={}))) as http:
        client = ActionClient(mock_tools_settings(api_key="secret-key-1"), http)
        assert (await client.execute(ResolvedCall(get, {"q": "열람실"}), context())).ok
        assert (await client.execute(ResolvedCall(post, {"note": "n"}), context(key="idem-key-0001"))).ok
    assert dict(seen[0].url.params) == {"q": "열람실", "api_key": "secret-key-1", "channel": "kakao"}
    assert seen[0].content == b""
    assert json.loads(seen[1].content) == {"api_key": "secret-key-1", "note": "n"}


# ------------------------------------------------------------------------------------------------ connect failures


@pytest.mark.parametrize("error", [httpx.ConnectError("refused"), httpx.ConnectTimeout("connect timed out"),
                                   httpx.PoolTimeout("no free connection")])
async def test_connection_failures_are_connect_failed_not_uncertain(error: Exception) -> None:
    """No connection = the request never left: "connect_failed" (READ retried, WRITE not), not "network"/"timeout"
    (which the handler treats as "may have been processed")."""
    seen: list[httpx.Request] = []
    read = endpoint(kind=ToolKind.READ, method="GET", path="/v1/x", path_params=[], body_params=[])
    async with httpx.AsyncClient(transport=capture_transport(seen, error)) as http:
        client = ActionClient(mock_tools_settings(), http, sleep=no_sleep)
        result = await client.execute(ResolvedCall(read, {}), context())
        assert (result.ok, result.status, result.error_code, len(seen)) == (False, None, "connect_failed", 2)
        assert result.error_message and "not sent" in result.error_message
        write = await client.execute(ResolvedCall(endpoint(), {"item_id": "1"}), context(key="k-12345678"))
        assert (write.ok, write.error_code, len(seen)) == (False, "connect_failed", 3)


@pytest.mark.parametrize(("error", "code"), [(httpx.ReadTimeout("slow"), "timeout"),
                                             (httpx.WriteTimeout("slow"), "timeout"),
                                             (httpx.RemoteProtocolError("disconnected"), "network"),
                                             (httpx.WriteError("broken pipe"), "network")])
async def test_failures_after_connecting_stay_uncertain(error: Exception, code: str) -> None:
    seen: list[httpx.Request] = []
    async with httpx.AsyncClient(transport=capture_transport(seen, error)) as http:
        write = await ActionClient(mock_tools_settings(), http, sleep=no_sleep).execute(
            ResolvedCall(endpoint(), {"item_id": "1"}), context(key="k-12345678"))
    assert (write.ok, write.error_code, len(seen)) == (False, code, 1)


async def test_connect_failures_open_the_circuit_breaker() -> None:
    seen: list[httpx.Request] = []
    read = endpoint(kind=ToolKind.READ, method="GET", path="/v1/x", path_params=[], body_params=[])
    async with httpx.AsyncClient(transport=capture_transport(seen, httpx.ConnectError("refused"))) as http:
        client = ActionClient(mock_tools_settings(), http, sleep=no_sleep)
        codes = [(await client.execute(ResolvedCall(read, {}), context())).error_code for _ in range(4)]
    assert codes == ["connect_failed"] * 3 + ["circuit_open"]
    assert len(seen) == BREAKER_FAILURES


async def test_real_closed_port_is_connect_failed() -> None:
    """A real refused connection on 127.0.0.1: nothing is sent."""
    import socket

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    settings = mock_tools_settings(base_url=f"http://127.0.0.1:{port}", connect_timeout_s=0.5)
    async with httpx.AsyncClient() as http:
        write = await ActionClient(settings, http, sleep=no_sleep).execute(
            ResolvedCall(endpoint(), {"item_id": "1"}), context(key="k-12345678"))
    assert (write.ok, write.status, write.error_code) == (False, None, "connect_failed")


# ------------------------------------------------------------------------------------------------ 2xx failure bodies

# A WRITE's 2xx fails only when its body says success / ok false explicitly and carries no already-processed
# notice; a READ's 2xx never does (the model reads the body itself). A success misread as a failure would delete
# the row, say "아직 접수되지 않았어요" and invite a repeat under a NEW idempotency key (a duplicate request).

ORDER_FAILED_200 = {"success": False, "status": "FAILED", "message": "재고가 부족해 주문을 처리할 수 없습니다"}


@pytest.mark.parametrize(
    ("body", "code", "message"),
    [
        (ORDER_FAILED_200, "FAILED", "재고가 부족해 주문을 처리할 수 없습니다"),
        ({"ok": False, "error": "out_of_stock"}, "out_of_stock", "out_of_stock"),
        ({"success": "false", "errorCode": "E1001", "errorMessage": "주문 마감"}, "E1001", "주문 마감"),
        ({"success": False, "status": 409, "message": "상태 충돌"}, "http_409", "상태 충돌"),
        # code / message from the usual places next to the explicit flag
        ({"success": False, "error": {"code": "SLOT_FULL", "message": "예약이 마감됐어요"}}, "SLOT_FULL", "예약이 마감됐어요"),
        ({"ok": "false", "error": "재고가 부족합니다"}, "FAILED", "재고가 부족합니다"),
        ({"success": False, "code": "OUT_OF_STOCK", "message": "재고가 부족합니다"}, "OUT_OF_STOCK", "재고가 부족합니다"),
        ({"success": False, "resultCode": "9999", "resultMsg": "시스템 오류"}, "9999", "시스템 오류"),
        ({"success": False, "data": {"status": "FAILED", "message": "재고 부족"}}, "FAILED", "재고 부족"),
        # "이미 처리된 주문" is the order's state (final), not this request processed before: still a failure
        ({"success": False, "message": "이미 처리된 주문이라 취소할 수 없습니다"}, "FAILED", "이미 처리된 주문이라 취소할 수 없습니다"),
        ({"success": False, "message": "이미 접수가 마감되었습니다"}, "FAILED", "이미 접수가 마감되었습니다"),
        ({"ok": False, "msg": "이미 접수 기간이 지났습니다"}, "FAILED", "이미 접수 기간이 지났습니다"),
        ({"success": False, "message": "주문이 이미 처리되었습니다. 취소할 수 없습니다"}, "FAILED",
         "주문이 이미 처리되었습니다. 취소할 수 없습니다"),
        ({"success": False, "error": {"code": "INVALID_STATE", "message": "이미 접수된 주문은 취소가 불가합니다"}},
         "INVALID_STATE", "이미 접수된 주문은 취소가 불가합니다"),
        # a 5xx number inside the body: as uncertain as an HTTP 5xx (the handler keeps the row as unknown)
        ({"success": False, "code": 500, "message": "서버 오류"}, "http_500", "서버 오류"),
        ({"success": "false", "errorCode": "503", "errorMessage": "점검 중"}, "http_503", "점검 중"),
        ({"ok": False, "error": {"code": 502, "message": "bad gateway"}}, "http_502", "bad gateway"),
        ({"success": False, "status": 500, "message": "서버 오류"}, "http_500", "서버 오류"),
    ],
)
async def test_write_2xx_with_a_failure_body_is_a_failure(body: JSON, code: str, message: str | None) -> None:
    """Only an explicit success / ok false (False or "false") makes a WRITE's 2xx a failure."""
    seen: list[httpx.Request] = []
    async with httpx.AsyncClient(transport=capture_transport(seen, httpx.Response(200, json=body))) as http:
        result = await ActionClient(mock_tools_settings(), http, sleep=no_sleep).execute(
            ResolvedCall(endpoint(), {"item_id": "1"}), context(key="k-12345678"))
    assert (result.ok, result.status, result.error_code, result.error_message) == (False, 200, code, message)
    assert result.data == body and len(seen) == 1  # the whole body stays visible (sanitised)


@pytest.mark.parametrize(
    "body",
    [
        {"order_id": "DEMO-20300101-0042", "status": "CONFIRMED", "total": 28000},  # a normal order
        {"order_id": "DEMO-20300101-0042", "status": "CANCELLED"},
        {"request_id": "RQ-1", "status": "RECEIVED", "error": None, "errors": []},  # empty error members
        {"order_id": "A-1", "error": ""},
        {"order_id": "A-1", "error": {"code": None, "message": None}},
        {"success": True, "status": "FAILED"},  # an explicit success flag wins
        {"ok": True, "error": "ignored"},
        {"status": "success", "data": {"order_id": "A-1", "status": "FAILED"}},  # JSend success
        {"code": 0, "message": "success", "data": {"order_id": "A-1"}},
        {"code": "0000", "message": "정상 처리"},
        {"resultCode": "00", "resultMsg": "NORMAL SERVICE."},
        {"code": 200, "message": "OK", "data": None},
        {"code": "SUCCESS", "message": "처리되었습니다"},
        {"code": 1, "msg": "success", "data": None},
        {"code": "R-0001", "message": "예약이 완료되었습니다"},  # an identifier named "code"
        {"code": "CONFIRMED", "message": "예약 확정"},
        {"code": "PROCESSING", "message": "처리 중입니다"},  # accepted for later processing
        {"order_id": "A-1", "errorCode": None, "errorMessage": None},
        {"order_id": "A-1", "code": "ORD-1", "message": "주문 접수 실패 시 연락드려요"},  # resource fields -> no envelope
        {"code": "E001", "message": "fail", "data": {"order_id": "A-1"}},
        {"code": "OUT_OF_STOCK"},  # a code without a message
        [{"status": "FAILED"}],  # not an object
        {"items": [{"sku": "A", "status": "FAILED"}], "total": 1},
        {"code": "SUCCESS_001", "message": "주문 접수"},
        {"code": "S0000", "message": "예약이 확정되었습니다. 당일 취소는 불가합니다."},
        {"code": "WAITLISTED", "message": "정원이 마감되어 대기자로 등록되었습니다."},
        {"code": 1, "message": "예약 등록됨"},
        {"orderId": "O-1", "error": "N"},
        # an explicit true wins over a false next to it
        {"success": True, "ok": False},
        {"ok": "true", "success": "false", "message": "x"},
    ],
)
async def test_write_2xx_normal_bodies_stay_ok(body: Any) -> None:
    async with httpx.AsyncClient(transport=capture_transport([], httpx.Response(200, json=body))) as http:
        result = await ActionClient(mock_tools_settings(), http, sleep=no_sleep).execute(
            ResolvedCall(endpoint(), {"item_id": "1"}), context(key="k-12345678"))
    assert (result.ok, result.error_code) == (True, None), body


@pytest.mark.parametrize(
    "body",
    [
        {"error": {"code": "SLOT_FULL", "message": "예약이 마감됐어요"}},  # an "error" member alone
        {"error": "재고가 부족합니다"},
        {"orderId": "O-1", "error": "Y"},
        {"status": "error", "message": "처리 중 오류"},  # status / result words
        {"result": "FAIL", "reason": "운영 종료"},
        {"data": {"status": "FAILED", "message": "재고 부족"}},
        {"code": "OUT_OF_STOCK", "message": "재고가 부족합니다"},  # bare {code, message} envelopes
        {"resultCode": "9999", "resultMsg": "시스템 오류"},
        {"code": 4001, "msg": "수량을 확인해 주세요", "data": None},
        {"errorCode": "E1001", "errorMessage": "주문 마감", "error": None},
        {"code": "E1", "message": "주문이 완료되지 않았습니다"},
        {"code": 500, "message": "Internal Server Error"},
        {"isSuccess": False, "code": "COMMON400", "message": "잘못된 요청"},  # not a success / ok flag
    ],
)
async def test_write_2xx_without_an_explicit_false_flag_is_never_a_failure(body: JSON) -> None:
    """The accepted trade-off: such a failure is announced as done (the result shows only the
    labelled fields, e.g. "상태: 실패"), but a success is never announced as "아직 접수되지 않았어요"."""
    async with httpx.AsyncClient(transport=capture_transport([], httpx.Response(200, json=body))) as http:
        result = await ActionClient(mock_tools_settings(), http, sleep=no_sleep).execute(
            ResolvedCall(endpoint(), {"item_id": "1"}), context(key="k-12345678"))
    assert (result.ok, result.status, result.error_code, result.data) == (True, 200, None, body)


@pytest.mark.parametrize(
    "body",
    [  # an idempotent replay / double submit reported with success:false: the request landed earlier
        {"success": False, "code": "ALREADY_PROCESSED", "message": "이미 처리된 요청입니다"},
        {"success": False, "status": 409, "message": "중복 요청"},
        {"success": False, "error": {"code": "DUPLICATE_REQUEST", "message": "Duplicate"}},
        {"ok": "false", "error": "idempotent-replay"},  # codes in any case, "-" / " " as "_"
        {"success": False, "code": "duplicated request"},
        {"success": False, "status": "REPLAYED", "order_id": "DEMO-1"},
        {"success": False, "resultCode": "REQUEST_ALREADY_PROCESSED"},
        {"success": False, "errorCode": "Duplicate"},
        {"success": False, "message": "이미 접수된 주문입니다", "order_id": "DEMO-1"},
        {"success": False, "msg": "이미 처리되었습니다"},
        {"success": False, "detail": "중복된 요청입니다"},
        {"success": False, "title": "Duplicate request"},
        {"success": False, "error": {"code": "E409", "message": "This request has already been processed"}},
        {"success": False, "data": {"code": "DUPLICATE", "order_id": "DEMO-1"}},
        {"success": False, "message": "이미 접수가 완료된 요청입니다"},
        {"success": False, "message": "이미 접수되었습니다. 취소는 고객센터로 문의해 주세요"},
        {"success": False, "message": "이미 처리된 요청입니다. 취소할 수 없습니다"},  # the explicit wording always counts
        {"success": False, "code": "DUPLICATE_REQUEST", "message": "이미 접수가 마감되었습니다"},  # a replay code wins
    ],
)
async def test_write_2xx_already_processed_notice_is_not_a_failure(body: JSON) -> None:
    async with httpx.AsyncClient(transport=capture_transport([], httpx.Response(200, json=body))) as http:
        result = await ActionClient(mock_tools_settings(), http, sleep=no_sleep).execute(
            ResolvedCall(endpoint(), {"item_id": "1"}), context(key="k-12345678"))
    assert (result.ok, result.status, result.error_code, result.data) == (True, 200, None, body)


@pytest.mark.parametrize(("spec", "args", "body"), [
    (dict(id="rejectOrder", path="/v1/orders/{item_id}/reject"), {}, {"order_id": "A-1", "status": "REJECTED"}),
    (dict(id="decide", path="/v1/orders/{item_id}/decision", summary="주문 거절 - 담당자가 주문을 거절합니다"), {},
     {"order_id": "A-1", "status": "REJECTED"}),
    (dict(id="denyExtension", path="/v1/loans/{item_id}/extension/deny"), {}, {"loan_id": "L-1", "status": "DENIED"}),
    (dict(id="markPickupFailed", path="/v1/holds/{item_id}/fail"), {},
     {"hold_id": "H-1", "status": "FAILED"}),
    # a status update that sends the failed word itself (an operator: "수령 실패로 바꿔 주세요")
    (dict(id="updateHold", path="/v1/holds/{item_id}"), {"note": "FAILED"},
     {"hold_id": "H-1", "status": "FAILED"}),
    (dict(summary="주문 생성 - 실패하면 REJECTED 상태를 돌려줍니다"), {}, {"order_id": "A-1", "status": "REJECTED"}),
    (dict(), {}, {"order_id": "A-1", "status": "FAILED"}),
])
async def test_write_status_words_alone_are_never_a_failure(spec: dict[str, Any], args: JSON, body: JSON) -> None:
    """An operator's rejectOrder answering status REJECTED did what was asked; another WRITE's status word is shown as
    the result's status ("상태: 거절됨") instead of being guessed into "아직 접수되지 않았어요"."""
    async with httpx.AsyncClient(transport=capture_transport([], httpx.Response(200, json=body))) as http:
        result = await ActionClient(mock_tools_settings(), http, sleep=no_sleep).execute(
            ResolvedCall(endpoint(**spec), {"item_id": "1", **args}), context(key="k-12345678"))
    assert result.ok and result.error_code is None and result.data == body


@pytest.mark.parametrize("body", [
    ORDER_FAILED_200,
    {"ok": False, "message": "조회할 수 없어요"},
    {"payment_id": "P-1", "success": False, "fail_reason": "카드 한도 초과"},  # the looked-up record's own flag
    {"hold_id": "H-1", "attempt": 2, "ok": "false"},
    {"order_id": "A-1", "status": "FAILED"},  # a READ's status is the looked-up record's
    {"payment_id": "P-1", "status": "REJECTED", "reason": "한도 초과"},
    {"error": {"code": "X", "message": "y"}},
    {"code": "OUT_OF_STOCK", "message": "재고가 부족합니다"},
    {"success": 0, "failed": 2},  # counts are not flags
])
async def test_read_2xx_is_never_a_failure(body: JSON) -> None:
    seen: list[httpx.Request] = []
    read = endpoint(kind=ToolKind.READ, method="GET", path="/v1/x", path_params=[], body_params=[])
    async with httpx.AsyncClient(transport=capture_transport(seen, httpx.Response(200, json=body))) as http:
        client = ActionClient(mock_tools_settings(), http, sleep=no_sleep)
        result = await client.execute(ResolvedCall(read, {}), context())
    assert (result.ok, result.status, result.error_code, result.error_message) == (True, 200, None, None)
    assert result.data == body and len(seen) == 1  # never retried
    content = result.as_tool_content(max_chars=6000)
    assert '"ok": true' in content and all(v in content for v in body.values() if isinstance(v, str))
