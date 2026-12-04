"""tools.openapi_loader + tools.registry: endpoint loading, overrides, tool specs, resolve."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any

import pytest

from trusted_action_agent.interfaces import EndpointSpec, ToolCall, ToolKind, ToolsSettings
from trusted_action_agent.tools.openapi_loader import classify_kind, load_endpoints, parse_injection
from trusted_action_agent.tools.registry import STRICT_MAX_UNION_PARAMS, ToolRegistry, lint_endpoints, main
from trusted_action_agent.tools.schema import strict_complexity


def write(tmp_path: Path, name: str, text: str) -> str:
    path = tmp_path / name
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return str(path)


def call(name: str, **arguments: Any) -> ToolCall:
    return ToolCall(id="call-1", name=name, arguments=arguments)


# ------------------------------------------------------------------------------------------------ loader


def test_classify_kind() -> None:
    assert classify_kind("GET", "/v1/orders/{id}") is ToolKind.READ
    assert classify_kind("head", "/x") is ToolKind.READ
    assert classify_kind("POST", "/v1/checkout/quote") is ToolKind.READ
    assert classify_kind("POST", "/v1/products/search/") is ToolKind.READ
    assert classify_kind("POST", "/v1/orders:search") is ToolKind.READ
    assert classify_kind("POST", "/v1/orders") is ToolKind.WRITE
    assert classify_kind("POST", "/v1/quotes") is ToolKind.WRITE  # only exact suffixes count
    assert classify_kind("POST", "/v1/orders/{order_id}/cancel") is ToolKind.WRITE
    assert classify_kind("DELETE", "/v1/orders/{id}") is ToolKind.WRITE
    assert classify_kind("post", "/v1/seats/{seat_id}:validate") is ToolKind.READ


@pytest.mark.parametrize("method", ["DELETE", "PUT", "PATCH", "patch"])
@pytest.mark.parametrize("path", ["/v1/orders/{id}/validate", "/v1/reservations/{id}/preview",
                                  "/v1/orders:search", "/v1/checkout/quote/", "/v1/x/estimate"])
def test_classify_kind_read_suffix_is_post_only(method: str, path: str) -> None:
    # A state-changing method stays WRITE (confirmation required) even on a read-looking path.
    assert classify_kind(method, path) is ToolKind.WRITE


def test_parse_injection() -> None:
    assert parse_injection("settings:api_key") == ("settings", "api_key")
    assert parse_injection("const:true") == ("const", True)
    assert parse_injection("const:3") == ("const", 3)
    assert parse_injection("const:kakao") == ("const", "kakao")
    assert parse_injection("ctx:customer_ref") == ("ctx", "customer_ref")
    with pytest.raises(ValueError):
        parse_injection("ctx:password")


def test_registry_yaml_format(tmp_path: Path) -> None:
    spec = write(tmp_path, "registry.yaml", """
        components:
          Reason: {type: string, maxLength: 50}
        endpoints:
          - id: findOrders
            method: get
            path: /orders/{order_id}/lines
            summary: 주문 줄 조회
            input_schema:
              type: object
              properties:
                order_id: {type: string}
                limit: {type: integer, minimum: 1}
          - id: extend
            method: POST
            path: /extensions
            summary: 연장 신청
            requires_customer_ref: true
            forbidden_fields: [amount]
            input_schema:
              type: object
              required: [reason]
              properties:
                reason: {$ref: "#/components/Reason"}
                amount: {type: integer}
    """)
    find, extend = load_endpoints(spec)
    assert (find.kind, find.path_params, find.query_params, find.body_params) == (ToolKind.READ, ["order_id"], ["limit"], [])
    assert find.input_schema["required"] == ["order_id"]
    assert (extend.kind, extend.body_params, extend.requires_customer_ref) == (ToolKind.WRITE, ["reason", "amount"], True)
    assert extend.input_schema["properties"]["reason"] == {"type": "string", "maxLength": 50}
    assert extend.summary == "연장 신청" and extend.forbidden_fields == ["amount"]
    with pytest.raises(ValueError, match="unknown key"):
        load_endpoints(write(tmp_path, "bad.yaml", "endpoints:\n  - {id: a, method: GET, path: /a, colour: red}\n"))
    with pytest.raises(ValueError, match="neither"):
        load_endpoints(write(tmp_path, "empty.yaml", "foo: 1\n"))


FASTAPI_STYLE = """
openapi: 3.1.0
info: {title: Example actions, version: "1"}
servers: [{url: "https://action.example.com/api"}]
components:
  securitySchemes:
    bearer: {type: http, scheme: bearer}
  schemas:
    Item:
      type: object
      required: [sku, qty]
      properties:
        sku: {type: string, title: Sku}
        qty: {type: integer, exclusiveMinimum: 0, title: Qty}
        id: {type: string, readOnly: true}
    Order:
      allOf:
        - {$ref: "#/components/schemas/Base"}
        - type: object
          required: [items]
          properties:
            items: {type: array, items: {$ref: "#/components/schemas/Item"}}
            note: {anyOf: [{type: string}, {type: "null"}], title: Note}
    Base:
      type: object
      properties:
        channel: {type: string, enum: [kakao, web]}
    Node:
      type: object
      properties:
        child: {$ref: "#/components/schemas/Node"}
paths:
  /orders/{order_id}:
    parameters:
      - {name: order_id, in: path, required: true, schema: {type: string}}
    get:
      operationId: read order.v2
      parameters:
        - {name: X-Trace, in: header, required: true, schema: {type: string}}
      responses: {"200": {description: ok}}
    put:
      operationId: read order.v2
      requestBody:
        required: true
        content:
          application/json:
            schema: {$ref: "#/components/schemas/Order"}
      responses: {"200": {description: ok}}
  /trees:
    post:
      requestBody:
        content:
          application/json:
            schema: {type: array, items: {$ref: "#/components/schemas/Node"}}
      responses: {"200": {description: ok}}
  /legacy:
    get:
      operationId: legacy
      parameters:
        - {name: size, in: query, schema: {type: integer, minimum: 1, exclusiveMaximum: true, maximum: 10, nullable: true}}
      responses: {"200": {description: ok}}
"""


def test_openapi_31_fastapi_style_document(tmp_path: Path) -> None:
    get, put, trees, legacy = load_endpoints(write(tmp_path, "openapi.yaml", FASTAPI_STYLE))
    assert (get.id, put.id) == ("read_order_v2", "read_order_v2_2")  # sanitised + de-duplicated
    assert get.path_params == ["order_id"] and get.kind is ToolKind.READ
    assert put.kind is ToolKind.WRITE and put.path_params == ["order_id"]
    assert put.body_params == ["channel", "items", "note"]
    assert put.input_schema["required"] == ["order_id", "items"]
    item = put.input_schema["properties"]["items"]["items"]
    assert "id" not in item["properties"]  # readOnly dropped from inputs
    assert item["properties"]["qty"]["exclusiveMinimum"] == 0
    assert trees.id == "post_trees" and trees.body_params == ["body"]
    assert trees.input_schema["properties"]["body"]["items"]["properties"]["child"]["description"] == "(recursive structure)"
    size = legacy.input_schema["properties"]["size"]
    assert size == {"type": ["integer", "null"], "minimum": 1, "exclusiveMaximum": 10}
    registry = ToolRegistry([get, put, trees, legacy], ToolsSettings())
    for spec in registry.tool_specs():
        assert spec.input_schema["type"] == "object"


def test_swagger2_document(tmp_path: Path) -> None:
    spec = write(tmp_path, "swagger.yaml", """
        swagger: "2.0"
        info: {title: s, version: "1"}
        basePath: /v2
        paths:
          /pets:
            get:
              operationId: findPets
              parameters:
                - {name: limit, in: query, type: integer, maximum: 50}
            post:
              operationId: addPet
              parameters:
                - name: body
                  in: body
                  required: true
                  schema: {$ref: "#/definitions/Pet"}
        definitions:
          Pet:
            type: object
            required: [name]
            properties:
              name: {type: string}
    """)
    find, add = load_endpoints(spec)
    assert find.input_schema["properties"]["limit"] == {"type": "integer", "maximum": 50}
    assert (add.kind, add.body_params, add.input_schema["required"]) == (ToolKind.WRITE, ["name"], ["name"])


def test_path_keys_with_a_query_part_share_one_route(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    spec = write(tmp_path, "openapi.json", json.dumps({
        "openapi": "3.1.0", "info": {"title": "t", "version": "1"},
        "paths": {
            "/v1/reservations?member_id=": {"get": {"operationId": "reservations-by-member", "parameters": [
                {"name": "X-Example-Header", "in": "header", "required": True, "schema": {"type": "string"}},
                {"name": "member_id", "in": "query", "required": True, "schema": {"type": "string"}}]}},
            "/v1/reservations?seat_id=": {"get": {"operationId": "reservations-by-seat", "parameters": [
                {"name": "seat_id", "in": "query", "required": True, "schema": {"type": "string"}}]}},
            "/v1/seats?zone=": {"get": {"parameters": [
                {"name": "floor", "in": "query", "schema": {"type": "string"}}]}},
        },
    }))
    by_member, by_seat, undeclared = load_endpoints(spec)
    assert (by_member.id, by_member.path, by_member.query_params) == (
        "reservations-by-member", "/v1/reservations", ["member_id"])
    assert (by_seat.id, by_seat.path, by_seat.query_params) == ("reservations-by-seat", "/v1/reservations", ["seat_id"])
    assert by_member.input_schema["required"] == ["member_id"]  # the header never reaches the LLM schema
    assert "X-Example-Header" not in by_member.input_schema["properties"]
    assert (undeclared.id, undeclared.path) == ("get_v1_seats_zone", "/v1/seats")  # slug from the key
    assert "query 'zone' in the path key" in caplog.text


# ------------------------------------------------------------------------------------------------ tool specs


def many_endpoints(count: int, optional_each: int) -> list[EndpointSpec]:
    props = {f"p{i}": {"type": "string"} for i in range(optional_each)}
    return [
        EndpointSpec(id=f"search{n}", method="GET", path=f"/s{n}", kind=ToolKind.READ, summary=f"search {n}",
                     input_schema={"type": "object", "properties": dict(props), "required": []},
                     query_params=list(props))
        for n in range(count)
    ]


def test_strict_budget_downgrades_extra_tools() -> None:
    registry = ToolRegistry(many_endpoints(10, 2), ToolsSettings())
    specs = registry.tool_specs()
    strict = [s for s in specs if s.strict]
    loose = [s for s in specs if not s.strict]
    assert len(strict) == STRICT_MAX_UNION_PARAMS // 2 and len(loose) == 2
    assert sum(strict_complexity(s.input_schema)[0] for s in strict) <= STRICT_MAX_UNION_PARAMS
    for spec in loose:  # original optionality, no null unions, still closed
        assert spec.input_schema["required"] == [] and spec.input_schema["additionalProperties"] is False
        assert spec.input_schema["properties"]["p0"] == {"type": "string"}
    assert [s.name for s in specs] == [f"search{n}" for n in range(10)]  # order kept


# ------------------------------------------------------------------------------------------------ resolve


def _fields(endpoint: EndpointSpec) -> dict[str, Any]:
    return {name: getattr(endpoint, name) for name in EndpointSpec.__dataclass_fields__}


def test_summarize_write_fallback_and_missing_fields(tmp_path: Path) -> None:
    spec = write(tmp_path, "registry.yaml", """
        endpoints:
          - id: requestExtension
            method: POST
            path: /extensions
            summary: 연장 신청
            forbidden_fields: [amount]
            input_schema:
              type: object
              properties:
                order_id: {type: string}
                items: {type: array, items: {type: object, properties: {sku: {type: string}, qty: {type: integer}}}}
                amount: {type: integer}
          - id: templated
            method: POST
            path: /t
            confirm_template: "{order_id} / {items[0][sku]} / {missing}"
            input_schema: {type: object, properties: {order_id: {type: string}, items: {type: array}}}
    """)
    registry = ToolRegistry(load_endpoints(spec), ToolsSettings())
    extension = registry.resolve(call("requestExtension", order_id="A-1", items=[{"sku": "DEMO-1", "qty": 2}], amount=99))
    text = registry.summarize_write(extension)

    assert text == "다음 작업을 진행할까요?\n- 작업: 연장 신청\n- order id: A-1\n- items: DEMO-1 x2"
    assert "99" not in text
    templated = registry.resolve(call("templated", order_id="B-2", items=[{"sku": "S"}]))
    assert registry.summarize_write(templated) == "B-2 / S / -"
    broken = registry.resolve(call("templated", order_id="B-2", items=[]))  # {items[0]} -> IndexError
    assert registry.summarize_write(broken).startswith("다음 작업을 진행할까요?")


# ------------------------------------------------------------------------------------------------ lint / describe / CLI


def test_load_resolves_relative_paths_from_project_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)  # defaults are relative ("examples/library/openapi.yaml")
    registry = ToolRegistry.load(ToolsSettings())
    assert len(registry.endpoints()) == 4
    with pytest.raises(FileNotFoundError):
        ToolRegistry.load(ToolsSettings(spec_path="config/missing.yaml"))


def test_registry_rejects_bad_ids() -> None:
    bad = EndpointSpec(id="bad id", method="GET", path="/x", kind=ToolKind.READ, summary="", input_schema={"type": "object"})
    with pytest.raises(ValueError, match="invalid endpoint id"):
        ToolRegistry([bad], ToolsSettings())
    ok = EndpointSpec(id="dup", method="GET", path="/x", kind=ToolKind.READ, summary="", input_schema={"type": "object"})
    with pytest.raises(ValueError, match="duplicate"):
        ToolRegistry([ok, ok], ToolsSettings())


def test_lint_warns_about_open_objects() -> None:
    """Objects that accept arbitrary extra keys are an injection surface (price/role)."""
    schema = {
        "type": "object",
        "properties": {
            "qty": {"type": "integer"},
            "details": {"type": "object", "additionalProperties": True},
            "meta": {"type": "object"},
            "items": {"type": "array", "items": {"type": "object", "properties": {"sku": {"type": "string"}},
                                                 "additionalProperties": {"type": "string"}}},
            "closed": {"type": "object", "properties": {"a": {"type": "string"}}},
        },
        "additionalProperties": False,
    }
    ep = EndpointSpec(id="createThing", method="POST", path="/v1/things", kind=ToolKind.WRITE, summary="x",
                      input_schema=schema, body_params=list(schema["properties"]), requires_idempotency_key=True,
                      requires_customer_ref=True, confirm_template="ok?")
    open_warnings = [w for w in lint_endpoints([ep]) if "arbitrary extra fields" in w]
    assert sorted(w.split(": ")[1].split(" ")[0] for w in open_warnings) == ["details", "items", "meta"]


RSV_SPEC = """\
openapi: 3.0.3
info: {title: rsv, version: "1"}
paths:
  /v1/reservations:
    post:
      operationId: createReservation
      summary: 예약 생성
      requestBody:
        required: true
        content:
          application/json:
            schema:
              type: object
              required: [seat, time_slot, party_size]
              properties:
                seat: {type: string, enum: [A01, A02, B01]}
                time_slot: {type: string, enum: [T1030, T1100]}
                party_size: {type: integer}
                seat_type: {type: string, enum: [WINDOW_SEAT, TERRACE]}
      responses:
        "201": {description: ok}
"""


@pytest.mark.parametrize(("template", "expected"), [
    ("좌석 {seat}, 시간 {time_slot}, {party_size}명, {seat_type}으로 예약할까요?",
     "좌석 A01, 시간 T1030, 4명, window seat으로 예약할까요?"),
    (None, "다음 작업을 진행할까요?\n- 작업: 예약 생성\n- 좌석 번호: A01\n- time slot: T1030\n- 인원: 4\n- 좌석: window seat"),
])
def test_confirm_card_shows_enum_codes_with_digits_as_they_are(tmp_path: Path, template: str | None,
                                                               expected: str) -> None:
    """a seat 'A01' read 'a 01' and a slot 'T1030' read 't 1030' on the card; only word
    codes without a display name (WINDOW_SEAT) are spelled out."""
    from trusted_action_agent.agent import evidence
    from trusted_action_agent.guard.output_guard import OutputGuard
    from trusted_action_agent.interfaces import GuardSettings, ResolvedCall

    entry: dict[str, Any] = {"kind": "write"}
    if template:
        entry["confirm_template"] = template
    overrides = tmp_path / "rsv.overrides.json"
    overrides.write_text(json.dumps({"endpoints": {"createReservation": entry}}, ensure_ascii=False), encoding="utf-8")
    reg = ToolRegistry.load(ToolsSettings(spec_path=write(tmp_path, "rsv.yaml", RSV_SPEC), overrides_path=str(overrides)))
    endpoint = reg.get("createReservation")
    args = {"seat": "A01", "time_slot": "T1030", "party_size": 4, "seat_type": "WINDOW_SEAT"}
    details = None if template else evidence.confirm_details(args, None, schema=endpoint.input_schema)
    summary = reg.summarize_write(ResolvedCall(endpoint=endpoint, args=args), details=details)
    assert summary == expected
    guard = OutputGuard(GuardSettings(), system_prompt="역할: 도우미", tool_names=reg.tool_names(), template_texts=[])
    assert guard.filter(summary).action == "ok"


@pytest.mark.parametrize(("code", "shown"), [
    ("A01", "A01"), ("B2", "B2"), ("T1030", "T1030"), ("R-1001", "R-1001"), ("S-12", "S-12"), ("ROOM_2F", "ROOM_2F"),
    ("WINDOW_SEAT", "window seat"), ("windowSeat", "window seat"), ("GOLD_PLUS", "gold plus"),  # word codes
    ("main", "main"), ("DAMAGED", "DAMAGED"),  # words
    ("SEAT_A01_WINDOW_SIDE_PREMIUM_X1", "seat a 01 window side premium…"),  # longer than a code: never raw
])
def test_enum_text_keeps_short_codes_and_spells_out_word_codes(code: str, shown: str) -> None:
    from trusted_action_agent.tools.registry import enum_text

    schema = {"type": "string", "enum": [code]}
    assert enum_text(code, schema) == shown
    assert enum_text(code, {**schema, "x-enum-descriptions": ["창가"]}) == "창가"  # a display name always wins
