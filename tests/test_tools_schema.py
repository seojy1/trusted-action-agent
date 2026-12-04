"""tools.schema: strict-mode sanitiser, argument validation and schema/arg helpers."""
from __future__ import annotations

import copy
from typing import Any, Iterator

import pytest

from trusted_action_agent.interfaces import JSON
from trusted_action_agent.tools.openapi_loader import load_endpoints
from trusted_action_agent.tools.schema import (
    STRICT_UNSUPPORTED_KEYWORDS,
    merge_all_of,
    remove_fields,
    sanitize_for_strict,
    strict_complexity,
    strip_fields,
    strip_optional_nulls,
    validate_args,
)

# Keywords both vendors accept in strict schemas (Anthropic structured-outputs docs + OpenAI strict rules).
STRICT_OK = {"type", "enum", "const", "description", "title", "properties", "required", "additionalProperties", "items", "anyOf"}


@pytest.fixture
def schemas(sample_openapi_path: str) -> dict[str, JSON]:
    loaded = {e.id: e.input_schema for e in load_endpoints(sample_openapi_path)}
    loaded["createQuote"] = {
        "type": "object",
        "required": ["branch", "items", "contact"],
        "properties": {
            "branch": {"type": "string", "enum": ["main", "annex"]},
            "items": {"type": "array", "minItems": 1, "items": {
                "type": "object", "required": ["sku", "qty"], "properties": {
                    "sku": {"type": "string"}, "qty": {"type": "integer", "minimum": 1, "maximum": 100},
                },
            }},
            "contact": {"type": "object", "required": ["name", "phone", "address"], "properties": {
                "name": {"type": "string", "maxLength": 20},
                "phone": {"type": "string", "pattern": "^01[0-9]-?[0-9]{3,4}-?[0-9]{4}$"},
                "address": {"type": "string"},
            }},
            "desired_date": {"type": "string", "format": "date"},
        },
    }
    loaded["getOrder"] = {
        "type": "object", "required": ["order_id"],
        "properties": {"order_id": {"type": "string", "pattern": "^DEMO-[0-9]{8}-[0-9]{4}$"}},
    }
    loaded["listOpenings"] = {
        "type": "object", "properties": {"days": {"type": "integer", "default": 7, "maximum": 30}},
    }
    loaded["listEvents"] = {
        "type": "object", "properties": {key: {"type": "string"} for key in ("type", "from", "to")},
    }
    loaded["listProducts"] = {
        "type": "object", "required": ["branch"],
        "properties": {"branch": {"type": "string", "enum": ["main", "annex"]}},
    }
    return loaded


def nodes(node: Any) -> Iterator[JSON]:
    if isinstance(node, dict):
        yield node
        for sub in (node.get("properties") or {}).values():
            yield from nodes(sub)
        yield from nodes(node.get("items"))
        for sub in node.get("anyOf") or []:
            yield from nodes(sub)


def assert_strict_compatible(schema: JSON) -> None:
    for node in nodes(schema):
        assert set(node) <= STRICT_OK, set(node) - STRICT_OK
        assert not (set(node) & set(STRICT_UNSUPPORTED_KEYWORDS))
        if "properties" in node:
            assert node["additionalProperties"] is False
            assert node["required"] == list(node["properties"])
        if "anyOf" not in node:
            assert isinstance(node.get("type"), str), node


def test_unsupported_keywords_are_moved_into_descriptions(schemas: dict[str, JSON]) -> None:
    quote = sanitize_for_strict(schemas["createQuote"])
    assert_strict_compatible(quote)
    qty = quote["properties"]["items"]["items"]["properties"]["qty"]
    assert qty["type"] == "integer"
    assert "minimum: 1" in qty["description"] and "maximum: 100" in qty["description"]
    contact = quote["properties"]["contact"]["properties"]
    assert "pattern: ^01[0-9]-?[0-9]{3,4}-?[0-9]{4}$" in contact["phone"]["description"]
    assert "maxLength: 20" in contact["name"]["description"]
    assert "minItems: 1" in quote["properties"]["items"]["description"]
    assert "format: date" in quote["properties"]["desired_date"]["description"]
    order = sanitize_for_strict(schemas["getOrder"])
    assert "pattern: ^DEMO-[0-9]{8}-[0-9]{4}$" in order["properties"]["order_id"]["description"]


def test_every_object_is_closed_and_fully_required(schemas: dict[str, JSON]) -> None:
    for name, schema in schemas.items():
        sanitized = sanitize_for_strict(schema)
        assert_strict_compatible(sanitized)
        for node in nodes(sanitized):
            if node.get("type") == "object":
                assert node["additionalProperties"] is False, name
                assert set(node["required"]) == set(node["properties"]), name


def test_optional_params_become_nullable_unions(schemas: dict[str, JSON]) -> None:
    quote = sanitize_for_strict(schemas["createQuote"])
    assert quote["properties"]["desired_date"] == {
        "anyOf": [{"type": "string"}, {"type": "null"}],
        "description": "(optional) (format: date)",
    }
    days = sanitize_for_strict(schemas["listOpenings"])["properties"]["days"]
    assert days["anyOf"] == [{"type": "integer"}, {"type": "null"}]
    assert days["description"].startswith("(optional)")
    assert "default: 7" in days["description"] and "maximum: 30" in days["description"]
    branch = sanitize_for_strict(schemas["listProducts"])["properties"]["branch"]
    assert branch == {"type": "string", "enum": ["main", "annex"]}  # required: unchanged


def test_all_required_false_keeps_original_required(schemas: dict[str, JSON]) -> None:
    loose = sanitize_for_strict(schemas["createQuote"], all_required=False)
    assert loose["required"] == ["branch", "items", "contact"]
    assert loose["properties"]["desired_date"]["type"] == "string"
    assert loose["additionalProperties"] is False


def test_nullable_forms_type_lists_and_enums() -> None:
    schema = {
        "type": "object",
        "required": ["a", "b", "c"],
        "properties": {
            "a": {"type": ["string", "null"], "enum": ["x", "y", None]},
            "b": {"type": "integer", "nullable": True, "description": "count"},
            "c": {"oneOf": [{"type": "string"}, {"type": "integer"}, {"type": "null"}]},
            "d": {"type": "object", "properties": {"k": {"type": "string"}}},
        },
    }
    out = sanitize_for_strict(schema)
    assert_strict_compatible(out)
    assert out["properties"]["a"] == {"anyOf": [{"type": "string", "enum": ["x", "y"]}, {"type": "null"}]}
    assert out["properties"]["b"] == {"anyOf": [{"type": "integer"}, {"type": "null"}], "description": "count"}
    assert out["properties"]["c"]["anyOf"] == [{"type": "string"}, {"type": "integer"}, {"type": "null"}]
    d = out["properties"]["d"]
    assert d["description"] == "(optional)"
    assert d["anyOf"][0] == {"type": "object", "properties": {"k": {"anyOf": [{"type": "string"}, {"type": "null"}],
                                                                       "description": "(optional)"}},
                             "required": ["k"], "additionalProperties": False}


def test_all_of_merge_inference_and_free_form_values() -> None:
    schema = {
        "allOf": [
            {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]},
            {"properties": {"b": {"enum": [1, 2]}, "c": {}, "d": {"type": "array"}, "e": {"maxLength": 3}}},
        ],
        "x-internal": True,
        "description": "merged",
    }
    out = sanitize_for_strict(schema)
    assert_strict_compatible(out)
    assert out["description"] == "merged"
    props = out["properties"]
    assert props["a"] == {"type": "string"}
    assert props["b"]["anyOf"][0] == {"type": "integer", "enum": [1, 2]}
    assert props["c"]["anyOf"][0] == {"type": "string"} and "free-form value" in props["c"]["description"]
    assert props["d"]["anyOf"][0]["items"] == {"type": "string", "description": "(free-form value)"}
    assert props["e"]["anyOf"][0] == {"type": "string"} and "maxLength: 3" in props["e"]["description"]


def test_null_defaults_add_no_noise() -> None:
    fastapi_style = {"type": "object", "properties": {"note": {"anyOf": [{"type": "string"}, {"type": "null"}],
                                                               "default": None, "title": "Note"}}}
    assert sanitize_for_strict(fastapi_style)["properties"]["note"] == {
        "anyOf": [{"type": "string"}, {"type": "null"}], "title": "Note", "description": "(optional)"}


def test_sanitize_rejects_refs_and_non_object_roots() -> None:
    with pytest.raises(ValueError, match="unresolved"):
        sanitize_for_strict({"type": "object", "properties": {"a": {"$ref": "#/components/schemas/A"}}})
    with pytest.raises(ValueError, match="root"):
        sanitize_for_strict({"type": "string"})
    original = {"type": "object", "properties": {"q": {"type": "string", "maxLength": 5}}}
    snapshot = copy.deepcopy(original)
    sanitize_for_strict(original)
    assert original == snapshot  # input never mutated


def test_vendor_sdk_strict_normalisers_leave_our_schemas_unchanged(schemas: dict[str, JSON]) -> None:
    """Both installed SDKs ship a 'make this schema strict-compatible' helper; on our output they must
    be no-ops (Anthropic: lib/_parse/_transform.transform_schema; OpenAI: lib/_pydantic)."""
    anthropic_transform = pytest.importorskip("anthropic.lib._parse._transform").transform_schema
    openai_strict = pytest.importorskip("openai.lib._pydantic")._ensure_strict_json_schema
    for name, schema in schemas.items():
        sanitized = sanitize_for_strict(schema)
        assert anthropic_transform(copy.deepcopy(sanitized)) == sanitized, name
        mine = copy.deepcopy(sanitized)
        assert openai_strict(mine, path=(), root=mine) == sanitized, name


def test_validate_args_enforces_original_limits(schemas: dict[str, JSON]) -> None:
    quote = schemas["createQuote"]
    person = {"name": "가상인", "phone": "010-0000-0000", "address": "가상시 예시구 열람로 12"}
    ok = {"branch": "main", "items": [{"sku": "ITEM-B", "qty": 2}], "contact": person}
    assert validate_args(quote, ok) == []
    for bad_qty in (0, 101, "2"):
        errors = validate_args(quote, {**ok, "items": [{"sku": "ITEM-B", "qty": bad_qty}]})
        assert errors and errors[0].startswith("items[0].qty:"), errors
    assert any("unexpected" in e for e in validate_args(quote, {**ok, "price": 1}))
    assert any("unexpected" in e for e in validate_args(quote, {**ok, "items": [{"sku": "A", "qty": 1, "unit_price": 1}]}))
    assert validate_args(quote, {**ok, "desired_date": "6월 1일"})  # format: date is checked
    assert validate_args(quote, {**ok, "desired_date": "2030-05-28"}) == []
    assert validate_args(quote, {**ok, "contact": {**person, "phone": "02-123"}})  # pattern
    order = schemas["getOrder"]
    assert validate_args(order, {"order_id": "DEMO-20300524-0012"}) == []
    assert validate_args(order, {"order_id": "../admin"})
    assert validate_args(order, {}) == ["(root): 'order_id' is a required property"]
    assert validate_args(order, ["not", "an", "object"]) == ["(root): arguments must be a JSON object"]  # type: ignore[arg-type]


def test_validate_args_respects_explicit_additional_properties_and_broken_schemas() -> None:
    open_schema = {"type": "object", "properties": {"a": {"type": "string"}}, "additionalProperties": True}
    assert validate_args(open_schema, {"a": "x", "b": 1}) == []
    broken = {"type": "object", "properties": {"a": {"type": "string", "pattern": "(?<bad"}}}
    assert validate_args(broken, {"a": "x"})[0].startswith("(schema):")


def test_strip_optional_nulls(schemas: dict[str, JSON]) -> None:
    quote = schemas["createQuote"]
    args = {"branch": "main", "desired_date": None, "items": [{"sku": "A", "qty": 1}], "contact": None, "zzz": None}
    assert strip_optional_nulls(quote, args) == {"branch": "main", "items": [{"sku": "A", "qty": 1}], "contact": None}
    nullable = {"type": "object", "properties": {"n": {"type": ["string", "null"]}, "m": {"type": "string"}}}
    assert strip_optional_nulls(nullable, {"n": None, "m": None}) == {"n": None}


def test_remove_and_strip_fields_with_dotted_paths() -> None:
    schema = {
        "type": "object",
        "required": ["items", "confirmed"],
        "properties": {
            "confirmed": {"type": "boolean"},
            "items": {"type": "array", "items": {"type": "object", "required": ["sku", "unit_price"],
                                                 "properties": {"sku": {"type": "string"}, "unit_price": {"type": "integer"}}}},
        },
    }
    out = remove_fields(schema, ["confirmed", "items.unit_price", "missing.path"])
    assert list(out["properties"]) == ["items"] and out["required"] == ["items"]
    assert out["properties"]["items"]["items"]["required"] == ["sku"]
    assert "unit_price" in schema["properties"]["items"]["items"]["properties"]  # original intact
    args = {"confirmed": True, "items": [{"sku": "A", "unit_price": 1}, {"sku": "B"}]}
    stripped, removed = strip_fields(args, ["confirmed", "items.unit_price"])
    assert stripped == {"items": [{"sku": "A"}, {"sku": "B"}]}
    assert removed == ["confirmed", "items.unit_price"]
    assert args["confirmed"] is True  # original intact


def test_strict_complexity_counts_unions_and_optionals(schemas: dict[str, JSON]) -> None:
    assert strict_complexity(sanitize_for_strict(schemas["listEvents"])) == (3, 0)  # type/from/to optional
    assert strict_complexity(sanitize_for_strict(schemas["listEvents"], all_required=False)) == (0, 3)
    assert strict_complexity(sanitize_for_strict(schemas["reserveSeat"])) == (0, 0)


def test_merge_all_of_merges_properties_and_required() -> None:
    merged = merge_all_of({
        "description": "parent",
        "allOf": [
            {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"], "description": "part"},
            {"properties": {"a": {"maxLength": 3}, "b": {"type": "integer"}}, "required": ["b", "a"]},
        ],
    })
    assert merged["description"] == "parent" and merged["type"] == "object"
    assert merged["required"] == ["a", "b"]
    assert merged["properties"]["a"] == {"type": "string", "maxLength": 3}
