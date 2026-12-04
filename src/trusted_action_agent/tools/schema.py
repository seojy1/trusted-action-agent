"""JSON-schema helpers for strict tool mode and argument validation.

sanitize_for_strict(schema, *, all_required=True) returns a deep copy that both
Anthropic (``tools[].strict``) and OpenAI (strict function tools) accept. Recursively:
  - keywords strict mode does not support (STRICT_UNSUPPORTED_KEYWORDS and any other unknown keyword)
    are REMOVED and their meaning is appended to the node's "description", e.g.
    "수량 (minimum: 1, maximum: 100)"; $schema/$id/$comment/xml/externalDocs/discriminator/readOnly/
    writeOnly and vendor extensions (x-*) are dropped silently
  - OpenAPI 3.0 ``nullable: true``, type lists containing "null" and enums containing null become a
    ``{"anyOf": [<schema>, {"type": "null"}]}`` union; oneOf -> anyOf; allOf is merged (merge_all_of)
  - every object gets ``"additionalProperties": false``. With all_required (the default) "required"
    lists every property and the originally optional ones become nullable unions with "(optional)"
    in front of their description: OpenAI strict mode demands all-required, and anyOf+null is the
    Optional form both vendors' SDK strict normalisers produce (pydantic style). Not ``type: [T, "null"]``:
    Anthropic's SDK transformer rejects type lists while both SDKs pass anyOf+null through unchanged
    (see tests/test_tools_schema.py).
    all_required=False keeps the original "required" (tools sent with strict=False, registry.py).
  - a node without "type" gets one inferred (object/array/enum value type), else "string" with
    "(free-form value)"; arrays without items get free-form items
  - a leftover "$ref" -> ValueError (the loader resolves references first)
validate_args(schema, args) validates with jsonschema Draft 2020-12 (+ FormatChecker: date, time,
  email, ipv4/6, uuid...) against the ORIGINAL schema, so the limits moved into descriptions are still
  enforced in code. Objects are closed (unknown fields rejected) unless the schema explicitly allows
  additionalProperties. Returns short violation strings (safe to show the LLM); [] = valid.
Helpers shared with the loader/registry: merge_all_of, strip_optional_nulls, remove_fields,
  strip_fields, strict_complexity.
"""
from __future__ import annotations

import copy
import json
from collections.abc import Iterable, Iterator
from functools import lru_cache
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker

from trusted_action_agent.interfaces import JSON

__all__ = [
    "sanitize_for_strict",
    "validate_args",
    "STRICT_UNSUPPORTED_KEYWORDS",
    "merge_all_of",
    "strip_optional_nulls",
    "remove_fields",
    "strip_fields",
    "strict_complexity",
]

STRICT_UNSUPPORTED_KEYWORDS: tuple[str, ...] = (
    "minLength", "maxLength", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "pattern",
    "format", "minItems", "maxItems", "uniqueItems", "multipleOf", "default", "example", "examples",
    "nullable", "readOnly", "writeOnly", "deprecated", "$schema", "xml", "externalDocs",
)

# Keywords handled structurally by _sanitize (everything else becomes a description note or is dropped).
_STRUCTURAL = frozenset({
    "type", "enum", "const", "description", "title", "properties", "required", "additionalProperties",
    "items", "anyOf", "oneOf", "allOf",
})
# Keywords with no meaning for the model: dropped without a note.
_SILENT = frozenset({
    "$schema", "$id", "$comment", "$defs", "definitions", "xml", "externalDocs", "discriminator",
    "readOnly", "writeOnly", "nullable", "contentEncoding", "contentMediaType",
})
# Sub-schema containers walked by _closed (validation copy).
_SUBSCHEMA_KEYS = frozenset({
    "items", "additionalProperties", "anyOf", "oneOf", "not", "prefixItems", "contains", "if", "then",
    "else", "propertyNames", "unevaluatedProperties", "unevaluatedItems",
})
_TITLE_MAX = 40
_NOTE_VALUE_MAX = 80
_MAX_VIOLATIONS = 8
_MESSAGE_MAX = 200


# ------------------------------------------------------------------------------------------------
# sanitize_for_strict
# ------------------------------------------------------------------------------------------------


def sanitize_for_strict(schema: JSON, *, all_required: bool = True) -> JSON:
    """Strict-mode copy of an object schema (see module docstring). Raises ValueError for a
    non-object root or an unresolved $ref."""
    if not isinstance(schema, dict):
        raise ValueError("tool input schema must be a JSON object schema")
    out = _sanitize(schema, all_required)
    if out.get("type") != "object":
        raise ValueError(f"tool input schema root must be an object, got {out.get('type', 'a union')!r}")
    return out


def _sanitize(node: Any, all_required: bool) -> JSON:
    if node is True or node is None:
        node = {}
    if not isinstance(node, dict):
        raise ValueError(f"invalid schema node: {node!r:.80}")
    if "$ref" in node:
        raise ValueError(f"unresolved $ref {node['$ref']!r}: resolve references before sanitizing")
    if "allOf" in node:
        node = merge_all_of(node)
    notes: list[str] = []
    raw_type = node.get("type")
    if isinstance(raw_type, str):
        types = [raw_type]
    elif isinstance(raw_type, list):
        types = [t for t in raw_type if isinstance(t, str)]
    else:
        types = []
    union = node.get("anyOf") if isinstance(node.get("anyOf"), list) else node.get("oneOf")
    if types and set(types) == {"null"} and not isinstance(union, list):
        return {"type": "null"}
    nullable = node.get("nullable") is True or "null" in types
    types = [t for t in types if t != "null"]

    out: JSON
    if isinstance(union, list):
        variants: list[JSON] = []
        for variant in union:
            sanitized = _sanitize(variant, all_required)
            for part in sanitized["anyOf"] if _pure_union(sanitized) else [sanitized]:
                if _is_null(part):
                    nullable = True
                else:
                    variants.append(part)
        if not variants:
            out = {"type": "string"}
            notes.append("free-form value")
        elif len(variants) == 1:
            out = dict(variants[0])
        else:
            out = {"anyOf": variants}
        if "enum" in node:
            notes.append(_note("enum", node["enum"]))
    else:
        typ = types[0] if types else _infer_type(node)
        if typ is None:
            typ = "string"
            notes.append("free-form value")
        if len(types) > 1:
            notes.append("also accepts: " + ", ".join(types[1:]))
        out = {"type": typ}
        if typ == "object":
            _sanitize_object(node, out, notes, all_required)
        elif typ == "array":
            items = node.get("items")
            out["items"] = _sanitize(items if isinstance(items, dict) else {}, all_required)
        enum = node.get("enum")
        if isinstance(enum, list) and enum:
            if all(v is None or isinstance(v, (str, int, float, bool)) for v in enum):
                values = [v for v in enum if v is not None]
                nullable = nullable or len(values) < len(enum)
                if values:
                    out["enum"] = values
            else:
                notes.append(_note("enum", enum))
        if "const" in node:
            if isinstance(node["const"], (str, int, float, bool)):
                out["const"] = node["const"]
            else:
                notes.append(_note("const", node["const"]))

    for key, value in node.items():
        if key in _STRUCTURAL or key in _SILENT or key.startswith("x-") or (key == "default" and value is None):
            continue
        notes.append(_note(key, value))
    title = node.get("title")
    if isinstance(title, str) and 0 < len(title.strip()) <= _TITLE_MAX:
        out["title"] = title.strip()
    own = node.get("description")
    base = own if isinstance(own, str) and own.strip() else out.get("description")
    description = _describe(base if isinstance(base, str) else None, notes)
    if description:
        out["description"] = description
    return _nullable(out) if nullable else out


def _sanitize_object(node: JSON, out: JSON, notes: list[str], all_required: bool) -> None:
    props = node.get("properties") if isinstance(node.get("properties"), dict) else {}
    raw_required = node.get("required") if isinstance(node.get("required"), list) else []
    required = [r for r in raw_required if isinstance(r, str) and r in props]
    sanitized: JSON = {}
    for name, sub in props.items():
        schema = _sanitize(sub, all_required)
        if all_required and name not in required:
            schema = _optional(schema)
        sanitized[name] = schema
    out["properties"] = sanitized
    out["required"] = list(sanitized) if all_required else required
    out["additionalProperties"] = False
    extra = node.get("additionalProperties")
    if not props and (extra is True or isinstance(extra, dict)):
        notes.append("free-form object: strict mode allows no keys")


def _infer_type(node: JSON) -> str | None:
    if isinstance(node.get("properties"), dict) or "additionalProperties" in node or "required" in node:
        return "object"
    if "items" in node or "minItems" in node or "maxItems" in node:
        return "array"
    values = node.get("enum") if isinstance(node.get("enum"), list) else ([node["const"]] if "const" in node else [])
    sample = next((v for v in values if v is not None), None)
    if isinstance(sample, bool):
        return "boolean"
    if isinstance(sample, int):
        return "integer"
    if isinstance(sample, float):
        return "number"
    if isinstance(sample, str):
        return "string"
    if any(k in node for k in ("minLength", "maxLength", "pattern", "format")):
        return "string"
    if any(k in node for k in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf")):
        return "number"
    return None


def _is_null(schema: JSON) -> bool:
    return schema.get("type") == "null" and "anyOf" not in schema


def _pure_union(schema: JSON) -> bool:
    return isinstance(schema.get("anyOf"), list) and not (set(schema) - {"anyOf", "description", "title"})


def _allows_null(schema: JSON) -> bool:
    return isinstance(schema.get("anyOf"), list) and any(_is_null(v) for v in schema["anyOf"])


def _nullable(schema: JSON) -> JSON:
    if _is_null(schema) or _allows_null(schema):
        return schema
    inner = dict(schema)
    description = inner.pop("description", None)
    title = inner.pop("title", None)
    variants = inner["anyOf"] if _pure_union(inner) else [inner]
    out: JSON = {"anyOf": [*variants, {"type": "null"}]}
    if title:
        out["title"] = title
    if description:
        out["description"] = description
    return out


def _optional(schema: JSON) -> JSON:
    out = _nullable(schema)
    description = str(out.get("description") or "")
    if not description.startswith("(optional)"):
        out["description"] = f"(optional) {description}".rstrip()
    return out


def _note(key: str, value: Any) -> str:
    if key == "deprecated" and value is True:
        return "deprecated"
    if isinstance(value, str):
        text = value
    elif isinstance(value, bool):
        text = "true" if value else "false"
    else:
        text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    if len(text) > _NOTE_VALUE_MAX:
        text = text[: _NOTE_VALUE_MAX - 1] + "…"
    return f"{key}: {text}"


def _describe(base: str | None, notes: list[str]) -> str:
    parts = [" ".join(base.split())] if base and base.strip() else []
    if notes:
        parts.append("(" + ", ".join(notes) + ")")
    return " ".join(parts)


# ------------------------------------------------------------------------------------------------
# allOf merging
# ------------------------------------------------------------------------------------------------


def merge_all_of(schema: JSON) -> JSON:
    """Fold ``allOf`` parts into one schema: properties merged (recursively when both define one),
    required unioned, otherwise the first value wins and the parent's own keywords win over the parts.
    Returns a new top-level dict; nested values are shared with the input (copy before mutating)."""
    parts = schema.get("allOf")
    if not isinstance(parts, list):
        return schema
    out: JSON = {k: v for k, v in schema.items() if k != "allOf"}
    for part in parts:
        if not isinstance(part, dict):
            continue
        part = merge_all_of(part)
        for key, value in part.items():
            if key == "properties" and isinstance(value, dict):
                props = dict(out.get("properties") or {})
                for name, sub in value.items():
                    old = props.get(name)
                    both = isinstance(old, dict) and isinstance(sub, dict)
                    props[name] = merge_all_of({"allOf": [old, sub]}) if both else sub
                out["properties"] = props
            elif key == "required" and isinstance(value, list):
                out["required"] = list(dict.fromkeys([*(out.get("required") or []), *value]))
            elif key not in out:
                out[key] = value
    return out


# ------------------------------------------------------------------------------------------------
# validation
# ------------------------------------------------------------------------------------------------


def validate_args(schema: JSON, args: JSON) -> list[str]:
    """Validate tool arguments against the original (unsanitised) schema; [] means valid."""
    if not isinstance(args, dict):
        return ["(root): arguments must be a JSON object"]
    try:
        validator = _validator(json.dumps(schema, sort_keys=True, ensure_ascii=False, default=str))
        errors = sorted(
            validator.iter_errors(args), key=lambda e: ([str(p) for p in e.absolute_path], e.message)
        )
    except Exception as exc:  # broken schema (e.g. a regex Python cannot compile) must not crash a turn
        return [f"(schema): cannot validate arguments ({type(exc).__name__})"]
    out = [f"{_error_path(e.absolute_path)}: {_short(e.message)}" for e in errors[:_MAX_VIOLATIONS]]
    if len(errors) > _MAX_VIOLATIONS:
        out.append(f"... and {len(errors) - _MAX_VIOLATIONS} more")
    return out


@lru_cache(maxsize=512)
def _validator(schema_json: str) -> Draft202012Validator:
    return Draft202012Validator(_closed(json.loads(schema_json)), format_checker=FormatChecker())


def _closed(node: Any) -> Any:
    """Copy where every object schema with properties rejects unknown keys unless it says otherwise."""
    if isinstance(node, list):
        return [_closed(v) for v in node]
    if not isinstance(node, dict):
        return node
    if "allOf" in node:
        node = merge_all_of(node)
    out: JSON = {}
    for key, value in node.items():
        if key == "properties" and isinstance(value, dict):
            out[key] = {name: _closed(sub) for name, sub in value.items()}
        elif key in _SUBSCHEMA_KEYS:
            out[key] = _closed(value)
        else:
            out[key] = value
    if isinstance(out.get("properties"), dict) and "additionalProperties" not in out and "patternProperties" not in out:
        out["additionalProperties"] = False
    return out


def _error_path(parts: Iterable[Any]) -> str:
    out = ""
    for part in parts:
        if isinstance(part, int):
            out += f"[{part}]"
        else:
            out += f".{part}" if out else str(part)
    return out or "(root)"


def _short(message: str) -> str:
    text = " ".join(str(message).split())
    return text if len(text) <= _MESSAGE_MAX else text[: _MESSAGE_MAX - 1] + "…"


# ------------------------------------------------------------------------------------------------
# argument / schema surgery
# ------------------------------------------------------------------------------------------------


def strip_optional_nulls(schema: JSON | None, value: Any) -> Any:
    """Drop ``None`` values of properties that are optional and do not accept null (strict-mode
    models send null for "omitted"). Recurses into nested objects and arrays; returns new containers."""
    if isinstance(value, dict) and isinstance(schema, dict):
        schema = merge_all_of(schema)
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        required = set(schema.get("required") or [])
        out: JSON = {}
        for key, item in value.items():
            sub = props.get(key)
            if item is None and key not in required and not (isinstance(sub, dict) and _raw_allows_null(sub)):
                continue
            out[key] = strip_optional_nulls(sub if isinstance(sub, dict) else None, item)
        return out
    if isinstance(value, list):
        items = schema.get("items") if isinstance(schema, dict) else None
        return [strip_optional_nulls(items if isinstance(items, dict) else None, v) for v in value]
    return value


def _raw_allows_null(schema: JSON) -> bool:
    if schema.get("nullable") is True:
        return True
    typ = schema.get("type")
    if typ == "null" or (isinstance(typ, list) and "null" in typ):
        return True
    if isinstance(schema.get("enum"), list) and None in schema["enum"]:
        return True
    for key in ("anyOf", "oneOf"):
        variants = schema.get(key)
        if isinstance(variants, list) and any(isinstance(v, dict) and _raw_allows_null(v) for v in variants):
            return True
    constrained = ("type", "properties", "items", "enum", "const", "anyOf", "oneOf", "allOf")
    return not any(k in schema for k in constrained)


def remove_fields(schema: JSON, paths: Iterable[str]) -> JSON:
    """Deep copy of ``schema`` without the given properties. Paths are dotted ("attendees.member_id");
    array levels are traversed through "items". Removed names also leave "required". Expects allOf
    to be merged already (the loader does that)."""
    out = copy.deepcopy(schema)
    for path in paths:
        parts = [p for p in str(path).split(".") if p]
        node: JSON | None = out
        for part in parts[:-1]:
            node = _child_object(node, part) if node is not None else None
        if not parts or node is None:
            continue
        props = node.get("properties")
        if isinstance(props, dict):
            props.pop(parts[-1], None)
        if isinstance(node.get("required"), list):
            node["required"] = [r for r in node["required"] if r != parts[-1]]
    return out


def _child_object(node: JSON, name: str) -> JSON | None:
    props = node.get("properties")
    child = props.get(name) if isinstance(props, dict) else None
    while isinstance(child, dict) and isinstance(child.get("items"), dict):
        child = child["items"]
    return child if isinstance(child, dict) else None


def strip_fields(args: JSON, paths: Iterable[str]) -> tuple[JSON, list[str]]:
    """Copy of ``args`` without the dotted ``paths`` (lists are traversed); returns (args, removed)."""
    out = copy.deepcopy(args)
    removed: list[str] = []
    for path in paths:
        parts = [p for p in str(path).split(".") if p]
        if not parts:
            continue
        for container in _containers(out, parts[:-1]):
            if parts[-1] in container:
                del container[parts[-1]]
                removed.append(".".join(parts))
    return out, sorted(set(removed))


def _containers(node: Any, parts: list[str]) -> Iterator[JSON]:
    if isinstance(node, list):
        for item in node:
            yield from _containers(item, parts)
    elif isinstance(node, dict):
        if not parts:
            yield node
        elif parts[0] in node:
            yield from _containers(node[parts[0]], parts[1:])


def strict_complexity(schema: JSON) -> tuple[int, int]:
    """(union_params, optional_params) of a sanitized schema, counted like Anthropic's strict-mode
    limits: every node using anyOf or a type list, and every property missing from "required"."""
    unions = optional = 0
    for node in _nodes(schema):
        if isinstance(node.get("anyOf"), list) or isinstance(node.get("type"), list):
            unions += 1
        props = node.get("properties")
        if isinstance(props, dict):
            required = set(node.get("required") or [])
            optional += sum(1 for name in props if name not in required)
    return unions, optional


def _nodes(node: Any) -> Iterator[JSON]:
    if not isinstance(node, dict):
        return
    yield node
    props = node.get("properties")
    if isinstance(props, dict):
        for sub in props.values():
            yield from _nodes(sub)
    yield from _nodes(node.get("items"))
    for sub in node.get("anyOf") or []:
        yield from _nodes(sub)
