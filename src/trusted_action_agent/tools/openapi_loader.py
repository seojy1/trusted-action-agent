"""Load EndpointSpecs from an OpenAPI 3.x / Swagger 2.0 document or the simple registry YAML.

Rules:
- OpenAPI: one EndpointSpec per (path, method), in document order (get/put/post/delete/patch/head/
  options). id = operationId (characters outside [A-Za-z0-9_-] -> "_", <= 64 chars) or the slug
  "<method>_<path>"; a duplicate id gets "_2", "_3"... and "call_action" is renamed (generic tool name).
  input_schema = one object schema merging path params, query params and the JSON requestBody
  properties (required = union; a non-object body becomes a single "body" property flagged
  RAW_BODY_FLAG). A name may appear in several param lists (e.g. path and body): the client sends the
  value to each place. Path-item parameters are merged with operation parameters. A path key with a
  query part ("/reservations?member_id=", used by specs that put two searches on one route) is the route
  before "?" (sent and matched as "/reservations"); the slug id still uses the whole key, and a name after
  "?" that is not a declared query parameter is logged.
- Local $refs (#/...) are resolved recursively and cycle-safe (a recursive ref becomes a free-form
  object); external refs -> ValueError. OpenAPI 3.0 quirks are normalised to JSON Schema 2020-12 so
  validate_args can enforce them: nullable -> type/enum/anyOf with null, boolean exclusiveMinimum/
  Maximum -> numbers, readOnly properties dropped from inputs, allOf merged, Swagger "file" -> string,
  uncompilable patterns dropped (logged), x-* / discriminator / xml / externalDocs dropped - except the
  enum display names in ENUM_LABEL_KEYS (x-enum-descriptions, x-enumNames, ...), kept for the
  confirmation summary (registry.enum_text); the LLM schemas drop every x-* key (schema.sanitize_for_strict).
- kind: classify_kind(method, path) - GET/HEAD/OPTIONS -> READ; PUT/PATCH/DELETE -> WRITE; POST -> WRITE
  except paths whose last segment (or ":verb") is in READ_POST_SUFFIXES. Misclassifying a WRITE as READ
  would skip the confirmation, so the exception is POST-only (DELETE .../validate stays WRITE) and only
  exact suffix matches count; anything else is fixed via overrides.
- Header params: customer_ref_header -> requires_customer_ref; idempotency_header (or any header name
  containing "idempotency") -> requires_idempotency_key; api_key_header / Authorization ignored; any
  other required header is logged (inject it via overrides: {"header:<Name>": "const:<value>"}).
  Header and cookie params never enter input_schema: the LLM never sets headers.
- Overrides YAML: {"default_enabled": true|false, "endpoints": {<id>: {kind, enabled, summary,
  forbidden_fields, injected_fields, confirm_template, requires_customer_ref, requires_idempotency_key}}}.
  Unknown ids or keys -> ValueError (fail fast at startup). default_enabled: false = allowlist mode
  (endpoints not listed are disabled). forbidden_fields may be dotted paths into nested objects/arrays
  ("attendees.member_id"). injected_fields values: "const:<JSON literal or text>" | "ctx:customer_ref" |
  "ctx:idempotency_key" | "ctx:turn_id" | "ctx:user_key" (raw botUserKey - only if the server demands
  it) | "settings:api_key" (ACTION_API_KEY for servers that want it in the query/body); keys are
  top-level field names or "header:<Name>". Top-level "x-*" keys are ignored (room for YAML anchors).
- Registry YAML (no OpenAPI): {"endpoints": [{id, method, path, kind?, summary?, input_schema?,
  path_params?, query_params?, body_params?, requires_customer_ref?, requires_idempotency_key?,
  injected_fields?, forbidden_fields?, confirm_template?, enabled?}]}. When the param lists are omitted
  they are derived: {name} placeholders -> path; other properties -> query for GET/HEAD/OPTIONS/DELETE,
  else body. Local $refs inside the file are resolved too.
- Paths are appended verbatim to ToolsSettings.base_url, so ACTION_API_BASE_URL must include any base
  path from servers[0].url / basePath (logged when the spec has one).
"""
from __future__ import annotations

import copy
import dataclasses
import datetime as dt
import json
import logging
import re
import string
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

from trusted_action_agent.interfaces import GENERIC_TOOL_NAME, JSON, EndpointSpec, ToolKind
from trusted_action_agent.logging_setup import log_event
from trusted_action_agent.tools.schema import merge_all_of

__all__ = [
    "load_endpoints",
    "classify_kind",
    "parse_injection",
    "iter_placeholders",
    "resolve_config_path",
    "READ_POST_SUFFIXES",
    "RAW_BODY_FLAG",
    "ENUM_LABEL_KEYS",
    "CTX_SOURCES",
    "SETTINGS_SOURCES",
]

READ_POST_SUFFIXES: tuple[str, ...] = ("quote", "search", "estimate", "preview", "validate")
RAW_BODY_FLAG = "x-trusted-action-agent-raw-body"  # marks the synthetic "body" property of a non-object JSON body
#: Vendor keys giving display names to enum values (a list aligned with "enum", or a value -> name map).
#: Kept in input schemas for the confirmation summary only; every other x-* key is dropped.
ENUM_LABEL_KEYS: tuple[str, ...] = ("x-enum-descriptions", "x-enumDescriptions", "x-enum-names", "x-enumNames",
                                    "x-enum-labels")
CTX_SOURCES = frozenset({"ctx:customer_ref", "ctx:idempotency_key", "ctx:turn_id", "ctx:user_key"})
SETTINGS_SOURCES = frozenset({"settings:api_key"})  # the API key outside a header (query/body)

_HTTP_METHODS = ("get", "put", "post", "delete", "patch", "head", "options")
_READ_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_OVERRIDE_KEYS = frozenset({
    "kind", "enabled", "summary", "forbidden_fields", "injected_fields", "confirm_template",
    "requires_customer_ref", "requires_idempotency_key",
})
_REGISTRY_KEYS = _OVERRIDE_KEYS | {"id", "method", "path", "input_schema", "path_params", "query_params", "body_params"}
_ID_OK = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_PLACEHOLDER = re.compile(r"\{([^{}/]+)\}")
_QUERY_KEY_NAME = re.compile(r"(?:^|&)([^=&]+)")  # "member_id=&x=1" -> member_id, x
_SUMMARY_MAX = 300
_PROJECT_ROOT = Path(__file__).resolve().parents[3]

log = logging.getLogger(__name__)


# ------------------------------------------------------------------------------------------------
# public helpers
# ------------------------------------------------------------------------------------------------


def classify_kind(method: str, path: str) -> ToolKind:
    """READ for safe methods and for POST endpoints whose last segment (or ":verb") is in
    READ_POST_SUFFIXES; every other method (PUT/PATCH/DELETE...) is WRITE whatever the path."""
    upper = method.upper()
    if upper in _READ_METHODS:
        return ToolKind.READ
    if upper != "POST":
        return ToolKind.WRITE
    last = path.rstrip("/").rsplit("/", 1)[-1].rsplit(":", 1)[-1].lower()
    return ToolKind.READ if last in READ_POST_SUFFIXES else ToolKind.WRITE


def parse_injection(source: str) -> tuple[str, Any]:
    """"const:<v>" -> ("const", JSON value or the raw text); "ctx:<attr>" -> ("ctx", attr);
    "settings:api_key" -> ("settings", "api_key"). Raises ValueError for anything else."""
    if not isinstance(source, str):
        raise ValueError(f"injected source must be a string, got {source!r}")
    if source.startswith("const:"):
        raw = source[len("const:"):]
        try:
            return "const", json.loads(raw)
        except ValueError:
            return "const", raw
    if source in CTX_SOURCES:
        return "ctx", source[len("ctx:"):]
    if source in SETTINGS_SOURCES:
        return "settings", source[len("settings:"):]
    allowed = sorted(CTX_SOURCES | SETTINGS_SOURCES)
    raise ValueError(f"injected source {source!r} must be 'const:<value>' or one of {allowed}")


def resolve_config_path(path: str) -> str:
    """Relative config paths resolve against the working directory first, then the project root."""
    candidate = Path(path)
    if candidate.is_absolute() or candidate.exists():
        return str(candidate)
    fallback = _PROJECT_ROOT / candidate
    return str(fallback) if fallback.exists() else str(candidate)


def load_endpoints(
    spec_path: str,
    overrides_path: str | None = None,
    *,
    customer_ref_header: str = "X-Customer-Ref",
    idempotency_header: str = "Idempotency-Key",
    api_key_header: str = "X-API-Key",
) -> list[EndpointSpec]:
    """Endpoints from an OpenAPI/Swagger document or a registry YAML, with overrides applied."""
    doc = _read_document(spec_path)
    if isinstance(doc, dict) and ("openapi" in doc or "swagger" in doc):
        headers = _Headers(customer_ref_header.lower(), idempotency_header.lower(), api_key_header.lower())
        endpoints = _OpenAPIReader(doc, spec_path, headers).endpoints()
    elif isinstance(doc, dict) and isinstance(doc.get("endpoints"), list):
        endpoints = _from_registry(doc, spec_path)
    else:
        raise ValueError(f"{spec_path}: neither an OpenAPI/Swagger document nor a registry YAML with an 'endpoints' list")
    if overrides_path:
        endpoints = _apply_overrides(endpoints, _read_document(overrides_path), overrides_path)
    ids = [e.id for e in endpoints]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"{spec_path}: duplicate endpoint ids {duplicates}")
    log_event(
        log, "tool.load", spec=spec_path, overrides=overrides_path, endpoints=len(endpoints),
        read=sum(e.kind is ToolKind.READ for e in endpoints), write=sum(e.kind is ToolKind.WRITE for e in endpoints),
        disabled=[e.id for e in endpoints if not e.enabled],
    )
    return endpoints


# ------------------------------------------------------------------------------------------------
# documents
# ------------------------------------------------------------------------------------------------


def _read_document(path: str) -> Any:
    text = Path(path).read_text(encoding="utf-8-sig")
    try:
        return _plain(yaml.safe_load(text))
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: invalid YAML/JSON: {exc}") from exc


def _plain(node: Any) -> Any:
    """YAML turns unquoted dates into date objects and may produce non-string keys: normalise."""
    if isinstance(node, dict):
        return {str(k): _plain(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_plain(v) for v in node]
    if isinstance(node, (dt.date, dt.datetime)):
        return node.isoformat()
    return node


def _warn(message: str) -> None:
    log_event(log, "tool.load_warning", message, level=logging.WARNING)


@dataclasses.dataclass(frozen=True, slots=True)
class _Headers:
    customer_ref: str
    idempotency: str
    api_key: str


class _Resolver:
    """Local $ref resolution + OpenAPI 3.0 -> JSON Schema 2020-12 normalisation."""

    def __init__(self, doc: JSON, source: str) -> None:
        self.doc = doc
        self.source = source

    def lookup(self, ref: str) -> Any:
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{self.source}: only local $refs (#/...) are supported, got {ref!r}")
        node: Any = self.doc
        for raw in ref[2:].split("/"):
            part = raw.replace("~1", "/").replace("~0", "~")
            if isinstance(node, dict) and part in node:
                node = node[part]
            elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
                node = node[int(part)]
            else:
                raise ValueError(f"{self.source}: cannot resolve $ref {ref!r}")
        return node

    def deref(self, node: Any) -> Any:
        """Resolve a $ref chain at this node only (parameters, requestBodies, path items)."""
        seen: set[str] = set()
        while isinstance(node, dict) and "$ref" in node:
            ref = node["$ref"]
            if ref in seen:
                raise ValueError(f"{self.source}: circular $ref {ref!r}")
            seen.add(ref)
            target = self.lookup(ref)
            siblings = {k: v for k, v in node.items() if k != "$ref"}
            node = {**target, **siblings} if isinstance(target, dict) else target
        return node

    def schema(self, node: Any, stack: tuple[str, ...] = ()) -> JSON:
        """Fully resolved, normalised deep copy of a schema."""
        if not isinstance(node, dict):
            return {}
        if "$ref" in node:
            ref = node["$ref"]
            if ref in stack:
                _warn(f"{self.source}: recursive schema {ref} replaced by a free-form object")
                return {"type": "object", "description": "(recursive structure)"}
            target = self.lookup(ref)
            merged = {**target, **{k: v for k, v in node.items() if k != "$ref"}} if isinstance(target, dict) else {}
            return self.schema(merged, (*stack, ref))
        out: JSON = {}
        for key, value in node.items():
            if key.startswith("x-") and key != RAW_BODY_FLAG and key not in ENUM_LABEL_KEYS:
                continue
            if key == "properties" and isinstance(value, dict):
                out[key] = {name: self.schema(sub, stack) for name, sub in value.items()}
            elif key in ("items", "additionalProperties", "not", "contains", "propertyNames", "if", "then", "else"):
                if isinstance(value, dict):
                    out[key] = self.schema(value, stack)
                elif key == "items" and isinstance(value, list):  # draft-04 tuple form -> first item
                    out[key] = self.schema(value[0], stack) if value else {}
                else:
                    out[key] = value
            elif key in ("allOf", "anyOf", "oneOf", "prefixItems") and isinstance(value, list):
                out[key] = [self.schema(v, stack) for v in value]
            elif key in ("$defs", "definitions", "patternProperties", "dependentSchemas", "discriminator", "xml", "externalDocs"):
                continue
            else:
                out[key] = copy.deepcopy(value)
        return self._normalise(out)

    def _normalise(self, node: JSON) -> JSON:
        if "allOf" in node:
            node = merge_all_of(node)
        if node.pop("nullable", False) is True:
            _add_null(node)
        for key, bound in (("exclusiveMinimum", "minimum"), ("exclusiveMaximum", "maximum")):
            value = node.get(key)
            if isinstance(value, bool):  # OpenAPI 3.0 / draft-04 boolean form
                node.pop(key)
                if value and bound in node:
                    node[key] = node.pop(bound)
        if node.get("type") == "file":
            node["type"] = "string"
        props = node.get("properties")
        if isinstance(props, dict):
            read_only = [k for k, v in props.items() if isinstance(v, dict) and v.get("readOnly") is True]
            for name in read_only:
                props.pop(name)
            if read_only and isinstance(node.get("required"), list):
                node["required"] = [r for r in node["required"] if r not in read_only]
        pattern = node.get("pattern")
        if isinstance(pattern, str):
            try:
                re.compile(pattern)
            except re.error:
                node.pop("pattern")
                _warn(f"{self.source}: dropped pattern Python cannot compile: {pattern!r}")
        return node


def _add_null(node: JSON) -> None:
    typ = node.get("type")
    if isinstance(typ, str):
        node["type"] = [typ, "null"]
    elif isinstance(typ, list) and "null" not in typ:
        node["type"] = [*typ, "null"]
    elif typ is None:
        for key in ("anyOf", "oneOf"):
            if isinstance(node.get(key), list):
                node[key] = [*node[key], {"type": "null"}]
                break
    if isinstance(node.get("enum"), list) and None not in node["enum"]:
        node["enum"] = [*node["enum"], None]


# ------------------------------------------------------------------------------------------------
# OpenAPI / Swagger
# ------------------------------------------------------------------------------------------------


class _OpenAPIReader:
    def __init__(self, doc: JSON, source: str, headers: _Headers) -> None:
        self.doc = doc
        self.source = source
        self.headers = headers
        self.resolver = _Resolver(doc, source)
        self.seen_ids: set[str] = set()

    def endpoints(self) -> list[EndpointSpec]:
        self._log_spec_hints()
        out: list[EndpointSpec] = []
        paths = self.doc.get("paths") or {}
        if not isinstance(paths, dict):
            raise ValueError(f"{self.source}: 'paths' must be a mapping")
        for path, raw_item in paths.items():
            item = self.resolver.deref(raw_item)
            if not isinstance(item, dict) or not str(path).startswith("/"):
                continue
            shared = item.get("parameters") if isinstance(item.get("parameters"), list) else []
            for method in _HTTP_METHODS:
                operation = item.get(method)
                if isinstance(operation, dict):
                    out.append(self._endpoint(str(path), method.upper(), operation, shared))
        if not out:
            raise ValueError(f"{self.source}: no operations found under 'paths'")
        return out

    def _log_spec_hints(self) -> None:
        servers = self.doc.get("servers")
        first = servers[0].get("url") if isinstance(servers, list) and servers and isinstance(servers[0], dict) else None
        base_path = urlsplit(first).path if isinstance(first, str) else self.doc.get("basePath")
        if isinstance(base_path, str) and base_path.strip("/"):
            _warn(f"{self.source}: spec base path {base_path!r} - include it in ACTION_API_BASE_URL")
        components = self.doc.get("components") if isinstance(self.doc.get("components"), dict) else {}
        schemes = components.get("securitySchemes") or self.doc.get("securityDefinitions") or {}
        for name, scheme in (schemes.items() if isinstance(schemes, dict) else []):
            scheme = self.resolver.deref(scheme)
            if not isinstance(scheme, dict):
                continue
            if scheme.get("type") == "apiKey" and scheme.get("in") == "header":
                if str(scheme.get("name", "")).lower() != self.headers.api_key:
                    _warn(f"{self.source}: security scheme {name!r} uses header {scheme.get('name')!r}; set ACTION_API_KEY_HEADER")
            elif scheme.get("type") in ("http", "oauth2", "openIdConnect") and self.headers.api_key != "authorization":
                _warn(f"{self.source}: security scheme {name!r} ({scheme.get('type')}): set ACTION_API_KEY_HEADER=Authorization and ACTION_API_KEY='Bearer <token>'")

    def _endpoint(self, key: str, method: str, op: JSON, shared: list[Any]) -> EndpointSpec:
        endpoint_id = self._endpoint_id(op, method, key)
        # a path key "/reservations?member_id=" (several searches on one route, one key each) -> route "/reservations";
        # the query names after "?" are only a discriminator, the declared query parameters are what is sent
        path, _, key_query = key.partition("?")
        properties: JSON = {}
        required: list[str] = []
        path_params: list[str] = []
        query_params: list[str] = []
        body_params: list[str] = []
        form: JSON = {}
        form_required: list[str] = []
        requires_ref = requires_idem = False
        body: JSON | None = None
        body_required = False
        for param in self._parameters(shared, op.get("parameters")):
            name, where = param.get("name"), param.get("in")
            if not isinstance(name, str) or not name:
                continue
            lowered = name.lower()
            if where == "header":
                if lowered == self.headers.customer_ref:
                    requires_ref = True
                elif lowered == self.headers.idempotency or "idempotency" in lowered:
                    requires_idem = True
                elif lowered not in (self.headers.api_key, "authorization") and param.get("required"):
                    _warn(f"{endpoint_id}: required header {name!r} is not sent; add injected_fields "
                          f"{{'header:{name}': 'const:<value>'}} in the overrides")
                continue
            if where == "cookie":
                if param.get("required"):
                    _warn(f"{endpoint_id}: required cookie {name!r} is not supported")
                continue
            if where == "body":  # Swagger 2.0
                body, body_required = self.resolver.schema(param.get("schema") or {}), bool(param.get("required"))
                continue
            if where == "formData":  # Swagger 2.0
                form[name] = self._param_schema(param)
                if param.get("required"):
                    form_required.append(name)
                continue
            if where not in ("path", "query"):
                continue
            properties[name] = self._param_schema(param)
            if where == "path":
                path_params.append(name)
                required.append(name)
            else:
                query_params.append(name)
                if param.get("required"):
                    required.append(name)
        for name in _PLACEHOLDER.findall(path):
            if name not in path_params:
                _warn(f"{endpoint_id}: path placeholder {{{name}}} is not declared; treated as a required string")
                properties.setdefault(name, {"type": "string"})
                path_params.append(name)
                required.append(name)
        for name in _QUERY_KEY_NAME.findall(key_query):
            if name not in query_params:
                _warn(f"{endpoint_id}: query {name!r} in the path key {key!r} is not a declared query parameter")
        if form:
            body, body_required = {"type": "object", "properties": form, "required": form_required}, True
            _warn(f"{endpoint_id}: formData body will be sent as JSON")
        request_body = self.resolver.deref(op.get("requestBody")) if op.get("requestBody") else None
        if isinstance(request_body, dict):
            body, body_required = self._json_body(endpoint_id, request_body), bool(request_body.get("required"))
        if body is not None:
            body = merge_all_of(body)
            if body.get("type") == "object" or isinstance(body.get("properties"), dict):
                body_props = body.get("properties") if isinstance(body.get("properties"), dict) else {}
                for name, sub in body_props.items():
                    properties.setdefault(name, sub)
                    body_params.append(name)
                if body_required:
                    required.extend(r for r in body.get("required") or [] if r in body_props)
            elif body:
                properties["body"] = {**body, RAW_BODY_FLAG: True}
                body_params.append("body")
                if body_required:
                    required.append("body")
        return EndpointSpec(
            id=endpoint_id,
            method=method,
            path=path,
            kind=classify_kind(method, path),
            summary=_summary(op, method, path),
            input_schema={
                "type": "object",
                "properties": properties,
                "required": list(dict.fromkeys(required)),
                "additionalProperties": False,
            },
            path_params=path_params,
            query_params=query_params,
            body_params=body_params,
            requires_customer_ref=requires_ref,
            requires_idempotency_key=requires_idem,
        )

    def _endpoint_id(self, op: JSON, method: str, path: str) -> str:
        raw = op.get("operationId")
        if isinstance(raw, str) and raw.strip():
            base = re.sub(r"[^A-Za-z0-9_-]+", "_", raw.strip()).strip("_")
        else:
            base = re.sub(r"[^A-Za-z0-9]+", "_", f"{method.lower()}_{path}").strip("_")
        base = (base or "endpoint")[:64]
        if base == GENERIC_TOOL_NAME:
            base = f"{base}_op"
        endpoint_id, n = base, 2
        while endpoint_id in self.seen_ids:
            suffix = f"_{n}"
            endpoint_id, n = base[: 64 - len(suffix)] + suffix, n + 1
        if endpoint_id != base:
            _warn(f"{self.source}: duplicate operation id {base!r} renamed to {endpoint_id!r}")
        self.seen_ids.add(endpoint_id)
        return endpoint_id

    def _parameters(self, shared: list[Any], own: Any) -> list[JSON]:
        merged: dict[tuple[str, str], JSON] = {}
        for raw in [*shared, *(own if isinstance(own, list) else [])]:
            param = self.resolver.deref(raw)
            if isinstance(param, dict):
                merged[(str(param.get("name")), str(param.get("in")))] = param
        return list(merged.values())

    def _param_schema(self, param: JSON) -> JSON:
        if isinstance(param.get("schema"), dict):
            schema = self.resolver.schema(param["schema"])
        elif isinstance(param.get("content"), dict) and param["content"]:
            media = next(iter(param["content"].values()))
            schema = self.resolver.schema(media.get("schema") if isinstance(media, dict) else {})
        else:  # Swagger 2.0: the schema keywords live on the parameter itself
            keys = ("type", "format", "items", "enum", "default", "minimum", "maximum", "exclusiveMinimum",
                    "exclusiveMaximum", "minLength", "maxLength", "pattern", "minItems", "maxItems",
                    "uniqueItems", "multipleOf")
            schema = self.resolver.schema({k: param[k] for k in keys if k in param})
        if isinstance(param.get("description"), str) and param["description"].strip():
            schema["description"] = param["description"]
        if "example" in param and "example" not in schema:
            schema["example"] = copy.deepcopy(param["example"])
        if param.get("deprecated") is True:
            schema["deprecated"] = True
        return schema

    def _json_body(self, endpoint_id: str, request_body: JSON) -> JSON | None:
        content = request_body.get("content") if isinstance(request_body.get("content"), dict) else {}
        media = None
        for content_type, candidate in content.items():
            if content_type.split(";")[0].strip().lower() == "application/json":
                media = candidate
                break
        if media is None:
            media = next((c for t, c in content.items() if "json" in t.lower()), None)
        if media is None and content:
            content_type, media = next(iter(content.items()))
            _warn(f"{endpoint_id}: request body {content_type!r} is not JSON; it will be sent as JSON")
        if not isinstance(media, dict):
            return None
        return self.resolver.schema(media.get("schema") or {})


def _summary(op: JSON, method: str, path: str) -> str:
    summary = " ".join(str(op.get("summary") or "").split())
    description = " ".join(str(op.get("description") or "").split())
    if description and description != summary:
        summary = f"{summary} - {description}" if summary else description
    summary = summary or f"{method} {path}"
    return summary if len(summary) <= _SUMMARY_MAX else summary[: _SUMMARY_MAX - 1] + "…"


# ------------------------------------------------------------------------------------------------
# registry YAML
# ------------------------------------------------------------------------------------------------


def _from_registry(doc: JSON, source: str) -> list[EndpointSpec]:
    resolver = _Resolver(doc, source)
    out: list[EndpointSpec] = []
    for index, raw in enumerate(doc["endpoints"]):
        where = f"{source}: endpoints[{index}]"
        if not isinstance(raw, dict):
            raise ValueError(f"{where} must be a mapping")
        unknown = sorted(set(raw) - _REGISTRY_KEYS)
        if unknown:
            raise ValueError(f"{where}: unknown key(s) {unknown}; allowed: {sorted(_REGISTRY_KEYS)}")
        endpoint_id, method, path = raw.get("id"), str(raw.get("method", "")).upper(), raw.get("path")
        if not isinstance(endpoint_id, str) or not _ID_OK.match(endpoint_id) or endpoint_id == GENERIC_TOOL_NAME:
            raise ValueError(f"{where}: id must match [A-Za-z0-9_-]{{1,64}} and not be {GENERIC_TOOL_NAME!r}")
        if method.lower() not in _HTTP_METHODS:
            raise ValueError(f"{where} ({endpoint_id}): unsupported method {method!r}")
        if not isinstance(path, str) or not path.startswith("/"):
            raise ValueError(f"{where} ({endpoint_id}): path must start with '/'")
        schema = merge_all_of(resolver.schema(raw.get("input_schema") or {"type": "object"}))
        schema["type"] = "object"
        props = schema.setdefault("properties", {})
        required = list(schema.get("required") or [])
        placeholders = _PLACEHOLDER.findall(path)
        for name in placeholders:
            if name not in props:
                props[name] = {"type": "string"}
            if name not in required:
                required.append(name)
        schema["required"] = required
        path_params = _names(raw.get("path_params"), f"{where}.path_params") or placeholders
        query_params = _names(raw.get("query_params"), f"{where}.query_params")
        body_params = _names(raw.get("body_params"), f"{where}.body_params")
        if raw.get("query_params") is None and raw.get("body_params") is None:
            rest = [k for k in props if k not in path_params]
            if method in _READ_METHODS or method == "DELETE":
                query_params = rest
            else:
                body_params = rest
        endpoint = EndpointSpec(
            id=endpoint_id, method=method, path=path,
            kind=classify_kind(method, path), summary=f"{method} {path}", input_schema=schema,
            path_params=path_params, query_params=query_params, body_params=body_params,
        )
        changes = {k: _override_value(k, raw[k], f"{where} ({endpoint_id}).{k}") for k in _OVERRIDE_KEYS if k in raw}
        out.append(dataclasses.replace(endpoint, **changes))
    return out


def _names(value: Any, where: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise ValueError(f"{where} must be a list of names")
    return list(value)


# ------------------------------------------------------------------------------------------------
# overrides
# ------------------------------------------------------------------------------------------------


def _apply_overrides(endpoints: list[EndpointSpec], doc: Any, source: str) -> list[EndpointSpec]:
    if doc is None:
        return endpoints
    if not isinstance(doc, dict):
        raise ValueError(f"{source}: overrides must be a mapping")
    unknown_top = sorted(k for k in set(doc) - {"endpoints", "default_enabled"} if not k.startswith("x-"))
    if unknown_top:
        raise ValueError(f"{source}: unknown top-level key(s) {unknown_top}; allowed: default_enabled, endpoints, x-*")
    entries = doc.get("endpoints") or {}
    if not isinstance(entries, Mapping):
        raise ValueError(f"{source}: 'endpoints' must map endpoint id -> overrides")
    default_enabled = doc.get("default_enabled", True)
    if not isinstance(default_enabled, bool):
        raise ValueError(f"{source}: default_enabled must be true or false")
    known = {e.id for e in endpoints}
    unknown_ids = sorted(set(entries) - known)
    if unknown_ids:
        raise ValueError(f"{source}: unknown endpoint id(s) {unknown_ids}; known ids: {sorted(known)}")
    out: list[EndpointSpec] = []
    for endpoint in endpoints:
        entry = entries.get(endpoint.id) or {}
        if not isinstance(entry, Mapping):
            raise ValueError(f"{source}: {endpoint.id}: overrides must be a mapping")
        unknown = sorted(set(entry) - _OVERRIDE_KEYS)
        if unknown:
            raise ValueError(f"{source}: {endpoint.id}: unknown key(s) {unknown}; allowed: {sorted(_OVERRIDE_KEYS)}")
        changes = {k: _override_value(k, v, f"{source}: {endpoint.id}.{k}") for k, v in entry.items()}
        if endpoint.id not in entries and not default_enabled:
            changes["enabled"] = False
        out.append(dataclasses.replace(endpoint, **changes))
    return out


def _override_value(key: str, value: Any, where: str) -> Any:
    if key == "kind":
        try:
            return ToolKind(str(value).strip().lower())
        except ValueError:
            raise ValueError(f"{where}: must be 'read' or 'write'") from None
    if key in ("enabled", "requires_customer_ref", "requires_idempotency_key"):
        if not isinstance(value, bool):
            raise ValueError(f"{where}: must be true or false")
        return value
    if key == "summary":
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{where}: must be a non-empty string")
        return " ".join(value.split())
    if key == "confirm_template":
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{where}: must be a string")
        return value
    if key == "forbidden_fields":
        return _names(value, where)
    if key == "injected_fields":
        if not isinstance(value, Mapping):
            raise ValueError(f"{where}: must map field -> source")
        out: dict[str, str] = {}
        for field, source in value.items():
            if not isinstance(field, str) or not field.strip() or field == "header:":
                raise ValueError(f"{where}: invalid field name {field!r}")
            try:
                parse_injection(source)
            except ValueError as exc:
                raise ValueError(f"{where}.{field}: {exc}") from None
            out[field] = source
        return out
    raise ValueError(f"{where}: unknown key")  # pragma: no cover - guarded by the callers


def iter_placeholders(template: str) -> Iterable[str]:
    """Top-level field names used by a str.format template ("{items[0][sku]}" -> "items").
    Raises ValueError for a malformed template."""
    for _, field, _, _ in string.Formatter().parse(template):
        if field:
            yield re.split(r"[.\[]", field, maxsplit=1)[0]
