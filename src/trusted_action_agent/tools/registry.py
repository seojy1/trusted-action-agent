"""Endpoint registry -> LLM tool specs -> resolved calls.

- tool_specs(include_write): one ToolSpec per enabled endpoint (name = endpoint id, description =
  summary + " [READ]" / " [WRITE - requires user confirmation]", input_schema =
  sanitize_for_strict(schema minus forbidden_fields and injected fields)). include_write=False drops
  WRITE endpoints (guard CAUTION turns). If the number of enabled endpoints exceeds
  settings.generic_tool_threshold, ONE ToolSpec GENERIC_TOOL_NAME is returned instead, with schema
  {endpoint_id: enum[...], params: object} and the catalogue (id [KIND] - method path - summary |
  params, * = required) in its description; it is strict=False because a free-form "params" object
  cannot be expressed in strict mode - resolve() validates the params in code.
- Anthropic strict-mode budget (Anthropic structured-outputs docs): per request at most 20
  strict tools, 24 optional and 16 union-typed (anyOf / type list) parameters across all strict
  schemas, else 400. tool_specs keeps the most tools strict within that budget (cheapest first) and
  sends the rest with strict=False and their original "required" lists (logged as tool.strict_budget).
- Returned specs are deep copies (providers may adapt schemas in place, e.g. Gemini) and identical
  between calls (prompt-cache stable).
- resolve(call, *, include_write=True): tool name (or call_action's endpoint_id) -> EndpointSpec;
  unknown/disabled (or WRITE when include_write=False, for CAUTION turns) -> ToolArgsError; JSON-string
  arguments are parsed; forbidden and injected fields are stripped (warning logged); null values of optional
  params are dropped; validate_args against the original schema minus the hidden fields ->
  ToolArgsError("; ".join(violations)); "const:" injected_fields are applied (session-derived values are
  injected later by ActionClient from ActionContext). Never touches the network.
- is_write(call): endpoint.kind is WRITE (unknown names -> False).
- summarize_write(resolved, *, details=None): Korean confirmation text from confirm_template
  (str.format_map with a default dict: missing fields -> "-", values whitespace-collapsed and clipped,
  lists/dicts rendered compactly, enum values by their display name (``enum_text``), "{items[0][sku]}"
  indexing works; the reserved ``{details}`` placeholder takes the caller's ready detail lines -
  agent.evidence.confirm_details: item names, amounts, dates, labelled leftover fields - and
  lines left empty are dropped) or the generic "다음 작업을 진행할까요?" + "- 작업: <task_label>" + (details,
  else one "- <humanized key>: <value>" line per field) summary. Contains only the content; the
  [확정]/[취소] instruction and the expiry sentence come from template T06. At most 600 chars.
- Card-safe text (specs without summaries or templates): the generic summary never shows an
  operationId, a route ("POST /v1/..."), a header name or the spec description - the output guard would
  replace the whole confirmation with T02/T15 and the action could never be confirmed. ``task_label``:
  the summary's first clause when it is short Korean wording (``card_label``; the loader's " - description"
  part is cut off), else 취소 (DELETE / "cancel"), 변경 (PUT/PATCH), 등록 (POST creating a resource), else
  "요청하신 작업". Field labels (``field_label``): a Korean schema title / description clause, else the
  caller's known Korean label, else the key's words ("party_size" -> "party size"); system fields
  (``is_system_field``: idempotency / customer-ref / auth / token...) are never shown.
- describe() / lint_endpoints(): human-readable registry report and warnings (WRITE without
  idempotency header, POST classified READ, identity/price/privilege-like fields the LLM can set,
  unknown confirm_template placeholders...). CLI:
    uv run --no-sync python -m trusted_action_agent.tools.registry [SPEC [OVERRIDES]] [--json] [--threshold N]
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import re
import sys
from collections.abc import Mapping, Sequence
from typing import Any

from trusted_action_agent.interfaces import (
    GENERIC_TOOL_NAME,
    JSON,
    EndpointSpec,
    ResolvedCall,
    ToolArgsError,
    ToolCall,
    ToolKind,
    ToolSpec,
    ToolsSettings,
)
from trusted_action_agent.logging_setup import log_event
from trusted_action_agent.tools.openapi_loader import (
    ENUM_LABEL_KEYS,
    iter_placeholders,
    load_endpoints,
    parse_injection,
    resolve_config_path,
)
from trusted_action_agent.tools.schema import (
    merge_all_of,
    remove_fields,
    sanitize_for_strict,
    strict_complexity,
    strip_fields,
    strip_optional_nulls,
    validate_args,
)

__all__ = [
    "ToolRegistry",
    "lint_endpoints",
    "main",
    "READ_TAG",
    "WRITE_TAG",
    "STRICT_MAX_TOOLS",
    "STRICT_MAX_UNION_PARAMS",
    "STRICT_MAX_OPTIONAL_PARAMS",
    "card_label",
    "task_label",
    "field_label",
    "humanize_key",
    "is_system_field",
    "property_schema",
    "enum_labels",
    "enum_text",
    "has_enum",
]

READ_TAG = "[READ]"
WRITE_TAG = "[WRITE - requires user confirmation]"
STRICT_MAX_TOOLS = 20
STRICT_MAX_UNION_PARAMS = 16
STRICT_MAX_OPTIONAL_PARAMS = 24

_TOOL_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SUMMARY_MAX = 600  # confirmation summary (T06 adds ~60 chars; kakao.skill splits long text into bubbles)
#: Reserved confirm_template placeholder filled with the code-built detail lines (summarize_write).
DETAILS_PLACEHOLDER = "details"
_VALUE_MAX = 80
_SIGNATURE_MAX = 400
_IDENTITY = re.compile(
    r"(?i)(customer|user|member|owner|account|buyer|role|admin|staff|permission|privilege|token|password|secret|api_?key|access_?key)"
)
_MONEY = re.compile(r"(?i)(price|amount|total|discount|fee|cost|coupon|refund|point|payment|charge)")

# Generic confirmation summary (an endpoint without confirm_template); see "Card-safe text" above.
GENERIC_HEAD = "다음 작업을 진행할까요?"
TASK_FIELD = "작업"
TASK_FALLBACK = "요청하신 작업"
TASK_CANCEL = "취소"
TASK_CHANGE = "변경"
TASK_CREATE = "등록"
#: Longest label a card shows (task and field labels; longer text is not cut, it is not used).
LABEL_MAX = 20
_ENUM_LABEL_MAX = 30
#: Longest enum code with digits shown as is (A01, T1030, R-1001; enum_text). Longer ones get their words.
_CODE_MAX = 30
_FIELD_LINES_MAX = 12
#: Where a label's first clause ends: the loader's "summary - description" join, a parenthetical note,
#: sentence punctuation.
_CLAUSE_END = re.compile(r"\s+[-–—]\s+|[(\[{（【.,;!?。\n]")
_HANGUL = re.compile(r"[가-힣]")
_ASCII_TOKEN = re.compile(r"[A-Za-z0-9]+")
#: Never in a card label: identifier / route / URL / markup characters (a colon introduces notes such as
#: "내부용: ..."), header-like hyphenated names (X-API-Key), credential words, developer notes.
_LABEL_UNSAFE = re.compile(
    r"[_/\\:@{}()<>=`|#$%^*~\[\]\"]"
    r"|[A-Za-z]-[A-Za-z0-9]|[A-Za-z0-9]-[A-Za-z]"
    r"|(?i:(?<![a-z0-9])(?:authorization|bearer|api ?key|token|secret|password|idempotency|header)(?![a-z0-9]))"
    r"|내부|테스트|개발|임시|미사용|사용\s*금지|TODO|FIXME|TBD"
)
_SENTENCE_END = re.compile(r"(?:다|요)$")  # "예약을 생성합니다" reads as a description, not a label
#: Clauses that say how to fill a field, not what it is ("필수 - 방문 인원" must not label it "필수").
_NOT_A_LABEL = frozenset({"필수", "선택", "옵션", "선택 사항", "선택사항", "필수 항목", "필수값", "참고", "주의", "예시",
                          "기본값", "예"})
_CREATE_ID = re.compile(r"^(?:[Cc]reate|[Aa]dd|[Rr]egister|[Nn]ew|[Ss]ubmit|[Ii]nsert)(?:[A-Z_\-]|$)")
_PLURAL = re.compile(r"(?i)[a-z](?<![su])s$|ies$")  # reservations, seats, inquiries; not address / status
#: Body/query fields a card never shows even when the spec forgot to mark them injected / forbidden
#: (identity / idempotency / credentials; an "authorization" label would also trip the output guard).
_SYSTEM_FIELD = re.compile(
    r"(?i)idempot|customer[_\-\s]?ref|api[_\-\s]?key|access[_\-\s]?key|secret|password|passwd|token"
    r"|authori[sz]ation|^auth(?:[_\-]|$)|user[_\-\s]?key|bot[_\-\s]?user|canary")
_NUMERIC_TEXT = re.compile(r"^[\d.,:~\-\s]+$")

log = logging.getLogger("trusted_action_agent.tools.registry")  # explicit: also correct when run as __main__


class ToolRegistry:
    def __init__(self, endpoints: Sequence[EndpointSpec], settings: ToolsSettings) -> None:
        self._endpoints: dict[str, EndpointSpec] = {}
        for endpoint in endpoints:
            if not _TOOL_NAME.match(endpoint.id) or endpoint.id == GENERIC_TOOL_NAME:
                raise ValueError(f"invalid endpoint id {endpoint.id!r} (tool names: [A-Za-z0-9_-]{{1,64}})")
            if endpoint.id in self._endpoints:
                raise ValueError(f"duplicate endpoint id {endpoint.id!r}")
            self._endpoints[endpoint.id] = endpoint
        self.settings = settings
        # what the LLM may set: the raw schema minus forbidden / injected fields (still with all limits)
        self._llm_schemas: dict[str, JSON] = {
            e.id: remove_fields(merge_all_of(e.input_schema), _hidden_fields(e)) for e in endpoints
        }
        self._specs: dict[bool, list[ToolSpec]] = {}

    @classmethod
    def load(cls, settings: ToolsSettings) -> "ToolRegistry":
        """load_endpoints(settings.spec_path, settings.overrides_path) -> registry (header names from
        settings; relative paths resolved against the working directory, then the project root)."""
        overrides = resolve_config_path(settings.overrides_path) if settings.overrides_path else None
        endpoints = load_endpoints(
            resolve_config_path(settings.spec_path),
            overrides,
            customer_ref_header=settings.customer_ref_header,
            idempotency_header=settings.idempotency_header,
            api_key_header=settings.api_key_header,
        )
        registry = cls(endpoints, settings)
        for warning in lint_endpoints(endpoints):
            log_event(log, "tool.lint", warning, level=logging.WARNING)
        specs = registry.tool_specs()
        log_event(
            log, "tool.registry", endpoints=len(endpoints), enabled=len(registry.endpoints()),
            generic=registry.generic_mode, tools=len(specs), strict=sum(s.strict for s in specs),
        )
        return registry

    # ---------------------------------------------------------------------------------------- lookups

    @property
    def generic_mode(self) -> bool:
        """True when the enabled endpoints are exposed through the single call_action tool."""
        return len(self.endpoints()) > self.settings.generic_tool_threshold

    def endpoints(self, *, kind: ToolKind | None = None) -> list[EndpointSpec]:
        """Enabled endpoints in spec order, optionally of one kind."""
        return [e for e in self._endpoints.values() if e.enabled and (kind is None or e.kind is kind)]

    def get(self, endpoint_id: str) -> EndpointSpec:
        """Any registered endpoint (also disabled ones); KeyError for unknown ids."""
        try:
            return self._endpoints[endpoint_id]
        except KeyError:
            raise KeyError(f"unknown endpoint id: {endpoint_id!r}") from None

    def tool_names(self) -> list[str]:
        """Names exposed to the LLM (used by OutputGuard to block tool-name leaks): every enabled
        endpoint id, plus GENERIC_TOOL_NAME in generic mode (the ids appear in its catalogue)."""
        names = [e.id for e in self.endpoints()]
        return [GENERIC_TOOL_NAME, *names] if self.generic_mode else names

    # ---------------------------------------------------------------------------------------- tool specs

    def tool_specs(self, *, include_write: bool = True) -> list[ToolSpec]:
        if include_write not in self._specs:
            self._specs[include_write] = self._build_specs(include_write)
        return copy.deepcopy(self._specs[include_write])

    def _build_specs(self, include_write: bool) -> list[ToolSpec]:
        endpoints = [e for e in self.endpoints() if include_write or e.kind is ToolKind.READ]
        if not endpoints:
            return []
        if self.generic_mode:
            return [self._generic_spec(endpoints)]
        specs = [ToolSpec(e.id, _description(e), sanitize_for_strict(self._llm_schemas[e.id])) for e in endpoints]
        costs = [strict_complexity(s.input_schema) for s in specs]
        tools = unions = optional = 0
        downgraded: list[str] = []
        for index in sorted(range(len(specs)), key=lambda i: (costs[i], i)):
            u, o = costs[index]
            fits = (tools < STRICT_MAX_TOOLS and unions + u <= STRICT_MAX_UNION_PARAMS
                    and optional + o <= STRICT_MAX_OPTIONAL_PARAMS)
            if fits:
                tools, unions, optional = tools + 1, unions + u, optional + o
                continue
            endpoint = endpoints[index]
            loose = sanitize_for_strict(self._llm_schemas[endpoint.id], all_required=False)
            specs[index] = ToolSpec(endpoint.id, specs[index].description, loose, strict=False)
            downgraded.append(endpoint.id)
        if downgraded:
            log_event(log, "tool.strict_budget", "tools sent with strict=False (Anthropic strict limits)",
                      level=logging.WARNING, downgraded=downgraded, strict_unions=unions, strict_optional=optional)
        return specs

    def _generic_spec(self, endpoints: list[EndpointSpec]) -> ToolSpec:
        lines = [
            "Call one action-server endpoint by id with its parameters. [READ] endpoints run "
            "immediately; [WRITE] endpoints only prepare a request that runs after the user confirms "
            "with [확정].",
            "Endpoints (id [KIND] - method path - summary | params, * = required):",
        ]
        for e in endpoints:
            tag = "WRITE" if e.kind is ToolKind.WRITE else "READ"
            lines.append(f"- {e.id} [{tag}] - {e.method} {e.path} - {_clip(e.summary, 160)} | "
                         f"params: {_signature(self._llm_schemas[e.id])}")
        schema: JSON = {
            "type": "object",
            "properties": {
                "endpoint_id": {"type": "string", "enum": [e.id for e in endpoints],
                                "description": "Endpoint id from the list."},
                "params": {"type": "object", "description": "Parameters of that endpoint as a JSON object ({} when none)."},
            },
            "required": ["endpoint_id", "params"],
            "additionalProperties": False,
        }
        return ToolSpec(GENERIC_TOOL_NAME, "\n".join(lines), schema, strict=False)

    # ---------------------------------------------------------------------------------------- calls

    def resolve(self, call: ToolCall, *, include_write: bool = True) -> ResolvedCall:
        """Validated call. include_write=False (CAUTION turns) also rejects WRITE endpoints, which a
        model can still name although they were not offered (e.g. via call_action, non-strict)."""
        endpoint, params = self._target(call)
        if not include_write and endpoint.kind is ToolKind.WRITE:
            raise ToolArgsError(f"tool {endpoint.id!r} is not available in this conversation")
        args, removed = strip_fields(params, _hidden_fields(endpoint))
        if removed:
            log_event(log, "tool.args_stripped", "forbidden/injected fields removed from LLM arguments",
                      level=logging.WARNING, endpoint=endpoint.id, fields=removed)
        schema = self._llm_schemas[endpoint.id]
        args = strip_optional_nulls(schema, args)
        violations = validate_args(schema, args)
        if violations:
            raise ToolArgsError(f"{endpoint.id}: invalid arguments: " + "; ".join(violations))
        for field, source in endpoint.injected_fields.items():
            kind, value = parse_injection(source)
            if kind == "const" and not field.startswith("header:"):
                args[field] = value
        return ResolvedCall(endpoint=endpoint, args=args)

    def is_write(self, call: ToolCall) -> bool:
        try:
            endpoint, _ = self._target(call)
        except ToolArgsError:
            return False
        return endpoint.kind is ToolKind.WRITE

    def _target(self, call: ToolCall) -> tuple[EndpointSpec, JSON]:
        args: Any = call.arguments
        if isinstance(args, str):  # a provider that forgot to parse the JSON arguments
            try:
                args = json.loads(args) if args.strip() else {}
            except ValueError:
                raise ToolArgsError(f"{call.name}: arguments are not valid JSON") from None
        if call.name == GENERIC_TOOL_NAME:
            if not isinstance(args, dict):
                raise ToolArgsError(f"{GENERIC_TOOL_NAME}: arguments must be an object with endpoint_id and params")
            endpoint_id = args.get("endpoint_id")
            if "params" in args:
                params = args.get("params")
            else:  # model flattened the params next to endpoint_id
                params = {k: v for k, v in args.items() if k != "endpoint_id"}
            if isinstance(params, str):
                try:
                    params = json.loads(params)
                except ValueError:
                    raise ToolArgsError(f"{GENERIC_TOOL_NAME}: params must be a JSON object") from None
            params = {} if params is None else params
        else:
            endpoint_id, params = call.name, args
        endpoint = self._endpoints.get(endpoint_id) if isinstance(endpoint_id, str) else None
        if endpoint is None:
            available = ", ".join(e.id for e in self.endpoints())
            raise ToolArgsError(f"unknown tool {str(endpoint_id)[:64]!r}; available: {available}")
        if not endpoint.enabled:
            raise ToolArgsError(f"tool {endpoint.id!r} is not available")
        if not isinstance(params, dict):
            raise ToolArgsError(f"{endpoint.id}: arguments must be a JSON object")
        return endpoint, params

    def summarize_write(self, resolved: ResolvedCall, *, details: str | None = None) -> str:
        """Confirmation summary. ``details`` = ready "- 라벨: 값" lines (agent.evidence.confirm_details:
        names, amount, recipient, dates...) for the reserved ``{details}`` placeholder and for the
        generic summary; without it ``{details}`` renders nothing and the generic summary shows k=v."""
        endpoint = resolved.endpoint
        hidden = set(_hidden_fields(endpoint))
        if endpoint.confirm_template:
            try:
                values = _Values(resolved.args, endpoint.input_schema)
                filled = (details or "").strip()
                values[DETAILS_PLACEHOLDER] = _Raw(filled)
                text = endpoint.confirm_template.format_map(values)
                if not filled and "{" + DETAILS_PLACEHOLDER + "}" in endpoint.confirm_template:
                    text = "\n".join(line for line in text.split("\n") if line.strip())  # the empty {details} line
                return _clip(text.strip(), _SUMMARY_MAX)
            except (KeyError, IndexError, ValueError, AttributeError, TypeError):
                log_event(log, "tool.summary_fallback", level=logging.WARNING, endpoint=endpoint.id)
        # never the summary as is: it may be an operationId, "POST /v1/...", or carry the spec description
        lines = [GENERIC_HEAD, f"- {TASK_FIELD}: {task_label(endpoint)}"]
        if details and details.strip():
            lines.append(details.strip())
        else:  # no detail lines from the caller: the fields under their words, never a raw key
            for key, value in resolved.args.items():
                if key in hidden or is_system_field(key) or value is None or value == "" or value == [] or value == {}:
                    continue
                prop = property_schema(endpoint.input_schema, key)
                lines.append(f"- {field_label(key, prop)}: {_render(value, prop)}")
                if len(lines) >= 2 + _FIELD_LINES_MAX:
                    break
        return _clip("\n".join(lines), _SUMMARY_MAX)

    # ---------------------------------------------------------------------------------------- report

    def describe(self) -> str:
        """Human-readable report of how the spec was interpreted (sanity check)."""
        enabled = self.endpoints()
        threshold = self.settings.generic_tool_threshold
        mode = (f"one '{GENERIC_TOOL_NAME}' tool ({len(enabled)} enabled > threshold {threshold})" if self.generic_mode
                else f"one tool per endpoint ({len(enabled)} enabled <= threshold {threshold})")
        specs = self.tool_specs()
        loose = [s.name for s in specs if not s.strict]
        lines = [f"endpoints: {len(self._endpoints)}, mode: {mode}",
                 f"tools sent: {len(specs)}, strict: {len(specs) - len(loose)}, non-strict: {', '.join(loose) or '-'}"]
        for e in self._endpoints.values():
            state = "" if e.enabled else "  (DISABLED)"
            lines.append(f"- {e.id} [{e.kind.value.upper()}] {e.method} {e.path}{state}")
            lines.append(f"    summary: {_clip(e.summary, 120)}")
            lines.append(f"    params: {_signature(self._llm_schemas[e.id])}")
            lines.append(f"    sent as: path={e.path_params or '-'} query={e.query_params or '-'} body={e.body_params or '-'}")
            headers = [n for n, on in (("customer-ref", e.requires_customer_ref),
                                       ("idempotency-key", e.requires_idempotency_key or e.kind is ToolKind.WRITE)) if on]
            if headers:
                lines.append(f"    headers: {', '.join(headers)}")
            if e.forbidden_fields:
                lines.append(f"    forbidden: {', '.join(e.forbidden_fields)}")
            if e.injected_fields:
                lines.append("    injected: " + ", ".join(f"{k}={v}" for k, v in e.injected_fields.items()))
            if e.confirm_template:
                lines.append(f"    confirm: {_clip(' / '.join(e.confirm_template.splitlines()), 120)}")
        warnings = lint_endpoints(list(self._endpoints.values()))
        lines.append(f"warnings ({len(warnings)}):")
        lines.extend(f"  ! {w}" for w in warnings)
        return "\n".join(lines)


# ------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------


def _hidden_fields(endpoint: EndpointSpec) -> list[str]:
    """Fields the LLM never sets: forbidden ones and body/query/path fields injected by code."""
    injected = [k for k in endpoint.injected_fields if not k.startswith("header:")]
    return list(dict.fromkeys([*endpoint.forbidden_fields, *injected]))


def _description(endpoint: EndpointSpec) -> str:
    tag = WRITE_TAG if endpoint.kind is ToolKind.WRITE else READ_TAG
    return f"{endpoint.summary.strip() or endpoint.method + ' ' + endpoint.path} {tag}"


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _signature(schema: JSON, depth: int = 0) -> str:
    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    required = set(schema.get("required") or [])
    parts = [f"{name}{'*' if name in required else ''} {_type_hint(sub, depth)}" for name, sub in props.items()]
    return _clip(", ".join(parts) or "(none)", _SIGNATURE_MAX)


def _type_hint(schema: Any, depth: int) -> str:
    if not isinstance(schema, dict):
        return "any"
    schema = merge_all_of(schema)
    if isinstance(schema.get("enum"), list):
        values = [str(v) for v in schema["enum"] if v is not None]
        return "|".join(values[:8]) + ("|…" if len(values) > 8 else "")
    for key in ("anyOf", "oneOf"):
        if isinstance(schema.get(key), list):
            hints = [_type_hint(v, depth) for v in schema[key] if not (isinstance(v, dict) and v.get("type") == "null")]
            return "|".join(dict.fromkeys(hints)) or "null"
    typ = schema.get("type")
    typ = "/".join(t for t in typ if t != "null") if isinstance(typ, list) else typ
    if typ == "object" or isinstance(schema.get("properties"), dict):
        return "{" + _signature(schema, depth + 1) + "}" if depth < 2 else "object"
    if typ == "array":
        return f"[{_type_hint(schema.get('items'), depth + 1)}]"
    limit_keys = ("minimum", "exclusiveMinimum", "maximum", "exclusiveMaximum", "minLength", "maxLength", "pattern", "format")
    limits = [f"{k}={schema[k]}" for k in limit_keys if k in schema]
    base = typ if isinstance(typ, str) and typ else "any"
    return base + (f"({', '.join(limits)})" if limits else "")


class _Shown:
    """Template value: renders compactly (enum values by display name), supports {x[0][key]} / {x.key}
    lookups. ``schema`` = the value's property schema (from the endpoint's input schema), or {}."""

    def __init__(self, value: Any, schema: Any = None) -> None:
        self.value = value
        self.schema = schema if isinstance(schema, dict) else {}

    def __getitem__(self, key: Any) -> "_Shown":
        if isinstance(self.value, list) and isinstance(key, int):
            items = self.schema.get("items")
            return _Shown(self.value[key], _unwrap_nullable(items) if isinstance(items, dict) else None)
        if isinstance(self.value, dict):
            return _Shown(self.value[key], property_schema(self.schema, str(key)))
        raise KeyError(key)

    def __getattr__(self, name: str) -> "_Shown":
        if name.startswith("__") or not isinstance(self.value, dict) or name not in self.value:
            raise AttributeError(name)
        return _Shown(self.value[name], property_schema(self.schema, name))

    def __format__(self, spec: str) -> str:
        return format(_render(self.value, self.schema), spec)

    def __str__(self) -> str:
        return _render(self.value, self.schema)


class _Raw(str):
    """Template value printed as is (the prepared {details} lines; no compact rendering or clipping)."""


class _Values(dict[str, Any]):
    def __init__(self, args: JSON, schema: Any = None) -> None:
        super().__init__({k: _Shown(v, property_schema(schema, k)) for k, v in args.items()})

    def __missing__(self, key: str) -> str:
        return "-"


def _render(value: Any, schema: Any = None) -> str:
    """Compact card text for one value; ``schema`` (its property schema) names enum values."""
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "예" if value else "아니요"
    if has_enum(schema, value):
        return _clip(enum_text(value, schema), _VALUE_MAX)
    if isinstance(value, int):
        return f"{value:,}" if abs(value) >= 10000 else str(value)
    if isinstance(value, list):
        items = schema.get("items") if isinstance(schema, dict) else None
        items = _unwrap_nullable(items) if isinstance(items, dict) else None
        shown = [_render(v, items) for v in value[:5]]
        more = f" 외 {len(value) - 5}건" if len(value) > 5 else ""
        return _clip(", ".join(shown) + more, _VALUE_MAX * 2)
    if isinstance(value, dict):
        label = next((value[k] for k in ("name", "title", "sku", "id", "product_id") if value.get(k)), None)
        count = next((value[k] for k in ("qty", "quantity", "count") if value.get(k) is not None), None)
        if label is not None and count is not None:
            return f"{_render(label)} x{_render(count)}"
        parts = [f"{field_label(str(k), property_schema(schema, str(k)))} {_render(v, property_schema(schema, str(k)))}"
                 for k, v in value.items() if v is not None and not is_system_field(str(k))]
        return _clip(", ".join(parts), _VALUE_MAX * 2)
    text = " ".join(str(value).split())
    return _clip(text, _VALUE_MAX)


# ------------------------------------------------------------------------------------------------
# card-safe labels and values (confirmation summary)
# ------------------------------------------------------------------------------------------------


def card_label(text: Any, *, limit: int = LABEL_MAX) -> str:
    """The first clause of ``text`` when a card may show it as a label: Korean, at most ``limit`` chars,
    not a sentence or a how-to-fill note, and no identifier, route, URL, header name or developer note
    (only digits and short upper-case acronyms such as SMS may be ASCII). "" otherwise. The clause ends
    at the loader's " - " (summary - description join), "(", "[", or sentence punctuation."""
    if not isinstance(text, str):
        return ""
    head = _CLAUSE_END.split(" ".join(text.split()), maxsplit=1)[0].strip(" -–—•·")
    if (not head or len(head) > limit or head in _NOT_A_LABEL or not _HANGUL.search(head)
            or _LABEL_UNSAFE.search(head) or _SENTENCE_END.search(head)):
        return ""
    for token in _ASCII_TOKEN.findall(head):
        if not (token.isdigit() or (token.isalpha() and token.isupper() and len(token) <= 5)):
            return ""
    return head


def _plain_label(text: Any) -> str:
    """An enum display name a card may show: like card_label, but any language (x-enumNames are often
    English words); "" for identifiers, header names, URLs or text longer than 30 chars."""
    if not isinstance(text, str):
        return ""
    head = _CLAUSE_END.split(" ".join(text.split()), maxsplit=1)[0].strip(" -–—•·")
    if not head or len(head) > _ENUM_LABEL_MAX or _LABEL_UNSAFE.search(head):
        return ""
    if any(_identifier_like(token) for token in _ASCII_TOKEN.findall(head)):
        return ""
    return head


def _identifier_like(text: str) -> bool:
    """The output guard's notion of an identifier (camelCase, snake_case, letters with digits, 16+ chars)."""
    if _NUMERIC_TEXT.match(text):
        return False
    return bool(re.search(r"[a-z][A-Z]|_", text) or (re.search(r"\d", text) and re.search(r"[A-Za-z]", text))
                or len(text) >= 16)


def humanize_key(name: Any) -> str:
    """A field / enum identifier as plain words: "party_size" / "partySize" -> "party size",
    "WINDOW_SEAT" -> "window seat", "address2" -> "address 2"."""
    words = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name))
    words = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", words)
    words = re.sub(r"(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])", " ", words)
    words = " ".join(re.sub(r"[_\-.:/\\\s]+", " ", words).split()).lower()
    return _clip(words, 30) or "-"


def is_system_field(name: Any) -> bool:
    """Idempotency / customer-ref / credential / session fields: never shown on a card."""
    return bool(_SYSTEM_FIELD.search(str(name)))


def _unwrap_nullable(schema: Any) -> JSON:
    """allOf merged; an Optional union (anyOf/oneOf of one schema and null) -> that schema, with the
    outer title / description winning."""
    if not isinstance(schema, dict):
        return {}
    schema = merge_all_of(schema)
    for key in ("anyOf", "oneOf"):
        variants = schema.get(key)
        if isinstance(variants, list):
            real = [v for v in variants if isinstance(v, dict) and v.get("type") != "null"]
            if len(real) == 1 and len(variants) <= 2:
                outer = {k: v for k, v in schema.items() if k != key}
                return {**merge_all_of(real[0]), **outer}
    return schema


def property_schema(schema: Any, name: str) -> JSON:
    """The (nullable-unwrapped) schema of property ``name`` of an object schema, {} when unknown."""
    if not isinstance(schema, dict):
        return {}
    props = merge_all_of(schema).get("properties")
    sub = props.get(name) if isinstance(props, dict) else None
    return _unwrap_nullable(sub) if isinstance(sub, dict) else {}


def field_label(name: str, schema: Any = None, known: Mapping[str, str] | None = None) -> str:
    """The label of a field on a card: a Korean schema title, else the Korean first clause of its
    description (card_label), else ``known`` (Korean labels by snake_case key, from the agent layer), else
    the key's words (humanize_key). Never a raw identifier."""
    prop = schema if isinstance(schema, dict) else {}
    for text in (prop.get("title"), prop.get("description")):
        label = card_label(text)
        if label:
            return label
    words = humanize_key(name)
    if known:
        label = known.get(words.replace(" ", "_"))
        if label:
            return label
    return words


def enum_labels(schema: Any) -> dict[str, str]:
    """Display names of a schema's enum values: ENUM_LABEL_KEYS (list aligned with "enum" or a map),
    oneOf/anyOf {const, title|description}, or "CODE=라벨" / "CODE: 라벨" / "CODE(라벨)" pairs in the
    description. Only names a card may show (_plain_label). Never raises."""
    try:
        return _enum_labels(_unwrap_nullable(schema))
    except Exception:  # noqa: BLE001 - a display name is decoration; it must never cost the summary
        return {}


def _enum_labels(schema: JSON) -> dict[str, str]:
    raw = schema.get("enum") if isinstance(schema.get("enum"), list) else []
    values = [v for v in raw if v is not None]
    found: dict[str, str] = {}
    for key in ENUM_LABEL_KEYS:
        labels = schema.get(key)
        pairs: list[tuple[Any, Any]] = []
        if isinstance(labels, dict):
            pairs = list(labels.items())
        elif isinstance(labels, list):
            aligned = raw if len(labels) == len(raw) else values if len(labels) == len(values) else []
            pairs = list(zip(aligned, labels))
        for value, label in pairs:
            if value is not None and isinstance(label, str):
                found.setdefault(str(value), label)
    for key in ("oneOf", "anyOf"):
        for member in schema.get(key) or []:
            if isinstance(member, dict) and isinstance(member.get("const"), (str, int, float)):
                label = member.get("title") or member.get("description")
                if isinstance(label, str):
                    found.setdefault(str(member["const"]), label)
    description = schema.get("description")
    if isinstance(description, str):
        for value in values:
            code = str(value)
            if code in found or not code.strip():
                continue
            match = re.search(rf"(?<![A-Za-z0-9_]){re.escape(code)}(?![A-Za-z0-9_])\s*(?:[:=：]|->|→|\(|-)\s*"
                              r"([^,;/|\n()]+)", description)
            if match:
                found[code] = match.group(1)
    out: dict[str, str] = {}
    for code, label in found.items():
        shown = _plain_label(label)
        if shown:
            out[code] = shown
    return out


def has_enum(schema: Any, value: Any) -> bool:
    """``value`` is one of the schema's enum values (or oneOf/anyOf consts)."""
    if not isinstance(schema, dict) or not isinstance(value, (str, int, float)) or isinstance(value, bool):
        return False
    schema = _unwrap_nullable(schema)
    if isinstance(schema.get("enum"), list) and value in schema["enum"]:
        return True
    return any(isinstance(m, dict) and m.get("const") == value
               for key in ("oneOf", "anyOf") for m in (schema.get(key) or []))


def enum_text(value: Any, schema: Any) -> str:
    """One enum value on a card: its display name (enum_labels), else the value when it reads as a word
    (main, DAMAGED) or is a code with digits of at most _CODE_MAX chars (A01, B2, T1030, R-1001, S-12,
    ROOM_2F: the code the user sees on a seat map or time table and may type back), else its words
    (WINDOW_SEAT / windowSeat -> window seat): never a raw word identifier."""
    text = " ".join(str(value).split())
    label = enum_labels(schema).get(text)
    if label:
        return label
    if _identifier_like(text) and not (len(text) <= _CODE_MAX and re.search(r"\d", text)):
        return humanize_key(text)
    return text


def task_label(endpoint: EndpointSpec) -> str:
    """The generic summary's '작업' line: the summary's first clause when card_label accepts it (Korean,
    short, no identifier / route / header name; the loader's " - description" part is cut off), else
    취소 (DELETE or "cancel" in the id/path), 변경 (PUT/PATCH), 등록 (POST creating a resource: create/add/
    register... id, or a plural collection path such as /v1/reservations), else "요청하신 작업"."""
    label = card_label(endpoint.summary)
    if label:
        return label
    method = (endpoint.method or "").upper()
    if method == "DELETE" or "cancel" in f"{endpoint.id} {endpoint.path}".lower():
        return TASK_CANCEL
    if method in ("PUT", "PATCH"):
        return TASK_CHANGE
    if method == "POST":
        segments = [s for s in (endpoint.path or "").split("/") if s]
        last, prev = (segments[-1] if segments else ""), (segments[-2] if len(segments) > 1 else "")
        collection = (not last.startswith("{") and not prev.startswith("{")  # /v1/reservations, not /x/{id}/items
                      and bool(_PLURAL.search(last)))
        if _CREATE_ID.match(endpoint.id) or collection:
            return TASK_CREATE
    return TASK_FALLBACK


def lint_endpoints(endpoints: Sequence[EndpointSpec]) -> list[str]:
    """warnings about risky or incomplete endpoint configuration (advisory, never fatal)."""
    out: list[str] = []
    for e in endpoints:
        if not e.enabled:
            continue
        hidden = set(_hidden_fields(e))
        if e.kind is ToolKind.WRITE:
            if not e.requires_idempotency_key:
                out.append(f"{e.id}: WRITE without an Idempotency-Key header in the spec (the key is sent anyway; "
                           "the server may not deduplicate)")
            if not e.requires_customer_ref and "ctx:customer_ref" not in e.injected_fields.values():
                out.append(f"{e.id}: WRITE without a customer identity (no customer-ref header, no ctx:customer_ref)")
            if not e.confirm_template:
                out.append(f"{e.id}: no confirm_template - the generic confirmation summary is used "
                           f"(작업: {task_label(e)})")
        elif e.method not in ("GET", "HEAD", "OPTIONS"):
            out.append(f"{e.id}: {e.method} classified READ - runs without confirmation; make sure it has no side effects")
        for name in _field_names(e.input_schema):
            if name in hidden or name.split(".")[0] in hidden:
                continue
            leaf = name.rsplit(".", 1)[-1]
            if _IDENTITY.search(leaf) or (e.kind is ToolKind.WRITE and _MONEY.search(leaf)):
                out.append(f"{e.id}: the LLM can set {name!r} - forbid or inject it if it is identity/price/privilege/credential data")
        if e.confirm_template:
            try:
                fields = set(iter_placeholders(e.confirm_template))
            except ValueError:
                out.append(f"{e.id}: confirm_template is not a valid format string")
                fields = set()
            known = (set((e.input_schema.get("properties") or {}).keys()) | set(e.injected_fields)
                     | {DETAILS_PLACEHOLDER})
            for field in sorted(fields - known):
                out.append(f"{e.id}: confirm_template uses {{{field}}} which is not a parameter")
        for field, source in e.injected_fields.items():
            if source == "ctx:user_key":
                out.append(f"{e.id}: {field} is injected with the raw botUserKey (prefer ctx:customer_ref)")
        for path in _open_objects(e.input_schema):
            out.append(f"{e.id}: {path} accepts arbitrary extra fields (additionalProperties not false) - "
                       "the LLM can add keys such as price/role; close it unless the server needs free-form input")
    return out


def _open_objects(schema: Any, path: str = "(root)", depth: int = 0) -> list[str]:
    """Paths of object schemas validate_args would NOT close: additionalProperties true / a schema, or
    an object without declared properties (schema._closed only closes objects with properties)."""
    if not isinstance(schema, dict) or depth > 6:
        return []
    schema = merge_all_of(schema)
    out: list[str] = []
    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else None
    extra = schema.get("additionalProperties", None)
    is_object = schema.get("type") == "object" or props is not None
    if is_object and extra is not False and "patternProperties" not in schema:
        if extra is True or isinstance(extra, dict) or (extra is None and props is None):
            out.append(path)
    for name, sub in (props or {}).items():
        child = f"{name}" if path == "(root)" else f"{path}.{name}"
        while isinstance(sub, dict) and isinstance(sub.get("items"), dict):
            sub = sub["items"]
        out.extend(_open_objects(sub, child, depth + 1))
    return out


def _field_names(schema: Any, prefix: str = "", depth: int = 0) -> list[str]:
    if not isinstance(schema, dict) or depth > 4:
        return []
    schema = merge_all_of(schema)
    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    out: list[str] = []
    for name, sub in props.items():
        path = f"{prefix}{name}"
        out.append(path)
        while isinstance(sub, dict) and isinstance(sub.get("items"), dict):
            sub = sub["items"]
        out.extend(_field_names(sub, path + ".", depth + 1))
    return out


# ------------------------------------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    defaults = ToolsSettings()
    parser = argparse.ArgumentParser(
        prog="python -m trusted_action_agent.tools.registry",
        description="Show how an OpenAPI / registry YAML becomes LLM tools (kinds, headers, injected and "
                    "forbidden fields, strict budget, warnings). Without SPEC the sample spec and sample "
                    "overrides are used; with SPEC, overrides are used only when OVERRIDES is given.",
    )
    parser.add_argument("spec", nargs="?", help=f"OpenAPI or registry YAML (default {defaults.spec_path})")
    parser.add_argument("overrides", nargs="?", help="overrides YAML")
    parser.add_argument("--threshold", type=int, default=defaults.generic_tool_threshold,
                        help="generic call_action threshold (TOOLS_GENERIC_THRESHOLD)")
    parser.add_argument("--json", action="store_true", help="also print the tool specs as JSON")
    args = parser.parse_args(argv)
    # loader warnings (unsent headers, base path, auth scheme...) go to stderr; lint is in describe()
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("warning: %(message)s"))
    handler.addFilter(lambda record: getattr(record, "event", "") != "tool.lint")
    package_logger = logging.getLogger("trusted_action_agent")
    previous_level = package_logger.level
    package_logger.addHandler(handler)
    package_logger.setLevel(logging.WARNING)
    spec = args.spec or defaults.spec_path
    overrides = args.overrides if args.spec else (args.overrides or defaults.overrides_path)
    settings = ToolsSettings(spec_path=spec, overrides_path=overrides, generic_tool_threshold=args.threshold)
    try:
        registry = ToolRegistry.load(settings)
        print(registry.describe())
        if args.json:
            specs = [{"name": s.name, "strict": s.strict, "description": s.description, "input_schema": s.input_schema}
                     for s in registry.tool_specs()]
            print(json.dumps(specs, ensure_ascii=False, indent=2))
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:  # leave the process-wide logger as we found it (tests, embedding)
        package_logger.removeHandler(handler)
        package_logger.setLevel(previous_level)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
