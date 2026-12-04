"""Summarize bounded tool results for confirmation and later turns.

1. Evidence lines. Each READ call of an answered turn becomes one line, "<tool>(<args>) → <facts>": the facts
   are the items of the response (name or id, price / unit, quantity, remaining amount, status, a date) or,
   for records named only by an id field, "<id>: status, dates, amounts, item names", then the remaining
   top-level scalars. Every value passes ``clean`` (one line, no control / bidi characters, no brackets that
   could open a tag), a turn keeps at most EVIDENCE_TURN_MAX_CHARS. The handler stores them per conversation and
   shows the newest ones to the model (prompts.EVIDENCE_NOTE, inside the untrusted-data tag), so it can see
   what its earlier answers were based on.
2. Previews. READ results that preview a WRITE (``is_preview_like``: side-effect-free POST / PUT reads and
   endpoints named quote / preview / estimate / checkout / cart) are kept as plain JSON (``preview_record``).
   ``match_preview`` finds the one a WRITE refers to: "strong" when a non-item id among the WRITE args
   (e.g. a quote or reservation id) occurs in the preview's data, else "items" when only item ids do.
3. Confirmation details. ``confirm_details`` builds the "- 라벨: 값" lines of a WRITE confirmation: items with
   names and units, the amount (from the preview only when it describes exactly this action), recipient and
   address, the requested and the server-computed dates, payment due and notices, then every other WRITE arg
   labelled from the endpoint's input schema (prompts.CONFIRM_FIELD_LABELS for common keys), never a raw key.
"""
from __future__ import annotations

import json
import re
from typing import Any, Iterable, Mapping, Sequence

from trusted_action_agent.agent import prompts
from trusted_action_agent.tools.registry import enum_text, field_label, has_enum, is_system_field, property_schema

__all__ = [
    "EVIDENCE_TURN_MAX_CHARS",
    "PREVIEW_MAX_CHARS",
    "PREVIEWS_PER_TURN",
    "clean",
    "evidence_line",
    "turn_note",
    "is_preview_like",
    "preview_record",
    "match_preview",
    "confirm_details",
]

#: Characters of one turn's evidence lines (all READ calls of the turn together).
EVIDENCE_TURN_MAX_CHARS = 600
#: Items shown per READ result in an evidence line.
EVIDENCE_MAX_ITEMS = 8
#: A stored preview (endpoint + args + data as JSON) larger than this is not kept.
PREVIEW_MAX_CHARS = 6000
#: Previews stored per turn (newest kept).
PREVIEWS_PER_TURN = 2

_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f\u200b-\u200f\u2028-\u202e\u2060-\u206f\ufeff]")
_BRACKETS = str.maketrans({"<": "‹", ">": "›", "[": "(", "]": ")"})
_PREVIEW_HINT = re.compile(r"(?i)quote|preview|estimate|checkout|cart|견적|미리")

_NAME_KEYS = ("name", "title", "product_name", "item_name", "display_name", "label")
_ITEM_ID_KEYS = ("sku", "product_id", "item_id", "product_code", "item_code", "code")
_PRICE_KEYS = ("price", "unit_price", "sale_price")
_STOCK_KEYS = ("available", "stock", "stock_available", "remaining", "inventory", "qty_available",
               "available_qty", "quantity_available")
_QTY_KEYS = ("qty", "quantity", "count")
_STATUS_KEYS = ("status", "sale_status", "state", "shipping_status", "payment_status")
_SUBTOTAL_KEYS = ("subtotal", "line_total", "amount")
_ITEM_LIST_KEYS = ("items", "lines", "line_items", "order_items", "products", "results", "data", "list",
                   "orders", "schedules", "rows", "entries")
_TOTAL_KEYS = ("total", "total_price", "total_amount", "grand_total", "amount", "price")
_FEE_KEYS = ("shipping_fee", "delivery_fee", "shipping_cost")
_RECIPIENT_KEYS = ("ship_to", "recipient", "receiver", "shipping_address", "address_info", "consignee")
_CONTAINER_KEYS = ("delivery", "shipping", "shipment")
_PERSON_NAME_KEYS = ("name", "recipient_name", "receiver_name", "full_name")
_PHONE_KEYS = ("phone", "tel", "mobile", "phone_number", "contact", "telephone", "recipient_phone",
               "receiver_phone")
_ADDRESS_KEYS = ("address", "addr", "full_address", "road_address", "address1", "recipient_address",
                 "receiver_address")
_ADDRESS_DETAIL_KEYS = ("address2", "address_detail", "detail_address")
_DATE_ARG_KEYS = ("desired_date", "ship_date", "delivery_date", "pickup_date", "date")
_EXPECTED_SHIP_KEYS = ("ship_date", "expected_ship_date", "earliest_ship_date", "delivery_date")
_DUE_KEYS = ("payment_due", "pay_by", "payment_deadline", "due_date", "payment_due_at")
_NOTICE_KEYS = ("warnings", "notices", "notes")
#: Top-level response scalars that are noise in an evidence line.
_NOISE_KEYS = frozenset({"created_at", "updated_at", "deleted_at", "request_id", "trace_id", "ok"})
_MONEY_KEY = re.compile(r"(?i)price|amount|total|fee|cost|subtotal|avg|min|max")
_ID_KEY = re.compile(r"(?i)(^|_)(id|no|number|code|sku)$|^sku$")
#: Remaining WRITE args shown as their own "- 라벨: 값" lines (confirm_details).
FIELD_LINES_MAX = 12
_ISO_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}\S*)?$")


# ------------------------------------------------------------------------------------------------
# small helpers
# ------------------------------------------------------------------------------------------------


def clean(value: Any, limit: int = 60) -> str:
    """One untrusted value as safe one-line text: whitespace collapsed (no newline survives), control /
    zero-width / bidi characters removed, angle and square brackets replaced, clipped to ``limit``."""
    text = _CONTROL.sub("", " ".join(str(value if value is not None else "").split()))
    return prompts.one_line(text.translate(_BRACKETS), limit)


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: max(0, limit - 1)].rstrip() + "…"


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _money(value: Any) -> str:
    return f"{int(value):,}원" if _number(value) else clean(value, 20)


def _scalar(value: Any) -> bool:
    return isinstance(value, (str, int, float)) and not isinstance(value, bool)


def _first(mapping: Mapping[str, Any], keys: Iterable[str]) -> tuple[str, Any] | tuple[None, None]:
    for key in keys:
        value = mapping.get(key)
        if value is not None and value != "" and not isinstance(value, bool):
            return key, value
    return None, None


def _unwrap(data: Any) -> Any:
    """{"data": {...}} / {"result": {...}} envelopes -> the inner object."""
    if isinstance(data, dict):
        for wrapper in ("data", "result"):
            inner = data.get(wrapper)
            if isinstance(inner, dict) and len(data) <= 3:
                return inner
    return data


def _item_list(data: Any) -> tuple[str | None, list[dict[str, Any]]]:
    """The response's list of objects: ``data`` itself, or the first list of objects in it."""
    if isinstance(data, list):
        return None, [d for d in data if isinstance(d, dict)]
    if isinstance(data, dict):
        for key in (*_ITEM_LIST_KEYS, *data.keys()):
            value = data.get(key)
            if isinstance(value, list) and value and all(isinstance(v, dict) for v in value[:3]):
                return key, [v for v in value if isinstance(v, dict)]
    return None, []


def _item_id(item: Mapping[str, Any]) -> str | None:
    _, value = _first(item, (*_ITEM_ID_KEYS, "id"))
    return str(value) if _scalar(value) else None


def _item_name(item: Mapping[str, Any]) -> str | None:
    _, value = _first(item, _NAME_KEYS)
    return clean(value, 40) if _scalar(value) else None


def _item_qty(item: Mapping[str, Any]) -> Any:
    _, value = _first(item, _QTY_KEYS)
    return value if _number(value) else None


# ------------------------------------------------------------------------------------------------
# 1. evidence lines
# ------------------------------------------------------------------------------------------------


def _arg_text(value: Any) -> str | None:
    if _scalar(value):
        return clean(value, 30)
    if isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
        parts = []
        for item in value[:4]:
            ident, qty = _item_id(item), _item_qty(item)
            if ident:
                parts.append(clean(ident, 24) + (f" x{qty}" if qty is not None else ""))
        return "+".join(parts) if parts else None
    return None  # nested objects (a recipient's name / phone / address) stay out of the note


def _args_text(args: Mapping[str, Any]) -> str:
    shown = []
    for key, value in (args or {}).items():
        text = _arg_text(value)
        if text:
            shown.append(f"{clean(key, 24)}={text}")
    return ", ".join(shown[:6])


def _item_fact(item: Mapping[str, Any]) -> str:
    name = _item_name(item) or clean(_item_id(item) or "?", 30)
    bits: list[str] = []
    _, price = _first(item, _PRICE_KEYS)
    _, unit = _first(item, ("unit",))
    if price is not None:
        bits.append(_money(price) + (f"/{clean(unit, 6)}" if _scalar(unit) else ""))
    _, qty = _first(item, _QTY_KEYS)
    if qty is not None:
        _, subtotal = _first(item, _SUBTOTAL_KEYS)
        bits.append(f"{clean(qty, 8)}{clean(unit, 6) if _scalar(unit) else ''}"
                    + (f"({_money(subtotal)})" if subtotal is not None else ""))
    _, stock = _first(item, _STOCK_KEYS)
    if stock is not None:
        bits.append(f"{prompts.EVIDENCE_STOCK} {clean(stock, 10)}")
    _, status = _first(item, _STATUS_KEYS)
    if status is not None:
        bits.append(clean(status, 20))
    for key in ("ship_date", "date", "deleted_at"):
        if _scalar(item.get(key)):
            bits.append(f"{key}={clean(item[key], 25)}")
    return f"{name}: {', '.join(bits)}" if bits else name


_RECORD_DATE_KEY = re.compile(r"(?i)(_at|_date)$")


def _record_fact(item: Mapping[str, Any]) -> str:
    """"<id>: status, date, amount, item names" for a record without a product name / sku."""
    ident = next((clean(v, 30) for k, v in item.items() if _ID_KEY.search(k) and _scalar(v) and v not in ("", None)), None)
    bits: list[str] = []
    for key, value in item.items():
        if key in _NOISE_KEYS or value in (None, "") or isinstance(value, bool) or not _scalar(value):
            continue
        if key in _STATUS_KEYS:
            bits.append(clean(value, 20))
        elif _RECORD_DATE_KEY.search(key):
            bits.append(f"{clean(key, 20)}={clean(value, 16)}")
        elif _number(value) and _MONEY_KEY.search(key):
            bits.append(_money(value))
    for key in _ITEM_LIST_KEYS:
        sub = item.get(key)
        if isinstance(sub, list) and sub and isinstance(sub[0], dict):
            names = [n for n in (_item_name(x) or _item_id(x) for x in sub[:3] if isinstance(x, dict)) if n]
            if names:
                bits.append("+".join(clean(n, 24) for n in names))
            break
    if not ident and not bits:
        return ""
    return f"{ident or '?'}: {', '.join(bits[:6])}" if bits else str(ident)


def _scalar_facts(data: Mapping[str, Any], skip: str | None) -> list[str]:
    facts: list[str] = []
    for key, value in data.items():
        if key == skip or key in _NOISE_KEYS or value is None or value == "" or isinstance(value, bool):
            continue
        if _scalar(value):
            text = _money(value) if _number(value) and _MONEY_KEY.search(key) else clean(value, 40)
            facts.append(f"{clean(key, 24)}={text}")
        elif isinstance(value, dict):
            inner = [f"{clean(k, 16)}={_money(v) if _number(v) and _MONEY_KEY.search(k) else clean(v, 30)}"
                     for k, v in value.items() if _scalar(v) and k not in _NOISE_KEYS][:5]
            if inner:
                facts.append(f"{clean(key, 24)}({', '.join(inner)})")
        elif isinstance(value, list) and value and all(isinstance(v, str) for v in value[:2]):
            facts.append(f"{clean(key, 24)}={'; '.join(clean(v, 60) for v in value[:2])}")
    return facts


def evidence_line(tool: str, args: Mapping[str, Any] | None, *, ok: bool, data: Any = None,
                  error_code: str | None = None, error_message: str | None = None,
                  limit: int = EVIDENCE_TURN_MAX_CHARS) -> str:
    """"<tool>(<args>) → <facts>" for one READ call (see module doc). ``tool`` is a registry id."""
    head = f"{clean(tool, 40)}({_args_text(args or {})}) → "
    if not ok:
        facts = f"{prompts.EVIDENCE_FAILED} {clean(error_code or 'error', 40)}"
        if error_message:
            facts += f": {clean(error_message, 60)}"
        return _clip(head + facts, limit)
    body = _unwrap(data)
    list_key, items = _item_list(body)
    parts: list[str] = []
    if items:
        parts.extend(_item_fact(item) for item in items[:EVIDENCE_MAX_ITEMS])
        if len(items) > EVIDENCE_MAX_ITEMS:
            parts.append(prompts.EVIDENCE_MORE.replace("{n}", str(len(items) - EVIDENCE_MAX_ITEMS)))
        if not any(_item_name(item) or _item_id(item) for item in items[:3]):
            # records named only by an id field (*_id / *_no / *_number / *_code): one compact line per
            # record instead of nothing, so a later turn still sees what an earlier answer was based on
            # (an empty "-" made the model retract a record it had found)
            parts = [fact for fact in (_record_fact(item) for item in items[:EVIDENCE_MAX_ITEMS]) if fact]
            if len(items) > EVIDENCE_MAX_ITEMS and parts:
                parts.append(prompts.EVIDENCE_MORE.replace("{n}", str(len(items) - EVIDENCE_MAX_ITEMS)))
    scalars = _scalar_facts(body, list_key) if isinstance(body, dict) else []
    if not parts and not scalars:
        if isinstance(body, list) and not body:
            scalars = ["0개"]
        elif _scalar(body):
            scalars = [clean(body, 80)]
    facts = " | ".join(parts + ([", ".join(scalars)] if scalars else [])) or "-"
    return _clip(head + facts, limit)


def turn_note(lines: Sequence[str], *, limit: int = EVIDENCE_TURN_MAX_CHARS) -> str:
    """One turn's evidence lines joined by newlines, capped at ``limit`` characters in total."""
    out: list[str] = []
    used = 0
    for line in lines:
        line = line.strip()
        if not line:
            continue
        room = limit - used - (1 if out else 0)
        if room < 20:
            break
        clipped = _clip(line, room)
        out.append(clipped)
        used += len(clipped) + (1 if len(out) > 1 else 0)
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------
# 2. previews + confirmation details
# ------------------------------------------------------------------------------------------------


def is_preview_like(endpoint: Any) -> bool:
    """READ results kept for later confirmation summaries: side-effect-free POST/PUT reads (quote,
    preview, search) and endpoints whose id or path says quote / preview / estimate / cart / 견적."""
    method = str(getattr(endpoint, "method", "") or "").upper()
    text = f"{getattr(endpoint, 'id', '')} {getattr(endpoint, 'path', '')}"
    return method in ("POST", "PUT") or bool(_PREVIEW_HINT.search(text))


def preview_record(endpoint_id: str, args: Mapping[str, Any] | None, data: Any) -> dict[str, Any] | None:
    """{"endpoint", "args", "data"} as plain JSON when it fits PREVIEW_MAX_CHARS, else None."""
    record = {"endpoint": str(endpoint_id), "args": dict(args or {}), "data": data}
    try:
        text = json.dumps(record, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return None
    if len(text) > PREVIEW_MAX_CHARS:
        return None
    return json.loads(text)


def _leaves(value: Any, key: str = "") -> Iterable[tuple[str, Any]]:
    if isinstance(value, dict):
        for k, v in value.items():
            yield from _leaves(v, str(k))
    elif isinstance(value, list):
        for v in value:
            yield from _leaves(v, key)
    elif _scalar(value):
        yield key, value


def _id_values(args: Mapping[str, Any]) -> tuple[set[str], set[str]]:
    """(non-item ids such as quote_id / order_id, item ids such as sku) among the WRITE args."""
    strong: set[str] = set()
    items: set[str] = set()
    for key, value in _leaves(args):
        text = str(value).strip()
        if len(text) < 3 or not _ID_KEY.search(key):
            continue
        (items if key in _ITEM_ID_KEYS else strong).add(text)
    return strong, items


def match_preview(write_args: Mapping[str, Any], candidates: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """The newest candidate the WRITE refers to (see module doc), with "match": "strong" | "items"."""
    strong_ids, item_ids = _id_values(write_args or {})
    if not strong_ids and not item_ids:
        return None
    weak: dict[str, Any] | None = None
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            continue
        values = {str(v).strip() for _, v in _leaves(candidate.get("data"))}
        if strong_ids & values:
            return {**candidate, "match": "strong"}
        if weak is None and item_ids and item_ids & values:
            weak = {**candidate, "match": "items"}
    return weak


def _find_dict(mapping: Mapping[str, Any], keys: Sequence[str]) -> tuple[str | None, dict[str, Any] | None]:
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, dict):
            return key, value
    return None, None


def _recipient(source: Mapping[str, Any]) -> tuple[str | None, dict[str, Any]]:
    """(top-level key consumed, {"name", "phone", "address"}) from a recipient object (_RECIPIENT_KEYS, top-level
    or inside a _CONTAINER_KEYS object) or flat recipient_* fields."""
    key, box = _find_dict(source, _RECIPIENT_KEYS)
    if box is None:
        ckey, container = _find_dict(source, _CONTAINER_KEYS)
        if container is not None:
            _, inner = _find_dict(container, _RECIPIENT_KEYS)
            if inner is not None:
                key, box = ckey, inner
            elif _first(container, _ADDRESS_KEYS)[0]:
                key, box = ckey, container
    found: dict[str, Any] = {}
    if box is not None:
        _, found["name"] = _first(box, _PERSON_NAME_KEYS)
        _, found["phone"] = _first(box, _PHONE_KEYS)
        _, address = _first(box, _ADDRESS_KEYS)
        _, detail = _first(box, _ADDRESS_DETAIL_KEYS)
        found["address"] = f"{address} {detail}" if address and detail else address
        return key, {k: v for k, v in found.items() if _scalar(v)}
    flat = {"name": _first(source, ("recipient_name", "receiver_name"))[1],
            "phone": _first(source, ("recipient_phone", "receiver_phone", "phone", "phone_number"))[1],
            "address": _first(source, ("recipient_address", "receiver_address", "address", "shipping_address"))[1]}
    return None, {k: v for k, v in flat.items() if _scalar(v)}


def _flat_recipient_keys(source: Mapping[str, Any]) -> set[str]:
    names = {"recipient_name", "receiver_name", "recipient_phone", "receiver_phone", "phone", "phone_number",
             "recipient_address", "receiver_address", "address", "shipping_address"}
    return {k for k in source if k in names}


def _date_arg(source: Mapping[str, Any]) -> tuple[str | None, str | None, Any]:
    """(top-level key consumed, date kind, value) from the args or their delivery object."""
    key, value = _first(source, _DATE_ARG_KEYS)
    if key is not None and _scalar(value):
        return key, key, value
    ckey, container = _find_dict(source, _CONTAINER_KEYS)
    if container is not None:
        key, value = _first(container, _DATE_ARG_KEYS)
        if key is not None and _scalar(value):
            return ckey, key, value
    return None, None, None


def _render_items(items: Sequence[Mapping[str, Any]], names: Mapping[str, str],
                  units: Mapping[str, str]) -> str:
    parts: list[str] = []
    for item in items[:3]:
        ident = _item_id(item)
        name = _item_name(item) or (names.get(ident) if ident else None) or (clean(ident, 30) if ident else None)
        if not name:
            continue
        qty = _item_qty(item)
        _, unit = _first(item, ("unit",))
        unit = unit if _scalar(unit) else (units.get(ident) if ident else None)
        parts.append(f"{name} {clean(qty, 8)}{clean(unit, 6) if unit else ''}" if qty is not None else name)
    if not parts:
        return ""
    more = len(items) - 3
    return ", ".join(parts) + (prompts.CONFIRM_MORE_ITEMS.replace("{n}", str(more)) if more > 0 else "")


def _pairs(items: Sequence[Mapping[str, Any]]) -> list[tuple[str, Any]]:
    return sorted((str(_item_id(i)), _item_qty(i)) for i in items)


def _field_text(value: Any, schema: Mapping[str, Any], depth: int = 0) -> str:
    """One remaining WRITE arg as card text ("" = not shown): 예/아니요, an enum value's display name,
    ISO dates in Korean words, lists joined, one level of nested object as "라벨 값" pairs; never a raw key."""
    if value is None or (isinstance(value, (str, list, dict)) and not value):
        return ""
    if isinstance(value, bool):
        return prompts.CONFIRM_YES if value else prompts.CONFIRM_NO
    if has_enum(schema, value):
        return clean(enum_text(value, schema), 40)
    if _number(value):
        return f"{value:,}" if isinstance(value, int) and abs(value) >= 10000 else clean(value, 20)
    if isinstance(value, str):
        text = clean(value, 60)
        return prompts.format_when(text) if _ISO_DAY.match(text) else text
    if isinstance(value, list):
        if all(isinstance(v, dict) for v in value):
            return _render_items(value, {}, {}) or prompts.CONFIRM_COUNT.replace("{n}", str(len(value)))
        items = schema.get("items") if isinstance(schema.get("items"), dict) else {}
        parts = [t for t in (_field_text(v, items, depth + 1) for v in value[:5]) if t]
        more = len(value) - 5
        return _clip(", ".join(parts), 120) + (prompts.CONFIRM_MORE_ITEMS.replace("{n}", str(more))
                                               if parts and more > 0 else "")
    if isinstance(value, dict) and depth <= 1:  # two levels (guest.contact): a WRITE sends every field it holds
        parts = []
        for key, sub in value.items():
            prop = property_schema(schema, str(key))
            text = "" if is_system_field(key) else _field_text(sub, prop, depth + 1)
            if text:
                parts.append(f"{field_label(str(key), prop, prompts.CONFIRM_FIELD_LABELS)} {text}")
        return _clip(", ".join(parts), 160)  # every field: the card must not hide what runs
    return ""


def _field_lines(fields: Mapping[str, Any], schema: Mapping[str, Any]) -> list[str]:
    """"- 라벨: 값" for each remaining WRITE arg (see module doc), at most FIELD_LINES_MAX."""
    lines: list[str] = []
    for key, value in fields.items():
        if is_system_field(key):
            continue
        prop = property_schema(schema, str(key))
        text = _field_text(value, prop)
        if text:
            lines.append(f"- {field_label(str(key), prop, prompts.CONFIRM_FIELD_LABELS)}: {text}")
    return lines[:FIELD_LINES_MAX]


def confirm_details(args: Mapping[str, Any], preview: Mapping[str, Any] | None = None, *,
                    hidden: Iterable[str] = (), shown: Iterable[str] = (),
                    schema: Mapping[str, Any] | None = None) -> str:
    """"- 라벨: 값" lines for a WRITE confirmation (see module doc). ``hidden`` = forbidden / injected
    fields (never shown, never used); ``shown`` = top-level fields the confirm_template prints itself
    (used for lookups, not repeated); ``schema`` = the endpoint's input schema (labels and enum names of
    the remaining fields)."""
    hidden_set = set(hidden)
    write = {k: v for k, v in (args or {}).items() if k not in hidden_set}
    shown_set = set(shown)
    labels = prompts.CONFIRM_DETAIL_LABELS
    strong = bool(preview) and preview.get("match") == "strong"
    pdata = _unwrap(preview.get("data")) if preview else None
    pdata = pdata if isinstance(pdata, dict) else {}
    pargs = preview.get("args") if preview and isinstance(preview.get("args"), dict) else {}
    consumed: set[str] = set()
    lines: list[str] = []

    # items: the WRITE's own items win (they are what runs); names / units come from the preview
    wkey, witems = _item_list({k: v for k, v in write.items() if isinstance(v, list)})
    _, pitems = _item_list(pdata)
    _, aitems = _item_list({k: v for k, v in pargs.items() if isinstance(v, list)})
    names = {i: n for i, n in ((_item_id(x), _item_name(x)) for x in pitems) if i and n}
    units = {i: str(u) for i, u in ((_item_id(x), x.get("unit")) for x in pitems) if i and _scalar(u)}
    items_text = ""
    if witems:
        consumed.add(str(wkey))
        items_text = _render_items(witems, names, units)
    elif strong and pitems:
        items_text = _render_items(pitems, names, units)
    elif strong and aitems:
        items_text = _render_items(aitems, names, units)
    if items_text:
        lines.append(f"- {labels['items']}: {items_text}")

    # amount: from the preview only when it describes exactly this action
    priced = strong or (bool(witems) and bool(pitems) and _pairs(witems) == _pairs(pitems))
    _, total = _first(pdata, _TOTAL_KEYS) if priced else (None, None)
    if total is None:
        tkey, total = _first(write, ("total", "total_price", "total_amount", "amount"))
        if tkey:
            consumed.add(tkey)
    if _number(total):
        _, fee = _first(pdata, _FEE_KEYS) if priced else (None, None)
        lines.append(f"- {labels['amount']}: {_money(total)}{prompts.fee_suffix(fee)}")

    # recipient + address: the WRITE args first, else the strongly matched preview call's args
    rkey, person = _recipient(write)
    if person:
        consumed.update({rkey} if rkey else _flat_recipient_keys(write))
    elif strong:
        _, person = _recipient(pargs)
    who = " / ".join(clean(person[k], 40) for k in ("name", "phone") if person.get(k))
    if who:
        lines.append(f"- {labels['recipient']}: {who}")
    if person.get("address"):
        lines.append(f"- {labels['address']}: {clean(person['address'], 120)}")

    # dates: what the user asked for, then what the server computed when it differs
    dkey, dkind, dvalue = _date_arg(write)
    if dkey:
        consumed.add(dkey)
    elif strong:
        _, dkind, dvalue = _date_arg(pargs)
    if dvalue is not None:
        label = labels.get(str(dkind), labels["date"])
        lines.append(f"- {label}: {prompts.format_when(dvalue)}")
    if priced:
        _, expected = _first(pdata, _EXPECTED_SHIP_KEYS)
        if expected is None:
            _, box = _find_dict(pdata, _CONTAINER_KEYS)
            _, expected = _first(box or {}, _EXPECTED_SHIP_KEYS)
        if _scalar(expected) and str(expected) != str(dvalue):
            lines.append(f"- {labels['expected_ship']}: {prompts.format_when(expected)}")
        _, due = _first(pdata, _DUE_KEYS)
        if _scalar(due):
            lines.append(f"- {labels['payment_due']}: {prompts.format_when(due)}")
        _, notices = _first(pdata, _NOTICE_KEYS)
        if isinstance(notices, list):
            for notice in [n for n in notices if _scalar(n)][:2]:
                lines.append(f"- {labels['notice']}: {clean(notice, 80)}")

    rest = {k: v for k, v in write.items() if k not in consumed and k not in shown_set}
    lines.extend(_field_lines(rest, schema or {}))
    return "\n".join(lines)
