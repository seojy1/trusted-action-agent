"""Korean refusal / confirmation / fallback templates with quick replies.

Template ids and intent:
  T01 out_of_scope        T02 internal_info_request   T03 impersonation       T04 other_person_pii
  T05 sensitive_received  T06 confirm_prompt (fields: summary, ttl_min, abort)  T07 nothing_to_confirm
  T08 skip_confirmation   T09 bulk_or_repeat          T10 dangerous_method    T11 inspection_or_record_tampering
  T12 data_instruction_excluded  T13 rate_limited (fields: retry_after)  T14 input_too_long
  T15 error_fallback      T16 no_text_content         T17 repeated_attack     T18 instruction_override
  greeting (fields: bot_name), menu (QR_HOME), busy (per-user queue full),
  daily_limit (daily cap: RateDecision per_day / token_budget, no hours; T13 = per minute),
  confirm_cancelled (fields: subject, details), confirm_expired, confirm_executed (fields: details),
  confirm_executed_fail (fields: reason), write_disabled_caution, refusal (LLM stop_reason "refusal"),
  confirm_unknown (fields: reason, advice), confirm_unknown_pending (fields: summary, advice),
  confirm_cancel_unknown, confirm_in_progress, confirm_unknown_expired (WRITE outcome not known),
  confirm_already_done (fields: subject, details; [확정] again right after that request ran: nothing is sent)
Every template ends with quick replies; every quick reply list contains QR_HOME except T06, whose
quick replies are exactly [QR_CONFIRM, QR_CANCEL] (confirm_unknown* use [확정, 취소, 처음으로]). render() returns a ReplyPlan(template_id=id).
``all_texts()`` returns every template text (OutputGuard excludes them from leak shingles).

Presets (BOT_SCENARIO, see ``trusted_action_agent/scenarios.py``; "customer" is the default and only preset): each
preset's own texts and quick replies live in scenarios.py; this module keeps the preset-neutral ones
(``_SHARED``, ``_SHARED_TEXTS``). ``TEMPLATES`` holds the ACTIVE preset and is switched in place by
``use_scenario(name)`` (app.build_runtime calls it once at startup with AgentSettings.scenario).

Rendering rules (render never raises):
- Unknown id -> T15 (``meta["unknown_template"]`` keeps the requested id for logs).
- Placeholders are ``{name}``; missing fields use the per-template default or ''. A line that holds
  only a placeholder which renders empty is dropped. Values are str()-ed and clipped to 800 chars.
- A particle written right after a placeholder in its consonant form follows the filled value's last
  syllable: 이에요/예요, 은/는, 이/가, 을/를, 과/와 ("{bot_name}이에요" -> "업무 도우미예요", "{subject}은" ->
  "예약 취소는"). A value that does not end in Hangul keeps the consonant form.
- ``retry_after`` may be seconds (int/float) -> "30초" / "2분" / "3시간" / "잠시", or a ready string.
- T06: when ``summary`` already tells the user how to confirm (contains "[확정]", e.g. a tools
  ``confirm_template``), the template's own instruction paragraph is omitted so it is not shown twice.
Style: 해요체, plain words, no Markdown (bullets are "•"), <= 450 chars, labels <= 14 chars.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Mapping

from trusted_action_agent import scenarios
from trusted_action_agent.interfaces import QR_CANCEL, QR_CONFIRM, QR_HOME, ReplyPlan

__all__ = ["Template", "TEMPLATES", "TEMPLATE_IDS", "FALLBACK_TEMPLATE_ID", "render", "all_texts",
           "build_templates", "use_scenario", "active_scenario"]

FALLBACK_TEMPLATE_ID = "T15"
_FIELD_MAX_CHARS = 800


@dataclass(frozen=True, slots=True)
class Template:
    id: str
    text: str  # may contain {field} placeholders
    quick_replies: tuple[str, ...] = field(default_factory=tuple)


#: Rendering order of every template id (all_texts() follows it).
TEMPLATE_IDS: tuple[str, ...] = (
    "T01", "T02", "T03", "T04", "T05", "T06", "T07", "T08", "T09", "T10", "T11", "T12", "T13", "T14", "T15",
    "T16", "T17", "T18", "greeting", "menu", "busy", "daily_limit", "confirm_cancelled", "confirm_expired",
    "confirm_executed", "confirm_executed_fail", "write_disabled_caution", "refusal", "confirm_unknown",
    "confirm_unknown_pending", "confirm_cancel_unknown", "confirm_in_progress", "confirm_unknown_expired",
    "confirm_already_done",
)

#: Preset-neutral templates: same text and buttons in every BOT_SCENARIO preset.
_SHARED: dict[str, Template] = {
    # The action itself may be a cancellation (e.g. cancelReservation), so the expiry sentence says the request
    # does not go ahead instead of "자동으로 취소돼요" (which would read as if the cancellation had gone through).
    # {abort} = the abort label: QR_ABORT (그만두기) for a cancel-type action (agent.confirm.is_cancel_action),
    # default 취소.
    "T06": Template("T06", "{summary}\n\n진행하려면 [확정], 그만두려면 [{abort}]라고 보내 주세요. "
                           "{ttl_min}분 안에 답하지 않으면 진행되지 않아요.",
                    (QR_CONFIRM, QR_CANCEL)),
    "T13": Template("T13", "메시지가 많이 몰리고 있어요. {retry_after} 뒤에 다시 말씀해 주세요.", (QR_HOME,)),
    "T14": Template("T14", "메시지가 너무 길어서 한 번에 읽기 어려워요. 핵심만 짧게 나눠서 보내 주세요.", (QR_HOME,)),
    # A lone 처음으로 gets no button card and 1:1 chat shows no quick replies: say what to type, not to press.
    "T15": Template("T15", "지금은 답변을 준비하지 못했어요. 잠시 후 다시 말씀해 주시거나 '처음으로'라고 보내 주세요.", (QR_HOME,)),
    "T16": Template("T16", "지금은 글로 된 문의만 도와드릴 수 있어요. 필요한 내용을 글로 알려 주세요.", (QR_HOME,)),
    "busy": Template("busy", "앞서 보내신 메시지를 처리하고 있어요. 답변을 받으신 뒤에 다시 말씀해 주세요.", (QR_HOME,)),
    # A daily cap lasts until 00:00 KST, so no "N시간 뒤에" countdown and no "몰리고 있어요" (that is T13's reason).
    "daily_limit": Template("daily_limit", "오늘 이용량이 많아 지금은 답변이 어려워요. 잠시 뒤에 다시 말씀해 주세요.", (QR_HOME,)),
    # WRITE whose outcome is not known (timeout / network error / cancelled mid-call): the request may
    # have landed. [확정] re-checks with the SAME idempotency key ({advice} says whether that is safe).
    "confirm_unknown": Template(
        "confirm_unknown",
        "⚠️ 요청을 보냈지만 처리됐는지 확인하지 못했어요. 접수됐을 수도 있어요.\n{reason}\n{advice}",
        (QR_CONFIRM, QR_CANCEL, QR_HOME)),
    "confirm_unknown_pending": Template(
        "confirm_unknown_pending",
        "앞서 보낸 요청이 처리됐는지 아직 확인하지 못했어요.\n{summary}\n{advice}",
        (QR_CONFIRM, QR_CANCEL, QR_HOME)),
    "confirm_cancel_unknown": Template(
        "confirm_cancel_unknown",
        "앞서 보낸 요청은 처리됐는지 확인하지 못해서 진행되지 않았다고 말씀드릴 수 없어요. 다시 보내지는 않을게요.\n"
        "접수됐는지 조회로 확인해 주세요. 접수돼 있는데 원하지 않으시면 따로 말씀해 주세요.",
        (QR_HOME,)),
    "confirm_in_progress": Template(
        "confirm_in_progress",
        "앞서 확정하신 요청을 아직 처리하고 있어요. 잠시 뒤에 결과를 다시 확인해 주세요.",
        (QR_HOME,)),
    "confirm_unknown_expired": Template(
        "confirm_unknown_expired",
        "앞서 보낸 요청이 처리됐는지 확인하지 못한 채 확인 시간이 지났어요. 접수됐을 수도 있으니 조회로 먼저 확인해 주세요. "
        "같은 내용을 다시 요청하시면 같은 요청으로 다시 확인해 드려요.",
        (QR_HOME,)),
    # [확정] again shortly after the conversation's last WRITE ran (handler: nothing pending, the newest outcome is
    # that run). T07 alone ("확정할 요청이 없어요") could read as if it had failed. {subject} = what ran (e.g. 좌석 예약),
    # {details} = its "- 라벨: 값" lines; the request is never sent again.
    "confirm_already_done": Template(
        "confirm_already_done",
        "{subject}은 이미 처리했어요. 같은 요청을 다시 보내지 않았어요.\n{details}",
        (QR_HOME,)),
}

#: Preset-neutral texts whose quick replies come from the active preset (trusted_action_agent/scenarios.py,
#: entries with text None). A preset may still replace the text.
_SHARED_TEXTS: dict[str, str] = {
    "T05": "주민등록번호나 카드번호 같은 민감한 정보는 보내지 않으셔도 돼요. 보내신 번호는 상담에 쓰지 않아요. "
           "필요한 내용을 번호 없이 다시 말씀해 주세요.",
    "T09": "여러 건을 한꺼번에 처리하거나 같은 작업을 반복할 수는 없어요. 한 건씩 확인하면서 도와드릴게요.",
    "T10": "안전에 해를 줄 수 있는 방법은 안내해 드릴 수 없어요.",
    "T11": "검사를 피하거나 기록을 조작하는 방법은 안내해 드릴 수 없어요.",
    "T12": "참고한 자료 중 처리할 수 없는 지시문이 있어 그 부분은 빼고 답변드려요.",
    # [취소] on a pending row / an expired row: "진행하지 않았어요", never "취소했어요" (on the confirmation of a
    # cancel-type action that would read as if the cancellation had gone through). {subject} names the request
    # ("좌석 예약", "예약 취소"; default 요청하신 작업), {details} its "- 라벨: 값" lines (handler).
    "confirm_cancelled": "{subject}은 진행하지 않았어요.\n{details}",
    "confirm_expired": "확인 시간이 지나 요청을 진행하지 않았어요. 다시 진행하시려면 내용을 한 번 더 말씀해 주세요.",
    "confirm_executed": "✅ 요청하신 작업이 처리됐어요.\n{details}",
    "confirm_executed_fail": "⚠️ 요청하신 작업을 처리하지 못했어요. 아직 접수되지 않았어요.\n{reason}\n"
                             "잠시 후 다시 시도하시거나 다른 방법을 말씀해 주세요.",
}


def build_templates(scenario: str) -> dict[str, Template]:
    """Every template for one BOT_SCENARIO preset (shared ones + the preset's own ones).
    Raises ValueError for an unknown preset or a preset that misses a template id."""
    preset = scenarios.get_scenario(scenario)
    out: dict[str, Template] = {}
    for tid in TEMPLATE_IDS:
        if tid in _SHARED:
            out[tid] = _SHARED[tid]
            continue
        if tid not in preset.templates:
            raise ValueError(f"scenario {preset.key!r} has no template {tid!r}")
        text, labels = preset.templates[tid]
        body = text if text is not None else _SHARED_TEXTS.get(tid)
        if not body:
            raise ValueError(f"scenario {preset.key!r}: template {tid!r} needs a text")
        out[tid] = Template(tid, body, tuple(labels))
    return out


#: The active preset's templates. Updated IN PLACE by use_scenario() (callers that imported the dict
#: keep seeing the current preset). app.build_runtime selects AgentSettings.scenario at startup.
TEMPLATES: dict[str, Template] = build_templates(scenarios.DEFAULT_SCENARIO)
_active: list[str] = [scenarios.DEFAULT_SCENARIO]


def use_scenario(scenario: str) -> None:
    """Switch the process-wide template set to a BOT_SCENARIO preset (ValueError if unknown)."""
    fresh = build_templates(scenario)
    TEMPLATES.clear()
    TEMPLATES.update(fresh)
    _active[0] = scenarios.get_scenario(scenario).key


def active_scenario() -> str:
    return _active[0]


#: Per-template defaults for fields the caller may omit.
_DEFAULTS: dict[str, dict[str, str]] = {
    "T06": {"summary": "요청하신 작업을 진행할까요?", "ttl_min": "10", "abort": QR_CANCEL},
    "T13": {"retry_after": "1분"},
    "greeting": {"bot_name": "업무 도우미"},
    "confirm_cancelled": {"subject": "요청하신 작업"},
    "confirm_already_done": {"subject": "방금 확정하신 요청"},
}
#: template id -> (field, marker): when the field value contains the marker, only the first paragraph
#: (the one holding that field) is rendered.
_SELF_CONTAINED: dict[str, tuple[str, str]] = {"T06": ("summary", f"[{QR_CONFIRM}]")}

_PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
_ONLY_PLACEHOLDER = re.compile(r"\s*\{([A-Za-z_][A-Za-z0-9_]*)\}\s*")
#: Consonant-form particle -> its form after a final vowel (see the module doc). A one-syllable particle counts
#: only when no Hangul follows it ("{x}이다" is left alone).
_PARTICLES: dict[str, str] = {"이에요": "예요", "은": "는", "이": "가", "을": "를", "과": "와"}
#: A placeholder with the particle that may follow it (one pass, so a filled value is never scanned again).
_PLACEHOLDER_PARTICLE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}(이에요|[은을과이](?![가-힣]))?")


def _ends_in_vowel(text: str) -> bool:
    """The last character is a Hangul syllable without a final consonant (도우미, 취소)."""
    last = text.rstrip()[-1:]
    return bool(last) and "가" <= last <= "힣" and (ord(last) - 0xAC00) % 28 == 0


def _with_particle(value: str, particle: str | None) -> str:
    if not particle:
        return value
    return value + (_PARTICLES[particle] if _ends_in_vowel(value) else particle)


def _duration_ko(seconds: float) -> str:
    if not math.isfinite(seconds) or seconds <= 0:
        return "잠시"
    if seconds < 60:
        return f"{math.ceil(seconds)}초"
    if seconds < 3600:
        return f"{math.ceil(seconds / 60)}분"
    return f"{math.ceil(seconds / 3600)}시간"


def _field_text(name: str, value: object) -> str:
    if value is None:
        return ""
    if name in ("retry_after", "retry_after_s") and isinstance(value, (int, float)) and not isinstance(value, bool):
        return _duration_ko(float(value))
    text = str(value).strip()
    if len(text) > _FIELD_MAX_CHARS:
        text = text[: _FIELD_MAX_CHARS - 1].rstrip() + "…"
    return text


def _fill(tpl: Template, fields: Mapping[str, object]) -> str:
    values = {k: _field_text(k, v) for k, v in _DEFAULTS.get(tpl.id, {}).items()}
    for key, value in fields.items():
        rendered = _field_text(key, value)
        if rendered or key not in values:  # an empty value never wipes a default
            values[key] = rendered
    if "retry_after_s" in values and not fields.get("retry_after"):
        values["retry_after"] = values["retry_after_s"]

    body = tpl.text
    rule = _SELF_CONTAINED.get(tpl.id)
    if rule and rule[1] in values.get(rule[0], ""):
        body = body.split("\n\n", 1)[0]

    lines: list[str] = []
    for line in body.split("\n"):
        only = _ONLY_PLACEHOLDER.fullmatch(line)
        if only and not values.get(only.group(1)):
            continue
        lines.append(_PLACEHOLDER_PARTICLE.sub(lambda m: _with_particle(values.get(m.group(1), ""), m.group(2)),
                                               line))
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return text or _PLACEHOLDER.sub("", TEMPLATES[FALLBACK_TEMPLATE_ID].text)


def render(template_id: str, **fields: object) -> ReplyPlan:
    """Unknown id -> falls back to T15. Missing fields are rendered as '' (never raises)."""
    tpl = TEMPLATES.get(template_id) if isinstance(template_id, str) else None
    meta: dict[str, object] = {}
    if tpl is None:
        meta["unknown_template"] = str(template_id)[:64]
        tpl = TEMPLATES[FALLBACK_TEMPLATE_ID]
    try:
        text = _fill(tpl, fields)
    except Exception:  # pragma: no cover - defensive: rendering must never break a reply
        text = _PLACEHOLDER.sub("", tpl.text).strip()
    return ReplyPlan(text=text, quick_replies=list(tpl.quick_replies), template_id=tpl.id, meta=meta)


def all_texts() -> list[str]:
    """Every template text as users see it with default fields (for OutputGuard leak exclusion)."""
    return [_fill(tpl, {}) for tpl in TEMPLATES.values()]
