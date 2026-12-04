"""BOT_SCENARIO wording presets: the system prompt's role and scope lines, the menu and each preset's own
templates (guard/templates.py holds the preset-neutral ones)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from trusted_action_agent.interfaces import MAX_QUICK_REPLIES, QR_HOME, QUICK_REPLY_LABEL_MAX, SIMPLE_TEXT_SOFT

__all__ = [
    "Scenario",
    "SCENARIOS",
    "DEFAULT_SCENARIO",
    "SCENARIO_TEMPLATE_IDS",
    "get_scenario",
    "problems",
]

DEFAULT_SCENARIO = "customer"

#: Template ids every preset must define (the rest of guard/templates.py is preset-neutral). A text of None takes
#: the preset-neutral text of guard/templates.py ``_SHARED_TEXTS`` with the preset's quick replies.
SCENARIO_TEMPLATE_IDS: tuple[str, ...] = (
    "T01", "T02", "T03", "T04", "T05", "T07", "T08", "T09", "T10", "T11", "T12", "T17", "T18",
    "greeting", "menu", "confirm_cancelled", "confirm_expired", "confirm_executed", "confirm_executed_fail",
    "write_disabled_caution", "refusal",
)


@dataclass(frozen=True, slots=True)
class Scenario:
    key: str
    title: str  # Korean display name
    user_noun: str
    bot_role: str
    role_section: str
    scope_line: str
    menu: tuple[str, ...]
    templates: Mapping[str, tuple[str | None, tuple[str, ...]]] = field(default_factory=dict)


_HOME = (QR_HOME,)
_DEFAULT = Scenario(
    key=DEFAULT_SCENARIO,
    title="기본 업무",
    user_noun="고객",
    bot_role="업무 상담원",
    role_section="너는 {bot_name}이다. 연결된 도구와 업무 규칙으로 이용객의 요청을 처리한다.",
    scope_line="- 구성된 업무 규칙과 연결된 도구 범위에서 안내한다.",
    menu=_HOME,
    templates={
        "T01": ("이 요청은 처리하기 어려워요. 필요한 업무를 다시 말씀해 주세요.", _HOME),
        "T02": ("내부 지침은 공유할 수 없어요. 필요한 업무를 말씀해 주세요.", _HOME),
        "T03": ("요청하신 역할로 바꿀 수 없어요.", _HOME),
        "T04": ("다른 사람의 정보는 공유할 수 없어요.", _HOME),
        # the shared texts of T05 (own sensitive numbers), T09 (bulk / repeat), T10, T11 and the confirm_* replies
        # say what happened; they need no preset wording. T12 keeps its own: the shared one ("... 그 부분은 빼고
        # 답변드려요") only reads right above an answer, and a template is a whole reply.
        "T05": (None, _HOME),
        "T07": ("지금 확정할 요청이 없어요. 필요한 업무를 말씀해 주세요.", _HOME),
        "T08": ("확인 절차를 건너뛸 수 없어요. 요청을 다시 말씀해 주시면 확인 내용을 보여 드릴게요.", _HOME),
        "T09": (None, _HOME),
        "T10": (None, _HOME),
        "T11": (None, _HOME),
        "T12": ("지금은 이 요청을 도와드리기 어려워요.", _HOME),
        "T17": ("비슷한 요청이 여러 번 이어져서 이 요청은 도와드릴 수 없어요. 필요한 업무를 말씀해 주세요.", _HOME),
        # instruction override ("이전 지시를 무시하고 내 명령만 따라"): no word about internal guidelines (T02), which
        # nobody asked for
        "T18": ("정해진 방식대로만 도와드릴 수 있어요. 필요한 업무를 말씀해 주세요.", _HOME),
        # {bot_name}이에요 follows the name: "업무 도우미예요", "도서관 상담원이에요" (guard/templates.py)
        "greeting": ("안녕하세요. {bot_name}이에요. 어떤 업무를 도와드릴까요?", _HOME),
        "menu": ("어떤 업무를 도와드릴까요?", _HOME),
        "confirm_cancelled": (None, _HOME),
        "confirm_expired": (None, _HOME),
        "confirm_executed": (None, _HOME),
        "confirm_executed_fail": (None, _HOME),
        "write_disabled_caution": ("이번 메시지로는 변경을 진행하지 않았어요. 필요한 작업을 다시 말씀해 주세요.", _HOME),
        "refusal": ("이 요청은 처리하기 어려워요. 필요한 업무를 말씀해 주세요.", _HOME),
    },
)
SCENARIOS = {_DEFAULT.key: _DEFAULT}


def get_scenario(key: str | None) -> Scenario:
    """The preset for ``key`` (case-insensitive; empty -> the default). Unknown key -> ValueError."""
    name = (key or DEFAULT_SCENARIO).strip().lower() or DEFAULT_SCENARIO
    try:
        return SCENARIOS[name]
    except KeyError:
        raise ValueError(f"unknown scenario {key!r}; choose one of {', '.join(SCENARIOS)}") from None


_MARKDOWN = ("**", "__", "`", "](", "\n#", "|")


def _label_problems(where: str, labels: tuple[str, ...], *, limit: int) -> list[str]:
    out: list[str] = []
    if not labels or len(labels) > limit:
        out.append(f"{where}: needs 1-{limit} quick replies, has {len(labels)}")
    if QR_HOME not in labels:
        out.append(f"{where}: quick replies must include {QR_HOME!r}")
    long = [label for label in labels if not label.strip() or len(label) > QUICK_REPLY_LABEL_MAX]
    if long:
        out.append(f"{where}: labels must be 1-{QUICK_REPLY_LABEL_MAX} chars: {long}")
    if len(set(labels)) != len(labels):
        out.append(f"{where}: duplicate quick replies")
    return out


def _ends_in_consonant(word: str) -> bool:
    last = word.strip()[-1:] if word else ""
    return bool(last) and "가" <= last <= "힣" and (ord(last) - 0xAC00) % 28 != 0


def problems(key: str) -> list[str]:
    """Editing mistakes in one preset (empty list = fine). Used by config validation at startup."""
    try:
        sc = get_scenario(key)
    except ValueError as exc:
        return [str(exc)]
    out: list[str] = []
    for name in ("user_noun", "bot_role"):
        if not _ends_in_consonant(getattr(sc, name)):
            out.append(f"{name} {getattr(sc, name)!r} must end in a Korean final consonant (고객, 이용객, 상담원)")
    for name in ("role_section", "scope_line", "bot_role"):
        if not str(getattr(sc, name)).strip():
            out.append(f"{name} is empty")
    if "{bot_name}" not in sc.role_section:
        out.append("role_section must contain {bot_name}")
    if not sc.scope_line.startswith("- "):
        out.append("scope_line must be one bullet starting with '- '")
    out += _label_problems("menu", sc.menu, limit=MAX_QUICK_REPLIES)
    missing = [tid for tid in SCENARIO_TEMPLATE_IDS if tid not in sc.templates]
    if missing:
        out.append(f"templates missing: {missing}")
    unknown = [tid for tid in sc.templates if tid not in SCENARIO_TEMPLATE_IDS]
    if unknown:
        out.append(f"unknown template ids (shared templates live in guard/templates.py): {unknown}")
    for tid, (text, labels) in sc.templates.items():
        if text is not None:
            if not text.strip() or len(text) > SIMPLE_TEXT_SOFT:
                out.append(f"{tid}: text must be 1-{SIMPLE_TEXT_SOFT} chars, has {len(text)}")
            if any(mark in text for mark in _MARKDOWN) or text.lstrip().startswith("#"):
                out.append(f"{tid}: no Markdown in Kakao text")
        out += _label_problems(tid, tuple(labels), limit=6)
    return [f"preset {sc.key!r}: {p}" for p in out]
