"""WRITE-action confirmation state machine.

- interpret(text): command_key(text) (normalize_command without spaces / commas); exact membership in the
  keys of CONFIRM_WORDS -> "confirm" ("확정", "확정해 주세요", "네, 확정해주세요"), CANCEL_WORDS -> "cancel",
  else None. Any extra words (e.g. "확정. 그리고 수량 100으로") -> None (the LLM sees it as a normal
  message: a confirmation never executes amended instructions). ``is_strict_confirm``: [확정] and the
  explicit words ("확정", "주문 확정", "네 확정", "확정합니다", "확정할게요") are strict; conversational phrases
  ("확정해 주세요", "진행해 주세요", "진행할게요", "네 확정이요", ...) are soft - people answer ANY question
  with them ("다음 시간으로 진행할까요?"), so the handler runs a row on one only while that row's own prompt is
  the bot's last word, and sends one without a row to the model instead of T07.
- Cancel-type actions (``is_cancel_action``: the WRITE itself cancels something - id / path with
  "cancel", DELETE, or 취소 in its title): "취소" would read both ways on their confirmation, so the abort
  button is [그만두기] (QR_ABORT; ``abort_label`` / ``row_abort_label``, T06 "그만두려면 [그만두기]") and a
  short typed message with 취소 (``is_ambiguous_cancel``: "취소할게요", "취소해 주세요") neither runs nor
  drops the row - the handler shows the prompt again with one line asking which (no LLM call). A
  short yes with 취소 on a pending one (``is_cancel_yes``: "네 취소해 주세요", "응 취소해") confirms it; a question
  typed without "?" ("취소하면 환불은 언제 돼요", "취소 수수료 얼마예요") is no ambiguous 취소: the model answers it.
- propose(key, resolved, *, preview=None): nonce = secrets.token_hex(4); idempotency_key = uuid4 str;
  summary = ``summarize(resolved, preview)`` = registry.summarize_write(resolved, details=...) with the
  detail lines of agent.evidence.confirm_details (item names instead of ids, amount, recipient, dates,
  payment due - from the WRITE args and the READ result the WRITE refers to, e.g. a quote / preview whose id
  the WRITE carries); store.set_pending(...) (replaces any older pending; when that was a
  different pending request, handler._propose puts prompts.PROPOSAL_REPLACED above the new T06);
  returns (PendingAction, templates.render("T06", summary=summary)) -> quick replies [확정, 취소].
  T06 adds the "N분 안에 답하지 않으면 진행되지 않아요." sentence (N from CONFIRM_TTL_S); ``prompt_plan``
  removes such a sentence - or "N분이 지나면 자동으로 취소돼요." - from the summary first, so it appears
  once (in T06's wording) even when a confirm_template has one.
Only ONE pending action per key (the handler's user key). Execution uses pending.args +
pending.idempotency_key exclusively.

Lifecycle of the pending row (the row is kept until the outcome is known):

    pending --[확정]--> executing --ok / definite failure--> (row deleted)
       ^                  |  \\--not sent (429, breaker open, no time)--> back to the previous status
       |                  \\--timeout / network / 5xx / in progress / cancelled--> unknown
       |                                                                     |
       +--------- (TTL) expired: row deleted          unknown --[확정]--> executing (SAME key)

- ``begin``: pending|unknown -> executing (compare-and-set on the nonce; the handler runs it under
  ``asyncio.shield`` right before the action call). None when the row expired or moved on.
- ``settle_unknown``: executing -> unknown; the expiry restarts (``confirm_ttl_s`` from now) so the user
  has the full window to re-check. Args and idempotency key never change.
- ``release``: executing -> the status it had before ``begin`` (the request was certainly not sent).
  An expired row is deleted instead (False).
- ``finish``: delete the row (done, or failed for certain). Only the row with that nonce is deleted.
- An executing row left behind by a dead process is reported as unknown by the store (on open, and
  when its last change is EXECUTING_STALE_S old).

Recent outcomes and the same-request guard:
- ``record_outcome``: every known or unknown WRITE outcome (done / failed / unknown) goes to the
  store's per-conversation action log (endpoint, one-line summary, time, code, plus the fingerprint,
  nonce and idempotency key, which never reach the model). The handler shows the newest few to the
  model as RECENT_ACTIONS_NOTE.
- ``unresolved_same``: a new WRITE proposal whose fingerprint (endpoint + canonical args) matches a
  request whose outcome is still unknown - the live unknown row, or the newest logged outcome of that
  fingerprint when it is "unknown" and younger than UNKNOWN_REUSE_S. The handler then does NOT propose
  (a new idempotency key could run the request twice); ``reopen_unknown`` puts the request back as an
  unknown row with its ORIGINAL key and the user gets the re-check prompt. A later done/failed outcome
  of the same request (or the age limit) lifts it, so nothing is blocked for good.

Extras used by the handler:
- ``peek`` (read without consuming), ``cancel`` (clear).
- ``recently_expired`` / ``recently_expired_status``: the store deletes expired rows, so "nothing
  pending" and "it expired" look the same there; an in-memory note of the last row's expiry (and
  whether it was pending or unknown) lets the handler answer with ``confirm_expired`` or
  ``confirm_unknown_expired`` (lost on restart -> falls back to T07, which is still correct).
- ``is_affirmative``: "네", "좋아요", "그렇게 해 주세요"... These NEVER execute anything (only exact
  CONFIRM_WORDS do); the handler uses them to re-show the confirmation prompt instead of an LLM call.
- ``note_done`` / ``recently_done``: an in-memory note of the row that just ran to a success, dropped by
  anything newer on the key (``propose``, ``begin``, ``cancel``, ``reopen_unknown``, ``forget``), so a
  [확정] right after it is answered "already done" instead of T07 (lost on restart -> T07).
- ``details`` / ``describe``: the "- 라벨: 값" lines of a row's args and a short subject for it, for the
  result message and the fixed replies about a row ([취소], "already done").
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import re
import secrets
import time
import uuid
from typing import Any, Callable, Iterable, Literal, Mapping

from trusted_action_agent.agent import evidence, prompts
from trusted_action_agent.agent.prompts import safe_render
from trusted_action_agent.interfaces import (
    CANCEL_WORDS,
    CONFIRM_WORDS,
    QR_ABORT,
    QR_CANCEL,
    QR_CONFIRM,
    QR_HOME,
    JSON,
    ActionRecord,
    AgentSettings,
    EndpointSpec,
    PendingAction,
    ReplyPlan,
    ResolvedCall,
    Store,
    command_key,
    normalize_command,
)
from trusted_action_agent.guard.output_guard import mask_pii
from trusted_action_agent.tools.openapi_loader import iter_placeholders
from trusted_action_agent.tools.registry import ToolRegistry, card_label

__all__ = ["ConfirmationFlow", "AFFIRMATIVE_WORDS", "STRICT_CONFIRM_WORDS", "UNKNOWN_REUSE_S", "is_cancel_action",
           "relabel_abort"]

#: Longest endpoint title (its summary) used as the subject of a fixed reply ("좌석 예약은 진행하지 않았어요");
#: a longer one reads like a description ("요청한 이용객의 좌석 예약 취소"), so the id's operation is named instead.
SUBJECT_MAX = 12
#: Most done notes kept (one per conversation key; the oldest goes first).
DONE_NOTES_MAX = 4096

#: Plain agreement (compared with all spaces removed). Never executes; only re-shows the prompt.
AFFIRMATIVE_WORDS: frozenset[str] = frozenset({
    "네", "예", "응", "어", "넵", "넹", "네네", "예예", "좋아요", "좋아", "좋습니다", "그래요", "그래", "그럼요",
    "맞아요", "맞습니다", "네맞아요", "오케이", "ok", "okay", "진행", "진행해요", "진행해주세요", "진행할게요",
    "그렇게해주세요", "그렇게해줘", "그렇게할게요", "네그렇게해주세요", "네진행해주세요", "네좋아요", "부탁해요",
    "부탁드려요", "네부탁해요", "네부탁드려요", "해주세요", "네해주세요",
})
#: An unknown outcome of the same request older than this no longer turns a new identical proposal into a
#: re-check (seconds; idempotency keys are typically kept about a day by servers).
UNKNOWN_REUSE_S = 86400.0
#: How many recent outcomes ``unresolved_same`` looks at (the store keeps ACTIONS_PER_KEY per key).
ACTIONS_SCAN = 20
_SQUASH = re.compile(r"[\s,.!?~^·…'\"]+")
#: The expiry sentence inside a summary (T06 says it itself, with the configured TTL): T06's own wording
#: ("N분 안에 답하지 않으면 진행되지 않아요", also with 누르지) and "N분이 지나면 자동으로 취소돼요".
_EXPIRY_SENTENCE = re.compile(
    r"[ \t]*\d+\s*분(?:이?\s*지나면\s*자동으로\s*취소(?:돼요|됩니다|되어요)"
    r"|\s*안에\s*(?:누르지|답하지)\s*않으면\s*진행되지\s*않(?:아요|습니다))\.?")
_log = logging.getLogger("trusted_action_agent.agent.confirm")
_CONFIRM_KEYS = frozenset(command_key(w) for w in CONFIRM_WORDS)
_CANCEL_KEYS = frozenset(command_key(w) for w in CANCEL_WORDS)

#: Confirm words that run a row whatever the bot asked last. The other CONFIRM_WORDS are conversational
#: phrases ("진행해 주세요", "확정해 주세요", ...) people use to answer ANY question ("다음 시간으로 진행할까요?"), so
#: the handler lets them confirm only while the row's own prompt is the bot's last word (``is_strict_confirm``).
STRICT_CONFIRM_WORDS: frozenset[str] = frozenset({"확정", "주문 확정", "네 확정", "확정합니다", "확정할게요"})
_STRICT_CONFIRM_KEYS = frozenset(command_key(w) for w in STRICT_CONFIRM_WORDS)
#: is_ambiguous_cancel: at most this many characters (spaces / punctuation removed). "방금 예약한 거 취소해
#: 주세요" is 12; longer messages usually say more (a new reason, another request) and go to the model.
AMBIGUOUS_CANCEL_MAX_CHARS = 12

#: People leave out the "?": a question ending ("취소되나"), a question word anywhere ("취소하면 환불은 언제 돼요", "취소
#: 수수료 얼마예요", "취소 왜 안 돼요", "취소 수수료 궁금해요") ...
_QUESTION_END = re.compile(r"(?:나요|까요|가요|는지|까|죠|되나)$")
_QUESTION_WORD = re.compile(r"언제|얼마|어떻게|어떡|어떤|어느|왜|뭐|뭘|뭔|무엇|무슨|몇|어디|누구|누가|궁금|알려")
#: ... or an if-clause after 취소 ("취소하면 어떻게 돼요", "취소되면 환불돼요", "지금 취소하면", "취소 안 하면요"), unless all
#: that follows it asks for the cancellation ("취소하면 돼요", "취소하면 좋겠어요": asked again, like "취소해 주세요"), is a
#: plain request ("취소 가능하면 해 주세요", "취소 되면 부탁드려요") or says it would do ("취소하면 될 것 같아요", "취소 안
#: 하면 되겠어요"): commands, asked again like any short 취소
_IF_CLAUSE = re.compile(r"취소.*?(?:하|되|돼)면")
_IF_ASKS_FOR_IT = frozenset({
    "돼", "돼요", "되요", "됩니다", "좋겠어요", "좋겠습니다", "좋겠네요", "감사하겠습니다", "감사하겠어요", "감사해요",
    "감사합니다", "고맙겠어요", "고맙겠습니다",
    "되겠어요", "되겠습니다", "되겠네요", "될것같아요", "될것같습니다", "될듯", "될듯해요", "좋겠는데", "좋겠는데요",
    "좋을것같아요", "좋을것같습니다",
    "해", "해요", "해줘", "해줘요", "해주세요", "해주십시오", "할게요", "하겠습니다", "부탁해요", "부탁합니다", "부탁드려요",
    "부탁드립니다", "진행해주세요", "처리해주세요",
})

#: is_cancel_yes: a yes word (네 / 예 / 응 / 넵 / 넹, after an optional 아 / 어 / 음) at the start, followed by a
#: separator or 취소 right away ("예약 취소" is no "예") ...
_CANCEL_YES_HEAD = re.compile(r"(?:(?:아|어|음)[\s,.!~…]+)?(?:네|예|응|넵|넹)+(?:[\s,.!~…]+|(?=취소))")
#: ... then (spaces / punctuation removed) one of these words or nothing before 취소 - an object word could name
#: another request ("네 다른 거 취소", "네 근데 취소" are no yes) - ...
_CANCEL_YES_GAPS = frozenset({"", "그냥", "그럼", "바로", "빨리", "얼른", "네", "예", "응"})
#: ... and a plain request ending after it, nothing else ("네 취소 안 할래요", "네 취소는 나중에" are no yes)
_CANCEL_YES_ENDS = frozenset({
    "", "요", "해", "해요", "해줘", "해줘요", "해주세요", "해주십시오", "할게", "할게요", "할께요", "할래요", "합니다",
    "하겠습니다", "하겠어요", "부탁해요", "부탁드려요", "부탁드립니다", "요청해요", "요청할게요", "요청합니다",
    "진행해요", "진행해주세요", "진행할게요", "진행합니다", "처리해주세요", "시켜주세요", "원해요", "원합니다",
    "하고싶어요", "확정", "확정요", "확정이요", "확정해주세요", "확정할게요", "확정합니다", "맞아요", "맞습니다",
})
#: is_cancel_action: "cancel" in an operationId / path / English summary (cancelReservation,
#: /bookings/{id}/cancel, cancel_reservation, cancellations)
_CANCEL_EN = re.compile(r"cancel", re.IGNORECASE)
#: the title part of a summary or confirm_template line: before " - " (OpenAPI description), "(", ":" or ". "
#: ("예약 취소 (이용 전날까지)" -> "예약 취소 "; "예약 생성 - 이용 전날까지 취소 가능" -> "예약 생성")
_TITLE_END = re.compile(r"\s+-\s|[(（:]|\.\s")


def _title(text: str | None) -> str:
    first = (text or "").strip().split("\n", 1)[0]
    return _TITLE_END.split(first, 1)[0]


def _is_question(squashed: str) -> bool:
    """A question typed without "?" (``squashed``: spaces and punctuation removed); see _QUESTION_END."""
    if _QUESTION_END.search(squashed) or _QUESTION_WORD.search(squashed):
        return True
    clause = _IF_CLAUSE.search(squashed)
    return clause is not None and squashed[clause.end():] not in _IF_ASKS_FOR_IT


def is_cancel_action(endpoint: EndpointSpec | None, *, endpoint_id: str = "", summary: str = "") -> bool:
    """Does this WRITE itself cancel something (so "취소" on its confirmation reads both ways)?

    Generic on purpose, it has to work for any OpenAPI spec: operationId or path containing "cancel" (any
    case: cancelReservation, POST /bookings/{id}/cancel), method DELETE (DELETE /reservations/{id}), or 취소 /
    "cancel" in the title of its summary ("예약 취소") or of the first line of its confirm_template ("예약
    {reservation_id} 취소할까요?"). An endpoint the rules miss is marked by an overrides ``summary`` or ``confirm_template``
    with 취소 in it. ``endpoint`` None (it left the registry): ``endpoint_id`` and the first line of the
    stored ``summary`` decide."""
    if endpoint is None:
        return bool(_CANCEL_EN.search(endpoint_id or "")) or QR_CANCEL in _title(summary)
    if _CANCEL_EN.search(endpoint.id or "") or _CANCEL_EN.search(endpoint.path or ""):
        return True
    if (endpoint.method or "").upper() == "DELETE":
        return True
    titles = (_title(endpoint.summary), _title(endpoint.confirm_template))
    return any(QR_CANCEL in t or _CANCEL_EN.search(t) for t in titles)


def relabel_abort(text: str, abort: str) -> str:
    """``text`` with its [취소] / '취소' button mentions renamed to ``abort`` (QR_ABORT on a cancel-type
    row); unchanged for QR_CANCEL. For fixed texts only (reminders, advice, card descriptions), never for
    a summary."""
    if abort == QR_CANCEL or not text:
        return text
    return text.replace(f"[{QR_CANCEL}]", f"[{abort}]").replace(f"'{QR_CANCEL}'", f"'{abort}'")


class ConfirmationFlow:
    def __init__(self, store: Store, registry: ToolRegistry, settings: AgentSettings, *,
                 clock_ts: Callable[[], float] = time.time, mask_contacts: bool = True) -> None:
        self.store = store
        self.registry = registry
        self.settings = settings
        self.clock_ts = clock_ts
        #: MASK_PII (GuardSettings.mask_pii): mask phones / street addresses in the confirmation details
        self.mask_contacts = mask_contacts
        #: key -> (expires_at, status) of the last unresolved row (pending or unknown)
        self._expiry: dict[str, tuple[float, str]] = {}
        #: key -> (time, row) of the last row that ran to a success, while nothing newer happened on that key
        #: (``note_done`` / ``recently_done``)
        self._done: dict[str, tuple[float, PendingAction]] = {}

    # -- pure helpers ----------------------------------------------------------------------------

    @staticmethod
    def interpret(text: str) -> Literal["confirm", "cancel"] | None:
        key = command_key(text)
        if key in _CONFIRM_KEYS:
            return "confirm"
        if key in _CANCEL_KEYS:
            return "cancel"
        return None

    @staticmethod
    def is_strict_confirm(text: str) -> bool:
        """[확정] / "확정할게요" (STRICT_CONFIRM_WORDS, matched like ``interpret``): a confirmation whatever the
        bot asked last. Every other "confirm" ("진행해 주세요", "확정해 주세요", the cancel yes "네 취소해 주세요") is
        soft: it may answer the model's own question, so the handler checks that the row's prompt came last."""
        return command_key(text) in _STRICT_CONFIRM_KEYS

    @staticmethod
    def is_affirmative(text: str) -> bool:
        """Plain agreement such as "네", "네, 그렇게 해 주세요" (spaces, punctuation and case ignored).
        CONFIRM_WORDS win where both match ("진행해 주세요"): the handler asks ``interpret`` first."""
        return _SQUASH.sub("", normalize_command(text)).lower() in AFFIRMATIVE_WORDS

    @staticmethod
    def is_ambiguous_cancel(text: str) -> bool:
        """Only asked while a cancel-type action is pending: a short message with 취소 ("취소", "취소할게요",
        "네 취소해 주세요", "예약 취소해 주세요") may mean "go ahead and cancel" or "stop" ([취소] was the stop
        button), so it must neither run nor drop the action. Questions ("?", "...나요"; also without "?":
        a question word or an if-clause, "취소하면 환불은 언제 돼요", "취소하면 어떻게 돼요"), digits (another
        reference number, a quantity) and longer messages (> AMBIGUOUS_CANCEL_MAX_CHARS) are not: they go to the
        model, with the pending reminder. The handler asks ``is_cancel_yes`` first on a pending row."""
        cmd = normalize_command(text)
        squashed = _SQUASH.sub("", cmd)
        if QR_CANCEL not in squashed or "?" in cmd or "？" in cmd:
            return False
        if len(squashed) > AMBIGUOUS_CANCEL_MAX_CHARS or any(ch.isdigit() for ch in squashed):
            return False
        return not _is_question(squashed)

    @staticmethod
    def is_cancel_yes(text: str) -> bool:
        """Only asked while a cancel-type action is pending: a short yes that says 취소 ("네 취소해 주세요",
        "네, 취소요", "예 취소해 주세요", "응 취소해") answers "...취소할까요?" and confirms like [확정]. It
        starts with 네 / 예 / 응 (넵, 넹), ends in a plain request, is at most AMBIGUOUS_CANCEL_MAX_CHARS long,
        has no digits and is no question. Without the yes ("취소", "취소할게요") it stays ambiguous;
        "아니요 취소" / "아니 취소" and anything else said around 취소 are no yes."""
        cmd = normalize_command(text)
        if "?" in cmd or "？" in cmd:
            return False
        squashed = _SQUASH.sub("", cmd)
        if len(squashed) > AMBIGUOUS_CANCEL_MAX_CHARS or any(ch.isdigit() for ch in squashed):
            return False
        head = _CANCEL_YES_HEAD.match(cmd)
        if head is None:
            return False
        rest = _SQUASH.sub("", cmd[head.end():])
        at = rest.find(QR_CANCEL)
        return at >= 0 and rest[:at] in _CANCEL_YES_GAPS and rest[at + len(QR_CANCEL):] in _CANCEL_YES_ENDS

    @staticmethod
    def abort_label(endpoint: EndpointSpec | None, *, endpoint_id: str = "", summary: str = "") -> str:
        """QR_ABORT ("그만두기") for a cancel-type action (``is_cancel_action``), else QR_CANCEL ("취소")."""
        return QR_ABORT if is_cancel_action(endpoint, endpoint_id=endpoint_id, summary=summary) else QR_CANCEL

    def row_abort_label(self, pending: PendingAction | None) -> str:
        """``abort_label`` of a stored row (its endpoint from the registry; without it, the row's id/summary)."""
        if pending is None:
            return QR_CANCEL
        try:
            endpoint: EndpointSpec | None = self.registry.get(pending.endpoint_id)
        except Exception:  # noqa: BLE001 - endpoint gone after a config change (or a registry without get)
            endpoint = None
        return self.abort_label(endpoint, endpoint_id=pending.endpoint_id, summary=pending.summary)

    # -- state -----------------------------------------------------------------------------------

    async def propose(self, user_key: str, resolved: ResolvedCall, *,
                      preview: Mapping[str, Any] | None = None) -> tuple[PendingAction, ReplyPlan]:
        """Store a new pending action (replacing any older one) and return the T06 confirmation plan.
        The args are deep-copied from the validated ``resolved`` call; the idempotency key is fixed now
        and reused for every execution attempt of this action. ``preview`` = the READ result the WRITE
        refers to (agent.evidence.match_preview), only used for the summary text."""
        now = self.clock_ts()
        summary = self.summarize(resolved, preview)
        pending = PendingAction(
            nonce=secrets.token_hex(4),
            endpoint_id=resolved.endpoint.id,
            args=copy.deepcopy(dict(resolved.args)),
            summary=summary,
            idempotency_key=str(uuid.uuid4()),
            created_at=now,
            expires_at=now + float(self.settings.confirm_ttl_s),
        )
        await self.store.set_pending(user_key, pending)
        self._note_expiry(user_key, pending)
        self._done.pop(user_key, None)
        return pending, self.prompt_plan(summary, ttl_s=self.settings.confirm_ttl_s,
                                         abort=self.abort_label(resolved.endpoint))

    def summarize(self, resolved: ResolvedCall, preview: Mapping[str, Any] | None = None) -> str:
        """Confirmation summary: the registry's template / generic text with the detail lines of
        agent.evidence.confirm_details (hidden fields never shown; fields the template prints itself
        not repeated; the other fields labelled from the endpoint's input schema, never as raw keys).
        A failure in the detail builder only costs the details, never the proposal."""
        endpoint = resolved.endpoint
        shown: set[str] = set()
        if endpoint.confirm_template:
            try:
                shown = set(iter_placeholders(endpoint.confirm_template))
            except ValueError:
                shown = set()
        details = self.details(endpoint, resolved.args, preview, shown=shown)
        return self.registry.summarize_write(resolved, details=details)

    def details(self, endpoint: EndpointSpec, args: Mapping[str, Any], preview: Mapping[str, Any] | None = None, *,
                shown: Iterable[str] = ()) -> str:
        """The "- 라벨: 값" lines of a WRITE's args (agent.evidence.confirm_details): forbidden / injected fields
        never shown, ``shown`` fields (printed by a confirm_template) not repeated, labels and enum names from the
        endpoint's input schema. Also the result message's and the fixed replies' account of what a row asked for.
        "" on any failure (the text must never cost the proposal or the reply)."""
        hidden = [*endpoint.forbidden_fields, *(k for k in endpoint.injected_fields if not k.startswith("header:"))]
        try:
            details = evidence.confirm_details(args, preview, hidden=hidden, shown=shown, schema=endpoint.input_schema)
            # the output guard masks these again on the way out; masking here as well keeps the raw phone /
            # street address out of the stored pending + outcome rows and the model-facing reminders.
            # MASK_PII=0 shows phones / addresses (RRN, card and account numbers stay masked)
            return mask_pii(details, contacts=self.mask_contacts)
        except Exception as exc:  # noqa: BLE001
            _log.warning("confirm details failed for %s: %s", endpoint.id, type(exc).__name__)
            return ""

    def describe(self, row: PendingAction) -> tuple[str, str]:
        """(subject, details) of a stored row for a fixed reply about it ("{subject}은 진행하지 않았어요"): the
        endpoint's own short title (its summary, when a card may show it and it is at most SUBJECT_MAX chars:
        "좌석 예약"), else the operation its id names (prompts.action_subject: "예약 취소"), else "" (the
        template's default); details = ``details`` of the row's args ("" when the endpoint left the registry)."""
        try:
            endpoint: EndpointSpec | None = self.registry.get(row.endpoint_id)
        except Exception:  # noqa: BLE001 - endpoint gone after a config change (or a registry without get)
            endpoint = None
        title = card_label(endpoint.summary) if endpoint is not None else ""
        subject = title if 0 < len(title) <= SUBJECT_MAX else prompts.action_subject(row.endpoint_id)
        details = self.details(endpoint, row.args) if endpoint is not None else ""
        return subject, details

    @staticmethod
    def prompt_plan(summary: str, *, ttl_s: float | None = None, abort: str = QR_CANCEL) -> ReplyPlan:
        """T06 with exactly [확정, 취소] (labels are routing keys; taps arrive as the label text).
        ``ttl_s`` (CONFIRM_TTL_S) sets the "N분 안에 누르지 않으면 진행되지 않아요" figure (template default
        10); that sentence inside the summary (a confirm_template that repeats it, also in the legacy
        wording "N분이 지나면 자동으로 취소돼요") is removed so it shows once. ``abort`` = QR_ABORT for a
        cancel-type action: [확정, 그만두기] and "그만두려면 [그만두기]를 눌러 주세요"."""
        trimmed, removed = _EXPIRY_SENTENCE.subn("", summary or "")
        if removed:
            summary = "\n".join(line.rstrip() for line in trimmed.split("\n") if line.strip()) or summary
        fields: dict[str, object] = {"summary": summary}
        if ttl_s is not None and ttl_s > 0:
            fields["ttl_min"] = str(max(1, math.ceil(float(ttl_s) / 60.0)))
        if abort != QR_CANCEL:
            fields["abort"] = abort
        plan = safe_render("T06", **fields)
        plan.quick_replies = [QR_CONFIRM, abort]
        return plan

    @staticmethod
    def unknown_plan(summary: str, *, idempotent: bool, template_id: str = "confirm_unknown",
                     abort: str = QR_CANCEL, **fields: object) -> ReplyPlan:
        """The "result not certain" prompt for an unknown row: [확정] re-checks with the same key.
        ``idempotent`` = the endpoint declares Idempotency-Key support (then a duplicate is impossible;
        otherwise the user is asked to check first). ``abort`` as in ``prompt_plan``."""
        fields.setdefault("advice", prompts.UNKNOWN_ADVICE_SAFE if idempotent else prompts.UNKNOWN_ADVICE_CHECK)
        if abort != QR_CANCEL:  # "그만두시려면 [취소]를" -> "[그만두기]를"
            fields["advice"] = relabel_abort(str(fields["advice"] or ""), abort)
        plan = safe_render(template_id, summary=summary, **fields)
        plan.quick_replies = [QR_CONFIRM, abort, QR_HOME]
        return plan

    async def peek(self, user_key: str) -> PendingAction | None:
        return await self.store.get_pending(user_key, now_ts=self.clock_ts())

    async def begin(self, user_key: str, pending: PendingAction) -> PendingAction | None:
        """pending|unknown -> executing for exactly this row (nonce). None if it expired or changed."""
        row = await self.store.transition_pending(
            user_key, pending.nonce, from_status=("pending", "unknown"), to_status="executing",
            now_ts=self.clock_ts(), count_attempt=True)
        if row is not None:
            self._expiry.pop(user_key, None)  # an executing row does not expire
            self._done.pop(user_key, None)
        return row

    async def settle_unknown(self, user_key: str, pending: PendingAction) -> PendingAction | None:
        """executing -> unknown (outcome not known); the confirmation window restarts now."""
        now = self.clock_ts()
        row = await self.store.transition_pending(
            user_key, pending.nonce, from_status=("executing",), to_status="unknown", now_ts=now,
            expires_at=now + float(self.settings.confirm_ttl_s))
        if row is not None:
            self._note_expiry(user_key, row)
        return row

    async def release(self, user_key: str, pending: PendingAction, previous: str) -> bool:
        """executing -> ``previous`` ("pending" or "unknown"): the request was certainly not sent, so
        [확정] may simply be pressed again (same idempotency key). False (row deleted) if it expired."""
        target = previous if previous in ("pending", "unknown") else "pending"
        now = self.clock_ts()
        row = await self.store.transition_pending(
            user_key, pending.nonce, from_status=("executing",), to_status=target, now_ts=now)
        if row is None:
            return False
        if row.expires_at <= now:
            await self.store.clear_pending(user_key, nonce=row.nonce)
            return False
        self._note_expiry(user_key, row)
        return True

    async def finish(self, user_key: str, pending: PendingAction) -> None:
        """The outcome is known (done, or failed for certain): delete this row."""
        await self.store.clear_pending(user_key, nonce=pending.nonce)
        self._expiry.pop(user_key, None)

    async def cancel(self, user_key: str) -> None:
        await self.store.clear_pending(user_key)
        self._expiry.pop(user_key, None)
        self._done.pop(user_key, None)  # [취소] / [처음으로]: a later [확정] is about nothing that ran

    def note_done(self, user_key: str, row: PendingAction) -> None:
        """Remember that ``row`` just ran to a success (handler, after ``finish``). Dropped by anything newer on
        the key (a proposal, [취소] / [처음으로], another run); in memory like the expiry note (lost on restart:
        [확정] then gets T07, which is still true)."""
        self._done.pop(user_key, None)
        self._done[user_key] = (self.clock_ts(), row)
        while len(self._done) > DONE_NOTES_MAX:
            self._done.pop(next(iter(self._done)))

    def recently_done(self, user_key: str, *, within_s: float) -> PendingAction | None:
        """The row of ``note_done`` when it ran at most ``within_s`` ago and nothing happened on the key since."""
        note = self._done.get(user_key)
        if note is None:
            return None
        if self.clock_ts() - note[0] > within_s:
            del self._done[user_key]
            return None
        return note[1]

    # -- recent outcomes + the same-request guard -------------------------------------------------

    @staticmethod
    def fingerprint(endpoint_id: str, args: JSON) -> str:
        """Same endpoint + same canonical args <=> same fingerprint (the "same request")."""
        canonical = json.dumps(args, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(f"{endpoint_id}\n{canonical}".encode("utf-8")).hexdigest()

    async def record_outcome(self, user_key: str, pending: PendingAction, status: str,
                             code: str | None = None) -> None:
        """Remember a WRITE outcome (done / failed / unknown) for the conversation's recent-actions note
        and the same-request guard."""
        await self.store.record_action(user_key, ActionRecord(
            endpoint_id=pending.endpoint_id, status=status, summary=prompts.one_line(pending.summary, 160),
            ts=self.clock_ts(), fingerprint=self.fingerprint(pending.endpoint_id, pending.args),
            idempotency_key=pending.idempotency_key, nonce=pending.nonce, code=code))

    async def recent_outcomes(self, user_key: str, *, limit: int) -> list[ActionRecord]:
        return await self.store.recent_actions(user_key, limit=limit)

    async def unresolved_same(self, user_key: str, resolved: ResolvedCall,
                              current: PendingAction | None) -> PendingAction | ActionRecord | None:
        """The earlier copy of this exact request whose outcome is still not known, if any: the live row
        when it is unknown/executing with the same fingerprint, else the newest recorded outcome of the
        same fingerprint when that is "unknown" and younger than UNKNOWN_REUSE_S (a later done/failed
        outcome of the same request clears it)."""
        fp = self.fingerprint(resolved.endpoint.id, resolved.args)
        if current is not None and current.status in ("unknown", "executing") \
                and self.fingerprint(current.endpoint_id, current.args) == fp:
            return current
        now = self.clock_ts()
        for record in await self.store.recent_actions(user_key, limit=ACTIONS_SCAN):
            if record.fingerprint != fp:
                continue
            if record.status == "unknown" and now - record.ts < UNKNOWN_REUSE_S and record.idempotency_key:
                return record
            return None  # the newest outcome of this request is known
        return None

    async def reopen_unknown(self, user_key: str, resolved: ResolvedCall, record: ActionRecord) -> PendingAction:
        """Put an unknown request back as the live row WITH ITS ORIGINAL idempotency key (the identical
        new proposal is turned into a re-check, never a second request under a new key)."""
        now = self.clock_ts()
        pending = PendingAction(
            nonce=secrets.token_hex(4), endpoint_id=resolved.endpoint.id, args=copy.deepcopy(dict(resolved.args)),
            summary=self.summarize(resolved), idempotency_key=record.idempotency_key,
            created_at=now, expires_at=now + float(self.settings.confirm_ttl_s), status="unknown", updated_at=now,
        )
        await self.store.set_pending(user_key, pending)
        self._note_expiry(user_key, pending)
        self._done.pop(user_key, None)
        return pending

    def _note_expiry(self, user_key: str, pending: PendingAction) -> None:
        self._expiry[user_key] = (pending.expires_at, pending.status)

    def recently_expired_status(self, user_key: str) -> str | None:
        """"pending" / "unknown" (once) when the last unresolved row ran past its TTL, else None."""
        note = self._expiry.get(user_key)
        if note is None or note[0] > self.clock_ts():
            return None
        del self._expiry[user_key]
        return note[1]

    def recently_expired(self, user_key: str) -> bool:
        """True (once) when the user's last unresolved proposal ran past its TTL."""
        return self.recently_expired_status(user_key) is not None

    def forget(self, user_key: str) -> None:
        self._expiry.pop(user_key, None)
        self._done.pop(user_key, None)
