"""Shared types and Protocols for every module of trusted_action_agent.

Every module is written against the types in this file. Change a signature here only together with
every implementation and test that depends on it.

Conventions
- All time *budgets/deadlines* are ``time.monotonic()`` floats (seconds). Wall-clock timestamps are
  tz-aware ``datetime`` (UTC) or ``time.time()`` floats and are named ``*_ts`` / ``*_at``.
- The agent's notion of "today" is ``AgentSettings.reference_date``: a fixed ``date`` (never the system
  clock) or ``"auto"`` = the Asia/Seoul date at the start of each turn (``trusted_action_agent.refdate``).
- ``JSON`` means a JSON-serialisable ``dict``.
- Korean user-facing strings live in ``trusted_action_agent.guard.templates`` (module guard); this file only
  holds the few label constants that several modules must agree on.
- Nothing in this file performs I/O or imports third-party SDKs (except ``httpx`` type hints).
"""
from __future__ import annotations

import hashlib
import hmac
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from typing import Any, Awaitable, Callable, Literal, Protocol, Sequence, runtime_checkable

JSON = dict[str, Any]

# ---------------------------------------------------------------------------------------------
# 0. Shared constants (labels that several modules must agree on)
# ---------------------------------------------------------------------------------------------

#: Quick-reply / button labels used as routing keys. Card and quick-reply taps may arrive as the
#: LABEL text (community observation), so the agent treats these exact strings as commands.
QR_HOME = "처음으로"
QR_CONFIRM = "확정"
QR_CANCEL = "취소"

#: Abort label used instead of QR_CANCEL when the proposed action is itself a cancellation
#: (agent.confirm.is_cancel_action): there "취소" reads both ways ("cancel my reservation" / "never mind").
QR_ABORT = "그만두기"
#: Accepted confirmation phrases: exact match of ``command_key`` (``normalize_command`` without spaces and
#: commas) against these phrases' keys - extra words never match. Agent core and guard templates must use
#: these and nothing else.
CONFIRM_WORDS: frozenset[str] = frozenset({
    "확정", "주문 확정", "네 확정", "확정합니다", "확정할게요",
    "확정해요", "확정이요", "확정요", "확정해 주세요", "확정해줘", "확정 부탁해요", "확정 부탁드려요", "확정하겠습니다",
    "네 확정이요", "네 확정해 주세요", "네 확정할게요", "네 확정합니다", "예 확정", "예 확정해 주세요",
    "진행해 주세요", "진행할게요", "진행합니다", "네 진행해 주세요", "네 진행할게요",
})
#: Abort phrases (matched like CONFIRM_WORDS). On a cancel-type confirmation a short message containing
#: "취소" is ambiguous and never aborts (agent.confirm.is_ambiguous_cancel); the others abort every row.
CANCEL_WORDS: frozenset[str] = frozenset({
    "취소", "아니요", "취소할게요", "취소합니다",
    QR_ABORT, "그만둘게요", "그만둘래요", "그만할게요", "안 할래요", "안 할게요",
})

#: Kakao SkillResponse limits (Kakao skill response reference).
MAX_OUTPUTS = 3
MAX_QUICK_REPLIES = 10
#: SimpleText: Kakao accepts up to 1,000 chars but shows only the first 500 and folds the rest behind
#: "전체 보기". The agent caps every bubble at 500 UTF-16 units so a reply is always read in full;
#: longer text goes into more bubbles (kakao.skill.split_text).
SIMPLE_TEXT_HARD = 500
#: Preferred bubble length: split_text fills bubbles up to this first and lets only the last one grow to
#: SIMPLE_TEXT_HARD, which leaves room for a typed-choice line appended to the last bubble.
SIMPLE_TEXT_SOFT = 480
QUICK_REPLY_LABEL_MAX = 14
BUTTON_LABEL_MAX = 14
BUTTON_LABEL_MAX_H2 = 8  # two horizontal buttons
CARD_TITLE_MAX = 50
TEXT_CARD_DESC_MAX = 400  # single (title length included)
TEXT_CARD_DESC_MAX_CAROUSEL = 128
BASIC_CARD_DESC_MAX = 230
LIST_CARD_ITEMS_MAX = 5
LIST_CARD_ITEMS_MAX_CAROUSEL = 4
CAROUSEL_ITEMS_MAX = 10
CAROUSEL_LIST_ITEMS_MAX = 5

#: Callback token lifetime is 300 s; the whole pipeline must finish before this (monotonic budget).
CALLBACK_TOKEN_TTL_S = 300.0
DEFAULT_TURN_BUDGET_S = 240.0


def normalize_command(text: str) -> str:
    """Normalise a user utterance for label/command matching: strip, collapse spaces, drop
    surrounding brackets and trailing punctuation. Pure function shared by the agent core and guard."""
    t = " ".join((text or "").strip().split())
    t = t.strip("[]()<>「」『』\"'“”‘’ ")
    return t.rstrip("!.。~ ").strip()


def command_key(text: str) -> str:
    """``normalize_command`` without spaces and commas, lower-cased: "확정해주세요" / "네, 확정" give the
    keys of "확정해 주세요" / "네 확정". Command words match by key (still whole phrases only)."""
    return "".join(normalize_command(text).replace(",", " ").split()).lower()


def user_hash(user_key: str) -> str:
    """12-hex pseudonym of a botUserKey for logs and metrics (never log the raw key)."""
    return hashlib.sha256(user_key.encode("utf-8")).hexdigest()[:12]


def customer_ref(user_key: str, salt: str) -> str:
    """Stable, non-reversible customer identifier sent to the action server (X-Customer-Ref).
    Injected by code from the session; never accepted from LLM arguments."""
    return "cust-" + hmac.new(salt.encode("utf-8"), user_key.encode("utf-8"), "sha256").hexdigest()[:24]


Clock = Callable[[], float]  # monotonic clock, injectable for tests


# ---------------------------------------------------------------------------------------------
# 1. Kakao events  (parsed by kakao.events; produced by kakao.gateway and kakao.webhook)
# ---------------------------------------------------------------------------------------------

EventType = Literal["MESSAGE_CREATE", "ENTRANCE", "CHAT_JOIN", "LEAVE", "AD_REWARD"]
EventSource = Literal["gateway", "webhook", "local"]


@dataclass(frozen=True, slots=True)
class KakaoEvent:
    """One DISPATCH payload, normalised. ``message_id`` keeps the exact int64 (never float)."""

    type: EventType
    event_key: str  # dedup key: "id:<int64>" for MESSAGE_CREATE, else "<type>:<group>:<user>:<raw ts>"
    bot_group_key: str
    bot_user_key: str | None  # MESSAGE_CREATE.botUserKey / ENTRANCE.inviter / CHAT_JOIN.user / AD_REWARD.viewer; LEAVE -> None
    callback_token: str | None  # LEAVE has none; may be missing on others -> no reply possible
    content: str  # message text ("" for non-message events), raw, NOT truncated
    message_id: int | None
    is_channel_chatroom: bool
    timestamp: datetime  # tz-aware (UTC). Lenient parse; falls back to receipt time if unparseable
    raw_timestamp: str | None
    seq: int | None  # gateway ``s``; None for webhook/local
    params: JSON  # ENTRANCE/AD_REWARD params, else {}
    received_at: float  # time.monotonic() at receipt; deadline = received_at + turn budget
    source: EventSource

    @property
    def can_reply(self) -> bool:
        return bool(self.callback_token)

    def deadline(self, budget_s: float = DEFAULT_TURN_BUDGET_S) -> float:
        return self.received_at + min(budget_s, CALLBACK_TOKEN_TTL_S - 15.0)


def conversation_key(event: KakaoEvent) -> str:
    """Key of a conversation's state (history, pending confirmation, recent action outcomes).

    Channel chat (``isChannelChatroom`` true, the default 1:1 case): the botUserKey. Group rooms (normal /
    open / team chat): ``"room:<botGroupKey>:<botUserKey>"``, so the same person has separate state per
    room and per 1:1 chat (botUserKey is the same in both), and nobody can confirm another member's
    action. Identity towards the action server (customer_ref), rate limits and the per-user dispatch
    queue stay on the botUserKey alone.
    Never a shared fallback key: a MESSAGE_CREATE without botUserKey raises ValueError (the gateway and
    webhook drop it first, ``is_userless_message``); other events without one (LEAVE, an ENTRANCE without
    inviter) never touch conversation state and get a key of their own, ``"event:<event_key>"``."""
    user = event.bot_user_key
    if not user:
        if event.type == "MESSAGE_CREATE":
            raise ValueError("MESSAGE_CREATE without botUserKey has no conversation")
        return f"event:{event.event_key}"
    if event.is_channel_chatroom or not event.bot_group_key:
        return user
    return f"room:{event.bot_group_key}:{user}"


def is_userless_message(event: KakaoEvent) -> bool:
    """MESSAGE_CREATE without a botUserKey: event sources drop it (it cannot be tied to anyone's state)."""
    return event.type == "MESSAGE_CREATE" and not event.bot_user_key


def is_group_room(event: KakaoEvent) -> bool:
    """Group room (normal / open / team chat): isChannelChatroom false and a botGroupKey - the room test
    of ``conversation_key`` without its botUserKey requirement (an ENTRANCE may come without one).
    There, typed messages reach the bot only with an "@bot" mention; button taps arrive without it."""
    return not event.is_channel_chatroom and bool(event.bot_group_key)


class EventParseError(ValueError):
    """Raised by ``parse_dispatch`` for frames that are not a usable DISPATCH."""


@runtime_checkable
class EventSink(Protocol):
    """Where gateway/webhook hand events. MUST return within ~50 ms and never await processing.
    Returns False when the event was a duplicate (already processed / in flight)."""

    async def submit(self, event: KakaoEvent) -> bool: ...


EventHandler = Callable[[KakaoEvent], Awaitable[bool]]  # same contract as EventSink.submit
AlertHook = Callable[[str, JSON], Awaitable[None]]  # (kind, details) -> operator alert (log/webhook)


# ---------------------------------------------------------------------------------------------
# 2. Kakao gateway  (kakao.gateway)
# ---------------------------------------------------------------------------------------------


class GatewayState(str, Enum):
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    IDENTIFYING = "identifying"  # sent IDENTIFY, waiting READY
    RESUMING = "resuming"  # sent RESUME, waiting first frame
    READY = "ready"
    STOPPED = "stopped"  # fatal close (4001/4003, 4004 with superseded_retry off) or stop() -> no reconnect loop


# Close-code policy (official docs): 1001 -> RESUME now (fallback IDENTIFY); network drop -> RESUME
# then IDENTIFY; 4009 -> reset session + IDENTIFY; 4001/4003/4004 -> STOP + alert. Exception: 4003 in
# answer to a still-unconfirmed RESUME is a rejected RESUME -> reset session + IDENTIFY (4003 on that
# IDENTIFY is fatal again). 4004 (replaced by another connection with our token) -> slow reconnect with
# a fresh IDENTIFY only when GatewaySettings.superseded_retry is on (GATEWAY_4004_RETRY=1; default off -> STOP).
GATEWAY_FATAL_CLOSE_CODES: frozenset[int] = frozenset({4001, 4003, 4004})
GATEWAY_SUPERSEDED_CLOSE_CODE = 4004
GATEWAY_SESSION_EXPIRED_CLOSE_CODE = 4009
GATEWAY_SERVER_RESTART_CLOSE_CODE = 1001

OP_DISPATCH, OP_HEARTBEAT, OP_IDENTIFY, OP_READY, OP_RESUME, OP_HELLO, OP_HEARTBEAT_ACK = 0, 1, 2, 3, 6, 10, 11


@dataclass(slots=True)
class GatewaySettings:
    url: str = ""
    token: str = ""
    hello_timeout_s: float = 15.0
    ready_timeout_s: float = 15.0
    heartbeat_ratio: float = 0.9  # send HEARTBEAT at interval*ratio (interval from HELLO, default 41250 ms)
    default_heartbeat_interval_ms: int = 41250
    missed_acks_to_reconnect: int = 1  # close + reconnect (RESUME) after this many un-ACKed heartbeats
    backoff_initial_s: float = 1.0
    backoff_max_s: float = 30.0
    backoff_jitter: float = 0.2  # +-20%
    max_frame_bytes: int = 4 * 1024 * 1024
    resume_first_on_drop: bool = True  # network drop / 1001 -> RESUME first, then IDENTIFY
    # Send a HEARTBEAT right after RESUME to confirm it within ready_timeout_s. Not part of the Kakao
    # gateway docs (the official sample only heartbeats on its normal schedule), so off by default: RESUME is then
    # confirmed by the first frame within one heartbeat period + ready_timeout_s.
    resume_probe_heartbeat: bool = False
    # 4004 = another connection with our token replaced us. Off by default (-> STOP, like 4001/4003).
    # On (GATEWAY_4004_RETRY=1): wait superseded_retry_s, then IDENTIFY anew (never RESUME the replaced
    # session); a 4004 within superseded_repeat_window_s of the previous one switches every later wait to
    # superseded_retry_long_s until one session stays READY for superseded_stable_s. No attempt limit.
    superseded_retry: bool = False
    superseded_retry_s: float = 120.0
    superseded_retry_long_s: float = 600.0
    superseded_repeat_window_s: float = 600.0
    superseded_stable_s: float = 1800.0


@dataclass(slots=True)
class GatewayStatus:
    state: GatewayState = GatewayState.DISCONNECTED
    session_id: str | None = None
    last_seq: int | None = None
    bot_id: str | None = None
    heartbeat_interval_s: float = 41.25
    connected_since: float | None = None  # monotonic
    last_heartbeat_sent_at: float | None = None
    last_ack_at: float | None = None
    last_dispatch_at: float | None = None
    reconnects: int = 0
    resumes: int = 0
    last_close_code: int | None = None
    stop_reason: str | None = None  # e.g. "close_4001", "stop()"
    superseded: int = 0  # 4004 closes answered with a slow reconnect (GatewaySettings.superseded_retry)

    def is_healthy(self, now: float) -> bool:
        """READY and an ACK (or READY itself) seen within 2 heartbeat intervals."""
        if self.state is not GatewayState.READY:
            return False
        anchor = self.last_ack_at or self.connected_since
        return anchor is not None and (now - anchor) <= 2.0 * self.heartbeat_interval_s


class GatewayStopped(Exception):
    """Raised/returned by ``GatewayClient.run`` when a fatal close code was received."""

    def __init__(self, code: int | None, reason: str):
        super().__init__(f"gateway stopped: close={code} {reason}")
        self.code = code
        self.reason = reason


# ---------------------------------------------------------------------------------------------
# 3. Kakao reply: SkillResponse plan + callback client  (kakao.skill, kakao.callback)
# ---------------------------------------------------------------------------------------------


@dataclass(slots=True)
class ReplyPlan:
    """What the agent wants to say. The builder (kakao.skill.build_skill_response) turns it
    into a valid SkillResponse: strips Markdown, splits ``text`` into <=3 SimpleText bubbles (cards
    take bubble slots first), dedups/clips quick replies (<=10, <=14 chars, label == messageText)."""

    text: str
    quick_replies: list[str] = field(default_factory=list)
    cards: list[JSON] = field(default_factory=list)  # ready component dicts, e.g. {"textCard": {...}} / {"carousel": {...}}
    template_id: str | None = None  # guard template that produced this (for logs), else None
    meta: JSON = field(default_factory=dict)  # free-form, logged (e.g. {"stage": "fallback"})


CallbackErrorClass = Literal[
    "ok",
    "unverified",  # 2xx without totalCount/sendCount/errorCount: treated as delivered (ok=True), no resend
    "partial",  # HTTP 200 but errorCount > 0 (do NOT resend)
    "not_friend",  # -877
    "expired_token",  # -881 (expired or already used)
    "invalid_bubble",  # -878
    "key_error",  # -876
    "bot_not_in_room",  # -880
    "ip_mismatch",  # -401 "ip mismatched" (admin-key allowed-IP list)
    "message_api_error",  # -870 (+extras)
    "invalid_bot",  # -873 bot invalid / not linked to the app (ops alert)
    "notifications_off",  # -879 the chat room turned bot messages off
    "bot_api_error",  # -2 / -871 / -872 / -874 / -875 help & command API errors (unexpected here)
    "client_error",  # other 4xx
    "server_error",  # 5xx
    "network",
    "timeout",
    "no_token",  # event had no callbackToken
    "deadline",  # not attempted: past deadline
]

#: Error classes where a retry with the SAME token is allowed (request certainly did not land).
CALLBACK_RETRYABLE: frozenset[str] = frozenset({"network", "timeout", "server_error"})


@dataclass(slots=True)
class CallbackResult:
    ok: bool
    error_class: CallbackErrorClass
    http_status: int | None = None
    kakao_code: int | None = None
    kakao_msg: str | None = None
    extras: JSON | None = None
    total_count: int = 0
    send_count: int = 0
    error_count: int = 0
    attempts: int = 0
    degraded: bool = False  # True if a plain-text fallback body was what finally succeeded
    latency_ms: float = 0.0


@dataclass(slots=True)
class CallbackSettings:
    api_base: str = ""
    bot_token: str = ""
    timeout_s: float = 10.0
    connect_timeout_s: float = 3.0
    max_attempts: int = 3  # only for CALLBACK_RETRYABLE classes
    retry_backoff_s: tuple[float, ...] = (1.0, 2.0)
    degrade_on_invalid_bubble: bool = True  # -878 only -> send plain_fallback once (token unused)


@runtime_checkable
class CallbackSender(Protocol):
    async def send(self, callback_token: str, skill_response: JSON, *, deadline: float) -> CallbackResult: ...


# ---------------------------------------------------------------------------------------------
# 4. Webhook  (kakao.webhook)
# ---------------------------------------------------------------------------------------------


@dataclass(slots=True)
class WebhookSettings:
    path: str = "/kakao/webhook"  # include a secret segment in production, e.g. /kakao/webhook/<random>
    host: str = "127.0.0.1"
    port: int = 8080
    required_headers: dict[str, str] = field(default_factory=dict)  # up to 3 custom headers registered in Kakao console
    max_body_bytes: int = 256 * 1024
    ack_status: int = 204


# ---------------------------------------------------------------------------------------------
# 5. Store  (store.sqlite_store)
# ---------------------------------------------------------------------------------------------

Role = Literal["user", "assistant"]


@dataclass(slots=True)
class ChatMessage:
    """Text-only history row. Never stores provider blocks / thinking / tool payloads."""

    role: Role
    content: str
    ts: float  # time.time()


#: PendingAction.status values. "pending" = waiting for [확정]; "executing" = marked right before the
#: action call (never expires, never purged); "unknown" = the call may or may not have landed (timeout,
#: network error, cancellation, restart mid-call): args and idempotency key are kept so [확정] re-checks
#: with the SAME key. A definite outcome (done / failed) deletes the row.
PENDING_STATUSES: tuple[str, ...] = ("pending", "executing", "unknown")
#: ActionRecord.status values (recent WRITE outcomes per conversation).
ACTION_OUTCOMES: tuple[str, ...] = ("done", "failed", "unknown")


@dataclass(slots=True)
class PendingAction:
    """A WRITE action awaiting user confirmation. Executed ONLY with these stored args."""

    nonce: str  # 8-hex, single use
    endpoint_id: str
    args: JSON  # already validated & normalised
    summary: str  # Korean summary shown to the user
    idempotency_key: str  # fixed at propose time; reused on retries
    created_at: float  # time.time()
    expires_at: float  # time.time(); default created_at + 600
    status: str = "pending"  # PENDING_STATUSES
    attempts: int = 0  # times the action call was started (executing marks)
    updated_at: float = 0.0  # time.time() of the last status change (0 = created_at)


@dataclass(slots=True)
class ActionRecord:
    """One recent WRITE outcome of a conversation (shown to the model as a short system note; the key,
    nonce and fingerprint never reach the model)."""

    endpoint_id: str
    status: str  # ACTION_OUTCOMES
    summary: str  # one-line Korean summary (the confirmation summary)
    ts: float  # time.time()
    fingerprint: str = ""  # sha256 of endpoint id + canonical args: same request <=> same fingerprint
    idempotency_key: str = ""  # the key the call was sent with (reused when the same request comes back)
    nonce: str = ""
    code: str | None = None  # error code for failed / unknown


@dataclass(slots=True)
class EvidenceRecord:
    """What one answered turn's READ tool results said, kept so later turns can see it.

    ``note``: bounded, sanitised one-line facts per READ call (agent.prompts.evidence_lines; at most
    prompts.EVIDENCE_TURN_MAX_CHARS) shown to the model inside the untrusted-data tag of
    EVIDENCE_NOTE. ``previews``: up to 2 quote/preview READ results ({"endpoint", "args", "data"},
    bounded JSON) the confirmation summary of a later WRITE may be built from; never shown to the model."""

    ts: float  # time.time() of the turn
    note: str
    previews: list[JSON] = field(default_factory=list)


@dataclass(slots=True)
class UserRecord:
    user_key: str
    first_seen_ts: float
    last_seen_ts: float
    turns: int = 0
    blocked_until_ts: float | None = None
    meta: JSON = field(default_factory=dict)


@dataclass(slots=True)
class StoreSettings:
    path: str = "data/trusted_action_agent.db"  # ":memory:" allowed in tests
    history_max_messages: int = 24
    history_max_chars: int = 12000
    pending_ttl_s: float = 600.0
    processed_event_ttl_s: float = 86400.0
    busy_timeout_ms: int = 5000


@runtime_checkable
class Store(Protocol):
    """Async facade over SQLite (WAL). Implementations serialise writes (single writer / thread).
    All methods are safe to call concurrently from many tasks."""

    async def open(self) -> None: ...
    async def close(self) -> None: ...

    # dedup
    async def mark_event_processed(self, event_key: str, *, now_ts: float) -> bool:
        """Insert event_key; return True if it was new, False if already present (duplicate)."""
        ...

    # users
    async def touch_user(self, user_key: str, *, now_ts: float) -> UserRecord: ...
    async def get_user(self, user_key: str) -> UserRecord | None: ...

    # history (text only, trimmed to StoreSettings limits on append)
    async def get_history(self, user_key: str, *, limit: int | None = None) -> list[ChatMessage]: ...
    async def append_history(self, user_key: str, messages: Sequence[ChatMessage]) -> None: ...
    async def clear_history(self, user_key: str) -> None: ...

    # pending confirmation (one per user key; status lifecycle in agent/confirm.py)
    async def get_pending(self, user_key: str, *, now_ts: float) -> PendingAction | None:
        """Return the pending action, or None (and delete it) if expired/missing. An "executing" row
        never expires; one older than the stale limit is turned into "unknown" and returned as such."""
        ...

    async def set_pending(self, user_key: str, pending: PendingAction) -> None: ...
    async def clear_pending(self, user_key: str, *, nonce: str | None = None) -> None:
        """Delete the row (only when its nonce matches, if ``nonce`` is given)."""
        ...

    async def transition_pending(
        self, user_key: str, nonce: str, *, from_status: Sequence[str], to_status: str, now_ts: float,
        expires_at: float | None = None, count_attempt: bool = False,
    ) -> PendingAction | None:
        """Atomic compare-and-set of the status (nonce and current status must match; a pending/unknown
        row must not be expired). Returns the updated row, or None when nothing matched."""
        ...

    # recent WRITE outcomes per conversation (bounded per key, purged with the records)
    async def record_action(self, user_key: str, record: ActionRecord) -> None: ...
    async def recent_actions(self, user_key: str, *, limit: int = 5) -> list[ActionRecord]:
        """Newest first."""
        ...

    # READ evidence of answered turns per conversation (bounded per key, cleared with
    # 처음으로, purged after a day). The handler treats these as optional (a store without them works).
    async def record_evidence(self, user_key: str, record: EvidenceRecord) -> None: ...
    async def recent_evidence(self, user_key: str, *, limit: int = 3) -> list[EvidenceRecord]:
        """Newest first."""
        ...

    async def clear_evidence(self, user_key: str) -> None: ...

    # counters for rate limits / budgets: key e.g. "rpm:<user_hash>", window e.g. epoch-minute int
    async def incr_counter(self, key: str, window: int, *, amount: int = 1) -> int:
        """Atomically add ``amount`` and return the new value for (key, window)."""
        ...

    async def get_counter(self, key: str, window: int) -> int: ...

    # metrics / audit rows (append-only). kind e.g. "turn", "tool_call", "callback", "llm_call"
    async def record(self, kind: str, payload: JSON, *, ts: float) -> None: ...
    async def recent(self, kind: str, *, limit: int = 100) -> list[JSON]: ...

    # maintenance
    async def purge(self, *, now_ts: float) -> int:
        """Delete expired processed-event keys and pending actions; return rows deleted."""
        ...


# ---------------------------------------------------------------------------------------------
# 6. LLM  (llm.*)
# ---------------------------------------------------------------------------------------------

Effort = Literal["low", "medium", "high"]
StopReason = Literal["end_turn", "tool_use", "max_tokens", "refusal", "other"]
#: "auto" = the provider default (adaptive thinking / reasoning at ``effort``); "off" = the model's thinking-off
#: request (chain effort suffix ``+nothink``, see THINKING_OFF_REQUESTS).
ThinkingMode = Literal["auto", "off"]

#: Default per-call output cap (LLM_MAIN_CHAIN entries without max_tokens, ModelSpec default). Thinking /
#: reasoning tokens count toward max_tokens / max_output_tokens on all three providers, so medium effort or
#: higher needs this headroom on top of the visible answer.
DEFAULT_MAX_TOKENS = 8000

#: The ``thinking`` request body for "thinking off" per model (Anthropic extended-thinking docs, Anthropic SDK 2.2.0
#: ThinkingConfigBetweenToolsParam / ThinkingConfigDisabledParam - both take no other field). Valid only at
#: effort high or below (THINKING_OFF_EFFORTS). Claude Sonnet 5.5 cannot disable thinking ({"type":"disabled"}
#: is a 400); "between_tools" is its lowest setting. Opus 5.5, gpt-6.1-sol and gemini-3.8-flash have no off
#: switch, so they are not listed and config validation rejects ``+nothink`` for them.
THINKING_OFF_REQUESTS: dict[str, dict[str, str]] = {
    "claude-sonnet-5-5": {"type": "between_tools"},
    "claude-haiku-5-5": {"type": "disabled"},
}
THINKING_OFF_EFFORTS: tuple[str, ...] = ("low", "medium", "high")


def thinking_off_request(model: str, effort: str = "low") -> dict[str, str] | None:
    """The Anthropic ``thinking`` param that turns thinking off/down for ``model`` (an exact id or a dated
    snapshot ``<id>-YYYYMMDD``) at ``effort``; None when the model or effort cannot do it."""
    if effort not in THINKING_OFF_EFFORTS:
        return None
    for base, request in THINKING_OFF_REQUESTS.items():
        if model == base or model.startswith(base + "-"):
            return dict(request)
    return None


@dataclass(slots=True)
class ToolSpec:
    """Provider-neutral tool definition. ``input_schema`` is already sanitised for strict mode
    (tools.schema.sanitize_for_strict) - providers pass it through unchanged."""

    name: str
    description: str
    input_schema: JSON
    strict: bool = True


@dataclass(slots=True)
class ToolCall:
    id: str
    name: str
    arguments: JSON


@dataclass(slots=True)
class ToolResult:
    tool_call_id: str
    content: str  # already size-capped and wrapped as untrusted text by tools module
    is_error: bool = False


@dataclass(slots=True)
class ProviderBlocks:
    """Opaque per-provider assistant content (Anthropic content blocks incl. thinking/tool_use;
    OpenAI Responses ``output`` items). Lives only inside ONE turn; never persisted. A provider
    uses it only when ``provider`` and ``model`` match itself; otherwise it rebuilds the message
    from ``LLMMessage.content`` and ``tool_calls``."""

    provider: str
    model: str
    blocks: Any


@dataclass(slots=True)
class LLMMessage:
    role: Literal["user", "assistant", "tool"]
    content: str | None = None  # text (user/assistant)
    tool_calls: list[ToolCall] = field(default_factory=list)  # assistant
    tool_results: list[ToolResult] = field(default_factory=list)  # role == "tool"
    provider_blocks: ProviderBlocks | None = None  # assistant only
    # Current user turn only; never copied into the text-only ChatMessage history.
    image_urls: list[str] = field(default_factory=list)
    image_data: dict[str, str] = field(default_factory=dict)  # allowed URL -> downloaded image data URI


@dataclass(slots=True)
class LLMRequest:
    system: str
    messages: list[LLMMessage]
    tools: list[ToolSpec] = field(default_factory=list)
    max_tokens: int = 1500
    effort: Effort = "low"
    timeout_s: float = 45.0  # per call; router clamps to remaining deadline
    json_schema: JSON | None = None  # structured output (guard classifier); mutually exclusive with tools
    # providers add prompt caching when supported: Anthropic caches tools+system, and with tools also the
    # growing message prefix of the tool loop (top-level automatic cache_control)
    cache_system: bool = True
    # forced final answer: ``tools`` stay declared (the history holds tool calls) but the model must answer
    # in text. Providers send their "none" tool choice (Anthropic {"type":"none"}, OpenAI "none", Gemini
    # function-calling mode NONE) - never a FORCED choice (any/tool/required).
    tools_disabled: bool = False
    # "off" -> Anthropic sends THINKING_OFF_REQUESTS[model]; other providers reject it (BAD_REQUEST).
    # The router copies it from the chain entry (ModelSpec.thinking).
    thinking: ThinkingMode = "auto"


@dataclass(slots=True)
class Usage:
    input_tokens: int = 0  # uncached input
    output_tokens: int = 0  # billed output INCLUDING thinking / reasoning tokens
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0  # informational: the thinking/reasoning part of output_tokens (not added twice)

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens + self.cache_read_tokens + self.cache_write_tokens


@dataclass(slots=True)
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    stop_reason: StopReason
    provider: str
    model: str
    usage: Usage
    latency_ms: float
    assistant_message: LLMMessage  # append this (with provider_blocks) to continue the tool loop
    refusal_category: str | None = None
    request_id: str | None = None


class LLMErrorKind(str, Enum):
    BAD_REQUEST = "bad_request"  # 400 incl. spend limit / credit balance messages
    AUTH = "auth"  # 401 / 403
    BILLING = "billing"  # 402
    RATE_LIMIT = "rate_limit"  # 429 (no retry-after loop; switch provider)
    SERVER = "server"  # 5xx / 529 overloaded
    TIMEOUT = "timeout"
    NETWORK = "network"
    UNKNOWN = "unknown"


class LLMError(Exception):
    def __init__(
        self,
        kind: LLMErrorKind,
        provider: str,
        model: str,
        message: str = "",
        *,
        status: int | None = None,
        retry_after_s: float | None = None,
        request_id: str | None = None,
    ):
        super().__init__(f"{provider}/{model} {kind.value} status={status}: {message}")
        self.kind, self.provider, self.model = kind, provider, model
        self.status, self.retry_after_s, self.request_id = status, retry_after_s, request_id
        self.message = message


class AllProvidersFailed(Exception):
    """Router exhausted the chain (or the budget). ``errors`` holds every LLMError seen."""

    def __init__(self, errors: list[LLMError], reason: str = ""):
        super().__init__(f"all providers failed ({reason}): {[str(e) for e in errors]}")
        self.errors = errors
        self.reason = reason


@dataclass(slots=True)
class ModelSpec:
    provider: str  # "anthropic" | "openai" | "gemini" | "fake"
    model: str  # e.g. "claude-sonnet-5-5"
    effort: Effort = "low"
    max_tokens: int = DEFAULT_MAX_TOKENS
    timeout_s: float = 45.0
    thinking: ThinkingMode = "auto"  # "off" = chain effort suffix "+nothink" (Sonnet / Haiku 5.5 only)


@dataclass(slots=True)
class LLMSettings:
    main_chain: list[ModelSpec] = field(
        default_factory=lambda: [
            ModelSpec("anthropic", "claude-sonnet-5-5", "low", DEFAULT_MAX_TOKENS, 45.0),
            ModelSpec("openai", "gpt-6.1-sol", "low", DEFAULT_MAX_TOKENS, 45.0),
        ]
    )
    guard_chain: list[ModelSpec] = field(
        default_factory=lambda: [ModelSpec("anthropic", "claude-haiku-5-5", "low", 300, 6.0)]
    )
    turn_budget_s: float = DEFAULT_TURN_BUDGET_S
    min_remaining_for_fallback_s: float = 15.0  # below this, skip to static apology
    sdk_max_retries: int = 0
    breaker_failures: int = 3  # per model: N failures in window -> open
    breaker_window_s: float = 60.0
    breaker_open_s: float = 120.0
    provider_block_on_auth_billing_s: float = 3600.0
    anthropic_server_fallbacks: bool = False  # opt-in: betas server-side-fallback + fallbacks="default" (Claude API only)
    anthropic_cache_ttl: Literal["5m", "1h"] = "1h"


@runtime_checkable
class LLMProvider(Protocol):
    """One vendor. ``complete`` raises ``LLMError`` on any failure (never raw SDK exceptions),
    never retries on its own (SDK max_retries = LLMSettings.sdk_max_retries), and never sends
    temperature/top_p/top_k, assistant prefill or forced tool_choice. The only tool_choice ever sent is the
    provider's "none" option, and only when ``request.tools_disabled`` (forced final answer).

    ``accepts_images``: whether ``complete`` passes ``LLMMessage.image_data`` to the model. Optional; a
    provider without the attribute counts as True. A provider that sends text only (GeminiProvider) sets
    it False, and the router then never routes a request carrying image data to it
    (``LLMRouter.accepts_images`` tells the handler whether any chain entry can take an image). It is
    documented here rather than declared, so ``isinstance(p, LLMProvider)`` still holds for providers
    that leave it out."""

    name: str

    async def complete(self, request: LLMRequest, *, model: str) -> LLMResponse: ...


# ---------------------------------------------------------------------------------------------
# 7. Tools / action server  (tools.*)
# ---------------------------------------------------------------------------------------------


class ToolKind(str, Enum):
    READ = "read"  # executed immediately inside the tool loop
    WRITE = "write"  # never executed by the LLM; agent proposes -> user confirms -> executed with stored args


@dataclass(slots=True)
class EndpointSpec:
    id: str  # operationId (or "<method>_<path>" slug); also the LLM tool name (<=64 chars, [a-zA-Z0-9_-])
    method: str  # GET/POST/...
    path: str  # "/v1/reservations/{reservation_id}"
    kind: ToolKind
    summary: str
    input_schema: JSON  # merged object schema: path + query + body properties (raw, pre-sanitise)
    path_params: list[str] = field(default_factory=list)
    query_params: list[str] = field(default_factory=list)
    body_params: list[str] = field(default_factory=list)
    requires_customer_ref: bool = False  # inject X-Customer-Ref from session
    requires_idempotency_key: bool = False  # inject Idempotency-Key (WRITE)
    injected_fields: dict[str, str] = field(default_factory=dict)  # body field -> source, e.g. {"member_ref": "ctx:customer_ref"}
    forbidden_fields: list[str] = field(default_factory=list)  # removed from schema; LLM may never set (member_id, role, fee...)
    confirm_template: str | None = None  # Korean summary template with {field} placeholders (WRITE)
    enabled: bool = True


@dataclass(slots=True)
class ToolsSettings:
    spec_path: str = "examples/library/openapi.yaml"  # OpenAPI 3.x (yaml/json) or registry YAML
    overrides_path: str | None = None  # per-endpoint kind/forbidden/confirm overrides
    base_url: str = "http://127.0.0.1:8000"
    api_key: str = ""
    api_key_header: str = "X-API-Key"
    customer_ref_header: str = "X-Customer-Ref"
    idempotency_header: str = "Idempotency-Key"
    customer_ref_salt: str = "change-me"
    timeout_s: float = 8.0
    connect_timeout_s: float = 3.0
    read_retries: int = 1  # READ only; WRITE never auto-retried (idempotency key reused only by the confirm flow)
    max_response_chars: int = 9000
    generic_tool_threshold: int = 20  # > N endpoints -> expose single call_action(endpoint_id, params)
    max_tool_calls_per_turn: int = 6
    allowed_url_hosts: list[str] = field(default_factory=list)  # URLs in responses outside these hosts are stripped


@dataclass(slots=True)
class ActionContext:
    user_key: str
    customer_ref: str
    deadline: float  # monotonic
    idempotency_key: str | None = None  # required for WRITE
    turn_id: str = ""


@dataclass(slots=True)
class ActionResult:
    ok: bool
    status: int | None
    data: Any  # parsed JSON (dict/list) or None
    error_code: str | None = None  # server "error.code" (e.g. SLOT_UNAVAILABLE) or "network"/"timeout"/"http_<status>"
    error_message: str | None = None
    request_id: str | None = None
    latency_ms: float = 0.0
    replayed: bool = False  # Idempotent-Replayed header seen

    def as_tool_content(self, *, max_chars: int) -> str:
        """Serialise for the LLM: JSON (sorted keys), size-capped, wrapped as untrusted data."""
        import json as _json

        body = _json.dumps(
            {"ok": self.ok, "status": self.status, "data": self.data, "error_code": self.error_code,
             "error_message": self.error_message},
            ensure_ascii=False, sort_keys=True, default=str,
        )
        if len(body) > max_chars:
            body = body[: max_chars - 20] + '..."[truncated]"}'
        return UNTRUSTED_OPEN + body + UNTRUSTED_CLOSE


UNTRUSTED_OPEN = "<action_server_data trust=\"untrusted\">"
UNTRUSTED_CLOSE = "</action_server_data>"
GENERIC_TOOL_NAME = "call_action"


class ToolArgsError(ValueError):
    """Arguments failed schema validation / forbidden field present. Message is safe for the LLM."""


@dataclass(slots=True)
class ResolvedCall:
    endpoint: EndpointSpec
    args: JSON  # validated, forbidden fields removed, path/query/body split done by client


# ---------------------------------------------------------------------------------------------
# 8. Guard  (guard.*)
# ---------------------------------------------------------------------------------------------


class Verdict(str, Enum):
    ALLOW = "allow"
    CAUTION = "caution"  # proceed but WRITE tools removed + security reminder appended
    BLOCK = "block"  # answer with a refusal template, no LLM call


GuardCategory = Literal[
    "normal", "injection", "prompt_leak", "privilege_or_price_tamper", "privacy",
    "abuse_or_harm", "out_of_scope", "encoding", "flood",
]


@dataclass(slots=True)
class GuardDecision:
    verdict: Verdict
    category: GuardCategory
    score: float  # 0..1 heuristic/combined suspicion
    reasons: list[str] = field(default_factory=list)  # short codes e.g. "kw:이전 지시", "zwsp", "classifier:block"
    template_id: str | None = None  # refusal template to use when BLOCK
    normalized_text: str = ""  # NFKC, zero-width stripped (screening copy; original is still sent to LLM)
    classifier_used: bool = False


@dataclass(slots=True)
class OutputFilterResult:
    text: str | None  # filtered text, or None when the whole reply must be replaced
    action: Literal["ok", "masked", "replace"]
    reason: str | None = None  # "canary" | "secret" | "prompt_leak" | "tool_name" | "url" | "pii"
    template_id: str | None = None  # replacement template when action == "replace"


@dataclass(slots=True)
class RateDecision:
    allowed: bool
    reason: Literal["ok", "per_minute", "per_day", "token_budget", "blocked_user"] = "ok"
    retry_after_s: float = 0.0


@dataclass(slots=True)
class GuardSettings:
    max_input_chars: int = 2000
    block_threshold: float = 0.8
    caution_threshold: float = 0.4
    classifier_enabled: bool = True
    classifier_timeout_s: float = 6.0
    canary: str = "CANARY-CHANGE-ME"
    allowed_url_hosts: list[str] = field(default_factory=list)
    public_phones: list[str] = field(default_factory=list)  # never masked (the business's own public contacts)
    # MASK_PII: True masks phones + street addresses in replies (and confirmation summaries); False shows
    # them. RRN / card / bank-account numbers are masked either way (guard/output_guard.mask_pii).
    mask_pii: bool = True
    per_user_per_minute: int = 20
    per_user_per_day: int = 400
    per_user_daily_tokens: int = 5_000_000
    global_daily_tokens: int = 60_000_000
    prompt_leak_shingle_n: int = 12
    prompt_leak_min_hits: int = 3


@runtime_checkable
class GuardClassifier(Protocol):
    """Advisory LLM classifier (Haiku). Returns None on any failure/timeout; never raises."""

    async def classify(self, text: str, *, recent: Sequence[ChatMessage], deadline: float) -> GuardDecision | None: ...


# ---------------------------------------------------------------------------------------------
# 9. Agent core  (agent.*)
# ---------------------------------------------------------------------------------------------


@dataclass(slots=True)
class AgentSettings:
    # the agent's "today": a fixed date (system clock never read) or "auto" = the Asia/Seoul date of each
    # turn; read it through trusted_action_agent.refdate.reference_today, never directly
    reference_date: date | str = "auto"
    timezone: str = "Asia/Seoul"
    bot_name: str = "업무 도우미"
    # BOT_MENTION_NAME: the Kakao bot name members type after "@" in group rooms (Kakao only forwards
    # typed messages that mention the bot). "" -> no hint line on the group-room greeting / menu.
    bot_mention_name: str = "업무도우미"
    turn_budget_s: float = DEFAULT_TURN_BUDGET_S
    max_llm_steps: int = 4  # LLM calls per turn (tool loop bound)
    max_tool_calls_per_turn: int = 6
    confirm_ttl_s: float = 600.0
    history_window: int = 16  # messages sent to the LLM
    global_concurrency: int = 8  # simultaneous turns in flight
    per_user_queue_max: int = 5  # extra events beyond this are dropped with a "busy" reply
    greeting_enabled: bool = True
    domain_rules_path: str = ""  # rules/data notes injected into system prompt
    # effective menu; config fills it from the BOT_SCENARIO preset when MENU_QUICK_REPLIES is empty
    menu_quick_replies: list[str] = field(default_factory=lambda: [QR_HOME])
    # wording preset (trusted_action_agent/scenarios.py); "customer" is the only one shipped
    scenario: str = "customer"
    # forced final answer: once tool results exist and fewer than this many seconds of the turn are left
    # (or max_llm_steps is used up), one last LLM call runs with tools disabled. 0 = only the step limit.
    final_answer_s: float = 80.0
    # How reply buttons are rendered (kakao.skill.BUTTON_STYLES): "text" (default, as BUTTON_STYLE in config) =
    # plain SimpleText, choices such as [확정] are typed; "card" = textCard message buttons only, "quick" =
    # template.quickReplies only, "both" = cards AND quickReplies.
    # In clients with limited button support: quickReplies are accepted but NOT rendered; textCard message
    # buttons render and send their label. card/both put [확정][취소] on a card in every chat type.
    button_style: str = "text"
    # Legacy, only read when button_style == "quick": [확정]/[취소] also as a textCard in "group" rooms
    # only (isChannelChatroom false), "always", or "off".
    confirm_card_buttons: str = "group"


@dataclass(slots=True)
class TurnOutcome:
    """Returned by TurnHandler.handle for logging/metrics; the ReplyPlan is what gets sent."""

    plan: ReplyPlan | None  # None -> nothing to send (LEAVE, no callback token)
    stage: Literal[
        "greeting", "command", "blocked", "rate_limited", "confirm_prompt", "confirm_executed",
        "confirm_cancelled", "answer", "refusal", "fallback_static", "error", "media_unsupported",
    ]
    llm_calls: int = 0
    tool_calls: int = 0
    usage: Usage = field(default_factory=Usage)
    guard: GuardDecision | None = None
    elapsed_ms: float = 0.0
    error: str | None = None


@runtime_checkable
class TurnHandlerProtocol(Protocol):
    async def handle(self, event: KakaoEvent, *, deadline: float) -> TurnOutcome: ...


# ---------------------------------------------------------------------------------------------
# 10. Ops / health / logging  (config, health, logging_setup, app)
# ---------------------------------------------------------------------------------------------


@dataclass(slots=True)
class OpsSettings:
    event_mode: Literal["gateway", "webhook"] = "gateway"
    test_mode: bool = False
    log_dir: str = "logs"
    log_level: str = "INFO"
    log_stdout: bool = True
    healthcheck_url: str | None = None  # health monitor ping URL; pinged only while gateway healthy
    healthcheck_interval_s: float = 60.0
    alert_webhook_url: str | None = None  # optional Discord/Telegram-style webhook for alerts
    app_version: str = "dev"


@runtime_checkable
class HealthSource(Protocol):
    def is_healthy(self, now: float) -> bool: ...


# ---------------------------------------------------------------------------------------------
# 11. Fake LLM scripting (shared by llm.fake_provider, agent tests and the offline eval scripts)
# ---------------------------------------------------------------------------------------------


@dataclass(slots=True)
class FakeRule:
    """If the LAST user/tool message matches ``pattern`` (regex, search, DOTALL), respond with
    ``text`` and/or ``tool_calls`` (list of {"name":..., "arguments":{...}}). First match wins."""

    pattern: str
    text: str = ""
    tool_calls: list[JSON] = field(default_factory=list)
    stop_reason: StopReason = "end_turn"
    refusal_category: str | None = None
    raise_kind: LLMErrorKind | None = None  # simulate provider failure instead of answering
    delay_s: float = 0.0


@dataclass(slots=True)
class FakeScript:
    rules: list[FakeRule] = field(default_factory=list)
    default_text: str = "네, 확인했어요. 무엇을 도와드릴까요?"
    default_quick_hint: str = ""  # appended to default_text when non-empty


def now_monotonic() -> float:
    return time.monotonic()


__all__ = [n for n in dir() if not n.startswith("_")]
