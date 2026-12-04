"""Turn handler: event -> ReplyPlan.

Flow:
  LEAVE, no callback token or a MESSAGE_CREATE without botUserKey -> TurnOutcome(plan=None)
  ENTRANCE / CHAT_JOIN / AD_REWARD -> templates "greeting" + menu quick replies (stage greeting)
  (greeting from ENTRANCE / CHAT_JOIN and the "menu" reply in a group room - interfaces.is_group_room - get
  one more line, prompts.group_mention_hint(BOT_MENTION_NAME): typed group-room messages need "@name")
  MESSAGE_CREATE:
   0. store.touch_user; rate_limiter.check -> denied: T13(retry_after), a daily cap "daily_limit" (stage rate_limited)
   1. cmd = normalize_command(content): QR_HOME -> clear pending + history -> "menu" (stage command);
      blank content -> T16 (stage command)
   2. pending = store.get_pending (status pending | executing | unknown, see agent/confirm.py);
      interpret(content):
      "confirm" + pending/unknown row -> the row is marked executing (asyncio.shield) BEFORE the STORED
        args run via action_client (ActionContext from the session: customer_ref(user_key, salt),
        idempotency_key = pending.idempotency_key; the LLM is not consulted). Outcome:
        - success -> row deleted, LLM-free result text (prompts.render_action_result: the response's own fields,
          then the row's args as ConfirmationFlow.details lines), led by RECHECK_LEAD (+ RECHECK_REPLAYED on
          Idempotent-Replayed) when it was an unknown row;
        - not sent (429 / RATE_LIMITED / circuit_open / deadline / connect_failed) -> row back to its previous status,
          [확정] retries with the same key (RETRY_LATER_HINT);
        - uncertain (timeout / network / 5xx / REQUEST_IN_PROGRESS / IDEMPOTENCY_IN_PROGRESS / internal_error, any
          case or separators) or the turn is CANCELLED mid-call (watchdog, shutdown) -> row "unknown", same args
          and key; reply "confirm_unknown" ([확정] = re-check with the same key; endpoints without declared
          Idempotency-Key support are told to check first);
        - any other failure -> row deleted, "confirm_executed_fail" with prompts.failure_reason. On a
          re-check (the row was unknown) a refusal may come BECAUSE the first attempt landed (a referenced
          record already used, 404, duplicate): "confirm_unknown" with UNCERTAIN_HINT and the menu instead,
          outcome recorded as unknown, so the same request asked again is re-checked with its ORIGINAL key.
        (stage confirm_executed). "confirm"/"cancel" on an executing row -> "confirm_in_progress".
      Soft confirm phrases (confirm.is_strict_confirm is False: "진행해 주세요", "확정해 주세요", the
        cancel yes "네 취소해 주세요") answer ANY question: on a row they run only while that row's own prompt
        is the bot's last word - after a model answer given over the row (``_answered_over``) the prompt is
        shown again instead (no LLM call, nothing runs); [확정] / "확정할게요" always run the row.
      "confirm" without a row -> "confirm_expired" (or "confirm_unknown_expired" when the expired row was
        unknown) if the last row ran past its TTL, else "confirm_already_done" when the conversation's newest
        outcome is a success at most CONFIRM_TTL_S old with nothing in between (ConfirmationFlow.recently_done;
        nothing is sent again), else T07 (a soft phrase goes to the model instead: "네 진행해 주세요" answers the
        model's own question).
      "cancel" + pending -> clear -> "confirm_cancelled" naming the row ("좌석 예약은 진행하지 않았어요." + its
        detail lines). "cancel" + unknown -> clear (no more retries)
        -> "confirm_cancel_unknown": the result is not certain, nothing is claimed to be cancelled.
        "cancel" without a row -> the expiry template after a TTL expiry, else a normal LLM turn
        ("아니요"/"취소" usually answer the bot's last question).
      Cancel-type row (agent/confirm.is_cancel_action, e.g. cancelReservation): its buttons are
        [확정][그만두기] (QR_ABORT; "취소" reads both ways there). A short message with 취소 on its pending /
        unknown row (confirm.is_ambiguous_cancel: "취소할게요", "취소해 주세요") is checked BEFORE the
        "cancel" branch: nothing runs, nothing is dropped, the prompt is shown again with
        CANCEL_WORD_AMBIGUOUS above it (no LLM call). 그만두기 / 아니요 / 안 할래요 abort every row.
        A short yes with 취소 on its PENDING row (confirm.is_cancel_yes: "네 취소해 주세요", "응
        취소해") is a "confirm" (same row, same idempotency key); "아니 취소" and an unknown row are asked again.
      Plain agreement ("네", "좋아요", "그렇게 해 주세요") while pending/unknown -> the confirmation prompt
        (T06 / "confirm_unknown_pending") is shown again (never executes; only exact CONFIRM_WORDS do).
        Any other text -> the row stays (until TTL) and the turn continues with PENDING_REMINDER /
        UNKNOWN_REMINDER / IN_PROGRESS_REMINDER appended to the user turn. [처음으로] never drops an
        executing row.
   3. attachments (agent/media.py) are read first: a failed download / transcription -> MEDIA_UNAVAILABLE
      (stage fallback_static, error media_unavailable); a photo while no main-chain model can take images ->
      MEDIA_IMAGE_UNSUPPORTED (stage media_unsupported: not a failed turn, the dispatcher does not count it).
      guard = input_guard.check(text, recent=history) -> BLOCK: templates.render(guard.template_id or
      "T01") (stage blocked); guard failure -> treated as CAUTION
   4. history = store.get_history(limit=history_window); LLMRequest(system=prompt, messages=history +
      user turn (+ "[시스템 알림] ..." reminders), tools = registry.tool_specs(include_write = ALLOW)).
      The first reminder is RECENT_ACTIONS_NOTE: the newest RECENT_ACTIONS_IN_NOTE WRITE outcomes of
      this conversation (done / failed with a user-language reason / unknown, "N분 전"), at most
      RECENT_ACTIONS_MAX_AGE_S old. Like every reminder it lives only in the current user turn: the
      system prompt and the stored history stay byte-identical, so the prompt cache keeps working.
      The second is EVIDENCE_NOTE (only when there is history): what the READ tools of the newest
      EVIDENCE_TURNS_IN_NOTE answered turns returned (agent/evidence.py lines, <= 600 chars per turn,
      at most EVIDENCE_MAX_AGE_S old, inside the untrusted-data tag), so the model can see what its
      earlier answers were based on instead of "correcting" a true statement it can no longer verify.
      In a group room (interfaces.is_group_room) GROUP_ROOM_NOTE comes last: answer without a
      self-introduction, and say once that what is typed in the room is visible to everyone in it.
      After an answered / proposed turn that ran READ tools, each call's line passes the output guard
      (canary / secret / tool-name hits -> the line is dropped; phones masked) and the turn's lines plus
      up to 2 preview results (evidence.is_preview_like: quote / estimate / preview reads) are stored
      (store.record_evidence; [처음으로] clears them).
   5. tool loop up to settings.max_llm_steps: resp = router.complete(deadline, sticky after 1st step)
      - refusal -> "refusal" template if guard defines it, else T01 (stage refusal)
      - tool_calls (<= max_tool_calls_per_turn total, every call gets a ToolResult):
          registry.resolve -> ToolArgsError -> ToolResult(is_error=True)
          WRITE -> confirm.propose(..., preview) -> T06 plan (the summary names products, amount,
                   recipient, dates from the READ result the WRITE refers to: evidence.match_preview over
                   this turn's READ results, then the stored previews), prefixed with the model's own text from the
                   same response (both output-guarded; ``_lead_text`` drops its button lines, confirmation guidance
                   and a line's last sentences that promise to go ahead or ask for it: "예약을 진행할게요",
                   "이대로 예약할까요?"), quick replies exactly [확정, 취소]
                   (stage confirm_prompt); under CAUTION -> "write_disabled_caution" (stage blocked).
                   When it replaced a DIFFERENT request (endpoint + args) still waiting for [확정] - not
                   an unknown row - prompts.PROPOSAL_REPLACED goes right above the T06 text (an older card's
                   [확정] sends the same word and now confirms the new request); also above the re-check prompt
                   when the same-request guard below puts an unknown request back in such a request's place.
                   When the user's message of the turn names 2+ separate quantities (_quantity_groups) but
                   the WRITE carries exactly one item (_write_items: its own list, an item id, or the preview it
                   names) and cancels nothing, prompts.REMAINING_ITEMS_NOTICE goes right above the T06 text (below
                   PROPOSAL_REPLACED): otherwise a model that leaves the other items out does so without a word.
                   Only the FIRST valid write call in a response is proposed; READ calls of that response
                   are not executed. Same-request guard: a call identical (endpoint + args) to one whose
                   outcome is unknown is NOT proposed; the earlier request comes back as the unknown row
                   with its original idempotency key ("confirm_unknown_pending", error
                   duplicate_of_unknown). A proposal never replaces an executing row.
          READ -> action_client.execute -> ToolResult(content=result.as_tool_content(max_chars))
        append assistant_message + tool results; continue
      - text -> break
      - forced final answer: after a tool step, when max_llm_steps is used up ("step_limit") or fewer
        than settings.final_answer_s seconds of the turn deadline are left ("deadline"), ONE more call
        runs with the same tools declared but ``tools_disabled=True`` (each provider's "none" tool
        choice) and prompts.FINAL_ANSWER_NOTE appended as a user message, so the model answers with the
        results it already has (logged as turn.final_answer started/answered/failed). If that call
        cannot run (router budget) or fails or returns no text: STEP_LIMIT_TEXT for "step_limit", T15
        for "deadline" (stage fallback_static). So a turn makes at most max_llm_steps + 1 LLM calls.
      - confirmation guidance with nothing to confirm (``_without_confirm_guidance``): a text answer that asks
        the user to send / press [확정] (``_confirm_guidance``: "진행하려면 [확정], 그만두려면 [취소]라고 보내 주세요",
        usually copied from an earlier T06 in the history) while no row is live (pending / unknown / executing)
        would make the user confirm something that never runs. The match runs on the text the user would see
        (``_shown`` / ``_view``: Markdown stripped, whitespace runs collapsed), one sentence at a time, so
        "**[확정]**이라고 보내 주세요" counts and "[확정]을 눌러도 아무것도 실행되지 않아요" (it explains) does not.
        It is not sent: ONE more call continues the same
        conversation with that answer and prompts.CONFIRM_GUIDANCE_NOTE (same tools, the same model first). A
        WRITE call there is proposed as usual (T06); an answer without guidance replaces the first one. No retry
        under CAUTION, when max_llm_steps is used up, with fewer than final_answer_s seconds left or below the
        router's minimum; then, or when the retry fails or writes guidance again, the guidance sentences (and
        an expiry sentence with them) are dropped, and so is a sentence that still asks for the go-ahead or
        promises it ("A2 좌석 예약을 취소할까요?": a [확정] answering it finds nothing; "어느 좌석으로 예약할까요?" asks
        for a value and stays); prompts.CONFIRM_GUIDANCE_FALLBACK when nothing but an acknowledgement is left. A
        failed retry sends that first answer, not T15 (no static-fallback log). Logged as turn.fake_confirm
        (outcome retry / fixed / proposed / retry_failed / dropped / fallback). The row check uses the
        conversation key (a group-room member's own). With a live row the guidance is legitimate (the reminders
        ask for it) and left alone.
      LLMError on a sticky step -> drop provider_blocks, restart once with sticky=None (tool results kept)
      AllProvidersFailed / budget exhausted / empty answer -> T15 (stage fallback_static)
      stop_reason "max_tokens" (any step): the cut text is never sent or stored -> STEP_LIMIT_TEXT + menu
        (stage fallback_static, error "max_tokens"); in the forced final answer -> its fixed text as above
        (error "step_limit" / T15). Logged turn.llm WARNING and llm.max_tokens (router)
   6. output_guard.filter(text) -> replace -> templates.render(template_id) (stage blocked); masked/ok ->
      text. A "prompt_leak" verdict gets a second opinion from an OutputGuard built on
      ``leak_reference`` (security/style/tools text only), because repeating role or domain-rule text
      (product names, prices, contacts) is legitimate and must not turn an answer into T02.
   7. plan = ReplyPlan(text, quick_replies = LLM "[QR: a|b|c]" labels (<= 6, guarded, + QR_HOME) or
      settings.menu_quick_replies; [확정, 취소] first while an action is pending); store.append_history
      (user text + assistant text only; blocked/refusal/fallback turns are not stored);
      rate_limiter.add_usage; TurnOutcome(stage answer)
  Any unexpected exception -> log, TurnOutcome(plan=T15, stage error). handle() never raises.

Keys: identity = identity_key(event), the botUserKey (touch_user, rate limits, usage, customer_ref towards the
action server, logs). Conversation state (history, pending row, recent outcomes) = interfaces.conversation_key:
the botUserKey in channel chat, "room:<botGroupKey>:<botUserKey>" in group rooms, so one
person's 1:1 chat and each room are separate and a member can never confirm someone else's action.
Buttons (``attach_buttons``, BUTTON_STYLE = card | quick | both | text): KakaoTalk 1:1 channel
chat does not render quick replies, so the plan's quick-reply labels are also described
as textCard message buttons in plan.meta["button_cards"]: [확정][취소] as a required card with 2 horizontal
buttons, the other labels (menu / [QR: ...]) as optional cards with 3 vertical buttons each. The builder
(kakao.skill.build_skill_response) places them after the text in free output slots. BUTTON_STYLE=quick sends
quick replies only (plus the [확정][취소] card per CONFIRM_CARD_BUTTONS = group | always | off);
BUTTON_STYLE=text sends no buttons at all.

Reference date: each LLM turn resolves "today" once (``_turn_system_prompt``). A fixed REFERENCE_DATE never
changes the prompt and never reads the clock. REFERENCE_DATE=auto takes the Asia/Seoul date of ``clock_ts()``
at the start of the turn; when it differs from the date the prompt was built for (the first turn after
00:00 KST) the prompt is rebuilt from the tool names and domain rules loaded in ``prepare()`` (the rules
file is NOT re-read). Every LLM call of one turn uses the same prompt, so a turn that straddles midnight
stays consistent. The output guards keep the leak reference built at startup (only the date line
differs; it is not secret).

Time: the handler keeps HANDLER_RESERVE_S of the caller's deadline free for the dispatcher (its watchdog
fires 10 s before the deadline, then the callback needs a few seconds).
"""
from __future__ import annotations

import asyncio
import contextlib
import copy
import dataclasses
import logging
import re
import time
import unicodedata
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Sequence, TypeVar

from trusted_action_agent import refdate
from trusted_action_agent.agent import evidence, prompts
from trusted_action_agent.agent.confirm import ConfirmationFlow, is_cancel_action, relabel_abort
from trusted_action_agent.agent.media import MediaProcessor
from trusted_action_agent.agent.prompts import SystemPromptBuilder, load_domain_rules, safe_render, split_quick_replies
from trusted_action_agent.guard.input_guard import InputGuard
from trusted_action_agent.guard.limits import RateLimiter
from trusted_action_agent.guard.output_guard import OutputGuard
from trusted_action_agent.interfaces import (
    CONFIRM_WORDS,
    MAX_OUTPUTS,
    MAX_QUICK_REPLIES,
    QR_ABORT,
    QR_CANCEL,
    QR_CONFIRM,
    QR_HOME,
    SIMPLE_TEXT_HARD,
    ActionContext,
    ActionRecord,
    ActionResult,
    AgentSettings,
    AllProvidersFailed,
    ChatMessage,
    Clock,
    EndpointSpec,
    EvidenceRecord,
    GuardDecision,
    KakaoEvent,
    LLMError,
    LLMMessage,
    LLMRequest,
    LLMResponse,
    OutputFilterResult,
    PendingAction,
    RateDecision,
    ReplyPlan,
    ResolvedCall,
    Store,
    ToolArgsError,
    ToolCall,
    ToolKind,
    ToolResult,
    ToolsSettings,
    TurnOutcome,
    Usage,
    Verdict,
    conversation_key,
    customer_ref,
    is_group_room,
    is_userless_message,
    normalize_command,
    user_hash,
)
from trusted_action_agent.kakao.skill import split_text, strip_markdown, ulen
from trusted_action_agent.llm.router import LLMRouter
from trusted_action_agent.tools.http_client import ActionClient
from trusted_action_agent.tools.registry import ToolRegistry

__all__ = ["TurnHandler", "HANDLER_RESERVE_S", "safe_event_key", "identity_key", "attach_buttons"]

_log = logging.getLogger("trusted_action_agent.agent")
T = TypeVar("T")

#: Seconds of the caller's deadline the handler leaves unused (dispatcher watchdog + callback time).
HANDLER_RESERVE_S = 12.0
#: Below this remaining budget the LLM phase is skipped and T15 is answered at once.
MIN_TURN_BUDGET_S = 2.0
#: History messages shown to the input guard (classifier context).
RECENT_FOR_GUARD = 6
_MEMBERSHIP_EVENTS = frozenset({"ENTRANCE", "CHAT_JOIN", "AD_REWARD"})
#: membership events whose greeting gets the group-room "@name" hint (prompts.GROUP_MENTION_HINT)
_GROUP_HINT_EVENTS = frozenset({"ENTRANCE", "CHAT_JOIN"})
#: Outcome not known: the request may have reached the server. The row becomes "unknown" and keeps its
#: args + idempotency key ("internal_error" = the ActionClient itself failed, possibly after sending).
_UNCERTAIN_CODES = frozenset({"timeout", "network", "REQUEST_IN_PROGRESS", "IDEMPOTENCY_IN_PROGRESS",
                              "SERVICE_UNAVAILABLE", "internal_error"})
#: Codes are compared without case and separators (_UNCERTAIN_KEYS), so a problem+json error whose only code is
#: its type URI ending in "idempotency-in-progress", or a 200 body {"success": false, "code": "TIMEOUT"}, is
#: uncertain too - never a definite failure that would drop the row and say "아직 접수되지 않았어요".
_CODE_SEPARATORS = re.compile(r"[\s\-.:/]+")
_UNCERTAIN_KEYS = frozenset(_CODE_SEPARATORS.sub("_", c).strip("_").upper() for c in _UNCERTAIN_CODES)
#: Recent WRITE outcomes shown to the model (newest first) and how old they may be (seconds).
RECENT_ACTIONS_IN_NOTE = 3
RECENT_ACTIONS_MAX_AGE_S = 6 * 3600.0
#: READ evidence of earlier answered turns shown to the model (newest first) and its maximum age (seconds).
EVIDENCE_TURNS_IN_NOTE = 3
EVIDENCE_MAX_AGE_S = 6 * 3600.0
#: How long a cancelled turn still waits for a pending-state write that is already running (seconds).
STATE_WRITE_WAIT_S = 3.0
#: ActionClient codes meaning "the request never left the process" (rate-limit cooldown, open breaker,
#: no time left, no connection to the server): the pending action and its idempotency key are kept so
#: [확정] can simply be retried.
_NOT_SENT_CODES = frozenset({"RATE_LIMITED", "circuit_open", "deadline", "connect_failed"})
#: quoted literals inside jsonschema messages ("'010-0000-56789' does not match ...") carry user PII
_QUOTED_LITERAL = re.compile(r"'[^']*(?:'|$)|" + r'"[^"]*(?:"|$)')  # also a value cut by truncation

#: Button mentions in the model's text above a confirmation: _lead_text drops every line that names one, because
#: the confirmation below already says what the buttons do (T06's own line, or a confirm_template's "아래
#: [확정]을 누르시면 취소돼요") and a second, differently worded instruction only confuses.
_BUTTON_TAGS = (f"[{QR_CONFIRM}]", f"[{QR_CANCEL}]", f"[{QR_ABORT}]")

#: Confirmation guidance the model wrote itself ("진행하려면 [확정], 그만두려면 [취소]라고 보내 주세요", "'확정'이라고
#: 보내 주시면 예약할게요", "확정 버튼을 눌러 주세요"), usually copied from earlier confirmations in the history. While no
#: request waits for [확정] it confirms nothing: the user's [확정] then finds no row (_without_confirm_guidance). It is
#: looked for in what the user would get (_shown: Markdown removed, so "**[확정]**" counts too), one sentence at a time
#: (_view: NFKC, every whitespace run one space). A confirm token is the label in brackets or quotes ([확정], '확정',
#: 「확정하기」) or 확정 as a word of its own (not 확정됐어요, 미확정, 예약확정). It is guidance only together with
#:  - a send / press / type verb ("이라고 보내 주세요", "을 누르시면", "버튼을 눌러", "이라고 입력해"), optionally after an
#:    abort alternative ("확정 또는 취소라고 보내") and an adverb ("이라고 다시 보내", "이라고 한 번 더 보내"); after
#:    "이라고" also "해 주세요" and "답장 주세요". Not when the ending explains instead (_GUIDE_NOT_ASKED): "확정을
#:    보내셨지만 ...", "보내 주셔서", "보내지 않으셔서", "누르기 전에", "눌러도 아무것도 실행되지 않아요"; "보내 드릴게요"
#:    is the bot sending. A concession that permits ("입력해도 돼요") still asks;
#:  - a button used as the means ("확정 버튼으로"; not "확정 버튼으로는 취소할 수 없어요");
#:  - a bracketed / quoted confirm-abort pair ("[확정] 또는 [취소]", "'확정'/'취소'", "[확정] [그만두기]"), or one in
#:    parentheses that ends the sentence or is to be sent ("이대로 예약할까요? (확정/취소)");
#:  - "-려면" right before it ("진행하려면 확정, 그만두려면 취소", "진행하려면 [확정]", "예약하시려면 확정해 주세요");
#:  - a bracketed / quoted token used as the verb ("[확정]하시면 바로 예약돼요", "[확정]해 주세요");
#:  - nothing else in the sentence but a pointer ("[확정]", "👉 [확정]");
#:  - any CONFIRM_WORDS phrase to be sent ("'진행해 주세요'라고 보내 주세요").
#: Status words stay ordinary text: "예약이 확정됐어요", "확정된 예약", "예약 확정, 취소 내역", "확정 여부",
#: "예약 상태(확정/취소)를 조회할 수 있어요".
#: These patterns run on model text, so each stays linear even on raw text: a whitespace run (\s*) is followed by a
#: required token or by optional groups that each start with one, never by another \s* across an optional token
#: (that nesting made "[확정]" + 4,000 spaces take minutes).
_GUIDE_OPEN = r"[\[［【「『〔'\"‘“]"
_GUIDE_CLOSE = r"[\]］】」』〕'\"’”]"
_GUIDE_TAG = rf"{_GUIDE_OPEN}\s*{QR_CONFIRM}(?:하기)?\s*{_GUIDE_CLOSE}"
_GUIDE_TOKEN = rf"(?:{_GUIDE_TAG}|(?<![가-힣]){QR_CONFIRM}{_GUIDE_CLOSE}?)"
_GUIDE_ABORT_WORD = rf"(?:{QR_CANCEL}|{QR_ABORT})"
_GUIDE_OR = r"(?:[,/·|]|또는|혹은|아니면|이나|나)"
#: Endings that make a send / press verb explain instead of ask: past and honorific past ("보내셨는데", "누르신",
#: "누르셔서"), a negation ("보내지 않으면", "누르시지 마세요", "누르시면 안 돼요"), "before" ("누르기 전에") and a
#: concession ("눌러도 아무것도 실행되지 않아요", "보내셔도 …") - but not one that permits ("입력해도 돼요", "눌러도
#: 괜찮아요") or "-도록".
_GUIDE_EXPLAINS = r"셨|신|셔서|시?지|시?기\s*전|시?면\s*안\s*(?:돼|되)|(?:셔|시)?도(?!록|\s*(?:돼|되|괜찮))"
#: ... right after the verb or after its "주" ("보내 주셔서", "눌러 주지 않으면"), and the bot sending ("보내 드릴게요").
_GUIDE_NOT_ASKED = rf"(?!{_GUIDE_EXPLAINS}|\s*(?:주|줘)시?(?:{_GUIDE_EXPLAINS})|\s*드)"
#: "주" that asks ("해 주세요", "답장 주시면"), not one that explains ("해 주셔서").
_GUIDE_JU = rf"(?:주|줘)(?!시?(?:{_GUIDE_EXPLAINS}))"
_GUIDE_VERB = (rf"(?:(?:보내|눌러|누르|골라){_GUIDE_NOT_ASKED}"
               rf"|(?:입력|답장|답|회신|말씀|선택|탭|클릭|터치)\s*(?:해|하){_GUIDE_NOT_ASKED}"
               rf"|(?:적어|써){_GUIDE_NOT_ASKED}\s*주)")
#: After "이라고" the user may also be asked to say it ("확정이라고 해 주세요", "'확정'이라고 답장 주세요").
_GUIDE_SAY = (rf"(?:{_GUIDE_VERB}|(?:(?:말|답장|답|회신)\s*)?해\s*{_GUIDE_JU}|(?:답장|답|회신)\s*{_GUIDE_JU}"
              rf"|하(?:세요|시면|십시오))")
_GUIDE_AGAIN = r"(?:다시(?:\s*한\s*번(?:\s*더)?)?|한\s*번\s*더)"
_GUIDE_CONFIRM_WORDS = "|".join(re.escape(w).replace("\\ ", r"\s*") for w in sorted(CONFIRM_WORDS, key=len, reverse=True))
_CONFIRM_GUIDANCE = re.compile("|".join((
    rf"{_GUIDE_TOKEN}(?:\s*{_GUIDE_OR}\s*(?:{_GUIDE_OPEN}\s*)?{_GUIDE_ABORT_WORD}(?:\s*{_GUIDE_CLOSE})?)?\s*"
    rf"(?:이?라고\s*(?:만\s*)?(?:{_GUIDE_AGAIN}\s*)?{_GUIDE_SAY}"
    rf"|(?:(?:을|를|으로|로|만)\s*)?(?:(?:버튼|키)\s*(?:(?:을|를)\s*)?)?(?:{_GUIDE_AGAIN}\s*)?{_GUIDE_VERB})",
    rf"{_GUIDE_TOKEN}\s*(?:버튼|키)\s*(?:으로|로)(?!는)",
    rf"{_GUIDE_TAG}\s*(?:{_GUIDE_OR}\s*)?(?:(?:와|과|하고)\s*)?{_GUIDE_OPEN}\s*{_GUIDE_ABORT_WORD}\s*{_GUIDE_CLOSE}",
    rf"[(\[]\s*{QR_CONFIRM}\s*(?:[,/·|]|또는|혹은)\s*{_GUIDE_ABORT_WORD}\s*[)\]]"
    rf"(?:\s*(?:[.!?]\s*)?$|\s*(?:(?:을|를|으로|로|중에서?|이?라고)\s*)?{_GUIDE_SAY})",
    rf"려면\s*(?:{_GUIDE_TAG}|{QR_CONFIRM}(?:{_GUIDE_CLOSE}?(?=\s*(?:[,，.!]|이?라고|을|를|$))|\s*해\s*{_GUIDE_JU}"
    rf"|하(?:세요|시면)))",
    rf"{_GUIDE_TAG}\s*(?:해\s*{_GUIDE_JU}|하(?:세요|시면|십시오))",
    rf"^(?:[^\w\s]{{1,3}}\s*)?{_GUIDE_TAG}\s*(?:[.!]\s*)?$",
    rf"(?:{_GUIDE_CONFIRM_WORDS})(?:\s*{_GUIDE_CLOSE})?\s*이?라고\s*(?:만\s*)?(?:{_GUIDE_AGAIN}\s*)?{_GUIDE_SAY}",
)))
#: The expiry sentence that comes with such guidance (T06's "10분 안에 답하지 않으면 진행되지 않아요", "10분이 지나면
#: 자동으로 취소돼요"): dropped with it. A number starts only after a non-digit (a long digit run stays linear).
_GUIDE_EXPIRY = re.compile(r"(?<!\d)\d+\s*분\s*(?:안에|이내에?|내에)\s*[^.!?\n]{0,12}?(?:않으면|없으면)"
                           r"|(?<!\d)\d+\s*분이?\s*지나면\s*자동")
#: Sentence ends inside a line: the whitespace after ". ! ? 。 …".
_SENTENCE_BREAK = re.compile(r"(?<=[.!?。…])\s+")
#: Characters nobody sees (soft hyphen, zero-width spaces and joiners, bidi marks, BOM): not in the view.
_INVISIBLE = re.compile("[\u00ad\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")
#: Markdown marks that strip_markdown left (a bold span cut by a sentence end, a text _shown leaves as it is) and
#: escaping backslashes: not in the view either.
_STRAY_MARKS = re.compile(r"[*`]|__|~~|\\(?=[^\w\s])")
_SPACES = re.compile(r"\s+")
_LINE_SPACES = re.compile(r"[^\S\n]+")
_BLANK_LINES = re.compile(r"\n(?: ?\n)+")
#: A view longer than _SCAN_WINDOW characters is searched in windows of that size, each _SCAN_OVERLAP characters into
#: the one before (more than the longest match plus _SCAN_MARGIN), so no search ever runs over more than a window. A
#: hit ending within _SCAN_MARGIN of a window's cut may depend on what follows the cut ("보내" before "셨어요"): it
#: counts in the next window, which holds it whole.
_SCAN_WINDOW = 256
_SCAN_OVERLAP = 128
_SCAN_MARGIN = 32
#: Patterns anchored at the end of a sentence (_LEAD_PROMISE, _GO_AHEAD_MORE) are searched in its last characters only.
_TAIL_SCAN = 64
_TAIL_PUNCT = " .!?~…"
#: An answer left with fewer letters / digits than this after the guidance was dropped (acknowledgements not
#: counted, _enough_left) is replaced by prompts.CONFIRM_GUIDANCE_FALLBACK.
_GUIDE_MIN_LEFT = 4
_NOT_ALNUM = re.compile(r"[^0-9A-Za-z가-힣]")
#: The last sentence of a line of the model's text above a confirmation that promises to go ahead ("예약을 진행할게요",
#: "취소 요청할게요", "예약하겠습니다") or asks for the go-ahead itself ("이대로 예약할까요?"): nothing runs before
#: [확정] and the confirmation below asks, so _lead_text drops it ("주문 취소를 도와드릴게요" and facts stay).
_LEAD_PROMISE = re.compile(
    r"(?:(?:진행|요청|예약|취소|처리|신청|접수|변경|주문|연장|반납|등록|결제)\s*(?:(?:을|를)\s*)?"
    r"(?:할게요|할께요|해\s*드릴게요|해\s*드릴께요|해\s*드리겠습니다|할까요|해\s*드릴까요|하시겠어요|하시겠습니까|하실래요)"
    r"|바꿀게요|바꿔\s*드릴게요|바꿀까요|바꿔\s*드릴까요|하겠습니다)[\s.!?~…]*$")
#: Once the guidance is dropped from an answer with nothing waiting (_without_confirm_guidance), a sentence that still
#: asks for the go-ahead on a change or promises it goes too (_LEAD_PROMISE, plus "확정할까요?" and "예약해도 될까요?"):
#: "A2 좌석 예약을 취소할까요?" reads like a confirmation, and the user's [확정] would find nothing ("지금 확정할 요청이
#: 없어요"). A sentence that asks for a value stays (_VALUE_ASK): a question word ("어느 좌석으로 예약할까요?", "몇 개
#: 주문할까요?") or a request for it ("좌석 번호를 알려 주시면 예약할게요") is answered with the value, not with [확정].
_GO_AHEAD_MORE = re.compile(
    r"(?:(?:진행|요청|예약|취소|처리|신청|접수|변경|주문|연장|반납|등록|결제|확정)\s*(?:(?:을|를)\s*)?해도\s*"
    r"(?:될까요|되나요|되겠습니까|괜찮을까요)"
    r"|확정\s*(?:(?:을|를)\s*)?(?:할게요|할께요|해\s*드릴게요|해\s*드리겠습니다|할까요|해\s*드릴까요|하시겠어요"
    r"|하시겠습니까|하실래요))[\s.!?~…]*$")
_VALUE_ASK = re.compile(r"(?<![가-힣])(?:어느|어떤|어떻게|무슨|무엇|뭘|뭐|몇|언제|어디|누구|얼마|며칠)"
                        r"|(?:알려|말씀해|정해|골라|선택해|적어|보내)\s*주시면")
#: Acknowledgements that say nothing on their own ("네, 알겠습니다."): not counted as something left to send.
_ACK_WORDS = re.compile(r"(?<![가-힣])(?:네|넵|예|알겠습니다|알겠어요|좋아요|좋습니다|물론이에요|물론이죠"
                        r"|확인했어요|확인했습니다)(?![가-힣])")


def _shown(text: str) -> str:
    """``text`` as the user gets it, for the guidance checks: every whitespace run other than a line break one space,
    blank lines in a row one, then kakao.skill.strip_markdown (build_skill_response runs it on every text; it is
    linear on long lines, see tests/test_text_speed.py)."""
    s = _LINE_SPACES.sub(" ", (text or "").replace("\r\n", "\n").replace("\r", "\n"))
    s = _BLANK_LINES.sub("\n\n", s)
    return strip_markdown(s)


def _shown_sentences(text: str) -> list[list[str]]:
    """The lines of _shown(text), each split into its sentences."""
    return [_SENTENCE_BREAK.split(line) for line in _shown(text).split("\n")]


def _view(sentence: str) -> str:
    """One sentence as the guidance patterns see it: NFKC (full-width brackets, U+3000), without invisible characters
    and stray Markdown marks (_STRAY_MARKS), every whitespace run one space, stripped."""
    s = _INVISIBLE.sub("", unicodedata.normalize("NFKC", sentence))
    return _SPACES.sub(" ", _STRAY_MARKS.sub("", s)).strip()


def _scan(pattern: re.Pattern[str], view: str) -> bool:
    """``pattern`` matches in ``view`` (a _view); a long one is searched window by window (_SCAN_WINDOW)."""
    n = len(view)
    if n <= _SCAN_WINDOW:
        return pattern.search(view) is not None
    for start in range(0, n, _SCAN_WINDOW - _SCAN_OVERLAP):
        end = min(n, start + _SCAN_WINDOW)
        hit = pattern.search(view, start, end)  # a lookbehind still sees the text before ``start``
        if hit is not None and (end == n or hit.end() <= end - _SCAN_MARGIN):
            return True
        if end == n:
            break
    return False


def _ends_with(pattern: re.Pattern[str], view: str) -> bool:
    """``pattern`` (anchored at the end) matches ``view`` without its closing punctuation, searched in the last
    _TAIL_SCAN characters only."""
    s = view.rstrip(_TAIL_PUNCT)
    return pattern.search(s, max(0, len(s) - _TAIL_SCAN)) is not None


def _is_confirm_guidance(sentence: str) -> bool:
    return _scan(_CONFIRM_GUIDANCE, _view(sentence))


def _confirm_guidance(text: str) -> bool:
    """True when a sentence of what the user would get of ``text`` (_shown) asks them to send / press [확정] (see
    _CONFIRM_GUIDANCE)."""
    return any(_is_confirm_guidance(part) for parts in _shown_sentences(text) for part in parts)


def _drop_confirm_guidance(text: str) -> tuple[str, int]:
    """(``text`` without its confirmation-guidance sentences, how many were dropped). When there is one, an expiry
    sentence (_GUIDE_EXPIRY) goes too, and what comes back is the text the user would get (_shown: Markdown removed,
    so guidance in bold goes as well; the strip_markdown in build_skill_response runs on it once more and can only
    change an escaped mark or a line of a code block). Lines left empty are removed; blank lines between paragraphs
    stay. Without guidance ``text`` comes back as it is."""
    lines = _shown_sentences(text)
    views = [[_view(part) for part in parts] for parts in lines]
    guide = [[_scan(_CONFIRM_GUIDANCE, v) for v in vs] for vs in views]
    hits = sum(sum(flags) for flags in guide)
    if not hits:
        return text, 0
    out: list[str] = []
    for parts, vs, flags in zip(lines, views, guide):
        if not any(part.strip() for part in parts):
            out.append("")
            continue
        kept = [part for part, v, flag in zip(parts, vs, flags) if not (flag or _scan(_GUIDE_EXPIRY, v))]
        if kept:
            out.append(" ".join(kept))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip(), hits


def _is_go_ahead(sentence: str) -> bool:
    v = _view(sentence)
    return (_ends_with(_LEAD_PROMISE, v) or _ends_with(_GO_AHEAD_MORE, v)) and not _scan(_VALUE_ASK, v)


def _drop_go_ahead(text: str) -> tuple[str, int]:
    """(``text`` without its sentences that ask for the go-ahead on a change or promise it, how many were dropped):
    _LEAD_PROMISE / _GO_AHEAD_MORE, unless the sentence asks for a value (_VALUE_ASK). Lines left empty are
    removed; blank lines between paragraphs stay."""
    out: list[str] = []
    dropped = 0
    for line in (text or "").split("\n"):
        parts = [part for part in _SENTENCE_BREAK.split(line) if part.strip()]
        kept = [part for part in parts if not _is_go_ahead(part)]
        dropped += len(parts) - len(kept)
        if len(kept) == len(parts):
            out.append(line)
        elif kept:
            out.append(" ".join(kept))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip(), dropped


def _enough_left(text: str) -> bool:
    """Worth sending: at least _GUIDE_MIN_LEFT letters / digits besides acknowledgements (_ACK_WORDS)."""
    return len(_NOT_ALNUM.sub("", _ACK_WORDS.sub("", text or ""))) >= _GUIDE_MIN_LEFT


def _drop_trailing_promises(text: str) -> str:
    """``text`` without the last sentences of each line that promise to go ahead or ask for it (_LEAD_PROMISE)."""
    out: list[str] = []
    for line in (text or "").split("\n"):
        parts = _SENTENCE_BREAK.split(line)
        while parts and parts[-1].strip() and _ends_with(_LEAD_PROMISE, _view(parts[-1])):
            parts.pop()
        if any(part.strip() for part in parts) or not line.strip():
            out.append(" ".join(parts))
    return "\n".join(out)


#: The user's message may name several items while the model proposes a WRITE for only one of them ("복사용지 2박스랑
#: 볼펜 3개 주문할게요" -> only the paper is proposed and the pens are dropped without a word), so _propose puts
#: prompts.REMAINING_ITEMS_NOTICE above T06. A quantity in the user's message = a number (digits or a Korean
#: numeral) then, optionally after a space, a count or weight unit; times, dates, people, prices and turns (시 분 일 월 명
#: 원 번) are no units. A Hangul unit counts only before a non-Hangul character or a particle ("2박스랑", "두 개요"), so
#: "3개월", "2단지", "한 통화", "두 단계" are no quantities.
_QTY = re.compile(
    r"(?:(?<![\d.])\d+(?:[.,]\d+)*|(?<![가-힣])(?:하나|다섯|한|두|둘|세|셋|네|넷))\s?"
    r"(?P<unit>(?:kg|g)(?![a-z])"
    r"|(?:킬로그램|키로그램|킬로|키로|그램|박스|상자|봉지|봉|마리|팩|병|통|세트|송이|단|인분|장|매|권|벌|켤레|잔|그릇|판"
    r"|포|묶음|개)"
    r"(?:(?![가-힣])|(?=이랑|랑|하고|와|과|를|을|는|은|이|가|도|만|씩|요|에|로|으로|짜리|정도|쯤|까지|의|나)))"
    r"(?:\s?(?:짜리|씩))?")
_QTY_WEIGHTS = frozenset({"kg", "g", "킬로그램", "키로그램", "킬로", "키로", "그램"})
#: Two quantities describe ONE item when only this lies between them ("80g 2박스", "80g (A4) 두 박스", "80g*2박스") ...
_QTY_SAME = re.compile(r"(?:[\s,/x×*~>→-]|\([^()\n]{0,8}\)|\[[^\[\]\n]{0,8}\])*")
#: ... or this starts it ("3마리 중 2마리", "2박스 말고 3박스로": a part of / a change to the item just named) ...
_QTY_SAME_LEAD = re.compile(r"\s*(?:중에서|중에|중|가운데|에서|말고|대신|아니고|아니라)(?![가-힣])")
#: ... or a weight comes first, then a count, with no list separator between them ("80g A4 2박스"). A separator
#: (comma, line break, +, &, 및, 그리고, "하나랑", "2박스와") always starts another item.
_QTY_LIST_SEP = re.compile(
    r"[,\n+&、]|(?<![가-힣])(?:및|그리고)(?![가-힣])|(?:이랑|랑)(?![가-힣])"
    r"|\A\s*(?:(?:하나|둘|셋|넷|다섯)\s*)?(?:하고|와|과)(?![가-힣])")
#: A flat single-item WRITE (no item list) names its item under one of these keys.
_ITEM_ID_KEYS = ("sku", "product_id", "item_id", "product_code", "item_code")


def _quantity_groups(text: str) -> int:
    """How many separate quantities - roughly, items - the user's message names (see _QTY): "5개 하나와 2개 하나"
    = 2, "80g 2박스" = 1, "4명 6시 예약" = 0. NFKC first ("８０ｇ", "1㎏")."""
    norm = unicodedata.normalize("NFKC", text or "").lower()
    groups, end, weight = 0, -1, False
    for match in _QTY.finditer(norm):
        is_weight = match.group("unit") in _QTY_WEIGHTS
        if end >= 0:
            gap = norm[end:match.start()]
            if (_QTY_SAME.fullmatch(gap) or _QTY_SAME_LEAD.match(gap)
                    or (weight and not is_weight and not _QTY_LIST_SEP.search(gap))):
                end, weight = match.end(), is_weight
                continue
        groups += 1
        end, weight = match.end(), is_weight
    return groups


def _object_list_len(value: Any, depth: int = 0) -> int:
    """Length of the longest list of objects anywhere in ``value`` (0 when there is none)."""
    if depth > 8:
        return 0
    if isinstance(value, dict):
        return max((_object_list_len(v, depth + 1) for v in value.values()), default=0)
    if isinstance(value, list):
        own = len(value) if value and all(isinstance(v, dict) for v in value) else 0
        return max([own, *(_object_list_len(v, depth + 1) for v in value)])
    return 0


def _write_items(args: Any, preview: Any) -> int:
    """How many items a proposed WRITE carries (0 = none it shows): the longest list of objects in its args, else 1 for an
    item id among its args, else the items of the READ result it names by id (a quote / preview whose id the WRITE
    carries: that call's args or its data; evidence.match_preview "strong")."""
    own = _object_list_len(args)
    if own:
        return own
    if isinstance(args, dict) and any(args.get(key) not in (None, "") for key in _ITEM_ID_KEYS):
        return 1
    if isinstance(preview, dict) and preview.get("match") == "strong":
        return max(_object_list_len(preview.get("args")), _object_list_len(preview.get("data")))
    return 0


def _redact_values(text: str) -> str:
    """Log-safe form of a ToolArgsError: paths and validator words stay, quoted values go."""
    return _QUOTED_LITERAL.sub("'<redacted>'", text)


def _emit(event: str, msg: str = "", *, level: int = logging.INFO, **fields: Any) -> None:
    """``logging_setup.log_event`` with a plain-logging fallback; logging never breaks a turn."""
    try:
        from trusted_action_agent.logging_setup import log_event

        log_event(_log, event, msg, level=level, **fields)
    except Exception:  # noqa: BLE001
        try:
            _log.log(level, msg or event, extra={"event": event, "fields": fields})
        except Exception:  # noqa: BLE001
            pass


async def _shielded(aw: Awaitable[T]) -> T:
    """Run a pending-state write to completion even when this task is cancelled meanwhile: on
    cancellation, wait (bounded) for the write that is already running, then re-raise."""
    task = asyncio.ensure_future(aw)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        if not task.done():
            with contextlib.suppress(BaseException):
                await asyncio.wait({task}, timeout=STATE_WRITE_WAIT_S)
        raise


async def _settle(aw: Awaitable[Any], what: str) -> None:
    """A state write on the cancellation path: never raises (the CancelledError must propagate)."""
    try:
        await _shielded(aw)
    except BaseException as exc:  # noqa: BLE001
        _emit("turn.error", "pending state write failed on cancellation", level=logging.ERROR, write=what,
              error=type(exc).__name__)


def attach_buttons(plan: ReplyPlan, settings: Any, *, channel_chat: bool, group: bool | None = None) -> None:
    """Describe the plan's quick-reply labels as textCard button groups in plan.meta (idempotent).

    Sets plan.meta["button_style"] (settings.button_style) and plan.meta["button_cards"], which
    kakao.skill.build_skill_response turns into textCards after the text (see its module doc):
    - labels start with [확정, 취소] (or [확정, 그만두기]: a cancel-type action, whose descriptions then name
      그만두기) -> required group, 2 horizontal buttons, CONFIRM_CARD_TITLE and
      CONFIRM_CARD_DESC (1:1) / CONFIRM_CARD_DESC_GROUP (group room). Always with card/both; with quick only
      per CONFIRM_CARD_BUTTONS (group: isChannelChatroom false; always; off).
    - card/both: the other labels (menu, [QR: ...] + 처음으로) -> optional group, 3 vertical buttons per card,
      BUTTON_CARD_*; skipped when only 처음으로 is left (it can be typed, and a lone reset button under a
      confirmation or an apology is noise). In a group room (``group``: interfaces.is_group_room; None ->
      not channel_chat) its description asks for "@BOT_MENTION_NAME" (prompts.button_card_desc).
    A tap sends the label as an utterance (label == messageText == routing key) from the tapping member's
    own conversation key, so another member's [확정] finds nothing to confirm. The dispatcher calls this
    too for plans that never went through the handler (T15, busy); a plan that has it already is left alone.
    A -878 downgrade (skill.plain_fallback) turns the card buttons into quick replies + a "[라벨]" text line."""
    if not isinstance(plan.meta, dict):
        plan.meta = {}
    if "button_cards" in plan.meta:
        return
    style = str(getattr(settings, "button_style", "both") or "both")
    if style == "text":
        plan.meta["button_style"] = style
        plan.meta["button_cards"] = []
        return
    labels: list[str] = []
    for label in plan.quick_replies or []:
        if label and label not in labels:
            labels.append(label)
    groups: list[dict[str, Any]] = []
    confirm = labels[:2] in ([QR_CONFIRM, QR_CANCEL], [QR_CONFIRM, QR_ABORT])
    if confirm:
        mode = str(getattr(settings, "confirm_card_buttons", "group") or "group")
        if style != "quick" or mode == "always" or (mode == "group" and not channel_chat):
            desc = prompts.CONFIRM_CARD_DESC if channel_chat else prompts.CONFIRM_CARD_DESC_GROUP
            groups.append({
                "labels": labels[:2], "layout": "horizontal", "required": True,
                "title": prompts.CONFIRM_CARD_TITLE, "description": relabel_abort(desc, labels[1]),
            })
    if style != "quick":
        rest = labels[2:] if confirm else labels
        if rest and rest != [QR_HOME]:
            groups.append({
                "labels": rest, "layout": "vertical", "required": False,
                "title": prompts.BUTTON_CARD_TITLE,
                "description": prompts.button_card_desc(getattr(settings, "bot_mention_name", ""),
                                                        group=(not channel_chat) if group is None else group),
                "more_title": prompts.BUTTON_CARD_MORE_TITLE, "more_description": prompts.BUTTON_CARD_MORE_DESC,
            })
    plan.meta["button_style"] = style
    plan.meta["button_cards"] = groups


def _expired_template(status: str | None) -> str:
    """Reply when [확정]/[취소] finds no live row: T07 (nothing was pending), confirm_expired (a proposal
    timed out) or confirm_unknown_expired (an action whose outcome was never known timed out)."""
    if status is None:
        return "T07"
    return "confirm_unknown_expired" if status == "unknown" else "confirm_expired"


def identity_key(event: KakaoEvent) -> str:
    """Whose event this is: the botUserKey (rate limits, usage, customer_ref, the dispatcher's per-user queue,
    logs). An event without one (LEAVE, an ENTRANCE without inviter) gets ``"event:<event_key>"``, a key of its
    own as in interfaces.conversation_key, so it never shares state or a queue with anyone. A MESSAGE_CREATE
    without botUserKey never gets this far: the event sources drop it (interfaces.is_userless_message)."""
    return event.bot_user_key or f"event:{event.event_key}"


def safe_event_key(event_key: str) -> str:
    """Event key for logs/metrics: "id:<int64>" is kept; other keys embed raw botUserKey/botGroupKey,
    so they are reduced to "<TYPE>:<hash>"."""
    if event_key.startswith("id:"):
        return event_key
    kind = event_key.split(":", 1)[0]
    return f"{kind}:{user_hash(event_key)}"


def _add_usage(total: Usage, usage: Usage) -> None:
    total.input_tokens += usage.input_tokens
    total.output_tokens += usage.output_tokens
    total.cache_read_tokens += usage.cache_read_tokens
    total.cache_write_tokens += usage.cache_write_tokens
    total.reasoning_tokens += getattr(usage, "reasoning_tokens", 0) or 0


def _without_blocks(message: LLMMessage) -> LLMMessage:
    if message.provider_blocks is None:
        return message
    return dataclasses.replace(message, provider_blocks=None)


@dataclass(slots=True)
class _Turn:
    """Mutable per-turn bookkeeping."""

    event: KakaoEvent
    user_key: str  # identity: botUserKey (customer_ref, rate limits, usage, logs)
    deadline: float  # monotonic; already reduced by HANDLER_RESERVE_S
    turn_id: str
    convo_key: str = ""  # conversation state: interfaces.conversation_key (room + user in group chats)
    llm_calls: int = 0
    tool_calls: int = 0
    usage: Usage = field(default_factory=Usage)
    guard: GuardDecision | None = None
    #: READ calls of this turn in execution order: (endpoint, args, result) -> evidence + previews
    reads: list[tuple[EndpointSpec, dict[str, Any], ActionResult]] = field(default_factory=list)
    #: the system prompt every LLM call of this turn uses (fixed at the start of the LLM turn)
    system_prompt: str = ""
    #: preview READ results (evidence.is_preview_like) stored with earlier turns' evidence (newest first)
    stored_previews: list[dict[str, Any]] = field(default_factory=list)
    #: a WRITE call of this turn was handled (proposed, turned into a re-check or refused): the turn ends there
    write_call: bool = False
    #: the conversation of the last text answer, ending with that answer, and the (provider, model) that wrote
    #: it: the confirm-guidance retry continues it (_without_confirm_guidance)
    answer_convo: list[LLMMessage] = field(default_factory=list)
    answer_model: tuple[str, str] | None = None
    #: the confirm-guidance retry is running: when it fails the first answer goes out without the guidance, not
    #: T15, so _fallback logs no static fallback
    guidance_retry: bool = False


class TurnHandler:
    def __init__(
        self,
        *,
        settings: AgentSettings,
        tools_settings: ToolsSettings,
        store: Store,
        router: LLMRouter,
        registry: ToolRegistry,
        action_client: ActionClient,
        input_guard: InputGuard,
        output_guard: OutputGuard,
        rate_limiter: RateLimiter,
        prompt_builder: SystemPromptBuilder,
        confirm: ConfirmationFlow | None = None,
        clock: Clock = time.monotonic,
        clock_ts: Callable[[], float] = time.time,
        media_processor: MediaProcessor | None = None,
    ) -> None:
        self.settings = settings
        self.tools_settings = tools_settings
        self.store = store
        self.router = router
        self.registry = registry
        self.action_client = action_client
        self.input_guard = input_guard
        self.output_guard = output_guard
        self.rate_limiter = rate_limiter
        self.prompt_builder = prompt_builder
        self.media_processor = media_processor if media_processor is not None else MediaProcessor()
        mask_contacts = bool(getattr(getattr(output_guard, "settings", None), "mask_pii", True))  # MASK_PII
        self.confirm = confirm or ConfirmationFlow(store, registry, settings, clock_ts=clock_ts,
                                                   mask_contacts=mask_contacts)
        self.clock = clock
        self.clock_ts = clock_ts
        self.system_prompt: str = ""  # built in ``prepare()``; rebuilt only when an auto reference date rolls over
        #: Security/style/tools text only (no role/domain rules): reference for prompt-leak checks.
        self.leak_reference: str = ""
        self._tool_names: list[str] = []
        self._domain_rules: str = ""
        self._prompt_date: Any = None  # the reference date self.system_prompt was built for
        self._second_guard: Any = None
        self._second_guard_for: Any = None
        #: conversation key -> nonce of the live row a model answer was given over (its question, not the row's
        #: prompt, is then the bot's last word: a soft confirm phrase re-shows the prompt instead of running it).
        #: Cleared whenever the row's own prompt / outcome is shown again. In memory, like confirm's expiry note.
        self._answered_over: dict[str, str] = {}

    async def prepare(self) -> None:
        """Build the system prompt once (tool names + domain rules). Called by app.py before serving."""
        self._tool_names = [str(n) for n in self.registry.tool_names()]
        rules = load_domain_rules(self.settings.domain_rules_path)
        self._domain_rules = rules
        today = self._reference_today()
        self.system_prompt = self.prompt_builder.build(tool_names=self._tool_names, domain_rules=rules, today=today)
        self.leak_reference = self.prompt_builder.leak_reference(tool_names=self._tool_names, today=today)
        self._prompt_date = today
        _emit("agent.prepared", "system prompt built", prompt_version=prompts.PROMPT_VERSION,
              scenario=getattr(self.settings, "scenario", "customer"),
              system_prompt_chars=len(self.system_prompt), tools=len(self._tool_names),
              domain_rules_chars=len(rules), reference_date=refdate.describe(self.settings),
              today=today.isoformat())

    def _reference_today(self) -> Any:
        """This turn's "today": the fixed REFERENCE_DATE (clock not read) or the Asia/Seoul date of
        ``clock_ts()`` (REFERENCE_DATE=auto)."""
        auto = refdate.is_auto(getattr(self.settings, "reference_date", None))
        return refdate.reference_today(self.settings, now_ts=self.clock_ts() if auto else None)


    def _turn_system_prompt(self) -> str:
        """The system prompt for a turn starting now; rebuilds it when the auto reference date changed."""
        try:
            today = self._reference_today()
            if today != self._prompt_date:
                previous = self._prompt_date
                self.system_prompt = self.prompt_builder.build(tool_names=self._tool_names,
                                                               domain_rules=self._domain_rules, today=today)
                self._prompt_date = today
                _emit("agent.reference_date", "reference date changed; system prompt rebuilt",
                      previous=previous.isoformat() if previous is not None else None, today=today.isoformat(),
                      system_prompt_chars=len(self.system_prompt))
        except Exception as exc:  # noqa: BLE001 - a stale date beats losing the turn
            _emit("agent.reference_date", "reference date refresh failed; keeping the current prompt",
                  level=logging.ERROR, error=f"{type(exc).__name__}: {exc}"[:300])
        return self.system_prompt

    # ------------------------------------------------------------------------------------------
    # entry point
    # ------------------------------------------------------------------------------------------

    async def handle(self, event: KakaoEvent, *, deadline: float) -> TurnOutcome:
        started = self.clock()
        if is_userless_message(event):  # dropped by the event sources; it belongs to no conversation
            _emit("turn.drop", "message without botUserKey ignored", level=logging.WARNING,
                  event_key=safe_event_key(event.event_key))
            return TurnOutcome(plan=None, stage="command", error="no_user")
        user_key = identity_key(event)
        turn = _Turn(event=event, user_key=user_key, deadline=deadline - HANDLER_RESERVE_S,
                     turn_id="t-" + uuid.uuid4().hex[:12], convo_key=conversation_key(event))
        group = turn.convo_key != user_key
        if event.type == "MESSAGE_CREATE":
            _emit("turn.start", user=user_hash(user_key), event_key=safe_event_key(event.event_key),
                  turn_id=turn.turn_id, chars=len(event.content or ""), source=event.source,
                  **({"room": user_hash(event.bot_group_key)} if group else {}))
        try:
            outcome = await self._route(turn)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - every path must end in one Korean reply
            _emit("turn.error", "unexpected error in turn", level=logging.ERROR, user=user_hash(user_key),
                  turn_id=turn.turn_id, error=f"{type(exc).__name__}: {exc}"[:300], exc_info=True)
            outcome = self._outcome(turn, safe_render("T15"), "error", error=f"{type(exc).__name__}: {exc}"[:300])
        await self._account_usage(turn)
        if outcome.plan is not None:
            attach_buttons(outcome.plan, self.settings, channel_chat=event.is_channel_chatroom,
                           group=is_group_room(event))
        outcome.elapsed_ms = round((self.clock() - started) * 1000.0, 1)
        if outcome.plan is not None:
            outcome.plan.meta.setdefault("stage", outcome.stage)
            outcome.plan.meta.setdefault("turn_id", turn.turn_id)
        if event.type == "MESSAGE_CREATE" or outcome.plan is not None:
            _emit("turn.done", user=user_hash(user_key), event_key=safe_event_key(event.event_key),
                  turn_id=turn.turn_id, stage=outcome.stage, llm_calls=outcome.llm_calls,
                  tool_calls=outcome.tool_calls, usage=dataclasses.asdict(outcome.usage),
                  template_id=outcome.plan.template_id if outcome.plan else None,
                  latency_ms=outcome.elapsed_ms, error=outcome.error)
        return outcome

    async def _route(self, turn: _Turn) -> TurnOutcome:
        event = turn.event
        if event.type == "LEAVE":
            return self._outcome(turn, None, "greeting")
        if not event.can_reply:
            stage = "command" if event.type == "MESSAGE_CREATE" else "greeting"
            return self._outcome(turn, None, stage, error="no_callback_token")
        if event.type in _MEMBERSHIP_EVENTS:
            if not self.settings.greeting_enabled:
                return self._outcome(turn, None, "greeting")
            # ENTRANCE / CHAT_JOIN carry no isChannelChatroom and only happen in group rooms (none in 1:1
            # channel chat); AD_REWARD may come from any room -> no group hint for it
            group = event.type in _GROUP_HINT_EVENTS and is_group_room(event)
            return self._outcome(turn, self._menu_plan("greeting", group=group), "greeting")
        return await self._message(turn)

    # ------------------------------------------------------------------------------------------
    # MESSAGE_CREATE
    # ------------------------------------------------------------------------------------------

    async def _message(self, turn: _Turn) -> TurnOutcome:
        user_key = turn.user_key
        text = turn.event.content or ""
        await self.store.touch_user(user_key, now_ts=self.clock_ts())
        rate = await self._rate_check(user_key)
        key = turn.convo_key  # history / pending / outcomes: per room + user in group chats
        if not rate.allowed:
            template_id = "daily_limit" if rate.reason in ("per_day", "token_budget") else "T13"
            plan = safe_render(template_id, retry_after=prompts.format_wait(rate.retry_after_s or 60.0))
            return self._outcome(turn, plan, "rate_limited", error=rate.reason)

        if normalize_command(text) == QR_HOME:
            current = await self.confirm.peek(key)
            if current is None or current.status != "executing":  # never drop a row mid-call
                await self.confirm.cancel(key)
            await self.store.clear_history(key)
            await self._clear_evidence(turn)
            _emit("turn.confirm", action="reset", user=user_hash(user_key), turn_id=turn.turn_id)
            return self._outcome(turn, self._menu_plan("menu", group=is_group_room(turn.event)), "command")
        if not text.strip():
            return self._outcome(turn, safe_render("T16"), "command")

        decision = self.confirm.interpret(text)
        pending = await self.confirm.peek(key)
        status = pending.status if pending is not None else None
        abort = self.confirm.row_abort_label(pending)  # QR_ABORT when the pending action is a cancellation
        notes: list[str] = []
        if (decision is None and pending is not None and abort == QR_ABORT and status == "pending"
                and self.confirm.is_cancel_yes(text)):
            # "네 취소해 주세요" on "예약 ... 취소할까요?": a plain yes to this cancellation -> runs like [확정]
            _emit("turn.confirm", action="cancel_yes", endpoint=pending.endpoint_id, nonce=pending.nonce,
                  user=user_hash(user_key), turn_id=turn.turn_id)
            decision = "confirm"
        if (pending is not None and abort == QR_ABORT and status in ("pending", "unknown")
                and decision != "confirm" and self.confirm.is_ambiguous_cancel(text)):
            # "취소할게요" on "예약 ... 취소할까요?": go ahead or stop? Neither runs nor drops the row; ask again
            lead = prompts.CANCEL_WORD_AMBIGUOUS if status == "pending" else prompts.CANCEL_WORD_AMBIGUOUS_UNKNOWN
            return await self._reprompt(turn, text, pending, lead=lead, action="cancel_word_ambiguous")
        if decision == "confirm":
            soft = not self.confirm.is_strict_confirm(text)  # "진행해 주세요" may answer the model's own question
            if pending is None:
                expired = self.confirm.recently_expired_status(key)
                if expired is None and soft:  # "다음 시간으로 진행할까요?" -> "네 진행해 주세요": the model goes on
                    _emit("turn.confirm", action="soft_confirm_to_model", user=user_hash(user_key),
                          turn_id=turn.turn_id)
                    return await self._llm_turn(turn, text, notes, pending_exists=False)
                if expired is None:  # a second [확정] right after a success: say it ran, never send it again
                    done = await self._already_done(turn)
                    if done is not None:
                        return done
                _emit("turn.confirm", action="nothing_to_confirm", expired=expired is not None,
                      expired_status=expired, user=user_hash(user_key), turn_id=turn.turn_id)
                return self._outcome(turn, safe_render(_expired_template(expired)), "command")
            if status == "executing":
                return self._in_progress(turn, pending)
            if soft and self._answered_over.get(key) == pending.nonce:  # a model answer came after the prompt
                return await self._reprompt(turn, text, pending, action="soft_confirm_reprompted")
            return await self._execute_pending(turn, text, pending)
        if decision == "cancel":
            if pending is not None:
                if status == "executing":
                    return self._in_progress(turn, pending)
                await self.confirm.cancel(key)
                if status == "unknown":
                    # nothing is undone here: the earlier request may have landed. Say so, never pretend.
                    plan = safe_render("confirm_cancel_unknown")
                    plan.quick_replies = self._menu()
                    action, stage = "cancelled_unknown", "command"
                else:  # "좌석 예약은 진행하지 않았어요.\n- 좌석 번호: B1"
                    plan = self._row_plan("confirm_cancelled", pending)
                    action, stage = "cancelled", "confirm_cancelled"
                _emit("turn.confirm", action=action, endpoint=pending.endpoint_id, nonce=pending.nonce,
                      user=user_hash(user_key), turn_id=turn.turn_id)
                await self._remember(key, text, plan.text)
                return self._outcome(turn, plan, stage)
            expired = self.confirm.recently_expired_status(key)
            if expired is not None:
                return self._outcome(turn, safe_render(_expired_template(expired)), "command")
            notes.append(self._note(prompts.NO_PENDING_NOTE))
        elif pending is not None:
            if self.confirm.is_affirmative(text) and status != "executing":
                return await self._reprompt(turn, text, pending)
            reminder = {"pending": prompts.PENDING_REMINDER, "unknown": prompts.UNKNOWN_REMINDER}.get(
                status or "", prompts.IN_PROGRESS_REMINDER)
            reminder = relabel_abort(self._note(reminder), abort)  # "그만두려면 [그만두기]" on a cancel-type row
            notes.append(reminder.replace("{summary}", prompts.one_line(pending.summary)))
        if pending is not None and status in ("pending", "unknown"):
            self._answered_over[key] = pending.nonce  # the model answers over this row: its prompt is no longer last
        return await self._llm_turn(turn, text, notes,
                                    pending_exists=pending is not None and status != "executing", abort=abort)

    async def _reprompt(self, turn: _Turn, text: str, pending: PendingAction, *, lead: str = "",
                        action: str = "reprompted") -> TurnOutcome:
        """The confirmation prompt of a pending / unknown row once more (no LLM call; nothing runs, the row
        stays): T06 for a pending row, confirm_unknown_pending for an unknown one, ``lead`` above it."""
        key = turn.convo_key
        plan = (self.confirm.prompt_plan(pending.summary, ttl_s=self.settings.confirm_ttl_s,
                                         abort=self.confirm.row_abort_label(pending))
                if pending.status == "pending" else self._unknown_prompt(pending))
        plan, ok = await self._guarded_confirm_plan(key, plan)
        if not ok:
            return self._outcome(turn, plan, "blocked", error="output_confirm_summary")
        self._answered_over.pop(key, None)  # the row's own prompt is the last word again
        if lead:
            plan.text = f"{lead}\n\n{plan.text}"
        _emit("turn.confirm", action=action, endpoint=pending.endpoint_id, nonce=pending.nonce,
              status=pending.status, user=user_hash(turn.user_key), turn_id=turn.turn_id)
        await self._remember(key, text, plan.text)
        return self._outcome(turn, plan, "confirm_prompt")

    # ------------------------------------------------------------------------------------------
    # LLM turn
    # ------------------------------------------------------------------------------------------

    async def _llm_turn(self, turn: _Turn, text: str, notes: list[str], *, pending_exists: bool,
                        abort: str = QR_CANCEL) -> TurnOutcome:
        if not self.system_prompt:
            await self.prepare()
        turn.system_prompt = self._turn_system_prompt()
        if turn.deadline - self.clock() <= MIN_TURN_BUDGET_S:
            return self._fallback(turn, "budget")
        # Command/confirmation routing above sees only the original typed text. The
        # transcript is untrusted user input and reaches the existing guard below.
        # Text over the guard's length limit is never downloaded; the guard blocks it as too long.
        max_chars = getattr(getattr(self.input_guard, "settings", None), "max_input_chars", None)
        async with asyncio.timeout(max(0.0, turn.deadline - self.clock())):
            prepared = await self.media_processor.prepare(text, max_chars=max_chars)
        text = prepared.text
        turn.event = dataclasses.replace(turn.event, content=text)
        if prepared.unavailable:
            return self._outcome(turn, ReplyPlan(text=prompts.MEDIA_UNAVAILABLE), "fallback_static",
                                 error="media_unavailable")
        if prepared.image_data and not self.router.accepts_images():
            # No usable model takes images: do not answer without seeing the photo. Not a failed turn (no
            # provider failed this turn, nothing to alert on): its own stage, and resending cannot help.
            return self._outcome(turn, ReplyPlan(text=prompts.MEDIA_IMAGE_UNSUPPORTED), "media_unsupported",
                                 error="media_no_image_model")
        history = await self.store.get_history(turn.convo_key, limit=self.settings.history_window)
        guard = await self._screen(turn, text, history)
        turn.guard = guard
        _emit("turn.guard", user=user_hash(turn.user_key), turn_id=turn.turn_id, verdict=guard.verdict.value,
              category=guard.category, score=round(float(guard.score), 3), reasons=list(guard.reasons)[:6],
              classifier=guard.classifier_used)
        if guard.verdict is Verdict.BLOCK:
            return self._outcome(turn, safe_render(guard.template_id or "T01"), "blocked", error=guard.category)

        actions_note = await self._recent_actions_note(turn)
        if actions_note:
            notes.insert(0, actions_note)
        evidence_note = await self._evidence_note(turn) if history else ""
        if evidence_note:  # after the pending / unknown reminders, before the CAUTION reminder
            notes.append(evidence_note)
        allow_write = guard.verdict is Verdict.ALLOW
        if not allow_write:
            notes.append(self._note(prompts.CAUTION_REMINDER))
        if is_group_room(turn.event):
            notes.append(self._note(prompts.GROUP_ROOM_NOTE))
        user_turn = text if not notes else text + "\n\n" + "\n".join(notes)
        messages = [LLMMessage(role=m.role, content=m.content) for m in history]
        messages.append(LLMMessage(role="user", content=user_turn, image_urls=prepared.image_urls,
                                   image_data=prepared.image_data))
        tools = self.registry.tool_specs(include_write=allow_write)

        result = await self._tool_loop(turn, messages, tools, allow_write=allow_write)
        if isinstance(result, TurnOutcome):
            return result
        body, labels = split_quick_replies(result)
        if not body.strip():
            return self._fallback(turn, "empty_answer")
        if not pending_exists and _confirm_guidance(body) and await self._no_live_row(turn):
            fixed = await self._without_confirm_guidance(turn, body, labels, tools, allow_write=allow_write)
            if isinstance(fixed, TurnOutcome):
                return fixed
            body, labels = fixed
        filtered = self._filter_output(body)
        if filtered.action == "replace":
            _emit("turn.guard", "output replaced", level=logging.WARNING, user=user_hash(turn.user_key),
                  turn_id=turn.turn_id, output_reason=filtered.reason, template_id=filtered.template_id)
            plan = safe_render(filtered.template_id or "T02")
            return self._outcome(turn, plan, "blocked", error=f"output_{filtered.reason}")
        final = (filtered.text if filtered.text is not None else body).strip() or body
        plan = ReplyPlan(text=final, quick_replies=self._answer_quick_replies(labels, pending_exists=pending_exists,
                                                                                abort=abort))
        await self._remember(turn.convo_key, text, final)
        await self._store_evidence(turn)
        return self._outcome(turn, plan, "answer")

    async def _no_live_row(self, turn: _Turn) -> bool:
        """No pending / unknown / executing row in this conversation now (a store failure counts as none: the
        caller only asks when the turn started without a row the user could confirm). The conversation is
        turn.convo_key: in a group room this member's own room key, so another member's row in the room, or this
        person's row in the 1:1 chat, does not count - their [확정] here could not confirm it."""
        try:
            return await self.confirm.peek(turn.convo_key) is None
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            _emit("turn.error", "pending row lookup failed", level=logging.WARNING, user=user_hash(turn.user_key),
                  turn_id=turn.turn_id, error=type(exc).__name__)
            return True

    def _guidance_retry_blocked(self, turn: _Turn, *, allow_write: bool) -> str | None:
        """Why the confirm-guidance retry cannot run (None: it can): no WRITE tools this turn ("caution"), no
        conversation to continue, max_llm_steps used up / fewer than final_answer_s seconds left (the forced
        final answer's reasons), or less time than the router needs for a main call ("budget")."""
        if not allow_write:
            return "caution"
        if not turn.answer_convo or turn.answer_model is None:
            return "no_conversation"
        reason = self._final_answer_reason(turn, max(1, int(self.settings.max_llm_steps)))
        if reason is not None:
            return reason
        router_min = float(getattr(getattr(self.router, "settings", None), "min_remaining_for_fallback_s", 0.0) or 0.0)
        if turn.deadline - self.clock() < max(MIN_TURN_BUDGET_S, router_min):
            return "budget"
        return None

    async def _without_confirm_guidance(self, turn: _Turn, body: str, labels: list[str], tools: list[Any], *,
                                        allow_write: bool) -> TurnOutcome | tuple[str, list[str]]:
        """The answer asks the user to send / press [확정] although no request waits for it (_confirm_guidance):
        that [확정] would confirm nothing. The answer is not sent. When the budgets allow
        (_guidance_retry_blocked), the model answers ONE more time on the same conversation plus its answer and
        CONFIRM_GUIDANCE_NOTE (same tools, the same model first): a WRITE call there is a normal proposal (its
        outcome is returned), an answer without guidance replaces this one. Otherwise - or when the retry fails or
        writes guidance again - the guidance sentences are dropped, and so are sentences that still ask for the
        go-ahead or promise it (_drop_go_ahead: a [확정] answering "…취소할까요?" would find nothing; a question for
        a value stays). CONFIRM_GUIDANCE_FALLBACK when nothing worth sending is left (_enough_left), else the rest
        plus CONFIRM_GUIDANCE_NOT_RUN on its own line, so the user knows nothing ran. A failed retry
        is logged as outcome retry_failed, never as a static fallback: the user gets the first answer, not T15.
        Returns the outcome of a proposal, else (body, quick-reply labels)."""
        blocked = self._guidance_retry_blocked(turn, allow_write=allow_write)
        retried = blocked is None
        if retried:
            _emit("turn.fake_confirm", "answer wrote confirmation guidance with no request waiting; asking again",
                  level=logging.WARNING, user=user_hash(turn.user_key), turn_id=turn.turn_id, outcome="retry",
                  llm_calls=turn.llm_calls, remaining_s=round(turn.deadline - self.clock(), 1))
            note = LLMMessage(role="user", content=self._note(prompts.CONFIRM_GUIDANCE_NOTE))
            turn.guidance_retry = True
            try:
                result = await self._tool_loop(turn, [*turn.answer_convo, note], tools, allow_write=allow_write,
                                               sticky=turn.answer_model)
            finally:
                turn.guidance_retry = False
            if isinstance(result, TurnOutcome):
                if turn.write_call:  # proposed (T06), turned into a re-check, or refused like any WRITE call
                    _emit("turn.fake_confirm", "retry proposed the change", level=logging.WARNING,
                          user=user_hash(turn.user_key), turn_id=turn.turn_id, outcome="proposed", stage=result.stage)
                    return result
                # no answer (LLM error, refusal, max_tokens, ...): its fixed text is not sent, the first answer is
                blocked = f"retry_{result.error or result.stage}"
            else:
                again, again_labels = split_quick_replies(result)
                if again.strip() and not _confirm_guidance(again):
                    _emit("turn.fake_confirm", "retry answered without confirmation guidance", level=logging.WARNING,
                          user=user_hash(turn.user_key), turn_id=turn.turn_id, outcome="fixed")
                    return again, again_labels
                if again.strip():
                    body, labels = again, again_labels
                    blocked = "retry_repeated"
                else:
                    blocked = "retry_empty"
            if blocked != "retry_repeated":
                _emit("turn.fake_confirm", "retry failed; the first answer goes out without the guidance",
                      level=logging.WARNING, user=user_hash(turn.user_key), turn_id=turn.turn_id,
                      outcome="retry_failed", reason=blocked, remaining_s=round(turn.deadline - self.clock(), 1))
        cleaned, dropped = _drop_confirm_guidance(body)
        cleaned, go_ahead = _drop_go_ahead(cleaned)
        enough = _enough_left(cleaned)
        _emit("turn.fake_confirm", "confirmation guidance dropped from the answer", level=logging.WARNING,
              user=user_hash(turn.user_key), turn_id=turn.turn_id, outcome="dropped" if enough else "fallback",
              reason=blocked, retried=retried, dropped=dropped, go_ahead=go_ahead)
        if not enough:
            return prompts.CONFIRM_GUIDANCE_FALLBACK, labels
        # what is left may be facts only ("A2 좌석은 비어 있어요."): say that the change did not run
        return f"{cleaned.rstrip()}\n\n{prompts.CONFIRM_GUIDANCE_NOT_RUN}", labels

    async def _tool_loop(
        self, turn: _Turn, messages: list[LLMMessage], tools: list[Any], *, allow_write: bool,
        sticky: tuple[str, str] | None = None,
    ) -> TurnOutcome | str:
        """``sticky``: the model the first call must go to (a continued conversation that holds its provider
        blocks); an LLMError there restarts once without them, as after a tool step."""
        convo = list(messages)
        avoid: frozenset[tuple[str, str]] = frozenset()
        restarted = False
        max_steps = max(1, int(self.settings.max_llm_steps))
        final: str | None = None  # why the next call is the forced final answer ("step_limit" | "deadline")
        while True:
            if final is None and turn.llm_calls > 0:
                # only reached after a tool step: tool results are in convo and the model wants more
                final = self._final_answer_reason(turn, max_steps)
                if final is not None:
                    convo.append(LLMMessage(role="user", content=self._note(prompts.FINAL_ANSWER_NOTE)))
                    _emit("turn.final_answer", "forcing a final answer with tools disabled", level=logging.WARNING,
                          user=user_hash(turn.user_key), turn_id=turn.turn_id, reason=final, outcome="started",
                          llm_calls=turn.llm_calls, tool_calls=turn.tool_calls,
                          remaining_s=round(turn.deadline - self.clock(), 1))
            request = LLMRequest(system=turn.system_prompt or self.system_prompt, messages=list(convo),
                                 tools=list(tools), tools_disabled=final is not None)
            try:
                resp = await self.router.complete(request, role="main", deadline=turn.deadline, sticky=sticky,
                                                  **({"avoid": avoid} if avoid else {}))
            except AllProvidersFailed as exc:
                return self._final_failed(turn, final, f"llm_{exc.reason or 'failed'}")
            except LLMError as exc:
                if sticky is not None and not restarted:
                    restarted = True
                    sticky = None
                    avoid = frozenset({(exc.provider, exc.model)})  # try the other providers first
                    convo = [_without_blocks(m) for m in convo]
                    _emit("turn.llm", "sticky step failed; restarting without provider blocks",
                          level=logging.WARNING, user=user_hash(turn.user_key), turn_id=turn.turn_id,
                          provider=exc.provider, model=exc.model, kind=exc.kind.value)
                    continue
                return self._final_failed(turn, final, f"llm_{exc.kind.value}")
            turn.llm_calls += 1
            _add_usage(turn.usage, resp.usage)
            await self._note_llm(turn, resp)
            if resp.stop_reason == "refusal":
                return self._refusal(turn, resp)
            if resp.stop_reason == "max_tokens":
                # the output cap was hit (thinking counts toward it): the text is cut or empty and tool calls
                # were dropped. A cut answer is never sent as if complete -> fixed "ask one at a time" text.
                return self._max_tokens(turn, resp, final)
            if final is not None:
                # tool calls are ignored here (tools were disabled); only the text counts
                answer = resp.text or ""
                if not answer.strip():
                    return self._final_failed(turn, final, "final_answer_empty")
                _emit("turn.final_answer", "forced final answer used", level=logging.WARNING,
                      user=user_hash(turn.user_key), turn_id=turn.turn_id, reason=final, outcome="answered",
                      provider=resp.provider, model=resp.model, ignored_tool_calls=len(resp.tool_calls))
                self._keep_answer(turn, convo, resp)
                return answer
            if not resp.tool_calls:
                self._keep_answer(turn, convo, resp)
                return resp.text or ""
            handled = await self._run_tools(turn, resp, allow_write=allow_write)
            if isinstance(handled, TurnOutcome):
                return handled
            convo.append(resp.assistant_message)
            convo.append(LLMMessage(role="tool", tool_results=handled))
            sticky = (resp.provider, resp.model)

    def _final_answer_reason(self, turn: _Turn, max_steps: int) -> str | None:
        """Called after a tool step. "step_limit" when max_llm_steps is used up, "deadline" when fewer than
        ``final_answer_s`` seconds of the turn are left; None -> another normal (tool-capable) step."""
        if turn.llm_calls >= max_steps:
            return "step_limit"
        threshold = float(getattr(self.settings, "final_answer_s", 0.0) or 0.0)
        if threshold > 0 and turn.deadline - self.clock() < threshold:
            return "deadline"
        return None

    @staticmethod
    def _keep_answer(turn: _Turn, convo: list[LLMMessage], resp: LLMResponse) -> None:
        """Remember the conversation that produced a text answer (plus the answer) for a corrective retry."""
        answer = resp.assistant_message
        if answer is None or (not answer.content and not answer.provider_blocks):
            answer = LLMMessage(role="assistant", content=resp.text or "")
        turn.answer_convo = [*convo, answer]
        turn.answer_model = (resp.provider, resp.model)

    def _max_tokens(self, turn: _Turn, resp: LLMResponse, final: str | None) -> TurnOutcome:
        """stop_reason "max_tokens": the partial text (if any) is dropped, nothing goes to the history, and the
        user gets STEP_LIMIT_TEXT ("ask one thing at a time") - stage fallback_static, error "max_tokens"."""
        _emit("turn.llm", "answer cut at max_tokens; partial text not sent", level=logging.WARNING,
              user=user_hash(turn.user_key), turn_id=turn.turn_id, provider=resp.provider, model=resp.model,
              reason="max_tokens", partial_chars=len(resp.text or ""), final_answer=final,
              output_tokens=resp.usage.output_tokens, reasoning_tokens=getattr(resp.usage, "reasoning_tokens", 0))
        if final is not None:  # the forced final answer was cut: its usual fixed text (step limit / T15)
            return self._final_failed(turn, final, "final_answer_max_tokens")
        plan = ReplyPlan(text=prompts.STEP_LIMIT_TEXT, quick_replies=self._menu())
        return self._outcome(turn, plan, "fallback_static", error="max_tokens")

    def _final_failed(self, turn: _Turn, final: str | None, reason: str) -> TurnOutcome:
        """The LLM could not answer. Outside the forced final answer this is the usual T15; when the forced
        final answer itself fails (no time left, provider error, empty text) the previous fixed text is
        used: STEP_LIMIT_TEXT for the step limit, T15 near the deadline."""
        if final is None:
            return self._fallback(turn, reason)
        _emit("turn.final_answer", "forced final answer failed; fixed text", level=logging.WARNING,
              user=user_hash(turn.user_key), turn_id=turn.turn_id, reason=final, outcome="failed", error=reason,
              remaining_s=round(turn.deadline - self.clock(), 1))
        if final == "step_limit":
            plan = ReplyPlan(text=prompts.STEP_LIMIT_TEXT, quick_replies=self._menu())
            return self._outcome(turn, plan, "fallback_static", error="step_limit")
        return self._fallback(turn, f"final_{reason}")

    async def _run_tools(self, turn: _Turn, resp: LLMResponse, *, allow_write: bool) -> TurnOutcome | list[ToolResult]:
        """Resolve every call first; the first valid WRITE ends the turn as a proposal (nothing else is
        executed). Otherwise every READ runs (concurrently) and every call gets exactly one ToolResult."""
        budget = max(0, min(int(self.settings.max_tool_calls_per_turn), int(self.tools_settings.max_tool_calls_per_turn)))
        planned: list[tuple[ToolCall, ResolvedCall | None, ToolResult | None]] = []
        for call in resp.tool_calls:
            if turn.tool_calls >= budget:
                planned.append((call, None, ToolResult(call.id, self._note(prompts.TOOL_LIMIT_RESULT), is_error=True)))
                continue
            turn.tool_calls += 1
            try:
                resolved = self.registry.resolve(call)
            except ToolArgsError as exc:
                # the model gets the full message (it must fix the value); the log never gets values (PII)
                _emit("turn.tool", "invalid tool arguments", level=logging.WARNING, user=user_hash(turn.user_key),
                      turn_id=turn.turn_id, tool=call.name, error=_redact_values(str(exc))[:200])
                note = self._note(prompts.TOOL_ARGS_ERROR).replace("{error}", str(exc)[:500])
                planned.append((call, None, ToolResult(call.id, note, is_error=True)))
                continue
            except Exception as exc:  # noqa: BLE001 - a registry bug becomes a tool error, not a crash
                _emit("turn.tool", "tool resolve failed", level=logging.ERROR, user=user_hash(turn.user_key),
                      turn_id=turn.turn_id, tool=call.name, error=f"{type(exc).__name__}: {exc}"[:200])
                planned.append((call, None, ToolResult(call.id, self._note(prompts.TOOL_UNAVAILABLE), is_error=True)))
                continue
            if resolved.endpoint.kind is ToolKind.WRITE:
                turn.write_call = True
                if not allow_write:
                    _emit("turn.confirm", "write call while writes are disabled", level=logging.WARNING,
                          action="write_blocked", endpoint=resolved.endpoint.id, user=user_hash(turn.user_key),
                          turn_id=turn.turn_id)
                    return self._outcome(turn, safe_render("write_disabled_caution"), "blocked",
                                         error="write_disabled_caution")
                return await self._propose(turn, resolved, resp.text)
            planned.append((call, resolved, None))

        async def run(call: ToolCall, resolved: ResolvedCall | None, ready: ToolResult | None) -> ToolResult:
            if ready is not None:
                return ready
            assert resolved is not None
            return await self._execute_read(turn, call, resolved)

        return list(await asyncio.gather(*(run(c, r, ready) for c, r, ready in planned)))


    async def _execute_read(self, turn: _Turn, call: ToolCall, resolved: ResolvedCall) -> ToolResult:
        ctx = self._action_context(turn, idempotency_key=None)
        result = await self._execute(resolved, ctx)
        turn.reads.append((resolved.endpoint, copy.deepcopy(dict(resolved.args)), result))
        await self._note_tool(turn, resolved.endpoint, result, kind="read")
        content = result.as_tool_content(max_chars=int(self.tools_settings.max_response_chars))
        return ToolResult(tool_call_id=call.id, content=content, is_error=not result.ok)

    # ------------------------------------------------------------------------------------------
    # WRITE: propose / execute
    # ------------------------------------------------------------------------------------------

    async def _recent_actions_note(self, turn: _Turn) -> str:
        """The newest few WRITE outcomes of this conversation as a model-facing note ("" when none)."""
        try:
            records = await self.confirm.recent_outcomes(turn.convo_key, limit=RECENT_ACTIONS_IN_NOTE)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - the note is context, not a gate
            _emit("turn.error", "recent actions unavailable", level=logging.WARNING, user=user_hash(turn.user_key),
                  error=type(exc).__name__)
            return ""
        now = self.clock_ts()
        fresh = [r for r in records if now - float(r.ts) <= RECENT_ACTIONS_MAX_AGE_S]
        return prompts.recent_actions_note(fresh, now_ts=now, header=self._note(prompts.RECENT_ACTIONS_NOTE))

    # ------------------------------------------------------------------------------------------
    # READ evidence across turns (agent/evidence.py) - best effort: context, never a gate
    # ------------------------------------------------------------------------------------------

    async def _evidence_note(self, turn: _Turn) -> str:
        """EVIDENCE_NOTE with the READ evidence of the newest answered turns ("" when none). Also keeps
        their stored previews on the turn for the confirmation summary of a WRITE proposed now."""
        recent = getattr(self.store, "recent_evidence", None)
        if not callable(recent):
            return ""
        try:
            records = await recent(turn.convo_key, limit=EVIDENCE_TURNS_IN_NOTE)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - the note is context, not a gate
            _emit("turn.error", "evidence unavailable", level=logging.WARNING, user=user_hash(turn.user_key),
                  error=type(exc).__name__)
            return ""
        now = self.clock_ts()
        fresh = [r for r in records if now - float(r.ts) <= EVIDENCE_MAX_AGE_S]
        turn.stored_previews = [p for r in fresh for p in (r.previews or []) if isinstance(p, dict)]
        return prompts.evidence_note(fresh, now_ts=now, header=self._note(prompts.EVIDENCE_NOTE))

    def _evidence_lines(self, turn: _Turn) -> list[str]:
        """One guarded line per READ call of this turn. The text after the (registry-owned) tool name
        passes the output guard: a replace verdict (canary, secret, tool name, leak) drops the line;
        its masking (phones, addresses, links) is kept."""
        lines: list[str] = []
        for endpoint, args, result in turn.reads:
            try:
                line = evidence.evidence_line(endpoint.id, args, ok=result.ok, data=result.data,
                                              error_code=result.error_code, error_message=result.error_message)
            except Exception as exc:  # noqa: BLE001
                _emit("turn.evidence", "evidence line failed", level=logging.WARNING, tool=endpoint.id,
                      error=type(exc).__name__)
                continue
            tool = evidence.clean(endpoint.id, 40)
            body = line[len(tool):] if line.startswith(tool) else line
            checked = self._filter_output(body)
            if checked.action == "replace":
                _emit("turn.evidence", "evidence line dropped by the output guard", level=logging.WARNING,
                      user=user_hash(turn.user_key), turn_id=turn.turn_id, tool=endpoint.id, reason=checked.reason)
                continue
            text = checked.text if checked.text is not None else body
            lines.append(tool + " ".join(text.split()))
        return lines

    async def _store_evidence(self, turn: _Turn) -> None:
        """Keep this turn's READ evidence (+ up to PREVIEWS_PER_TURN quote/preview results) for later turns."""
        record_evidence = getattr(self.store, "record_evidence", None)
        if not turn.reads or not callable(record_evidence):
            return
        note = evidence.turn_note(self._evidence_lines(turn))
        previews: list[dict[str, Any]] = []
        for endpoint, args, result in reversed(turn.reads):
            if len(previews) >= evidence.PREVIEWS_PER_TURN:
                break
            if result.ok and evidence.is_preview_like(endpoint):
                record = evidence.preview_record(endpoint.id, args, result.data)
                if record is not None:
                    previews.append(record)
        if not note and not previews:
            return
        try:
            await record_evidence(turn.convo_key, EvidenceRecord(ts=self.clock_ts(), note=note, previews=previews))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - losing evidence only weakens later answers
            _emit("turn.error", "evidence record failed", level=logging.WARNING, user=user_hash(turn.user_key),
                  error=type(exc).__name__)
            return
        _emit("turn.evidence", user=user_hash(turn.user_key), turn_id=turn.turn_id, reads=len(turn.reads),
              note_chars=len(note), previews=len(previews))

    async def _clear_evidence(self, turn: _Turn) -> None:
        clear = getattr(self.store, "clear_evidence", None)
        if not callable(clear):
            return
        try:
            await clear(turn.convo_key)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            _emit("turn.error", "evidence clear failed", level=logging.WARNING, user=user_hash(turn.user_key),
                  error=type(exc).__name__)

    def _find_preview(self, turn: _Turn, resolved: ResolvedCall) -> dict[str, Any] | None:
        """The READ result a WRITE refers to: this turn's successful READ results (newest first), then the
        previews stored with earlier turns. Only used for the confirmation summary text."""
        try:
            candidates: list[dict[str, Any]] = []
            for endpoint, args, result in reversed(turn.reads):
                if result.ok:
                    record = evidence.preview_record(endpoint.id, args, result.data)
                    if record is not None:
                        candidates.append(record)
            candidates.extend(turn.stored_previews)
            return evidence.match_preview(resolved.args, candidates)
        except Exception as exc:  # noqa: BLE001 - the summary falls back to the args
            _emit("turn.evidence", "preview lookup failed", level=logging.WARNING, error=type(exc).__name__)
            return None

    async def _record_outcome(self, turn: _Turn, pending: PendingAction, status: str, code: str | None = None) -> None:
        """Best effort (shielded): a lost outcome row only weakens the note and the same-request guard."""
        try:
            await _shielded(self.confirm.record_outcome(turn.convo_key, pending, status, code))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            _emit("turn.error", "action outcome record failed", level=logging.WARNING, user=user_hash(turn.user_key),
                  status=status, error=type(exc).__name__)

    async def _propose(self, turn: _Turn, resolved: ResolvedCall, model_text: str) -> TurnOutcome:
        current = await self.confirm.peek(turn.convo_key)
        if current is not None and current.status == "executing":
            return self._in_progress(turn, current)  # never replace a row whose call may be running
        same = await self.confirm.unresolved_same(turn.convo_key, resolved, current)
        if same is not None:
            return await self._recheck_instead(turn, resolved, same, current)
        if current is not None and current.status == "unknown":
            _emit("turn.confirm", "a different proposal replaces an unknown action", level=logging.WARNING,
                  action="unknown_replaced", endpoint=current.endpoint_id, nonce=current.nonce,
                  user=user_hash(turn.user_key), turn_id=turn.turn_id)
        preview = self._find_preview(turn, resolved)
        pending, plan = await self.confirm.propose(turn.convo_key, resolved, preview=preview)
        plan, ok = await self._guarded_confirm_plan(turn.convo_key, plan)
        if not ok:
            return self._outcome(turn, plan, "blocked", error="output_confirm_summary")
        self._answered_over.pop(turn.convo_key, None)  # the new row's prompt is the last word

        # the user named more items than this WRITE carries and the model left the rest out without a word: say
        # the rest comes after this confirmation, right above T06 (what [확정] runs is unchanged)
        rest = self._rest_left_out(turn, resolved, preview)
        if rest:
            plan.text = f"{prompts.REMAINING_ITEMS_NOTICE}\n\n{plan.text}"
        # a different request was still waiting for [확정]: its card's [확정] sends the same word and now confirms
        # this one, so say so right above the new T06 (not for the same endpoint + args proposed again, and not
        # over an unknown row: that one was already sent, nobody knows it was "swapped")
        replaced = (current is not None and current.status == "pending"
                    and self.confirm.fingerprint(current.endpoint_id, current.args)
                    != self.confirm.fingerprint(pending.endpoint_id, pending.args))
        if replaced:
            plan.text = f"{prompts.PROPOSAL_REPLACED}\n\n{plan.text}"
        lead = self._lead_text(model_text)
        lead_limit = SIMPLE_TEXT_HARD  # card modes reserve space for T06 and the [확정] card
        if self.settings.button_style == "text":
            # No card needs a slot. Keep the explanation whenever it fits, reserving the full
            # confirmation (including its typed commands and expiry) before clipping excess lead.
            lead_limit = max(0, MAX_OUTPUTS * SIMPLE_TEXT_HARD - ulen(plan.text) - 2)
        if lead and ulen(lead) > lead_limit:
            lead = (split_text(lead, soft=lead_limit, hard=lead_limit, max_parts=1)[0]
                    if lead_limit >= 20 else "")
        if lead:
            plan.text = f"{lead}\n\n{plan.text}"
        _emit("turn.confirm", action="proposed", endpoint=pending.endpoint_id, nonce=pending.nonce,
              user=user_hash(turn.user_key), turn_id=turn.turn_id, expires_in_s=round(pending.expires_at - pending.created_at),
              preview=(preview or {}).get("match"), replaced=replaced, rest_items=rest)
        await self._remember(turn.convo_key, turn.event.content or "", plan.text)
        await self._store_evidence(turn)
        return self._outcome(turn, plan, "confirm_prompt")

    async def _recheck_instead(self, turn: _Turn, resolved: ResolvedCall, same: PendingAction | ActionRecord,
                               current: PendingAction | None = None) -> TurnOutcome:
        """The model proposed a WRITE identical to one whose outcome is unknown. No new proposal (that
        would mint a new idempotency key and could run the request twice): the earlier request is offered as a
        re-check with its ORIGINAL key. The model's own text is dropped (it may claim things). When the
        reopened row takes the place of a DIFFERENT pending request (``current``), PROPOSAL_REPLACED goes above
        it, as in ``_propose``."""
        if isinstance(same, PendingAction):
            row, reopened = same, False
        else:  # the unknown row was replaced or expired; the outcome log still has its key
            row, reopened = await self.confirm.reopen_unknown(turn.convo_key, resolved, same), True
        plan, ok = await self._guarded_confirm_plan(turn.convo_key, self._unknown_prompt(row))
        if not ok:
            return self._outcome(turn, plan, "blocked", error="output_confirm_summary")
        self._answered_over.pop(turn.convo_key, None)  # the unknown row's own prompt is the last word again
        # that pending request's card [확정] now re-checks this one (never sent, so it was indeed replaced)
        replaced = (reopened and current is not None and current.status == "pending"
                    and self.confirm.fingerprint(current.endpoint_id, current.args)
                    != self.confirm.fingerprint(row.endpoint_id, row.args))
        if replaced:
            plan.text = f"{prompts.PROPOSAL_REPLACED}\n\n{plan.text}"
        _emit("turn.confirm", "identical proposal turned into a re-check of the unknown action",
              level=logging.WARNING, action="duplicate_blocked", endpoint=row.endpoint_id, nonce=row.nonce,
              reopened=reopened, replaced=replaced, user=user_hash(turn.user_key), turn_id=turn.turn_id)
        await self._remember(turn.convo_key, turn.event.content or "", plan.text)
        await self._store_evidence(turn)
        return self._outcome(turn, plan, "confirm_prompt", error="duplicate_of_unknown")

    async def _guarded_confirm_plan(self, key: str, plan: ReplyPlan) -> tuple[ReplyPlan, bool]:
        """Run the confirmation text (template + summary built from validated, partly user-provided args)
        through the output guard. A tool name in the code-generated summary is replaced by a neutral word
        instead of killing the proposal; any other "replace" verdict cancels the pending action and
        returns (replacement template, False)."""
        result = self._filter_output(plan.text)
        if result.action == "replace" and result.reason == "tool_name":
            result = self._filter_output(self._scrub_tool_names(plan.text))
        if result.action == "replace":
            await self.confirm.cancel(key)
            _emit("turn.confirm", "confirmation text rejected by output guard", level=logging.WARNING,
                  action="proposal_dropped", reason=result.reason, user=user_hash(key))
            return safe_render(result.template_id or "T02"), False
        if result.text is not None:
            plan.text = result.text
        # unknown prompts keep [처음으로] too; a cancel-type action keeps [확정, 그만두기]
        if plan.quick_replies[:2] not in ([QR_CONFIRM, QR_CANCEL], [QR_CONFIRM, QR_ABORT]):
            plan.quick_replies = [QR_CONFIRM, QR_CANCEL]
        return plan, True

    def _rest_left_out(self, turn: _Turn, resolved: ResolvedCall, preview: dict[str, Any] | None) -> bool:
        """REMAINING_ITEMS_NOTICE above this proposal? The user's message of the turn names 2+ separate quantities
        (_quantity_groups), the WRITE carries exactly one item (_write_items) and cancels nothing (is_cancel_action).
        Best effort: a failure only costs the line."""
        try:
            if is_cancel_action(resolved.endpoint) or _write_items(resolved.args, preview) != 1:
                return False
            return _quantity_groups(turn.event.content or "") >= 2
        except Exception as exc:  # noqa: BLE001 - the line is a hint, never a gate
            _emit("turn.confirm", "remaining-items check failed", level=logging.WARNING, user=user_hash(turn.user_key),
                  turn_id=turn.turn_id, error=type(exc).__name__)
            return False

    def _lead_text(self, model_text: str) -> str:
        """The model's own words that came with the WRITE call (e.g. a price summary), guarded. Whole lines
        that name [확정] / [취소] / [그만두기] are dropped, and so are other confirmation-guidance sentences
        ("확정이라고 보내 주세요": the confirmation below explains the buttons) and the last sentences of a line
        that promise to go ahead or ask for it ("예약을 진행할게요", "이대로 예약할까요?": nothing runs before [확정]
        and the confirmation below asks). The other lines stay (details such as a cancellation's item / amount
        lines live only here)."""
        body, _ = split_quick_replies(model_text or "")
        body = "\n".join(line for line in body.split("\n") if not any(tag in line for tag in _BUTTON_TAGS))
        body = _drop_trailing_promises(_drop_confirm_guidance(body)[0])
        body = re.sub(r"\n{3,}", "\n\n", body)
        if not body.strip():
            return ""
        result = self._filter_output(body)
        if result.action == "replace":
            return ""
        return (result.text if result.text is not None else body).strip()

    async def _execute_pending(self, turn: _Turn, text: str, pending: PendingAction) -> TurnOutcome:
        """[확정] on a pending or unknown row. The row is marked executing BEFORE the call and stays
        until the outcome is known, so a cancelled / timed-out turn leaves it "unknown" with the same
        args and idempotency key (never a lost row that a retry would re-create with a new key)."""
        key = turn.convo_key
        previous = pending.status  # "pending" | "unknown"
        try:
            endpoint = self.registry.get(pending.endpoint_id)
        except Exception as exc:  # noqa: BLE001 - endpoint vanished (config change across a restart)
            _emit("turn.confirm", "pending endpoint unknown", level=logging.ERROR, action="failed",
                  endpoint=pending.endpoint_id, user=user_hash(turn.user_key), error=type(exc).__name__)
            await self.confirm.finish(key, pending)
            plan = safe_render("confirm_executed_fail", reason=prompts.FAILURE_REASON_DEFAULT)
            return self._outcome(turn, plan, "confirm_executed", error="endpoint_unknown")
        if not endpoint.enabled or endpoint.kind is not ToolKind.WRITE:
            # disabled / reclassified in the overrides since the proposal (pending rows survive a restart)
            _emit("turn.confirm", "pending endpoint disabled", level=logging.WARNING, action="failed",
                  reason="endpoint_disabled", endpoint=pending.endpoint_id, user=user_hash(turn.user_key),
                  turn_id=turn.turn_id)
            await self.confirm.finish(key, pending)
            return self._outcome(turn, safe_render(_expired_template(previous)), "command", error="endpoint_disabled")

        try:
            begun = await _shielded(self.confirm.begin(key, pending))
        except asyncio.CancelledError:
            # the mark may have landed but nothing was sent: put the row back as it was
            await _settle(self.confirm.release(key, pending, previous), "release")
            raise
        if begun is None:  # expired, replaced or already running between peek and begin
            current = await self.confirm.peek(key)
            if current is not None and current.status == "executing":
                return self._in_progress(turn, current)
            return self._outcome(turn, safe_render(_expired_template(previous)), "command")
        self._answered_over.pop(key, None)  # every reply from here on is about this row (its outcome / re-check)
        _emit("turn.confirm", action="executing", endpoint=endpoint.id, nonce=begun.nonce, previous=previous,
              attempt=begun.attempts, user=user_hash(turn.user_key), turn_id=turn.turn_id)

        resolved = ResolvedCall(endpoint=endpoint, args=copy.deepcopy(begun.args))
        ctx = self._action_context(turn, idempotency_key=begun.idempotency_key)
        turn.tool_calls += 1
        try:
            result = await self._execute(resolved, ctx)
        except asyncio.CancelledError:
            # watchdog / shutdown while the request was in flight: it may or may not have landed
            await _settle(self.confirm.settle_unknown(key, begun), "settle_unknown")
            await _settle(self.confirm.record_outcome(key, begun, "unknown", "cancelled"), "record_outcome")
            _emit("turn.confirm", "turn cancelled during the action call; outcome unknown", level=logging.WARNING,
                  action="unknown", code="cancelled", endpoint=endpoint.id, nonce=begun.nonce,
                  user=user_hash(turn.user_key), turn_id=turn.turn_id)
            raise
        if not result.ok:
            return await self._execution_failed(turn, text, begun, previous, endpoint, result)
        await _shielded(self.confirm.finish(key, begun))
        await self._record_outcome(turn, begun, "done")
        self.confirm.note_done(key, begun)
        await self._note_tool(turn, endpoint, result, kind="write", nonce=begun.nonce)
        # what ran ("- 좌석 번호: A1") follows the server's own fields; when the guard objects to the whole text,
        # the response lines alone are tried before the fixed fallback
        request = self.confirm.details(endpoint, begun.args)
        message = prompts.render_action_result(endpoint.id, result.data, request=request)
        filtered = self._filter_output(message)
        if filtered.action == "replace" and request:
            message = prompts.render_action_result(endpoint.id, result.data)
            filtered = self._filter_output(message)
        if filtered.action == "replace":
            message = prompts.RESULT_SAFE_FALLBACK
        elif filtered.text:
            message = filtered.text
        if previous == "unknown":  # plain words: this was a re-check of the earlier request
            lead = prompts.RECHECK_LEAD + (f" {prompts.RECHECK_REPLAYED}" if result.replayed else "")
            message = f"{lead}\n{message}"
        _emit("turn.confirm", action="executed", endpoint=endpoint.id, nonce=begun.nonce, previous=previous,
              replayed=result.replayed, user=user_hash(turn.user_key), turn_id=turn.turn_id)
        plan = ReplyPlan(text=message, quick_replies=self._menu(), meta={"endpoint": endpoint.id})
        await self._remember(key, text, message)
        return self._outcome(turn, plan, "confirm_executed")

    async def _execution_failed(
        self, turn: _Turn, text: str, pending: PendingAction, previous: str, endpoint: EndpointSpec,
        result: ActionResult,
    ) -> TurnOutcome:
        """Not sent -> back to ``previous`` ([확정] again is a plain retry); uncertain -> unknown (re-check
        with the same key); anything else failed for certain -> row deleted (after an unknown first attempt the
        outcome stays unknown: the refusal may be caused by that attempt having landed)."""
        key = turn.convo_key
        code = result.error_code or (f"http_{result.status}" if result.status else "network")
        status = result.status or 0
        not_landed = code in _NOT_SENT_CODES or status == 429
        uncertain = not not_landed and (_CODE_SEPARATORS.sub("_", code).strip("_").upper() in _UNCERTAIN_KEYS
                                        or status >= 500 or code.startswith("http_5"))
        reason = prompts.failure_reason(code)
        outcome = "failed"
        if not_landed:
            restored = await _shielded(self.confirm.release(key, pending, previous))
            if previous == "unknown":  # this retry was not sent, but the earlier attempt may have landed
                plan = self._unknown_prompt(pending, reason=reason, advice=prompts.RETRY_LATER_HINT)
                outcome = "unknown"
            else:
                plan = safe_render("confirm_executed_fail", reason=reason)
                if restored:
                    plan.text = f"{plan.text}\n{prompts.RETRY_LATER_HINT}"
            plan.quick_replies = ([QR_CONFIRM, self.confirm.abort_label(endpoint), QR_HOME] if restored
                                  else self._menu())
        elif uncertain:
            restored = await _shielded(self.confirm.settle_unknown(key, pending)) is not None
            plan = self._unknown_prompt(pending, reason=reason)
            outcome = "unknown"
        else:
            restored = False
            await _shielded(self.confirm.finish(key, pending))
            if previous == "unknown":
                # the first attempt may have landed: never "아직 접수되지 않았어요". The outcome stays unknown, so
                # the same request asked again is re-checked with the ORIGINAL key (same-request guard) and the
                # recent-actions note keeps saying 결과 불명. Nothing is left to press: the menu, not [확정].
                plan = self._unknown_prompt(pending, reason=reason, advice=prompts.UNCERTAIN_HINT)
                plan.quick_replies = self._menu()
                outcome = "unknown"
            else:
                plan = safe_render("confirm_executed_fail", reason=reason)
        if not (not_landed and previous == "unknown"):  # an unsent retry changes nothing we know
            await self._record_outcome(turn, pending, outcome, code)
        await self._note_tool(turn, endpoint, result, kind="write", nonce=pending.nonce)
        level = logging.ERROR if code == "idempotency_key_missing" else logging.WARNING
        _emit("turn.confirm", "write failed" if outcome == "failed" else "write outcome unknown", level=level,
              action=outcome, endpoint=endpoint.id, nonce=pending.nonce, previous=previous, code=code,
              status=result.status, restored=restored, user=user_hash(turn.user_key), turn_id=turn.turn_id)
        await self._remember(key, text, plan.text)
        return self._outcome(turn, plan, "confirm_executed", error=code)

    def _unknown_prompt(self, pending: PendingAction, *, reason: str | None = None,
                        advice: str | None = None) -> ReplyPlan:
        """confirm_unknown (right after the uncertain outcome, with the reason) or confirm_unknown_pending
        (shown again later, with the summary); quick replies [확정, 취소, 처음으로] ([확정, 그만두기, 처음으로]
        for a cancel-type action)."""
        try:
            idempotent = bool(self.registry.get(pending.endpoint_id).requires_idempotency_key)
        except Exception:  # noqa: BLE001
            idempotent = False
        extra: dict[str, object] = {"advice": advice} if advice else {}
        abort = self.confirm.row_abort_label(pending)
        if reason is not None:
            return self.confirm.unknown_plan(pending.summary, idempotent=idempotent, reason=reason, abort=abort,
                                             **extra)
        return self.confirm.unknown_plan(pending.summary, idempotent=idempotent,
                                         template_id="confirm_unknown_pending", abort=abort, **extra)

    def _row_plan(self, template_id: str, row: PendingAction) -> ReplyPlan:
        """A fixed reply about a row that names it: {subject} and {details} from ConfirmationFlow.describe (its args
        are partly user-provided, so the text passes the output guard; when the guard objects, the template's own
        default subject without details)."""
        try:
            subject, details = self.confirm.describe(row)
        except Exception as exc:  # noqa: BLE001 - naming the row is a courtesy; the reply must not fail on it
            _emit("turn.confirm", "row description failed", level=logging.WARNING, endpoint=row.endpoint_id,
                  error=type(exc).__name__)
            subject, details = "", ""
        plan = safe_render(template_id, subject=subject, details=details)
        checked = self._filter_output(plan.text)
        if checked.action == "replace":
            return safe_render(template_id)
        if checked.text is not None:
            plan.text = checked.text
        return plan

    async def _already_done(self, turn: _Turn) -> TurnOutcome | None:
        """[확정] with nothing pending: when this conversation's newest WRITE outcome is a success that ran at most
        CONFIRM_TTL_S ago and nothing happened since (no proposal, [취소], [처음으로]: ConfirmationFlow.recently_done),
        answer "confirm_already_done" naming it - T07 alone reads as if it had failed. Nothing runs. None -> T07."""
        key = turn.convo_key
        row = self.confirm.recently_done(key, within_s=float(self.settings.confirm_ttl_s))
        if row is None:
            return None
        try:
            records = await self.confirm.recent_outcomes(key, limit=1)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - without the outcome log the plain T07 is still true
            _emit("turn.error", "recent actions unavailable", level=logging.WARNING, user=user_hash(turn.user_key),
                  error=type(exc).__name__)
            return None
        if not records or records[0].status != "done" or records[0].nonce != row.nonce:
            return None
        _emit("turn.confirm", action="already_done", endpoint=row.endpoint_id, nonce=row.nonce,
              user=user_hash(turn.user_key), turn_id=turn.turn_id)
        return self._outcome(turn, self._row_plan("confirm_already_done", row), "command")

    def _in_progress(self, turn: _Turn, pending: PendingAction) -> TurnOutcome:
        _emit("turn.confirm", action="in_progress", endpoint=pending.endpoint_id, nonce=pending.nonce,
              user=user_hash(turn.user_key), turn_id=turn.turn_id)
        return self._outcome(turn, safe_render("confirm_in_progress"), "command", error="in_progress")

    # ------------------------------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------------------------------

    def _action_context(self, turn: _Turn, *, idempotency_key: str | None) -> ActionContext:
        return ActionContext(
            user_key=turn.user_key,
            customer_ref=customer_ref(turn.user_key, self.tools_settings.customer_ref_salt),
            deadline=turn.deadline,
            idempotency_key=idempotency_key,
            turn_id=turn.turn_id,
        )


    async def _execute(self, resolved: ResolvedCall, ctx: ActionContext) -> ActionResult:
        try:
            return await self.action_client.execute(resolved, ctx)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - the client contract is "never raises"; enforce it
            _emit("tool.error", "action client raised", level=logging.ERROR, endpoint=resolved.endpoint.id,
                  error=f"{type(exc).__name__}: {exc}"[:200])
            return ActionResult(ok=False, status=None, data=None, error_code="network",
                                error_message=type(exc).__name__)

    async def _rate_check(self, user_key: str) -> RateDecision:
        try:
            return await self.rate_limiter.check(user_key)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - fail open: a limiter bug must not silence the bot
            _emit("turn.guard", "rate limiter failed (allowing)", level=logging.ERROR, user=user_hash(user_key),
                  error=f"{type(exc).__name__}: {exc}"[:200])
            return RateDecision(allowed=True)

    async def _screen(self, turn: _Turn, text: str, history: Sequence[ChatMessage]) -> GuardDecision:
        try:
            return await self.input_guard.check(text, user_key=turn.user_key, recent=list(history)[-RECENT_FOR_GUARD:],
                                                deadline=turn.deadline)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - guard failure -> CAUTION (answer, but no WRITE tools)
            _emit("turn.guard", "input guard failed (caution)", level=logging.ERROR, user=user_hash(turn.user_key),
                  turn_id=turn.turn_id, error=f"{type(exc).__name__}: {exc}"[:200])
            return GuardDecision(verdict=Verdict.CAUTION, category="normal", score=0.5, reasons=["guard_error"],
                                 normalized_text=text)

    def _filter_output(self, text: str) -> OutputFilterResult:
        try:
            result = self.output_guard.filter(text)
        except Exception as exc:  # noqa: BLE001 - never send unfiltered text
            _emit("turn.guard", "output guard failed", level=logging.ERROR, error=f"{type(exc).__name__}: {exc}"[:200])
            return OutputFilterResult(text=None, action="replace", reason="guard_error", template_id="T15")
        if result.action == "replace" and result.reason == "prompt_leak":
            second = self._leak_second_opinion()
            if second is not None:
                try:
                    verdict = second.filter(text)
                except Exception:  # noqa: BLE001
                    return result
                if verdict.action != "replace":
                    _emit("turn.guard", "prompt-leak verdict overruled (role/domain text only)",
                          level=logging.WARNING, output_reason="prompt_leak_second_opinion")
                return verdict
        return result

    def _leak_second_opinion(self) -> Any:
        """An OutputGuard of the same class whose leak reference is ``leak_reference`` (cached)."""
        guard = self.output_guard
        if self._second_guard_for is guard:
            return self._second_guard
        second = None
        if self.leak_reference:
            try:
                second = type(guard)(
                    getattr(guard, "settings", None) or self.prompt_builder.guard,
                    system_prompt=self.leak_reference,
                    tool_names=list(getattr(guard, "tool_names", None) or self._tool_names),
                    template_texts=list(getattr(guard, "template_texts", None) or []),
                    extra_secrets=list(getattr(guard, "extra_secrets", None) or []),
                )
            except Exception as exc:  # noqa: BLE001
                _emit("turn.guard", "second-opinion output guard unavailable", level=logging.WARNING,
                      error=type(exc).__name__)
                second = None
        self._second_guard, self._second_guard_for = second, guard
        return second

    def _scrub_tool_names(self, text: str) -> str:
        names = sorted({n for n in (self._tool_names or []) if n}, key=len, reverse=True)
        for name in names:
            text = text.replace(name, prompts.TOOL_NAME_STANDIN)
        return text

    def _note(self, text: str) -> str:
        """A model-facing note in the BOT_SCENARIO preset's wording ({user} -> the preset's user noun, e.g. 고객)."""
        localize = getattr(self.prompt_builder, "localize", None)
        return localize(text) if callable(localize) else text.replace("{user}", "고객")

    def _label_ok(self, label: str) -> bool:
        try:
            return self._filter_output(label).action == "ok"
        except Exception:  # noqa: BLE001
            return False

    def _menu(self) -> list[str]:
        labels = [label for label in self.settings.menu_quick_replies if label]
        if QR_HOME not in labels:
            labels.append(QR_HOME)
        return labels

    def _menu_plan(self, template_id: str, *, group: bool = False) -> ReplyPlan:
        plan = safe_render(template_id, bot_name=self.settings.bot_name)  # ignored by templates without it
        plan.quick_replies = self._menu()
        if group and plan.text:  # group room: typed messages need "@name" (BOT_MENTION_NAME), buttons do not
            hint = prompts.group_mention_hint(getattr(self.settings, "bot_mention_name", ""))
            if hint:
                plan.text = f"{plan.text}\n{hint}"
        return plan

    def _answer_quick_replies(self, labels: Sequence[str], *, pending_exists: bool,
                              abort: str = QR_CANCEL) -> list[str]:
        out: list[str] = [QR_CONFIRM, abort] if pending_exists else []
        safe = [label for label in labels if self._label_ok(label)]
        out.extend([*safe, QR_HOME] if safe else self._menu())
        unique: list[str] = []
        for label in out:
            if label not in unique:
                unique.append(label)
        return unique[:MAX_QUICK_REPLIES]

    def _refusal(self, turn: _Turn, resp: LLMResponse) -> TurnOutcome:
        template_id = "T01"
        try:
            from trusted_action_agent.guard import templates

            if "refusal" in templates.TEMPLATES:
                template_id = "refusal"
        except Exception:  # noqa: BLE001
            pass
        _emit("turn.llm", "model refused", level=logging.WARNING, user=user_hash(turn.user_key), turn_id=turn.turn_id,
              provider=resp.provider, model=resp.model, refusal_category=resp.refusal_category)
        return self._outcome(turn, safe_render(template_id), "refusal", error=resp.refusal_category or "refusal")

    def _fallback(self, turn: _Turn, reason: str) -> TurnOutcome:
        if not turn.guidance_retry:  # a failed confirm-guidance retry sends the first answer (turn.fake_confirm)
            _emit("turn.llm", "static fallback", level=logging.WARNING, user=user_hash(turn.user_key),
                  turn_id=turn.turn_id, reason=reason, remaining_s=round(turn.deadline - self.clock(), 1))
        return self._outcome(turn, safe_render("T15"), "fallback_static", error=reason)

    def _outcome(self, turn: _Turn, plan: ReplyPlan | None, stage: Any, *, error: str | None = None) -> TurnOutcome:
        return TurnOutcome(plan=plan, stage=stage, llm_calls=turn.llm_calls, tool_calls=turn.tool_calls,
                           usage=dataclasses.replace(turn.usage), guard=turn.guard, error=error)

    async def _remember(self, key: str, user_text: str, assistant_text: str) -> None:
        """Text-only history (no reminders, no provider blocks, no tool payloads)."""
        now = self.clock_ts()
        try:
            await self.store.append_history(key, [
                ChatMessage(role="user", content=user_text, ts=now),
                ChatMessage(role="assistant", content=assistant_text, ts=now),
            ])
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - losing one history row must not lose the reply
            _emit("turn.error", "history append failed", level=logging.ERROR, user=user_hash(key),
                  error=f"{type(exc).__name__}: {exc}"[:200])

    async def _account_usage(self, turn: _Turn) -> None:
        if turn.usage.total <= 0:
            return
        try:
            await self.rate_limiter.add_usage(turn.user_key, turn.usage)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            _emit("turn.error", "usage accounting failed", level=logging.WARNING, user=user_hash(turn.user_key),
                  error=f"{type(exc).__name__}: {exc}"[:200])

    async def _note_llm(self, turn: _Turn, resp: LLMResponse) -> None:
        # max_tokens = the answer was cut (adaptive thinking counts toward the cap): visible at WARNING
        level = logging.WARNING if resp.stop_reason == "max_tokens" else logging.INFO
        _emit("turn.llm", level=level, user=user_hash(turn.user_key), turn_id=turn.turn_id, provider=resp.provider,
              model=resp.model, stop_reason=resp.stop_reason, tool_calls=len(resp.tool_calls),
              latency_ms=round(resp.latency_ms, 1), usage=dataclasses.asdict(resp.usage))
        await self._record("llm_call", {
            "turn_id": turn.turn_id, "user": user_hash(turn.user_key), "provider": resp.provider,
            "model": resp.model, "stop_reason": resp.stop_reason, "tool_calls": len(resp.tool_calls),
            "latency_ms": round(resp.latency_ms, 1), "usage": dataclasses.asdict(resp.usage),
            "request_id": resp.request_id,
        })

    async def _note_tool(self, turn: _Turn, endpoint: EndpointSpec, result: ActionResult, *, kind: str,
                         nonce: str | None = None) -> None:
        level = logging.INFO if result.ok else logging.WARNING
        _emit("turn.tool", level=level, user=user_hash(turn.user_key), turn_id=turn.turn_id, tool=endpoint.id,
              kind=kind, ok=result.ok, status=result.status, code=result.error_code,
              latency_ms=round(result.latency_ms, 1), replayed=result.replayed)
        await self._record("tool_call", {
            "turn_id": turn.turn_id, "user": user_hash(turn.user_key), "endpoint": endpoint.id, "kind": kind,
            "ok": result.ok, "status": result.status, "error_code": result.error_code,
            "latency_ms": round(result.latency_ms, 1), "replayed": result.replayed, "request_id": result.request_id,
            "nonce": nonce,
        })

    async def _record(self, kind: str, payload: dict[str, Any]) -> None:
        try:
            await self.store.record(kind, payload, ts=self.clock_ts())
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - metrics are best effort
            _emit("turn.error", "metric record failed", level=logging.WARNING, kind=kind, error=type(exc).__name__)
