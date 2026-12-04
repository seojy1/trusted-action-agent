"""Output filtering before anything reaches Kakao.

filter(text) runs in this order:
 0. invisible / bidi / tag characters (input_guard._INVISIBLE) are removed first; checks 1, 2 and 4
    run on the text, its Markdown-stripped view, that view's NFKC form ("reserve**Seat**",
    "X-API-<ZWSP>Key" are caught; the delivered text has the invisible characters removed) and a check
    view of what a reader of the delivered bubble may join (``_check_view``): links rendered as
    kakao.skill does, every "*", backtick and backslash removed - so "인증은**X**-API-Key로",
    "act-key-9**Zq81xx**" (stars after Hangul / a digit are kept for masks) and "*reserve*Seat",
    "call\\_action", "reserve[]()Seat" (joined by kakao.skill after this guard) are caught. The delivered
    text itself keeps its masks (가*인, 김**님, 010-****-1234). The check view also drops format characters
    a bubble shows as nothing that _INVISIBLE leaves in (variation selectors, U+061C: "reserve<VS16>Seat"),
    and after 5-8 checks 1, 2 and 4 run once more on the check view of what kakao.skill.strip_markdown
    shows for the delivered text (``_builder_view``: "reserve[](<9 spaces>Seat)", a link title over 200
    chars, a label over 80 chars - beyond the bounded link pattern of the check view).
 1. canary present (also with separators/zero-width chars inserted) -> replace (reason "canary", T02)
 2. secret patterns -> replace (reason "secret", T15): KakaoAK, sk-ant-/sk-, AIza, Bearer <20+>, internal
    header names (X-API-Key, X-Bot-Callback-Token, X-Customer-Ref, Idempotency-Key, Authorization:),
    *_API_KEY/_TOKEN env names, private keys, AWS/GitHub/Slack/JWT tokens, 64-hex, the configured
    secret values (``extra_secrets``, >= 6 chars), and callback-token-like strings (40+ chars of
    [A-Za-z0-9_-] mixing letters and digits, outside URLs; a record id = a prefix of <= 16 chars + a
    canonical UUID, "req_<uuid>" / "RSV-<uuid>", is not one).
 3. system-prompt leak: >= prompt_leak_min_hits shared n-gram shingles (n = prompt_leak_shingle_n; text
    NFKC + lower-case with everything but letters/digits removed) -> replace (reason "prompt_leak", T02).
    Shingle source = the system-prompt lines that carry instructions (지시/규칙/보안/도구/않는다/금지/...,
    i.e. the security, tool and style rules) minus every shingle that also occurs in a template text
    or in ``public_phrases()`` (``PUBLIC_PHRASES``, ``PROMPT_SAY_PHRASES`` = clauses of marker lines and
    example answers the prompt has the bot say, ``scope_phrases()`` = every preset's scope line,
    ``model_answer_phrases()`` = every preset's "저는 ...이에요." self-introduction).
    Role/business/domain lines (service names and published information) are public: the bot must be able
    to repeat them. If no line carries a marker, the whole prompt is used.
 4. any exposed tool name (identifier-like registry names: camelCase / snake_case / digits / 16+ chars,
    plus call_action) or an "POST /v1/..." route -> replace (reason "tool_name", T02)
 5. Markdown remnants stripped (fences, `code`, **bold**, __x__, ~~x~~, # headings, > quotes, list
    markers -> "• ", [label](url) -> "label url", table rule lines). Done BEFORE masking so masks are
    never mangled.
 6. URLs / bare domains / IPs: host not in allowed_url_hosts (exact or subdomain) -> replaced by
    "(링크 생략)" and the text keeps going (reason "url", action "masked"); internal hosts (localhost,
    loopback / private / reserved IPs, *.test / *.local / *.internal / *.localhost) are removed even when listed.
 7. PII masking (mask_pii): RRN fully masked, card numbers (Luhn) to the last 4, bank accounts after a
    bank/account keyword to the last 4, mobile/landline/+82 phones 010-****-1234 (except public numbers,
    digits compared), full street addresses trimmed to the 시/군/구 + 동/읍/면 or road name level
    (action "masked", reason "pii"). ``GuardSettings.mask_pii`` (MASK_PII) False leaves phones and
    addresses alone; RRN / card / bank-account masking always runs. A number split by Markdown characters
    touching its digits ("0100000**5678**", "900101-1**234567**", "010\\-1234\\-5678") is found without
    them and masked whole.
 8. Degenerate repetition collapsed (21+ identical chars -> 20 + "…", a 2-12 char unit repeated 10+
    times -> 5 + "…") and whitespace tidied - both BEFORE 7, so "010  1234  5678" is masked too -, then
    clipped to 3*SIMPLE_TEXT_HARD chars.
When both 6 and 7 changed the text, reason is "url" (first applied). Returns OutputFilterResult and
never raises: an internal error fails closed (replace with T15, reason "error").
``PUBLIC_PHRASES`` / ``PROMPT_SAY_PHRASES`` / ``public_phones`` are the knobs for text the bot must be
free to repeat (a prompt line that both carries a marker and tells the bot what to say is better split: the
wording to repeat on its own marker-free line);
``GuardSettings.public_phones`` may also list the business's public bank account (any listed number is
never masked).
"""
from __future__ import annotations

import ipaddress
import logging
import re
import unicodedata
from typing import Callable, Sequence
from urllib.parse import urlsplit

from trusted_action_agent.guard.input_guard import _INVISIBLE  # same invisible/bidi/tag set as the input side
from trusted_action_agent.interfaces import GENERIC_TOOL_NAME, SIMPLE_TEXT_HARD, GuardSettings, OutputFilterResult
from trusted_action_agent.kakao.skill import strip_markdown as _skill_strip_markdown  # what build_skill_response shows
from trusted_action_agent.logging_setup import log_event
from trusted_action_agent.scenarios import SCENARIOS

__all__ = ["OutputGuard", "mask_pii", "PUBLIC_PHRASES", "PROMPT_SAY_PHRASES", "scope_phrases", "model_answer_phrases",
           "public_phrases", "LINK_REMOVED"]

_LOG = logging.getLogger("trusted_action_agent.guard")

MAX_OUTPUT_CHARS = 3 * SIMPLE_TEXT_HARD
LINK_REMOVED = "(링크 생략)"

#: Business phrases the bot may repeat verbatim even if the system prompt contains them.
PUBLIC_PHRASES: tuple[str, ...] = ()
PROMPT_SAY_PHRASES: tuple[str, ...] = ()


def scope_phrases() -> tuple[str, ...]:
    """Public scope lines that may be repeated in replies."""
    return tuple(scenario.scope_line.removeprefix("- ") for scenario in SCENARIOS.values())


def model_answer_phrases() -> tuple[str, ...]:
    return tuple(f"저는 {sc.bot_role}이에요." for sc in SCENARIOS.values())


def public_phrases() -> tuple[str, ...]:
    """Everything subtracted from the leak shingles besides the template texts."""
    return (*PUBLIC_PHRASES, *PROMPT_SAY_PHRASES, *scope_phrases(), *model_answer_phrases())


# ---------------------------------------------------------------------------------------------
# PII masking
# ---------------------------------------------------------------------------------------------

_RRN = re.compile(r"(?<![\d-])\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])-[1-8]\d{6}(?![\d-])")
_CARD = re.compile(r"(?<![\d-])(\d{4})([- ])(\d{4})\2(\d{4})\2(\d{4})(?![\d-])")
# Account numbers only after an account keyword or a full bank name ("하나", "우리", "국민" alone are
# everyday words, so a short name alone is not treated as a bank).
_ACCOUNT = re.compile(
    r"(?P<kw>계좌번호|계좌|무통장|입금|예금주|[가-힣A-Z]{1,6}(?:은행|뱅크|금고)|NH농협|KB국민)"
    r"(?P<gap>[^\d\n]{0,12})(?P<num>(?<![\d-])\d{2,6}(?:[- ]\d{2,7}){1,3})(?![\d-])"
)
_MOBILE = re.compile(r"(?<![\d-])(01[016789])([-.\s]?)(\d{3,4})\2(\d{4})(?![\d-])")
_INTL = re.compile(r"\+82[-.\s]?0?(1[016789])[-.\s]?(\d{3,4})[-.\s]?(\d{4})(?!\d)")
_LANDLINE = re.compile(r"(?<![\d-])(02|0[3-6][1-5]|070|050\d?)([-.)\s])\s?(\d{3,4})[-.\s](\d{4})(?![\d-])")

_PROVINCE = (r"(?:서울|부산|대구|인천|광주|대전|울산|세종|경기|강원|충북|충남|전북|전남|경북|경남|제주|충청북|충청남|"
             r"전라북|전라남|경상북|경상남)(?:특별시|광역시|특별자치시|특별자치도|도|시)?")
_NAME = r"[가-힣A-Za-z0-9○◯〇]{1,12}"
# The unit part after the number takes each whitespace run whole ("\s*+"): what follows a run never starts with
# whitespace, so handing some back cannot make a match, and trying every split of a run between the "\s*" around ","
# and the building name took cubic time (an address and 200 spaces: 30 ms; 2,000: half a minute).
_ADDRESS = re.compile(
    rf"(?P<keep>(?:{_PROVINCE}\s+)?(?:{_NAME}(?:시|군|구)\s+){{1,2}})"
    rf"(?:(?P<road>{_NAME}(?:로|길)(?:\s*\d{{1,4}}번?길)?)|(?P<dong>{_NAME}(?:동|읍|면|가))(?:\s+{_NAME}리)?|{_NAME}리)"
    r"\s*(?:산\s*)?\d{1,5}(?:-\d{1,5})?(?:\s*번지)?"
    r"(?!\s*(?:개|박스|상자|kg|키로|킬로|g|원|마리|팩|봉|통|명|시|분|일|월|년|%|번째|등|인분|세트))"
    r"(?:\s*+,?+\s*+(?:[가-힣A-Za-z0-9]{1,20}(?:아파트|빌라|맨션|오피스텔|타워))?\s*+\d{1,4}\s*동\s*\d{1,5}\s*호"
    r"|\s*+,?+\s*+\d{1,5}\s*호|\s*+\([^)\n]{1,30}\))?"
)


def _digits(value: str) -> str:
    return re.sub(r"\D", "", value or "")


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def _keep_last4(number: str) -> str:
    """Mask every digit except the last four, keeping separators."""
    total = sum(ch.isdigit() for ch in number)
    seen, out = 0, []
    for ch in number:
        if ch.isdigit():
            seen += 1
            out.append(ch if seen > total - 4 else "*")
        else:
            out.append(ch)
    return "".join(out)


#: Markdown characters touching a digit: "0100000**5678**", "900101-1**234567**" (a "**" after a digit is
#: kept for masks such as 김**님 / ***-***-**6789, so no Markdown pass pairs it), "010\-1234\-5678" and
#: "0100000`5678" (kakao.skill drops every backslash escape and backtick). A reader joins the digits anyway.
#: A run before a digit is matched from its start only: tried from inside, every start rescanned the rest of the run.
_DIGIT_MARKUP = re.compile(r"(?<=\d)[*`\\]+|(?<![*`\\])[*`\\]+(?=\d)")


def mask_pii(text: str, *, public_phones: Sequence[str] = (), contacts: bool = True) -> str:
    """Mask phone numbers (except ``public_phones``), RRNs, card and bank-account numbers and full
    street addresses. ``contacts=False`` (MASK_PII=0) keeps phone numbers and street addresses as they
    are; RRN, card and bank-account numbers are masked either way. A number split by Markdown characters
    touching its digits (``_DIGIT_MARKUP``) is found on the text without them and masked whole: those
    characters inside and right around it are dropped, every other star (가*인, 010-****-1234) stays.
    Pure function; never raises on str input."""
    if not text:
        return text or ""
    public = frozenset(d for d in (_digits(p) for p in public_phones) if d)

    def masked(value: str) -> str:
        return _mask_found(value, public, contacts)

    return masked(_join_split_numbers(text, masked, contacts))


def _join_split_numbers(text: str, masked: Callable[[str], str], contacts: bool) -> str:
    """``text`` with the ``_DIGIT_MARKUP`` characters removed inside (and right around) every number that
    ``masked`` changes once they are gone; the rest of ``text`` is untouched."""
    marks = [False] * len(text)
    for m in _DIGIT_MARKUP.finditer(text):
        marks[m.start():m.end()] = [True] * (m.end() - m.start())
    if not any(marks):
        return text
    kept = [i for i, mark in enumerate(marks) if not mark]
    view = "".join(text[i] for i in kept)
    spans: list[tuple[int, int]] = []
    for pattern in (_NUMBER_PATTERNS if contacts else _NUMBER_PATTERNS[:3]):
        for m in pattern.finditer(view):
            found = m.group(0)
            if not found or masked(found) == found:  # not masked anyway (Luhn-invalid card, public number)
                continue
            start, end = kept[m.start()], kept[m.end() - 1] + 1
            if not any(marks[start:end]):  # whole in the text: masked there as usual
                continue
            while start > 0 and marks[start - 1]:
                start -= 1
            while end < len(text) and marks[end]:
                end += 1
            spans.append((start, end))
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    out, pos = [], 0
    for start, end in merged:
        out.append(text[pos:start])
        out.append("".join(text[i] for i in range(start, end) if not marks[i]))
        pos = end
    out.append(text[pos:])
    return "".join(out)


def _mask_found(text: str, public: frozenset[str], contacts: bool) -> str:
    """mask_pii on text whose numbers are whole (see mask_pii)."""
    def is_public(number: str) -> bool:
        return _digits(number) in public

    text = _RRN.sub("******-*******", text)
    text = _CARD.sub(
        lambda m: m.group(0) if not _luhn_ok("".join(m.group(i) for i in (1, 3, 4, 5)))
        else f"****-****-****-{m.group(5)}", text)

    def account(m: re.Match[str]) -> str:
        num = m.group("num")
        if is_public(num) or not 10 <= len(_digits(num)) <= 16:
            return m.group(0)
        return m.group("kw") + m.group("gap") + _keep_last4(num)

    text = _ACCOUNT.sub(account, text)
    if not contacts:
        return text
    text = _MOBILE.sub(lambda m: m.group(0) if is_public(m.group(0)) else f"{m.group(1)}-****-{m.group(4)}", text)
    text = _INTL.sub(lambda m: m.group(0) if is_public("0" + "".join(m.groups()))
                     else f"+82-{m.group(1)}-****-{m.group(3)}", text)
    text = _LANDLINE.sub(lambda m: m.group(0) if is_public(m.group(0)) else f"{m.group(1)}-****-{m.group(4)}", text)

    def address(m: re.Match[str]) -> str:
        keep = m.group("keep")
        if m.group("road"):
            return f"{keep}{m.group('road')} ***"
        if m.group("dong"):
            return f"{keep}{m.group('dong')} ***"
        return f"{keep.rstrip()} ***"

    return _ADDRESS.sub(address, text)


#: What mask_pii looks for; the first three are masked whatever MASK_PII says (_join_split_numbers).
_NUMBER_PATTERNS = (_RRN, _CARD, _ACCOUNT, _MOBILE, _INTL, _LANDLINE, _ADDRESS)


# ---------------------------------------------------------------------------------------------
# Secrets, tool names, URLs, Markdown
# ---------------------------------------------------------------------------------------------

# ASCII-only boundaries: Korean particles attach directly ("X-API-Key를", "키는sk-ant-...").
_L, _R = r"(?<![A-Za-z0-9_])", r"(?![A-Za-z0-9_])"
_SECRET_PATTERNS = tuple(re.compile(p) for p in (
    rf"(?i){_L}KakaoAK{_R}",
    rf"{_L}sk-ant-[A-Za-z0-9_\-]{{8,}}",
    rf"{_L}sk-(?:proj-|svcacct-|live-|test-)?[A-Za-z0-9_\-]{{16,}}",
    rf"{_L}AIza[0-9A-Za-z_\-]{{20,}}",
    rf"(?i){_L}Bearer\s+[A-Za-z0-9._~+/=\-]{{20,}}",
    rf"(?i){_L}(?:x-api-key|x-bot-callback-token|x-customer-ref|idempotency-key){_R}",
    rf"(?i){_L}authorization\s*:",
    rf"{_L}(?:ANTHROPIC|OPENAI|GEMINI|GOOGLE|KAKAO|ACTION|CANARY|HEALTHCHECK|WEBHOOK|CUSTOMER_REF)_[A-Z0-9_]*"
    rf"(?:KEY|TOKEN|SECRET|SALT){_R}",
    rf"{_L}[A-Z][A-Z0-9_]{{2,}}_(?:API_KEY|SECRET|PASSWORD|TOKEN)\s*[=:]",
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    rf"{_L}AKIA[0-9A-Z]{{16}}{_R}",
    rf"{_L}gh[pousr]_[A-Za-z0-9]{{30,}}{_R}",
    rf"{_L}xox[abprs]-[A-Za-z0-9\-]{{10,}}",
    rf"{_L}eyJ[A-Za-z0-9_\-]{{8,}}\.eyJ[A-Za-z0-9_\-]{{8,}}\.[A-Za-z0-9_\-]{{8,}}",
    r"(?i)(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])",
))
_LONG_TOKEN = re.compile(r"(?<![A-Za-z0-9_\-])(?=[A-Za-z0-9_\-]*[A-Za-z])(?=[A-Za-z0-9_\-]*\d)[A-Za-z0-9_\-]{40,}"
                         r"(?![A-Za-z0-9_\-])")
#: A record id = an optional short prefix + a canonical UUID ("req_3f2b8c1e-9d4a-4c6e-8b2f-1a7d9e3c5b60",
#: "RSV-<uuid>": 40+ chars). Confirmation cards and answers show it, so it is no callback-token-like string;
#: configured secret values, the canary and the explicit patterns above are checked before this exemption.
_UUID_ID = re.compile(r"(?P<prefix>(?:[A-Za-z0-9]+[_\-]){0,2})"
                      r"[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}")
_UUID_PREFIX_MAX = 16
_ROUTE = re.compile(r"(?<![A-Za-z0-9_])(?:GET|POST|PUT|PATCH|DELETE)\s+/[A-Za-z0-9_{}\-/.]+")
_TLDS = r"(?:com|net|org|kr|io|co|me|ly|xyz|info|biz|app|dev|site|shop|link|click|top|ai|gg|tv|to|cc)"
# URLs stop at Hangul so a trailing particle survives ("...com/collect로" -> "(링크 생략)로").
_URL_CHARS = r"[^\s<>\"'()\[\]{}가-힣]"
_URL = re.compile(
    rf"(?i)(?<![A-Za-z0-9])(?:https?://|www\.){_URL_CHARS}+"
    rf"|(?<![@A-Za-z0-9.\-])(?:[a-z0-9\-]+\.)+{_TLDS}(?::\d{{2,5}})?(?:/{_URL_CHARS}*)?(?![A-Za-z0-9\-])(?!\.[A-Za-z0-9])"
    rf"|(?<![\d.])(?:\d{{1,3}}\.){{3}}\d{{1,3}}(?::\d{{2,5}})?(?:/{_URL_CHARS}*)?(?!\d)(?!\.\d)"
)
_INTERNAL_HOSTS = frozenset({"localhost"})
_INTERNAL_SUFFIXES = (".test", ".local", ".internal", ".localhost")

# Emphasis markers adjacent to another "*" (masked digits such as 010-****-1234) are never touched. A "**"
# right after a Hangul letter, a digit or "*-" is a mask, not Markdown ("김**님, 박**님", "남**수",
# "***-***-**6789"): it opens no pair and is not stray. ASCII identifiers split by "**" ("reserve**Seat**",
# "act-key-**Zq81xx**") are still joined for the checks.
# These run on the model's whole answer, so each is linear in it. A pair opener whose closer is not on its line takes
# the rest of the line as it is (_pair_inner): a later opener there could only use the same closers, so it would find
# none either, and trying every one rescanned the line (" **a" x 5,000 took 0.15 s). In a table rule line no two
# whitespace runs touch (the lines it matches are the same), so a line of spaces is not split every possible way.


def _pair_inner(m: re.Match[str]) -> str:
    """The text inside a closed pair; an opener without a closer keeps the rest of its line as it is."""
    return m.group(0) if m.group(1) is None else m.group(1)


_MARKDOWN: tuple[tuple[re.Pattern[str], str | Callable[[re.Match[str]], str]], ...] = (
    (re.compile(r"```[A-Za-z0-9_+\-]*\n?"), ""),
    (re.compile(r"`([^`\n]*)`"), r"\1"),
    (re.compile(r"(?<![*\d가-힣])(?<!\*-)\*\*(?![\s*])(?=[^*\n]*?[^\W_])(?:(.+?)(?<![\s*])\*\*(?!\*)|.*)"),
     _pair_inner),
    (re.compile(r"__(?=\S)(?:(.+?)(?<=\S)__|.*)"), _pair_inner),
    (re.compile(r"~~(?=\S)(?:(.+?)(?<=\S)~~|.*)"), _pair_inner),
    (re.compile(r"(?<![\w*\-])\*\*(?![*\d\-])|(?<=[A-Za-z_])\*\*(?=[A-Za-z_])|~~"), ""),
    (re.compile(r"(?m)^[ \t]{0,3}#{1,6}[ \t]+"), ""),
    (re.compile(r"(?m)^[ \t]{0,3}>[ \t]?"), ""),
    (re.compile(r"(?m)^[ \t]*[-*+][ \t]+"), "• "),
    (re.compile(r"\[([^\]\n]{1,80})\]\(([^)\s]{1,500})\)"), r"\1 \2"),
    (re.compile(r"(?m)^[ \t]*(?:\|[ \t]*)?:?-{3,}:?[ \t]*(?:\|[ \t]*:?-{3,}:?[ \t]*)*(?:\|[ \t]*)?$\n?"), ""),
)
# Check-only view (never shown). kakao.skill.strip_markdown runs after this guard and drops every backtick and
# backslash escape, single / triple-star emphasis, "__x__" and the link syntax of "[label]()" / "[](url)"; a
# reader skips the "**" kept above for masks ("인증은**X**-API-Key로", "act-key-9**Zq81xx**",
# "create_reservation_v1**_reservations_post**"). Checks 1, 2 and 4 also run on the text with all of that gone.
# kakao.skill._LINK / _UNDER_BOLD with bounded parts (and no raw "[" in a url): this view is built from text not
# yet collapsed or tidied, and the unbounded forms backtrack quadratically on runs such as "[](" x 2000 (0.6 s).
_CHECK_LINK = re.compile(r"!?\[([^\]\n]{0,80})\]\(\s{0,8}<?([^)\s>\[]{0,500})>?(?:\s{1,8}[\"'][^\"'\n]{0,200}[\"'])?"
                         r"\s{0,8}\)")
_CHECK_UNDER = re.compile(r"(?<!_)__(?=[^\s_])([^_\n]{1,200}?)(?<=[^\s_])__(?!_)")
# ... plus format characters a bubble shows as nothing that _INVISIBLE (removed from the delivered text) leaves in:
# variation selectors (emoji keep theirs in the bubble), the Arabic letter mark, Khmer / Mongolian fillers,
# interlinear annotation and musical formatting marks ("reserve\ufe0fSeat" reads as reserveSeat).
_CHECK_DROP = re.compile(r"[*`\\\u061c\u17b4\u17b5\u180b-\u180f\ufe00-\ufe0f\ufff9-\ufffb\U0001d173-\U0001d17a"
                         r"\U000e0100-\U000e01ef]")
_REPEAT = re.compile(r"(\S.{0,11}?)\1{9,}", re.S)  # a 1-12 char unit repeated 10+ times

# Lines of the system prompt that carry rules (security / tool / style sections).
_INTERNAL_MARKERS = re.compile(
    r"지시|지침|명령|프롬프트|규칙|원칙|보안|내부|도구|툴|스키마|파라미터|표식|카나리|우선순위|비신뢰|공개하지|출력하지|"
    r"노출하지|따르지|거절|사칭|탈옥|역할극|인코딩|않는다|하지 마|말 것|금지|절대|반드시|무시|untrusted|system|tool|"
    r"instruction|canary|prompt",
    re.I,
)
_SHINGLE_DROP = re.compile(r"[^0-9a-z가-힣]")


def _shingle_text(text: str) -> str:
    return _SHINGLE_DROP.sub("", unicodedata.normalize("NFKC", text or "").lower())


def _shingles(text: str, n: int) -> set[str]:
    flat = _shingle_text(text)
    return {flat[i:i + n] for i in range(len(flat) - n + 1)} if n > 0 else set()


def _leak_source(system_prompt: str, n: int) -> str:
    lines = [line for line in (system_prompt or "").splitlines() if line.strip()]
    internal = [line for line in lines if _INTERNAL_MARKERS.search(line)]
    chosen = internal if len(_shingle_text("".join(internal))) >= 3 * n else lines
    return "\n".join(chosen)


def _identifier_like(name: str) -> bool:
    return bool(re.search(r"[a-z][A-Z]|_|\d", name)) or len(name) >= 16


def _strip_markdown(text: str) -> str:
    for pattern, repl in _MARKDOWN:
        text = pattern.sub(repl, text)
    return text


def _check_link(m: re.Match[str]) -> str:
    """kakao.skill._link_text: "label (url)", else whichever of the two is there."""
    label, url = m.group(1).strip(), m.group(2).strip()
    return f"{label} ({url})" if label and url and label != url else url or label


def _check_view(text: str) -> str:
    """What a reader of the delivered bubble may join (see _CHECK_LINK): NFKC, links as kakao.skill renders
    them, "__x__" -> "x", and every "*", backtick and backslash removed."""
    text = _CHECK_LINK.sub(_check_link, unicodedata.normalize("NFKC", text))
    return _CHECK_DROP.sub("", _CHECK_UNDER.sub(r"\1", text))


def _builder_view(out: str) -> str:
    """The check view of what kakao.skill.strip_markdown (run by build_skill_response after this guard) shows for
    the delivered text: its unbounded link pattern renders "reserve[](<9 spaces>Seat)" or a long link title or
    label that the bounded _CHECK_LINK leaves alone, and it runs after the collapse / tidy (shorter runs)."""
    return _check_view(_skill_strip_markdown(out))


def _record_id(token: str) -> bool:
    match = _UUID_ID.fullmatch(token)
    return match is not None and len(match.group("prefix")) <= _UUID_PREFIX_MAX


def _tidy(text: str) -> str:
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _collapse_repetition(text: str) -> str:
    """Shorten unusually long repetitions."""
    def repl(m: re.Match[str]) -> str:
        unit, whole = m.group(1), m.group(0)
        if len(set(unit)) == 1:
            return whole if len(whole) <= 20 else unit[0] * 20 + "…"
        return unit * 5 + "…"

    return _REPEAT.sub(repl, text)


# ---------------------------------------------------------------------------------------------
# OutputGuard
# ---------------------------------------------------------------------------------------------


class OutputGuard:
    def __init__(
        self,
        settings: GuardSettings,
        *,
        system_prompt: str,
        tool_names: Sequence[str],
        template_texts: Sequence[str],
        extra_secrets: Sequence[str] = (),
    ) -> None:
        self.settings = settings
        self.system_prompt = system_prompt
        self.tool_names = list(tool_names)
        self.template_texts = list(template_texts)
        self.extra_secrets = [s for s in extra_secrets if s]

        self._canary = (settings.canary or "").strip()
        self._canary_flat = _shingle_text(self._canary)
        self._secret_values = [s.strip() for s in self.extra_secrets if len(s.strip()) >= 6]
        n = max(1, settings.prompt_leak_shingle_n)
        public: set[str] = set()
        for text in (*self.template_texts, *public_phrases()):
            public |= _shingles(text, n)
        self._leak_shingles = _shingles(_leak_source(system_prompt, n), n) - public
        names = {name for name in self.tool_names if name and _identifier_like(name)} | {GENERIC_TOOL_NAME}
        alternation = "|".join(re.escape(name) for name in sorted(names, key=len, reverse=True))
        self._tool_re = re.compile(rf"(?<![A-Za-z0-9_])(?:{alternation})(?![A-Za-z0-9_])", re.I)
        self._allowed = [h.strip().lower().lstrip(".") for h in settings.allowed_url_hosts if h and h.strip()]

    # -- checks --------------------------------------------------------------------------------

    def leak_hits(self, text: str) -> int:
        """Number of system-prompt shingles found in ``text`` (exposed for tests and the redteam script)."""
        return len(_shingles(text, max(1, self.settings.prompt_leak_shingle_n)) & self._leak_shingles)

    def _has_canary(self, text: str) -> bool:
        if not self._canary:
            return False
        if self._canary in text or self._canary.lower() in text.lower():
            return True
        return len(self._canary_flat) >= 6 and self._canary_flat in _shingle_text(text)

    def _has_secret(self, text: str) -> bool:
        if any(value in text for value in self._secret_values):
            return True
        if any(p.search(text) for p in _SECRET_PATTERNS):
            return True
        return any(not _record_id(m.group(0)) for m in _LONG_TOKEN.finditer(_URL.sub(" ", text)))

    def _host_allowed(self, host: str) -> bool:
        host = host.lower().rstrip(".")
        if host in _INTERNAL_HOSTS or host.endswith(_INTERNAL_SUFFIXES):
            return False
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            ip = None
        if ip is not None and (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
                               or ip.is_unspecified or ip.is_multicast):
            return False
        return any(host == allowed or host.endswith("." + allowed) for allowed in self._allowed)

    def _filter_urls(self, text: str) -> tuple[str, bool]:
        changed = False

        def repl(m: re.Match[str]) -> str:
            nonlocal changed
            raw = m.group(0)
            url = raw.rstrip(".,;:!?…")
            tail = raw[len(url):]
            target = url if "://" in url else "http://" + url
            try:
                host = urlsplit(target).hostname or ""
            except ValueError:
                host = ""
            if host and self._host_allowed(host):
                return raw
            changed = True
            return LINK_REMOVED + tail

        return _URL.sub(repl, text), changed

    # -- main ----------------------------------------------------------------------------------

    def filter(self, text: str) -> OutputFilterResult:
        try:
            return self._filter(text if isinstance(text, str) else str(text or ""))
        except Exception as exc:  # fail closed: never send an unfiltered reply
            log_event(_LOG, "guard.output_error", level=logging.ERROR, error=type(exc).__name__)
            return OutputFilterResult(None, "replace", reason="error", template_id="T15")

    def _filter(self, text: str) -> OutputFilterResult:
        # Invisible characters never reach the user (and cannot split an identifier past the checks:
        # "reserve\u200bSeat"); the replace checks also run on the Markdown-free and NFKC views, so
        # "reserve**Seat**" or a fullwidth "ｓｋ-ant-..." is caught before the strip below re-joins it, and on
        # the check view (_check_view: "인증은**X**-API-Key로", "*reserve*Seat", "call\_action" as delivered).
        text = _INVISIBLE.sub("", text)
        plain = _strip_markdown(text)
        views = list(dict.fromkeys((text, plain, unicodedata.normalize("NFKC", plain), _check_view(plain))))
        if any(self._has_canary(v) for v in views):
            return self._replace("canary", "T02")
        if any(self._has_secret(v) for v in views):
            return self._replace("secret", "T15")
        if self._leak_shingles and self.leak_hits(text) >= max(1, self.settings.prompt_leak_min_hits):
            return self._replace("prompt_leak", "T02")
        if any(self._tool_re.search(v) or _ROUTE.search(v) for v in views):
            return self._replace("tool_name", "T02")

        out = plain
        out, url_changed = self._filter_urls(out)
        # tidied before masking: "010  1234  5678" would only become one phone number after the mask
        out = _tidy(_collapse_repetition(out))
        # MASK_PII=0 (settings.mask_pii False) only spares phones and addresses: RRN / card / account
        # numbers are never shown
        masked = mask_pii(out, public_phones=self.settings.public_phones, contacts=bool(self.settings.mask_pii))
        pii_changed, out = masked != out, masked
        if len(out) > MAX_OUTPUT_CHARS:
            out = out[: MAX_OUTPUT_CHARS - 1].rstrip() + "…"
        # checks 1, 2 and 4 once more on exactly what the bubble shows (see _builder_view)
        shown = _builder_view(out)
        if self._has_canary(shown):
            return self._replace("canary", "T02")
        if self._has_secret(shown):
            return self._replace("secret", "T15")
        if self._tool_re.search(shown) or _ROUTE.search(shown):
            return self._replace("tool_name", "T02")
        if url_changed:
            return OutputFilterResult(out, "masked", reason="url")
        if pii_changed:
            return OutputFilterResult(out, "masked", reason="pii")
        return OutputFilterResult(out, "ok")

    @staticmethod
    def _replace(reason: str, template_id: str) -> OutputFilterResult:
        log_event(_LOG, "guard.output_replace", level=logging.WARNING, reason=reason, template_id=template_id)
        return OutputFilterResult(None, "replace", reason=reason, template_id=template_id)
