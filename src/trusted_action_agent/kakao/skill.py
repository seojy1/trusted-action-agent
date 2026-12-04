"""SkillResponse v2.0 builder with every Kakao limit enforced.

Card helpers return WRAPPED components, e.g. ``{"textCard": {...}}``, ready for ``ReplyPlan.cards``
or ``carousel()``. Limits: see the interfaces constants (Kakao skill response reference).

Design notes
- Lengths are counted in UTF-16 code units (``ulen``): Kakao's backend is Java, where an emoji outside
  the BMP counts as 2. For Korean text this is the same as ``len``.
- Labels (quick replies, message buttons, list-item titles) are routing keys: they are clipped WITHOUT
  "…" and label == messageText. Display text (card titles, descriptions) is clipped with "…".
- SimpleText length: Kakao accepts up to 1,000 chars per bubble but shows only the first 500 and folds
  the rest behind "전체 보기" (SIMPLE_TEXT_FOLD). The agent caps a bubble at SIMPLE_TEXT_HARD (500), so
  no bubble is ever folded; the validator checks the same cap.
- ``split_text`` keeps every bubble <= ``soft`` (SIMPLE_TEXT_SOFT, 480) whenever the text fits in
  ``max_parts`` bubbles. Otherwise the LAST bubble absorbs the overflow up to ``hard``; when that bubble
  would go past ``fold``, bubbles of up to ``fold`` are tried first. If that is still not enough, every
  bubble grows up to ``hard``. Only beyond that is the tail clipped with OVERFLOW_MARKER, so text is never
  cut without a visible marker.
- ``build_skill_response`` repairs what it safely can (clipping, a missing card button -> [처음으로])
  and turns cards it cannot repair into text (logged), so card content is never silently lost.
- Button cards (``plan.meta["button_cards"]``, filled by agent.handler.attach_buttons from BUTTON_STYLE):
  textCards whose message buttons carry the quick-reply labels, because KakaoTalk 1:1 channel chat
  may omit ``template.quickReplies``, while textCard ``message`` buttons render and
  send their messageText as a normal utterance. They go AFTER the text and only into output slots the
  text does not need: a required group ([확정][취소]) may make the text use fewer, longer bubbles (never
  clipped); an optional group (menu / [QR: ...]) only takes slots left free while every text bubble
  stays <= SIMPLE_TEXT_SOFT, or <= SIMPLE_TEXT_FOLD when only that frees a slot (a long answer would
  otherwise lose every visible button in 1:1 chat, where quick replies are not rendered). With no slot
  even then, its labels (without 처음으로) are added as one typeable "[라벨] [라벨]" line at the end of the
  last text bubble, as ``plain_fallback`` does: as many labels as still fit in that bubble
  (<= SIMPLE_TEXT_HARD). Buttons are dropped before text, least important first (처음으로 first, then
  from the end).
  A 처음으로 that alone would open one more card (4 labels -> 3+1) is left off the cards: every card repeats
  a title and an instruction line, and 처음으로 can be typed (it stays in the quick replies).
"""
from __future__ import annotations

import bisect
import json
import logging
import re
from typing import Any, Literal, Sequence

from trusted_action_agent.interfaces import (
    BASIC_CARD_DESC_MAX,
    BUTTON_LABEL_MAX,
    BUTTON_LABEL_MAX_H2,
    CARD_TITLE_MAX,
    CAROUSEL_ITEMS_MAX,
    CAROUSEL_LIST_ITEMS_MAX,
    JSON,
    LIST_CARD_ITEMS_MAX,
    LIST_CARD_ITEMS_MAX_CAROUSEL,
    MAX_OUTPUTS,
    MAX_QUICK_REPLIES,
    QR_HOME,
    QUICK_REPLY_LABEL_MAX,
    SIMPLE_TEXT_HARD,
    SIMPLE_TEXT_SOFT,
    TEXT_CARD_DESC_MAX,
    TEXT_CARD_DESC_MAX_CAROUSEL,
    ReplyPlan,
)
from trusted_action_agent.logging_setup import log_event

__all__ = [
    "strip_markdown", "split_text", "quick_replies", "button_message", "button_link", "text_card",
    "basic_card", "list_card", "carousel", "simple_text", "build_skill_response",
    "validate_skill_response", "plain_fallback", "ulen", "EMPTY_TEXT", "OVERFLOW_MARKER",
    "MAX_PAYLOAD_BYTES", "BUTTON_STYLES", "button_cards", "SIMPLE_TEXT_FOLD",
]

_logger = logging.getLogger("trusted_action_agent.kakao.skill")

EMPTY_TEXT = "(빈 응답)"
#: plan.meta["button_style"] (env BUTTON_STYLE): card = textCard buttons only, quick = template.quickReplies
#: only, both = textCard buttons AND quickReplies, text = SimpleText bubbles only (choices are typed; the
#: config default).
BUTTON_STYLES: tuple[str, ...] = ("card", "quick", "both", "text")
_BUTTONS_PER_CARD = 3  # vertical textCard
#: Kakao shows a SimpleText whole up to 500 chars and folds the rest behind "전체 보기" (it accepts 1,000).
SIMPLE_TEXT_FOLD = 500
OVERFLOW_MARKER = "…(이하 생략)"
MAX_PAYLOAD_BYTES = 30_000
# Not documented by Kakao: a list-item description shows about two lines on mobile (draft choice).
LIST_ITEM_DESC_MAX = 60
SIMPLE_IMAGE_ALT_MAX = 50
COMMERCE_TITLE_MAX, COMMERCE_DESC_MAX = 30, 40
ITEM_CARD_ITEMS_MAX, ITEM_CARD_ITEMS_MAX_CAROUSEL = 10, 5
ITEM_CARD_TEXT_MAX, ITEM_CARD_TEXT_MAX_CAROUSEL = 200, 100
ITEM_TITLE_MAX, SUMMARY_TITLE_MAX, SUMMARY_DESC_MAX = 6, 6, 14

COMPONENT_KINDS = frozenset(
    {"simpleText", "simpleImage", "textCard", "basicCard", "commerceCard", "listCard", "itemCard", "carousel"}
)
CAROUSEL_KINDS = frozenset({"textCard", "basicCard", "listCard", "itemCard", "commerceCard"})
CAROUSEL_HEADER_REQUIRED = frozenset({"basicCard", "commerceCard", "itemCard"})  # textCard/listCard: no header
BUTTON_ACTIONS = frozenset(
    {"message", "webLink", "phone", "share", "operator", "invite", "mention", "inviteMember", "settings", "guide"}
)
_HTTP_URL = re.compile(r"https?://\S+")


def _emit(event: str, msg: str = "", *, level: int = logging.INFO, **fields: Any) -> None:
    """``log_event``; if it fails, the same record shape via plain logging.
    Logging must never break the reply path."""
    try:
        log_event(_logger, event, msg, level=level, **fields)
    except Exception:
        _logger.log(level, msg or event, extra={"event": event, "fields": fields})


# ---------------------------------------------------------------------------------------------
# length helpers
# ---------------------------------------------------------------------------------------------


def ulen(text: str) -> int:
    """Length in UTF-16 code units (what a Java backend counts)."""
    return len(text.encode("utf-16-le")) // 2


def _cut(text: str, limit: int) -> str:
    """Longest prefix of ``text`` whose ``ulen`` is <= ``limit`` (never splits a code point)."""
    units = ulen(text)
    if units <= limit:
        return text
    if units == len(text):  # BMP only (all Korean text): code points == UTF-16 units
        return text[: max(0, limit)]
    units = 0
    for i, ch in enumerate(text):
        units += 2 if ord(ch) > 0xFFFF else 1
        if units > limit:
            return text[:i]
    return text


def _one_line(value: Any) -> str:
    return " ".join(str(value).split()) if value is not None else ""


def _label(value: Any, limit: int) -> str:
    """Routing-key label: one line, clipped WITHOUT an ellipsis."""
    return _cut(_one_line(value), limit).rstrip()


def _display(value: Any, limit: int) -> str:
    """Display text: clipped with a trailing "…" when too long."""
    text = str(value).strip() if value is not None else ""
    if ulen(text) <= limit:
        return text
    return _cut(text, max(0, limit - 1)).rstrip() + "…"


# ---------------------------------------------------------------------------------------------
# Markdown -> plain text (KakaoTalk renders no Markdown)
# ---------------------------------------------------------------------------------------------

# strip_markdown runs on every answer (the output guard's check and build_skill_response), so every step is linear in
# the text: a pattern never starts inside a run it would only scan again (a lookbehind keeps it at the run's start,
# "(?<![ \t])"), and links, autolinks and inline code are found by the scans below, which give what _LINK.sub,
# _AUTOLINK.sub and _INLINE_CODE.sub give without their quadratic retries (a line of 20,000 "[" or "[a](" took
# seconds; tests/test_text_speed.py).
_FENCE = re.compile(r"^\s{0,3}(?:`{3,}|~{3,})")
_HR = re.compile(r"^\s{0,3}(?:(?:-[ \t]*){3,}|(?:\*[ \t]*){3,}|(?:_[ \t]*){3,})$")
_SETEXT_H1 = re.compile(r"^\s{0,3}=+[ \t]*$")
_HEADING = re.compile(r"^\s{0,3}#{1,6}(?:[ \t]+|$)")
_CLOSING_HASHES = re.compile(r"(?<![ \t])[ \t]+#+[ \t]*$")
_QUOTE = re.compile(r"^\s{0,3}(?:>[ \t]?)+")
_BULLET = re.compile(r"^(\s*)[-*+][ \t]+(?:\[[ xX]\][ \t]+)?")
_BR = re.compile(r"<br\s*/?>", re.IGNORECASE)
#: [label](url) / ![label](url "title"): the reference form; _replace_links gives what _LINK.sub(_link_match) gives.
_LINK = re.compile(r"!?\[([^\]\n]*)\]\(\s*<?([^)\s>]*)>?(?:\s+[\"'][^\"'\n]*[\"'])?\s*\)")
_LINK_LABEL_END = re.compile(r"[\]\n]")
_LINK_SPACE = re.compile(r"\s*")
_LINK_URL = re.compile(r"[^)\s>]*")
#: After the url: an optional ">", an optional title, ")". No part can give anything back that another part could
#: use, so the possessive form matches exactly where _LINK's tail does.
_LINK_REST = re.compile(r">?+(?:\s++[\"'][^\"'\n]*+[\"'])?+\s*+\)")
#: _LINK's other way through "( 'title')": the whitespace after "(" taken by the title, the url empty.
_LINK_TITLE_ONLY = re.compile(r"[\"'][^\"'\n]*+[\"']\s*+\)")
_AUTOLINK = re.compile(r"<((?:https?|mailto):[^>\s]+)>")
#: A run without whitespace or ">" that ends in ">": the only place an _AUTOLINK match can be (it ends at that ">").
_AUTOLINK_RUN = re.compile(r"(?<![^>\s])[^>\s]++>")
#: Inline code, the reference form; _strip_inline_code gives what _INLINE_CODE.sub(r"\2", ...) gives.
_INLINE_CODE = re.compile(r"(`+)([^`\n]+?)\1")
_TICKS = re.compile(r"`+")
_TRAILING_SPACES = re.compile(r"(?<![ \t])[ \t]+\n")
# Delimiters must not touch another delimiter char on the outside, so runs such as the masks
# "010-****-1234" / "******-*******" produced by the output guard are never treated as emphasis.
# Emphasis also opens only at the start of a word (never right after a letter or digit, Hangul included,
# a "\" or a "-") and only around text holding a letter or digit, so stars inside words and masks stay:
# masked names "가*인 … 김*수", "김**님", "남**수", "24,000원*3", "5*3*2", "***-***-**6789", "화곡로 ***".
# A closer may still touch a Korean particle: "*35,000원*이에요", "**중요**해요".
_EMPH_OPEN = r"(?<![\w*\\-])"
_EMPH_WORD = r"(?=[^*\n]*?[^\W_])"
_BOLD_ITALIC = re.compile(_EMPH_OPEN + r"\*\*\*(?=[^\s*])" + _EMPH_WORD + r"([^*\n]+?)(?<=[^\s*])\*\*\*(?!\*)")
_BOLD = re.compile(_EMPH_OPEN + r"\*\*(?=[^\s*])" + _EMPH_WORD + r"([^*\n]+?)(?<=[^\s*])\*\*(?!\*)")
_UNDER_BOLD = re.compile(r"(?<!_)__(?=[^\s_])([^_\n]+?)(?<=[^\s_])__(?!_)")
_ITALIC = re.compile(_EMPH_OPEN + r"\*(?=[^\s*])" + _EMPH_WORD + r"([^*\n]+?)(?<=[^\s\\*])\*(?!\*)")
_STRIKE = re.compile(r"(?<!~)~~(?=[^\s~])([^~\n]+?)(?<=[^\s~])~~(?!~)")
_ESCAPE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!|~>])")


def _link_text(label: str, url: str) -> str:
    label, url = label.strip(), url.strip()
    if label and url and label != url:
        return f"{label} ({url})"
    return url or label


def _link_match(m: re.Match[str]) -> str:
    return _link_text(m.group(1), m.group(2))


def _replace_links(s: str) -> str:
    """``_LINK.sub(_link_match, s)`` in linear time. A link starts at the first "[" (with a "!" right before it) whose
    label - up to the next "]"; a line break ends it unmatched - is followed by "(" and a valid tail; every later "["
    before that "]" has the same tail, so none is tried again. Tails share their parts: a url runs to the next ")",
    whitespace or ">" (one scan serves every "](" inside it), and what follows a url is matched once per url end."""
    out: list[str] = []
    n = len(s)
    done = pos = 0  # end of the last link / where the next "[" is looked for
    url_from = url_end = -1  # the last url scan: a url starting anywhere in [url_from, url_end] ends at url_end
    rests: dict[int, int] = {}  # url end -> end of the tail after it (-1: no tail)
    while (i := s.find("[", pos)) >= 0:
        stop = _LINK_LABEL_END.search(s, i + 1)
        j = stop.start() if stop else n
        if j + 1 >= n or s[j] != "]" or s[j + 1] != "(":
            pos = j + 1
            continue
        q = _LINK_SPACE.match(s, j + 2).end()
        start = q + 1 if q < n and s[q] == "<" else q
        if not url_from <= start <= url_end:
            url_from, url_end = start, _LINK_URL.match(s, start).end()
        url, end = s[start:url_end], rests.get(url_end)
        if end is None:
            rest = _LINK_REST.match(s, url_end)
            end = rests[url_end] = rest.end() if rest else -1
        if end < 0 and q > j + 2:
            title = _LINK_TITLE_ONLY.match(s, q)
            if title:
                url, end = "", title.end()
        if end < 0:
            pos = j + 1
            continue
        first = i - 1 if i > done and s[i - 1] == "!" else i
        out += (s[done:first], _link_text(s[i + 1:j], url))
        done = pos = end
    out.append(s[done:])
    return "".join(out)


def _strip_autolinks(s: str) -> str:
    """``_AUTOLINK.sub(r"\\1", s)`` in linear time: the pattern is only tried on a run that ends in ">"."""
    return _AUTOLINK_RUN.sub(lambda m: _AUTOLINK.sub(r"\1", m.group(0)), s)


def _strip_inline_code(s: str) -> str:
    """``_INLINE_CODE.sub(r"\\2", s)`` in linear time. Code opens in a run of backticks and closes at the next run when
    no line break comes between; its fence is the opening run, or as many of its last backticks as the closing run
    has (the first ones stay as text), and a longer closing run keeps its remaining backticks for the next code."""
    out: list[str] = []
    done = 0
    runs = _TICKS.finditer(s)
    run = next(runs, None)
    while run is not None:
        after = next(runs, None)
        if after is None:
            break
        a, b, c = max(run.start(), done), run.end(), after.start()
        if a < b and s.find("\n", b, c) < 0:
            k = min(b - a, after.end() - c)
            out += (s[done:b - k], s[b:c])
            done = c + k
        run = after
    out.append(s[done:])
    return "".join(out)


def _is_table_separator(line: str) -> bool:
    return bool(line) and "|" in line and "-" in line and set(line) <= set("|:- \t")


def _table_cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|") if cell.strip()]


def _strip_blocks(text: str) -> str:
    lines = text.split("\n")
    out: list[str] = []
    in_fence = False
    for i, line in enumerate(lines):
        stripped = line.strip()
        if _FENCE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            out.append(line)
            continue
        if _is_table_separator(stripped):
            continue
        if stripped.startswith("|") and stripped.count("|") >= 2:
            cells = " · ".join(_table_cells(stripped))
            is_header = i + 1 < len(lines) and _is_table_separator(lines[i + 1].strip())
            out.append(cells if is_header else f"• {cells}")
            continue
        if _HR.match(line) or (_SETEXT_H1.match(line) and out and out[-1].strip()):
            out.append("")
            continue
        if _HEADING.match(line):
            line = _CLOSING_HASHES.sub("", _HEADING.sub("", line))
        line = _BULLET.sub(r"\1• ", _QUOTE.sub("", line))
        out.append(line)
    return "\n".join(out)


def strip_markdown(text: str) -> str:
    """Remove Markdown (fences, inline code, **bold**, __bold__, # headings, list markers -> '• ',
    [label](url) -> 'label (url)', table rules, 3+ blank lines -> 2). Keeps plain newlines.

    Also: table rows -> '• a · b' (header row without the bullet), *italic*, ~~strike~~, blockquotes,
    horizontal rules, <br>, backslash escapes. Masked values such as '010-****-1234', '가*인' or '김**님'
    and stars inside words ('24,000원*3') are left intact."""
    if not text:
        return ""
    s = _strip_blocks(str(text).replace("\r\n", "\n").replace("\r", "\n"))
    s = _BR.sub("\n", s)
    s = _strip_inline_code(_strip_autolinks(_replace_links(s)))
    for pattern in (_BOLD_ITALIC, _BOLD, _UNDER_BOLD, _ITALIC, _STRIKE):
        s = pattern.sub(r"\1", s)
    s = _ESCAPE.sub(r"\1", s.replace("`", ""))
    s = _TRAILING_SPACES.sub("\n", s)
    return re.sub(r"\n{3,}", "\n\n", s).strip()


# ---------------------------------------------------------------------------------------------
# text splitting
# ---------------------------------------------------------------------------------------------

# Coarse -> fine cut points: blank line, line break, sentence end, space; then a hard cut.
_SPLIT_LEVELS = (
    re.compile(r"\n[ \t]*\n\s*"),
    re.compile(r"\n"),
    re.compile(r"(?<=[.!?。！？…~])[ \t]+"),
    re.compile(r"[ \t]+"),
)


_ASTRAL = re.compile("[\U00010000-\U0010ffff]")  # code points that take 2 UTF-16 units


class _Splitter:
    """Greedy packing of ``text`` into spans of at most ``limit`` UTF-16 units."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.astral = [m.start() for m in _ASTRAL.finditer(text)]  # usually empty (Korean text)

    def units(self, start: int, end: int) -> int:
        extra = bisect.bisect_left(self.astral, end) - bisect.bisect_left(self.astral, start)
        return end - start + extra

    def _hard_cut(self, start: int, end: int, limit: int) -> list[tuple[int, int]]:
        spans = []
        while start < end:
            lo, hi = start + 1, end  # largest stop with units(start, stop) <= limit; at least 1 char
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if self.units(start, mid) <= limit:
                    lo = mid
                else:
                    hi = mid - 1
            spans.append((start, lo))
            start = lo
        return spans

    def _pieces(self, start: int, end: int, limit: int, level: int) -> list[tuple[int, int]]:
        if self.units(start, end) <= limit:
            return [(start, end)]
        if level == len(_SPLIT_LEVELS):  # one unbroken token longer than the limit
            return self._hard_cut(start, end, limit)
        spans, pos = [], start
        for match in _SPLIT_LEVELS[level].finditer(self.text, start, end):
            if match.start() > pos:
                spans.extend(self._pieces(pos, match.start(), limit, level + 1))
            pos = match.end()
        if pos < end:
            spans.extend(self._pieces(pos, end, limit, level + 1))
        return spans

    def pack(self, limit: int) -> list[tuple[int, int]]:
        chunks: list[tuple[int, int]] = []
        for start, end in self._pieces(0, len(self.text), limit, 0):
            if chunks and self.units(chunks[-1][0], end) <= limit:
                chunks[-1] = (chunks[-1][0], end)
            else:
                chunks.append((start, end))
        return chunks

    def texts(self, spans: Sequence[tuple[int, int]]) -> list[str]:
        return [t for t in (self.text[a:b].strip() for a, b in spans) if t]


def _clip_with_marker(text: str, limit: int) -> str:
    if ulen(text) <= limit:
        return text
    suffix = "\n" + OVERFLOW_MARKER
    cut = _cut(text, limit - ulen(suffix))
    window = int(len(cut) * 0.7)  # prefer ending on a whole line, then on a word, near the limit
    brk = cut.rfind("\n")
    if brk < window:
        brk = cut.rfind(" ")
    if brk >= window:
        cut = cut[:brk]
    return cut.rstrip() + suffix


def split_text(
    text: str, *, soft: int = SIMPLE_TEXT_SOFT, hard: int = SIMPLE_TEXT_HARD, max_parts: int = MAX_OUTPUTS,
    fold: int = SIMPLE_TEXT_FOLD,
) -> list[str]:
    """Split on paragraph/line boundaries into <= max_parts chunks each <= soft chars (never > hard).
    Overflow beyond max_parts is clipped into the last chunk with a '…(이하 생략)' marker.
    Empty input -> ['(빈 응답)'] is NOT allowed here; callers guarantee non-empty (builder substitutes).

    Precisely (see module doc): all chunks <= soft if the text fits; else the last chunk absorbs the
    overflow, but when that would take it past ``fold`` (500, where Kakao folds) all chunks <= ``fold``
    are tried first; the absorbing chunk may grow up to ``hard``; else all chunks grow up to ``hard``;
    else the tail is clipped with the marker. Blank input returns []."""
    body = str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not body:
        return []
    hard = max(hard, ulen(OVERFLOW_MARKER) + 11)
    soft = max(1, min(soft, hard))
    max_parts = max(1, max_parts)
    sp = _Splitter(body)
    total = sp.units(0, len(body))

    chunks = sp.pack(soft)
    if len(chunks) <= max_parts:
        return sp.texts(chunks)
    tail_start = chunks[max_parts - 1][0]
    if soft < fold <= hard and sp.units(tail_start, len(body)) > fold:  # the last bubble would fold:
        unfolded = sp.pack(fold)  # first try bubbles that all stay within the fold threshold
        if len(unfolded) <= max_parts:
            return sp.texts(unfolded)
    if sp.units(tail_start, len(body)) <= hard:
        return sp.texts(chunks[: max_parts - 1]) + [body[tail_start:].strip()]
    limit = max(soft, -(-total // max_parts))
    while True:
        limit = min(limit, hard)
        chunks = sp.pack(limit)
        if len(chunks) <= max_parts:
            return sp.texts(chunks)
        if limit >= hard:
            break
        limit += 25
    # Preferred paragraph/line boundaries can waste enough space to overflow even when all
    # content fits. Try UTF-16-safe cuts before discarding any text (e.g. four 300-char paragraphs).
    packed = sp._hard_cut(0, len(body), hard)
    if len(packed) <= max_parts:
        return sp.texts(packed)
    tail = body[chunks[max_parts - 1][0]:].strip()
    return sp.texts(chunks[: max_parts - 1]) + [_clip_with_marker(tail, hard)]


# ---------------------------------------------------------------------------------------------
# quick replies, buttons, cards
# ---------------------------------------------------------------------------------------------


def quick_replies(labels: Sequence[str]) -> list[JSON]:
    """Dedup (order kept), clip to 14 chars WITHOUT an ellipsis (labels are routing keys), drop empties,
    cap at 10. Each -> {"label": L, "action": "message", "messageText": L}."""
    out: list[JSON] = []
    seen: set[str] = set()
    for raw in labels or ():
        label = _label(raw, QUICK_REPLY_LABEL_MAX) if raw is not None else ""
        if not label or label in seen:
            continue
        seen.add(label)
        out.append({"label": label, "action": "message", "messageText": label})
        if len(out) == MAX_QUICK_REPLIES:
            break
    return out


def button_message(label: str, *, horizontal_pair: bool = False) -> JSON:
    text = _label(label, BUTTON_LABEL_MAX_H2 if horizontal_pair else BUTTON_LABEL_MAX)
    return {"label": text, "action": "message", "messageText": text}


def button_link(label: str, url: str, *, horizontal_pair: bool = False) -> JSON:
    text = _label(label, BUTTON_LABEL_MAX_H2 if horizontal_pair else BUTTON_LABEL_MAX)
    return {"label": text, "action": "webLink", "webLinkUrl": str(url).strip()}


def _fit_buttons(buttons: Any, layout: Any) -> tuple[list[JSON], str]:
    """Cap count (3 vertical / 2 horizontal), clip labels (8 for a horizontal pair), default [처음으로].
    A message button whose messageText equalled its label keeps label == messageText."""
    layout = layout if layout in ("vertical", "horizontal") else "vertical"
    items = [dict(b) for b in buttons if isinstance(b, dict)] if isinstance(buttons, list) else []
    if not items:
        items = [button_message(QR_HOME)]
    items = items[: 2 if layout == "horizontal" else 3]
    limit = BUTTON_LABEL_MAX_H2 if layout == "horizontal" and len(items) == 2 else BUTTON_LABEL_MAX
    for button in items:
        old = button.get("label")
        new = _label(old, limit) if old is not None else ""
        if button.get("action") == "message" and button.get("messageText") in (None, "", old):
            button["messageText"] = new
        button["label"] = new
    return items, layout


def _list_item(item: JSON) -> JSON:
    out = dict(item)
    if out.get("title") is not None:
        out["title"] = _label(out["title"], CARD_TITLE_MAX)  # taps may arrive as the title text
    if out.get("description"):
        out["description"] = _display(_one_line(out["description"]), LIST_ITEM_DESC_MAX)
    if "link" not in out and "action" not in out and out.get("title"):
        out["action"] = "message"
    if out.get("action") == "message" and not out.get("messageText") and out.get("title"):
        out["messageText"] = out["title"]
    return out


def _normalize_card(kind: str, body: JSON, *, in_carousel: bool) -> JSON:
    """Clip lengths and fill required buttons; never drops content fields (validation decides)."""
    card = dict(body)
    if kind in ("textCard", "basicCard"):
        if card.get("title") is not None:
            card["title"] = _display(_one_line(card["title"]), CARD_TITLE_MAX)
        if card.get("description") is not None:
            if kind == "basicCard":
                limit = BASIC_CARD_DESC_MAX
            elif in_carousel:
                limit = TEXT_CARD_DESC_MAX_CAROUSEL
            else:  # single textCard: 400 including the title
                limit = max(1, TEXT_CARD_DESC_MAX - ulen(str(card.get("title") or "")))
            card["description"] = _display(strip_markdown(str(card["description"])), limit)
    elif kind == "listCard":
        header = card.get("header")
        if isinstance(header, str):
            header = {"title": header}
        if isinstance(header, dict) and header.get("title") is not None:
            card["header"] = {**header, "title": _display(_one_line(header["title"]), CARD_TITLE_MAX)}
        if isinstance(card.get("items"), list):
            card["items"] = [_list_item(i) if isinstance(i, dict) else i for i in card["items"]]
    elif kind == "commerceCard":
        if card.get("title") is not None:
            card["title"] = _display(_one_line(card["title"]), COMMERCE_TITLE_MAX)
        if card.get("description") is not None:
            card["description"] = _display(_one_line(card["description"]), COMMERCE_DESC_MAX)
    if kind in CAROUSEL_KINDS:
        card["buttons"], card["buttonLayout"] = _fit_buttons(card.get("buttons"), card.get("buttonLayout"))
    return card


def text_card(
    title: str,
    description: str,
    buttons: Sequence[JSON] | None = None,
    *,
    in_carousel: bool = False,
    layout: Literal["vertical", "horizontal"] = "vertical",
) -> JSON:
    """-> {"textCard": {...}}. Buttons are REQUIRED by the docs: if none given, add button_message('처음으로')."""
    body = {"title": title, "description": description, "buttons": list(buttons or []), "buttonLayout": layout}
    return {"textCard": _normalize_card("textCard", body, in_carousel=in_carousel)}


def basic_card(
    title: str,
    description: str,
    thumbnail_url: str,
    buttons: Sequence[JSON] | None = None,
    *,
    in_carousel: bool = False,
    layout: Literal["vertical", "horizontal"] = "vertical",
) -> JSON:
    """-> {"basicCard": {...}} (thumbnail required, description <= 230)."""
    body = {
        "title": title,
        "description": description,
        "thumbnail": {"imageUrl": str(thumbnail_url or "").strip()},
        "buttons": list(buttons or []),
        "buttonLayout": layout,
    }
    return {"basicCard": _normalize_card("basicCard", body, in_carousel=in_carousel)}


def list_card(
    header: str,
    items: Sequence[JSON],
    buttons: Sequence[JSON] | None = None,
    *,
    in_carousel: bool = False,
) -> JSON:
    """-> {"listCard": {...}}. items: [{"title":..,"description":?,"imageUrl":?}]; each item gets
    action=message, messageText=title (taps may arrive as the title text). <=5 (carousel 4)."""
    cap = LIST_CARD_ITEMS_MAX_CAROUSEL if in_carousel else LIST_CARD_ITEMS_MAX
    usable = [dict(i) for i in items if isinstance(i, dict)]
    if len(usable) > cap:
        _emit("skill.list_items_capped", level=logging.INFO, given=len(usable), kept=cap)
    body = {"header": {"title": header}, "items": usable[:cap], "buttons": list(buttons or [])}
    return {"listCard": _normalize_card("listCard", body, in_carousel=in_carousel)}


def carousel(kind: Literal["textCard", "basicCard", "listCard", "itemCard", "commerceCard"],
             cards: Sequence[JSON], *, header: JSON | None = None) -> JSON:
    """-> {"carousel": {"type": kind, "items": [...], "header"?: ...}}. Accepts wrapped components of
    ``kind`` and unwraps them. <=10 items (listCard 5). header is required for basicCard/commerceCard/
    itemCard carousels and must be absent for textCard/listCard (docs). Channel chat only.

    Items are re-fitted to carousel limits (textCard description 128, listCard 4 items). A header passed
    for textCard/listCard is ignored; a missing required header is left for validation to report."""
    cap = CAROUSEL_LIST_ITEMS_MAX if kind == "listCard" else CAROUSEL_ITEMS_MAX
    items: list[JSON] = []
    for card in cards:
        body = card.get(kind) if isinstance(card, dict) and set(card) == {kind} else card
        if not isinstance(body, dict):
            continue
        body = _normalize_card(kind, body, in_carousel=True)
        if kind == "listCard" and isinstance(body.get("items"), list):
            body["items"] = body["items"][:LIST_CARD_ITEMS_MAX_CAROUSEL]
        items.append(body)
    if len(items) > cap:
        _emit("skill.carousel_capped", level=logging.INFO, given=len(items), kept=cap)
    out: JSON = {"type": kind, "items": items[:cap]}
    if header is not None and kind in CAROUSEL_HEADER_REQUIRED:
        out["header"] = header
    return {"carousel": out}


def _chunks(items: list[str], size: int) -> list[list[str]]:
    """ceil(n/size) chunks of balanced length (5 -> 3+2, 4 -> 2+2, 6 -> 3+3), order kept."""
    count = -(-len(items) // size)
    base, extra = divmod(len(items), count)
    out, pos = [], 0
    for i in range(count):
        step = base + (1 if i < extra else 0)
        out.append(items[pos:pos + step])
        pos += step
    return out


def button_cards(group: Any, free_slots: int) -> list[JSON]:
    """One button group -> wrapped textCards that fit in ``free_slots`` outputs ([] when nothing fits).

    ``group``: {"labels": [...], "title": str, "description": str, "layout": "vertical"|"horizontal",
    "more_title"?: str, "more_description"?: str, "required"?: bool}. Labels are routing keys
    (label == messageText): a label over the button limit (14, or 8 in a horizontal group) is DROPPED,
    never clipped, because a clipped label would send a different utterance. Vertical groups: 3 buttons
    per card, balanced over as many cards as needed; when that needs more cards than ``free_slots``, the
    least important labels go first: 처음으로, then from the end. 처음으로 is also left off when it alone
    would need one more card (3 labels + 처음으로 -> one card of 3, not 2+2). Horizontal groups: one card
    with at most 2 buttons. The first card uses title/description, later ones more_title/more_description."""
    if not isinstance(group, dict) or free_slots <= 0:
        return []
    horizontal = group.get("layout") == "horizontal"
    limit = BUTTON_LABEL_MAX_H2 if horizontal else BUTTON_LABEL_MAX
    labels: list[str] = []
    too_long = 0
    for raw in group.get("labels") or []:
        label = _one_line(raw)
        if not label or label in labels:
            continue
        if ulen(label) > limit:
            too_long += 1
            continue
        labels.append(label)
    if too_long:
        _emit("skill.button_label_dropped", level=logging.INFO, count=too_long, limit=limit)
    if horizontal:
        chunks = [labels[:2]] if labels else []
    else:
        ordered = [label for label in labels if label != QR_HOME] + ([QR_HOME] if QR_HOME in labels else [])
        capacity = free_slots * _BUTTONS_PER_CARD
        if len(ordered) > capacity:
            _emit("skill.buttons_dropped", level=logging.INFO, given=len(ordered), kept=capacity)
            ordered = ordered[:capacity]
        elif len(ordered) > 1 and ordered[-1] == QR_HOME and (len(ordered) - 1) % _BUTTONS_PER_CARD == 0:
            ordered = ordered[:-1]  # a lone 처음으로 would add a card (title + instruction repeated)
        chunks = _chunks(ordered, _BUTTONS_PER_CARD) if ordered else []
    title, desc = str(group.get("title") or "").strip(), str(group.get("description") or "").strip()
    more_title = str(group.get("more_title") or "").strip() or title
    more_desc = str(group.get("more_description") or "").strip() or desc
    cards: list[JSON] = []
    for i, chunk in enumerate(chunks):
        pair = horizontal and len(chunk) == 2
        card = text_card(title if i == 0 else more_title, desc if i == 0 else more_desc,
                         [button_message(label, horizontal_pair=pair) for label in chunk],
                         layout="horizontal" if horizontal else "vertical")
        problems = _component_problems(card)
        if problems:  # e.g. an empty title from a broken wording constant: skip it, the text still goes
            _emit("skill.button_card_invalid", level=logging.WARNING, problems=problems[:3])
            continue
        cards.append(card)
    return cards


def _text_parts_needed(body: str, limit: int) -> int:
    """Bubbles ``body`` takes when every bubble is <= ``limit`` (the packing split_text uses)."""
    return len(split_text(body, soft=limit, max_parts=1_000)) if body else 0


def _typeable_labels(group: Any) -> list[str]:
    """An optional group's labels for a "[라벨] [라벨]" text line: one line each, deduplicated, without
    처음으로 (it can always be typed). Typed text has no button limit, so long labels stay."""
    labels: list[str] = []
    for raw in (group.get("labels") or []) if isinstance(group, dict) else []:
        label = _one_line(raw)
        if label and label != QR_HOME and label not in labels:
            labels.append(label)
    return labels


def _labels_line(labels: Sequence[str], room: int) -> str:
    """'[a] [b] [c]' in at most ``room`` UTF-16 units, dropping labels from the end ('' when none fits)."""
    for count in range(len(labels), 0, -1):
        line = " ".join(f"[{label}]" for label in labels[:count])
        if ulen(line) <= room:
            return line
    return ""


def _place_button_cards(groups: Any, body: str, slots: int, *,
                        template_id: str | None) -> tuple[list[JSON], bool, list[str]]:
    """-> (button cards in group order, whether a required group got no card, labels of optional groups
    that found no free slot even at the fold threshold, for a text line). See build_skill_response."""
    if not isinstance(groups, list) or not groups:
        return [], False, []
    need_soft = _text_parts_needed(body, SIMPLE_TEXT_SOFT)  # every bubble readable without folding
    need_fold = _text_parts_needed(body, SIMPLE_TEXT_FOLD)  # every bubble still shown whole (folds after 500)
    need_hard = _text_parts_needed(body, SIMPLE_TEXT_HARD)  # fewest bubbles that still lose nothing
    placed: list[JSON] = []
    as_text: list[str] = []
    required_missing = False
    for group in groups:
        required = isinstance(group, dict) and bool(group.get("required"))
        free = slots - len(placed) - (need_hard if required else need_soft)
        made = button_cards(group, free)
        if not made and not required and need_fold < need_soft:
            # bubbles of up to 500 are still shown whole, and split_text keeps them within that
            free = slots - len(placed) - need_fold
            made = button_cards(group, free)
        if not made:
            required_missing = required_missing or required
            _emit("skill.button_card_skipped", level=logging.WARNING if required else logging.INFO,
                  required=required, free=free, template_id=template_id)
            if not required and free <= 0:
                as_text.extend(label for label in _typeable_labels(group) if label not in as_text)
        placed.extend(made)
    return placed, required_missing, as_text


# ---------------------------------------------------------------------------------------------
# response assembly
# ---------------------------------------------------------------------------------------------


def _skill(outputs: list[JSON], labels: Sequence[str] | None) -> JSON:
    template: JSON = {"outputs": outputs}
    qrs = quick_replies(labels or [])
    if qrs:
        template["quickReplies"] = qrs
    return {"version": "2.0", "template": template}


def _text_response(text: str, labels: Sequence[str] | None) -> JSON:
    parts = split_text(strip_markdown(text)) or [EMPTY_TEXT]
    sr = _skill([{"simpleText": {"text": p}} for p in parts], labels)
    if validate_skill_response(sr):  # cannot happen for text-only output; belt and braces
        sr = _skill([{"simpleText": {"text": EMPTY_TEXT}}], None)
    return sr


def simple_text(text: str, quick: Sequence[str] | None = None) -> JSON:
    """Convenience: full SkillResponse with SimpleText bubbles from ``text`` (strip + split) + quick replies."""
    return build_skill_response(ReplyPlan(text=text, quick_replies=list(quick or [])))


def _normalize_component(component: Any) -> JSON | None:
    if not isinstance(component, dict) or len(component) != 1:
        return None
    ((kind, body),) = component.items()
    if kind not in COMPONENT_KINDS or not isinstance(body, dict):
        return None
    if kind == "simpleText":
        return {"simpleText": {**body, "text": strip_markdown(str(body.get("text") or ""))}}
    if kind == "simpleImage":
        image = dict(body)
        if image.get("altText") is not None:
            image["altText"] = _display(_one_line(image["altText"]), SIMPLE_IMAGE_ALT_MAX)
        return {"simpleImage": image}
    if kind == "carousel":
        out = dict(body)
        ctype = out.get("type")
        if ctype in CAROUSEL_KINDS and isinstance(out.get("items"), list):
            items = [item.get(ctype) if isinstance(item, dict) and set(item) == {ctype} else item for item in out["items"]]
            out["items"] = [_normalize_card(ctype, i, in_carousel=True) if isinstance(i, dict) else i for i in items]
            if ctype not in CAROUSEL_HEADER_REQUIRED:
                out.pop("header", None)
        return {"carousel": out}
    return {kind: _normalize_card(kind, body, in_carousel=False)}


def build_skill_response(plan: ReplyPlan) -> JSON:
    """ReplyPlan -> {"version":"2.0","template":{"outputs":[1..3],"quickReplies"?:[<=10]}}.
    Order: plan.cards first (validated; invalid cards are dropped and logged), then SimpleText bubbles
    from plan.text until 3 outputs; ``plan.meta["cards_after_text"]`` puts the cards after the text
    instead (e.g. the [확정][취소] button card under a confirmation). If text does not fit the remaining slots, it is re-split with fewer
    parts. Empty text and no cards -> single SimpleText '(빈 응답)'. Result always passes validate.

    A dropped card's text (and any card beyond the slots, keeping one slot for text) is prepended to the
    text bubbles, so nothing the agent wanted to say is lost.

    ``plan.meta["button_cards"]`` (groups, see ``button_cards``) adds button textCards AFTER everything
    else, in group order, only into slots the text does not need (module doc); an optional group with no
    slot left becomes a "[라벨] [라벨]" line at the end of the last text bubble.
    ``plan.meta["button_style"] == "card"`` omits template.quickReplies, unless a required group could not
    be placed (then the quick replies stay as the only offered way to answer)."""
    text = strip_markdown(plan.text or "")
    cards: list[JSON] = []
    spill: list[str] = []
    for raw in plan.cards or []:
        card = _normalize_component(raw)
        problems = _component_problems(card) if card is not None else ["unsupported component"]
        if problems:
            _emit("skill.card_dropped", "invalid card converted to text", level=logging.WARNING,
                  kind=_kind_of(raw), problems=problems[:5], template_id=plan.template_id)
            spill.append(_flatten(raw))
        else:
            cards.append(card)
    if len(cards) > MAX_OUTPUTS or (len(cards) == MAX_OUTPUTS and (text or any(spill))):
        keep = MAX_OUTPUTS - 1
        _emit("skill.card_overflow", level=logging.INFO, given=len(cards), kept=keep)
        spill.extend(_flatten(card) for card in cards[keep:])
        cards = cards[:keep]
    body = "\n\n".join(t for t in [*(strip_markdown(s) for s in spill), text] if t)
    meta = plan.meta if isinstance(plan.meta, dict) else {}
    buttons, required_missing, as_text = _place_button_cards(meta.get("button_cards"), body,
                                                             MAX_OUTPUTS - len(cards), template_id=plan.template_id)
    parts = split_text(body, max_parts=MAX_OUTPUTS - len(cards) - len(buttons)) if body else []
    line = ""
    if parts and as_text:  # quick replies are not rendered in 1:1 chat: keep the choices as typeable text
        used = ulen(parts[-1]) + 2
        # as many labels as fit before the fold; with a larger ``hard`` the line may go past it
        line = _labels_line(as_text, SIMPLE_TEXT_FOLD - used) or _labels_line(as_text, SIMPLE_TEXT_HARD - used)
    if line:
        parts[-1] = f"{parts[-1]}\n\n{line}"
        _emit("skill.button_labels_as_text", level=logging.INFO, given=len(as_text), units=ulen(line),
              template_id=plan.template_id)
    texts = [{"simpleText": {"text": p}} for p in parts]
    ordered = [*texts, *cards] if meta.get("cards_after_text") else [*cards, *texts]
    outputs = [*ordered, *buttons] or [{"simpleText": {"text": EMPTY_TEXT}}]
    hide_quick = meta.get("button_style") == "text" or (meta.get("button_style") == "card" and not required_missing)
    sr = _skill(outputs, [] if hide_quick else plan.quick_replies)
    problems = validate_skill_response(sr)
    if problems:
        _emit("skill.invalid_after_build", level=logging.ERROR, problems=problems[:5], template_id=plan.template_id)
        sr = plain_fallback(sr)
    return sr


# ---------------------------------------------------------------------------------------------
# flattening (plain fallback)
# ---------------------------------------------------------------------------------------------


def _kind_of(component: Any) -> str:
    if isinstance(component, dict) and len(component) == 1:
        return str(next(iter(component)))
    return type(component).__name__


def _str(value: Any) -> str:
    return str(value).strip() if value not in (None, "") and not isinstance(value, (dict, list)) else ""


def _flatten_card(kind: Any, body: Any) -> str:
    if not isinstance(body, dict):
        return ""
    lines: list[str] = []

    def add(value: Any) -> None:
        if _str(value):
            lines.append(_str(value))

    if kind == "simpleText":
        add(body.get("text"))
    elif kind == "simpleImage":
        add(body.get("altText"))
    elif kind == "listCard":
        header = body.get("header")
        add(header.get("title") if isinstance(header, dict) else header)
        for item in body.get("items") or []:
            if isinstance(item, dict) and (_str(item.get("title")) or _str(item.get("description"))):
                lines.append("• " + " - ".join(x for x in (_str(item.get("title")), _str(item.get("description"))) if x))
    elif kind == "itemCard":
        for key in ("head", "profile"):
            part = body.get(key)
            add(part.get("title") or part.get("nickname") if isinstance(part, dict) else None)
        image_title = body.get("imageTitle")
        if isinstance(image_title, dict):
            add(image_title.get("title"))
            add(image_title.get("description"))
        add(body.get("title"))
        add(body.get("description"))
        for item in body.get("itemList") or []:
            if isinstance(item, dict):
                lines.append(f"• {_str(item.get('title'))}: {_str(item.get('description'))}".rstrip(": "))
        summary = body.get("itemListSummary")
        if isinstance(summary, dict):
            add(f"{_str(summary.get('title'))}: {_str(summary.get('description'))}".strip(": "))
    elif kind == "commerceCard":
        add(body.get("title"))
        add(body.get("description"))
        price, final = body.get("price"), body.get("discountedPrice")
        if isinstance(price, int) and not isinstance(price, bool):
            has_discount = isinstance(final, int) and not isinstance(final, bool) and final != price
            lines.append(f"{price:,}원" + (f" → {final:,}원" if has_discount else ""))
    else:  # textCard, basicCard, unknown cards with title/description
        add(body.get("title"))
        add(body.get("description"))
    taps: list[str] = []
    for button in body.get("buttons") or []:
        if not isinstance(button, dict):
            continue
        target = button.get("webLinkUrl") if button.get("action") == "webLink" else (
            button.get("phoneNumber") if button.get("action") == "phone" else None)
        if _str(target):
            lines.append(f"{_str(button.get('label'))}: {_str(target)}".lstrip(": "))
        elif button.get("action") == "message" and _str(button.get("label")):
            taps.append(f"[{_str(button.get('label'))}]")
    if taps:  # quick replies may not render (1:1 chat), so the choices stay visible as typeable text
        lines.append(" ".join(taps))
    return "\n".join(lines)


def _flatten(component: Any) -> str:
    """Every human-readable string of a component as plain text (cards, list items, carousels)."""
    if not isinstance(component, dict) or len(component) != 1:
        return ""
    ((kind, body),) = component.items()
    if kind != "carousel":
        return _flatten_card(kind, body)
    if not isinstance(body, dict):
        return ""
    ctype = body.get("type")
    blocks: list[str] = []
    header = body.get("header")
    if isinstance(header, dict):
        blocks.append("\n".join(x for x in (_str(header.get("title")), _str(header.get("description"))) if x))
    for item in body.get("items") or []:
        inner = item.get(ctype) if isinstance(item, dict) and set(item) == {ctype} else item
        blocks.append(_flatten_card(ctype, inner))
    return "\n\n".join(b for b in blocks if b)


def _message_button_labels(outputs: Sequence[Any]) -> list[str]:
    labels: list[str] = []

    def collect(card: Any) -> None:
        if isinstance(card, dict):
            for button in card.get("buttons") or []:
                if isinstance(button, dict) and button.get("action") == "message" and button.get("label"):
                    labels.append(str(button["label"]))

    for output in outputs:
        if not isinstance(output, dict) or len(output) != 1:
            continue
        ((kind, body),) = output.items()
        if kind == "carousel" and isinstance(body, dict):
            for item in body.get("items") or []:
                ctype = body.get("type")
                collect(item.get(ctype) if isinstance(item, dict) and set(item) == {ctype} else item)
        else:
            collect(body)
    return labels


def plain_fallback(sr: JSON, *, quick_replies: Sequence[str] | None = None) -> JSON:
    """Degrade any SkillResponse to SimpleText-only without losing information: flattens card title,
    description, listCard header + items (title - description), carousel items, itemCard itemList.
    Keeps quick replies from ``sr`` unless overridden.

    Without an override, the labels of the cards' message buttons are appended to the quick replies so
    the actions survive the downgrade."""
    template = sr.get("template") if isinstance(sr, dict) else None
    template = template if isinstance(template, dict) else {}
    outputs = template.get("outputs") if isinstance(template.get("outputs"), list) else []
    text = "\n\n".join(t for t in (_flatten(o) for o in outputs) if t)
    if quick_replies is None:
        existing = template.get("quickReplies") if isinstance(template.get("quickReplies"), list) else []
        labels = [str(q.get("label")) for q in existing if isinstance(q, dict) and q.get("label")]
        labels += _message_button_labels(outputs)
    else:
        labels = list(quick_replies)
    return _text_response(text or EMPTY_TEXT, labels)


# ---------------------------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------------------------


def _need_str(body: JSON, key: str, path: str, errs: list[str], *, max_units: int | None = None) -> str | None:
    value = body.get(key)
    if not isinstance(value, str) or not value.strip():
        errs.append(f"{path}.{key}: required")
        return None
    if max_units is not None and ulen(value) > max_units:
        errs.append(f"{path}.{key}: {ulen(value)} > {max_units} chars")
    return value


def _opt_str(body: JSON, key: str, path: str, errs: list[str], *, max_units: int) -> None:
    value = body.get(key)
    if value is None:
        return
    if not isinstance(value, str):
        errs.append(f"{path}.{key}: must be a string")
    elif ulen(value) > max_units:
        errs.append(f"{path}.{key}: {ulen(value)} > {max_units} chars")


def _need_url(body: Any, key: str, path: str, errs: list[str]) -> None:
    value = body.get(key) if isinstance(body, dict) else None
    if not (isinstance(value, str) and _HTTP_URL.fullmatch(value.strip())):
        errs.append(f"{path}.{key}: http(s) URL required")


def _check_buttons(body: JSON, path: str, errs: list[str]) -> None:
    buttons = body.get("buttons")
    if not isinstance(buttons, list) or not buttons:
        errs.append(f"{path}.buttons: required (at least 1)")
        return
    layout = body.get("buttonLayout", "vertical")
    if layout not in ("vertical", "horizontal"):
        errs.append(f"{path}.buttonLayout: invalid {layout!r}")
        layout = "vertical"
    cap = 2 if layout == "horizontal" else 3
    if len(buttons) > cap:
        errs.append(f"{path}.buttons: {len(buttons)} > {cap} ({layout})")
    label_max = BUTTON_LABEL_MAX_H2 if layout == "horizontal" and len(buttons) == 2 else BUTTON_LABEL_MAX
    for i, button in enumerate(buttons):
        bp = f"{path}.buttons[{i}]"
        if not isinstance(button, dict):
            errs.append(f"{bp}: must be an object")
            continue
        _need_str(button, "label", bp, errs, max_units=label_max)
        action = button.get("action")
        if action not in BUTTON_ACTIONS:
            errs.append(f"{bp}.action: invalid {action!r}")
        elif action == "message":
            _need_str(button, "messageText", bp, errs)
        elif action == "webLink":
            _need_url(button, "webLinkUrl", bp, errs)
        elif action == "phone":
            _need_str(button, "phoneNumber", bp, errs)


def _check_simple_text(b: JSON, p: str, car: bool, errs: list[str]) -> None:
    _need_str(b, "text", p, errs, max_units=SIMPLE_TEXT_HARD)


def _check_simple_image(b: JSON, p: str, car: bool, errs: list[str]) -> None:
    _need_url(b, "imageUrl", p, errs)
    _opt_str(b, "altText", p, errs, max_units=SIMPLE_IMAGE_ALT_MAX)


def _check_text_card(b: JSON, p: str, car: bool, errs: list[str]) -> None:
    title = _need_str(b, "title", p, errs, max_units=CARD_TITLE_MAX)
    desc = _need_str(b, "description", p, errs, max_units=TEXT_CARD_DESC_MAX_CAROUSEL if car else None)
    if not car and title and desc and ulen(title) + ulen(desc) > TEXT_CARD_DESC_MAX:
        errs.append(f"{p}: title+description {ulen(title) + ulen(desc)} > {TEXT_CARD_DESC_MAX} chars")
    _check_buttons(b, p, errs)


def _check_basic_card(b: JSON, p: str, car: bool, errs: list[str]) -> None:
    _need_str(b, "title", p, errs, max_units=CARD_TITLE_MAX)
    _need_str(b, "description", p, errs, max_units=BASIC_CARD_DESC_MAX)
    _need_url(b.get("thumbnail"), "imageUrl", f"{p}.thumbnail", errs)
    _check_buttons(b, p, errs)


def _check_list_card(b: JSON, p: str, car: bool, errs: list[str]) -> None:
    header = b.get("header")
    if isinstance(header, dict):
        _need_str(header, "title", f"{p}.header", errs)
    else:
        errs.append(f"{p}.header: required")
    cap = LIST_CARD_ITEMS_MAX_CAROUSEL if car else LIST_CARD_ITEMS_MAX
    items = b.get("items")
    if not isinstance(items, list) or not items:
        errs.append(f"{p}.items: required (1..{cap})")
        items = []
    elif len(items) > cap:
        errs.append(f"{p}.items: {len(items)} > {cap}")
    for i, item in enumerate(items):
        ip = f"{p}.items[{i}]"
        if not isinstance(item, dict):
            errs.append(f"{ip}: must be an object")
            continue
        _need_str(item, "title", ip, errs)
        if item.get("action") not in (None, "message"):
            errs.append(f"{ip}.action: must be 'message'")
        elif item.get("action") == "message":
            _need_str(item, "messageText", ip, errs)
    _check_buttons(b, p, errs)


def _check_item_card(b: JSON, p: str, car: bool, errs: list[str]) -> None:
    cap = ITEM_CARD_ITEMS_MAX_CAROUSEL if car else ITEM_CARD_ITEMS_MAX
    items = b.get("itemList")
    if not isinstance(items, list) or not items:
        errs.append(f"{p}.itemList: required (1..{cap})")
        items = []
    elif len(items) > cap:
        errs.append(f"{p}.itemList: {len(items)} > {cap}")
    for i, item in enumerate(items):
        ip = f"{p}.itemList[{i}]"
        if not isinstance(item, dict):
            errs.append(f"{ip}: must be an object")
            continue
        _need_str(item, "title", ip, errs, max_units=ITEM_TITLE_MAX)
        _need_str(item, "description", ip, errs)
    text_max = ITEM_CARD_TEXT_MAX_CAROUSEL if car else ITEM_CARD_TEXT_MAX
    _need_str(b, "title", p, errs, max_units=text_max)
    _need_str(b, "description", p, errs, max_units=text_max)
    if b.get("head") is not None and b.get("profile") is not None:
        errs.append(f"{p}: head and profile cannot be used together")
    summary = b.get("itemListSummary")
    if isinstance(summary, dict):
        _need_str(summary, "title", f"{p}.itemListSummary", errs, max_units=SUMMARY_TITLE_MAX)
        _need_str(summary, "description", f"{p}.itemListSummary", errs, max_units=SUMMARY_DESC_MAX)
    if b.get("thumbnail") is not None:
        _need_url(b.get("thumbnail"), "imageUrl", f"{p}.thumbnail", errs)
    _check_buttons(b, p, errs)


def _check_commerce_card(b: JSON, p: str, car: bool, errs: list[str]) -> None:
    price = b.get("price")
    if not isinstance(price, int) or isinstance(price, bool) or price < 0:
        errs.append(f"{p}.price: non-negative integer required")
    if b.get("currency") != "won":
        errs.append(f"{p}.currency: must be 'won'")
    thumbnails = b.get("thumbnails")
    if not isinstance(thumbnails, list) or len(thumbnails) != 1:
        errs.append(f"{p}.thumbnails: exactly 1 required")
    else:
        _need_url(thumbnails[0], "imageUrl", f"{p}.thumbnails[0]", errs)
    _opt_str(b, "title", p, errs, max_units=COMMERCE_TITLE_MAX)
    _opt_str(b, "description", p, errs, max_units=COMMERCE_DESC_MAX)
    _check_buttons(b, p, errs)


_CARD_CHECKERS = {
    "textCard": _check_text_card,
    "basicCard": _check_basic_card,
    "listCard": _check_list_card,
    "itemCard": _check_item_card,
    "commerceCard": _check_commerce_card,
}


def _check_carousel(b: JSON, p: str, car: bool, errs: list[str]) -> None:
    kind = b.get("type")
    if kind not in CAROUSEL_KINDS:
        errs.append(f"{p}.type: must be one of {sorted(CAROUSEL_KINDS)}")
        return
    cap = CAROUSEL_LIST_ITEMS_MAX if kind == "listCard" else CAROUSEL_ITEMS_MAX
    items = b.get("items")
    if not isinstance(items, list) or not items:
        errs.append(f"{p}.items: required (1..{cap})")
        items = []
    elif len(items) > cap:
        errs.append(f"{p}.items: {len(items)} > {cap}")
    for i, item in enumerate(items):
        ip = f"{p}.items[{i}]"
        if not isinstance(item, dict):
            errs.append(f"{ip}: must be an object")
        elif set(item) == {kind}:
            errs.append(f"{ip}: carousel items must be unwrapped {kind} objects")
        else:
            _CARD_CHECKERS[kind](item, ip, True, errs)
    header = b.get("header")
    if kind in CAROUSEL_HEADER_REQUIRED:
        if not isinstance(header, dict):
            errs.append(f"{p}.header: required for {kind} carousels")
        else:
            _need_str(header, "title", f"{p}.header", errs)
            _need_str(header, "description", f"{p}.header", errs)
            _need_url(header.get("thumbnail"), "imageUrl", f"{p}.header.thumbnail", errs)
    elif header is not None:
        errs.append(f"{p}.header: not supported for {kind} carousels")


_CHECKERS = {
    **_CARD_CHECKERS,
    "simpleText": _check_simple_text,
    "simpleImage": _check_simple_image,
    "carousel": _check_carousel,
}


def _check_component(component: Any, path: str) -> list[str]:
    if not isinstance(component, dict) or len(component) != 1:
        return [f"{path}: must be an object with exactly one component key"]
    ((kind, body),) = component.items()
    if kind not in _CHECKERS:
        return [f"{path}: unknown component {kind!r}"]
    if not isinstance(body, dict):
        return [f"{path}.{kind}: must be an object"]
    errs: list[str] = []
    _CHECKERS[kind](body, f"{path}.{kind}", False, errs)
    return errs


def _component_problems(component: JSON) -> list[str]:
    return _check_component(component, "card")


def validate_skill_response(sr: JSON) -> list[str]:
    """Return a list of violations (empty = valid). Checks: version, 1..3 outputs, <=10 quickReplies,
    quick-reply label <=14 and messageText present, SimpleText 1..SIMPLE_TEXT_HARD (500) UTF-16 units (the
    agent's own cap; Kakao accepts 1,000), card required fields
    (TextCard title/description/buttons; BasicCard thumbnail; ListCard header & items<=5/4), title<=50,
    description limits per card type (400/128 text, 230 basic), buttons <=3 vertical / <=2 horizontal,
    button label <=14 (8 when horizontal pair), message buttons need messageText, carousel type/items
    (<=10, listCard<=5)/header rules, payload <= 30 000 bytes JSON."""
    if not isinstance(sr, dict):
        return ["skillResponse: must be an object"]
    errs: list[str] = []
    if sr.get("version") != "2.0":
        errs.append("version: must be '2.0'")
    template = sr.get("template")
    if not isinstance(template, dict):
        return [*errs, "template: required"]
    outputs = template.get("outputs")
    if not isinstance(outputs, list) or not 1 <= len(outputs) <= MAX_OUTPUTS:
        count = len(outputs) if isinstance(outputs, list) else 0
        errs.append(f"template.outputs: {count} given, 1..{MAX_OUTPUTS} required")
    for i, output in enumerate(outputs if isinstance(outputs, list) else []):
        errs.extend(_check_component(output, f"outputs[{i}]"))
    qrs = template.get("quickReplies")
    if qrs is not None:
        if not isinstance(qrs, list):
            errs.append("template.quickReplies: must be a list")
            qrs = []
        elif len(qrs) > MAX_QUICK_REPLIES:
            errs.append(f"template.quickReplies: {len(qrs)} > {MAX_QUICK_REPLIES}")
        for i, qr in enumerate(qrs):
            qp = f"template.quickReplies[{i}]"
            if not isinstance(qr, dict):
                errs.append(f"{qp}: must be an object")
                continue
            _need_str(qr, "label", qp, errs, max_units=QUICK_REPLY_LABEL_MAX)
            if qr.get("action") != "message":
                errs.append(f"{qp}.action: must be 'message'")
            _need_str(qr, "messageText", qp, errs)
    try:
        size = len(json.dumps(sr, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8"))
    except (TypeError, ValueError, RecursionError) as exc:
        errs.append(f"payload: not JSON-serialisable ({type(exc).__name__})")
    else:
        if size > MAX_PAYLOAD_BYTES:
            errs.append(f"payload: {size} > {MAX_PAYLOAD_BYTES} bytes")
    return errs
