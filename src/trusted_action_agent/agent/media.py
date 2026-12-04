"""Bounded Kakao CDN attachments; only transcribed text survives the current turn.

A message is an attachment only when its whole trimmed body is one allowed HTTPS URL; any other
text, including several URLs, stays text. No URL or transcript is included in our logs. Downloads
never follow redirects; the audio deadline includes download, client creation and a bounded model
fallback. Only successful transcripts are cached, in a small LRU with a TTL.
"""
from __future__ import annotations

import asyncio
import base64
import logging
import os
import posixpath
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable
from urllib.parse import urlsplit

import httpx

from trusted_action_agent.agent.prompts import (
    AUDIO_TRANSCRIBE_PROMPT,
    AUDIO_TRANSCRIPT_FAILURE,
    AUDIO_TRANSCRIPT_PREFIX,
    IMAGE_ATTACHMENT,
    MEDIA_ATTACHMENT_FAILURE,
)
from trusted_action_agent.logging_setup import log_event

#: Kakao delivers one attachment per message, as a bare URL body.
MAX_ATTACHMENTS_PER_MESSAGE = 1
MAX_MEDIA_BYTES = 2 * 1024 * 1024
#: All downloads for one message together.
MAX_MESSAGE_MEDIA_BYTES = 2 * 1024 * 1024
FETCH_TIMEOUT_S = 3.0
TRANSCRIBE_REQUEST_TIMEOUT_S = 8.0
TRANSCRIBE_TIMEOUT_S = 12.0
TRANSCRIPT_CACHE_MAX_ENTRIES = 256
TRANSCRIPT_CACHE_TTL_S = 600.0
#: Transcription models (both listed in the pinned openai SDK's AudioModel type); the fallback is tried once
#: only when the default model is rejected with 400 / 404.
DEFAULT_TRANSCRIBE_MODEL = "gpt-transcribe"
FALLBACK_TRANSCRIBE_MODEL = "gpt-4o-transcribe"
_IMAGE_TYPES = frozenset({"image/jpeg", "image/png", "image/gif", "image/webp"})
#: Supported audio MIME type -> suffix of the filename sent for transcription.
_AUDIO_EXTENSIONS = {
    "audio/aac": ".aac",
    "audio/flac": ".flac",
    "audio/mp3": ".mp3",
    "audio/mpeg": ".mp3",
    "audio/mp4": ".m4a",
    "audio/m4a": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/ogg": ".ogg",
    "application/ogg": ".ogg",
    "audio/wav": ".wav",
    "audio/wave": ".wav",
    "audio/x-wav": ".wav",
    "audio/webm": ".webm",
}
#: URL path suffix -> MIME type, used when Content-Type is missing or generic and the bytes are not
#: recognised. Fixed here so the result does not depend on the OS MIME registry.
_EXTENSION_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".aac": "audio/aac",
    ".flac": "audio/flac",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".opus": "audio/ogg",
    ".wav": "audio/wav",
    ".webm": "audio/webm",
}
_GENERIC_TYPES = frozenset({"", "application/octet-stream", "binary/octet-stream"})
# ISO base media files with these brands are still images (HEIF/AVIF), not audio.
_FTYP_IMAGE_BRANDS = frozenset({b"heic", b"heix", b"hevc", b"heim", b"heis", b"mif1", b"msf1", b"avif", b"avis"})
_log = logging.getLogger("trusted_action_agent.media")


class MediaError(ValueError):
    """Invalid, unavailable or oversized media (messages never contain its URL)."""


class MediaRejected(MediaError):
    """A policy rejection must not be bypassed by a provider fetching the URL."""


@dataclass(frozen=True, slots=True)
class FetchedMedia:
    data: bytes
    content_type: str


@dataclass(slots=True)
class PreparedMedia:
    text: str
    image_urls: list[str] = field(default_factory=list)
    image_data: dict[str, str] = field(default_factory=dict)
    unavailable: bool = False


class TranscriptCache:
    """Successful transcripts by URL: least recently used entries beyond ``max_entries`` and entries
    older than ``ttl_s`` are dropped."""

    def __init__(self, *, max_entries: int, ttl_s: float, clock: Callable[[], float] = time.monotonic) -> None:
        self.max_entries = max_entries
        self.ttl_s = ttl_s
        self.clock = clock
        self._items: OrderedDict[str, tuple[float, str]] = OrderedDict()

    def __len__(self) -> int:
        return len(self._items)

    def get(self, url: str) -> str | None:
        item = self._items.get(url)
        if item is None:
            return None
        if self.clock() - item[0] >= self.ttl_s:
            del self._items[url]
            return None
        self._items.move_to_end(url)
        return item[1]

    def put(self, url: str, transcript: str) -> None:
        now = self.clock()
        for key in [key for key, (stored, _) in self._items.items() if now - stored >= self.ttl_s]:
            del self._items[key]
        self._items[url] = (now, transcript)
        self._items.move_to_end(url)
        while len(self._items) > self.max_entries:
            self._items.popitem(last=False)

    def clear(self) -> None:
        self._items.clear()


_TRANSCRIPT_CACHE = TranscriptCache(max_entries=TRANSCRIPT_CACHE_MAX_ENTRIES, ttl_s=TRANSCRIPT_CACHE_TTL_S)
_TRANSCRIPT_INFLIGHT: dict[str, asyncio.Task[str | None]] = {}


def allowed_url(url: str, host_suffix: str) -> bool:
    """Allow HTTPS subdomains of the configured media domain."""
    if not host_suffix or not isinstance(url, str) or re.search(r"[\s\\\x00-\x1f\x7f]", url):
        return False
    try:
        parsed = urlsplit(url)
        host = parsed.hostname or ""
        suffix = host_suffix.strip(".").lower()
        return (bool(suffix) and parsed.scheme.lower() == "https" and host.endswith("." + suffix)
                and all(re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", label)
                        for label in host.split("."))
                and parsed.username is None and parsed.password is None
                and parsed.port in (None, 443))
    except ValueError:
        return False


def attachment_urls(text: str, host_suffix: str) -> list[str]:
    """The attachment URLs of a message whose whole body is allowed URLs, else []."""
    words = text.split()
    if not 0 < len(words) <= MAX_ATTACHMENTS_PER_MESSAGE:
        return []
    return words if all(allowed_url(word, host_suffix) for word in words) else []


def sniff_type(data: bytes) -> str | None:
    """The supported MIME type that the leading bytes identify, else None."""
    head = bytes(data[:12])
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if head.startswith(b"RIFF") and head[8:12] == b"WEBP":
        return "image/webp"
    if head.startswith(b"RIFF") and head[8:12] == b"WAVE":
        return "audio/wav"
    if head.startswith(b"fLaC"):
        return "audio/flac"
    if head.startswith(b"OggS"):
        return "audio/ogg"
    if head.startswith(b"\x1a\x45\xdf\xa3"):
        return "audio/webm"
    if head[4:8] == b"ftyp":
        return None if head[8:12] in _FTYP_IMAGE_BRANDS else "audio/mp4"
    if head.startswith(b"ID3"):
        return "audio/mpeg"
    if len(head) >= 2 and head[0] == 0xFF:
        if head[1] & 0xF6 == 0xF0:  # ADTS frame sync, layer 0
            return "audio/aac"
        if head[1] & 0xE6 == 0xE2:  # MPEG audio frame sync, layer III
            return "audio/mpeg"
    return None


def _check_kind(content_type: str, kind: str) -> None:
    actual = "image" if content_type in _IMAGE_TYPES else "audio" if content_type in _AUDIO_EXTENSIONS else None
    if actual is None:
        raise MediaRejected("unsupported media type")
    if kind != "auto" and kind != actual:
        raise MediaRejected("unexpected media type")


async def fetch_media(url: str, *, kind: str, host_suffix: str, client: httpx.AsyncClient | None = None,
                      max_bytes: int = MAX_MEDIA_BYTES) -> FetchedMedia:
    started = time.monotonic()
    size = 0
    ok = False
    host = urlsplit(url).hostname if allowed_url(url, host_suffix) else ""
    limit = min(max_bytes, MAX_MEDIA_BYTES)
    owned = client is None
    try:
        if not host or kind not in {"image", "audio", "auto"}:
            raise MediaRejected("unsupported media URL or kind")
        if limit <= 0:
            raise MediaRejected("message media byte limit reached")
        async with asyncio.timeout(FETCH_TIMEOUT_S):
            if client is None:
                client = httpx.AsyncClient(timeout=FETCH_TIMEOUT_S, follow_redirects=False, trust_env=False)
            try:
                async with client.stream("GET", url, follow_redirects=False, timeout=FETCH_TIMEOUT_S) as response:
                    if response.is_redirect:
                        raise MediaRejected("media redirects are not allowed")
                    response.raise_for_status()
                    length = response.headers.get("content-length")
                    if length is not None and int(length) > limit:
                        raise MediaRejected("media exceeds byte limit")
                    content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                    if content_type in _GENERIC_TYPES:
                        content_type = ""  # decided from the body below
                    else:
                        _check_kind(content_type, kind)  # before reading a body we would reject
                    chunks = bytearray()
                    async for chunk in response.aiter_bytes(chunk_size=64 * 1024):
                        size += len(chunk)
                        if size > limit:
                            raise MediaRejected("media exceeds byte limit")
                        chunks.extend(chunk)
                    if not chunks:
                        raise MediaRejected("empty media")
                    if not content_type:
                        extension = posixpath.splitext(urlsplit(url).path)[1].lower()
                        content_type = sniff_type(chunks) or _EXTENSION_TYPES.get(extension, "")
                        _check_kind(content_type, kind)
                    ok = True
                    return FetchedMedia(bytes(chunks), content_type)
            finally:
                if owned:
                    await client.aclose()
    except asyncio.CancelledError:
        raise
    except MediaRejected:
        raise
    except Exception:
        # In particular HTTPStatusError contains the full URL; do not propagate it.
        raise MediaError("media fetch failed") from None
    finally:
        log_event(_log, "media.fetch", kind=kind, host=host, bytes=size,
                  ms=round((time.monotonic() - started) * 1000, 1), ok=ok)


class MediaProcessor:
    def __init__(self, *, api_key: str | None = None, model: str | None = None,
                 http_client: httpx.AsyncClient | None = None, transcription_client: Any = None,
                 enabled: bool = True, host_suffix: str = "") -> None:
        self.api_key = (os.environ.get("OPENAI_API_KEY", "") if api_key is None else api_key).strip()
        self.model = (model or os.environ.get("AUDIO_TRANSCRIBE_MODEL", "")).strip() or DEFAULT_TRANSCRIBE_MODEL
        self.http_client = http_client
        self.transcription_client = transcription_client
        self.enabled = enabled
        self.host_suffix = host_suffix.strip().lower()

    async def transcribe(self, url: str, *, fetched: FetchedMedia | None = None) -> str | None:
        if not self.enabled or not allowed_url(url, self.host_suffix):
            return None
        cached = _TRANSCRIPT_CACHE.get(url)
        if cached is not None:
            return cached
        task = _TRANSCRIPT_INFLIGHT.get(url)
        if task is None:
            task = asyncio.create_task(self._transcribe_once(url, fetched))
            _TRANSCRIPT_INFLIGHT[url] = task
        # One cancelled caller must not duplicate billing for another waiting turn.
        return await asyncio.shield(task)

    async def _transcribe_once(self, url: str, fetched: FetchedMedia | None) -> str | None:
        transcript = None
        transcribe_ms = 0.0
        try:
            async with asyncio.timeout(TRANSCRIBE_TIMEOUT_S):
                if not self.api_key and self.transcription_client is None:
                    return None
                if fetched is None:
                    fetched = await fetch_media(url, kind="audio", host_suffix=self.host_suffix, client=self.http_client)
                from openai import APIStatusError, AsyncOpenAI

                client = self.transcription_client
                owned = client is None
                if client is None:
                    client = AsyncOpenAI(api_key=self.api_key, timeout=TRANSCRIBE_REQUEST_TIMEOUT_S, max_retries=0)
                try:
                    # Derive the generated filename from the validated MIME type.
                    suffix = _AUDIO_EXTENSIONS[fetched.content_type]
                    kwargs = {
                        "file": ("voice" + suffix, fetched.data, fetched.content_type),
                        "prompt": AUDIO_TRANSCRIBE_PROMPT,
                        "response_format": "json",
                        "timeout": TRANSCRIBE_REQUEST_TIMEOUT_S,
                    }
                    language_hint = {"languages": ["ko"]} if self.model == DEFAULT_TRANSCRIBE_MODEL else {"language": "ko"}
                    api_started = time.monotonic()
                    try:
                        # Both attempts share this eight-second API window. SDK retries are off;
                        # only a 400/404 for the default model permits one fallback-model attempt.
                        async with asyncio.timeout(TRANSCRIBE_REQUEST_TIMEOUT_S):
                            try:
                                result = await client.audio.transcriptions.create(
                                    model=self.model, **kwargs, **language_hint,
                                )
                            except APIStatusError as exc:
                                if self.model != DEFAULT_TRANSCRIBE_MODEL or exc.status_code not in {400, 404}:
                                    raise
                                kwargs["timeout"] = max(0.001, TRANSCRIBE_REQUEST_TIMEOUT_S - (time.monotonic() - api_started))
                                result = await client.audio.transcriptions.create(
                                    model=FALLBACK_TRANSCRIBE_MODEL, language="ko", **kwargs,
                                )
                    finally:
                        transcribe_ms = (time.monotonic() - api_started) * 1000
                    value = getattr(result, "text", None)
                    if isinstance(value, str) and value.strip():
                        transcript = value.strip()
                finally:
                    if owned:
                        await client.close()
        except asyncio.CancelledError:
            raise
        except Exception:
            # Do not log exception bodies: an SDK error can echo media or user text.
            transcript = None
        finally:
            # Failures are not cached: a later delivery of the same URL tries again.
            if transcript is not None:
                _TRANSCRIPT_CACHE.put(url, transcript)
            _TRANSCRIPT_INFLIGHT.pop(url, None)
            log_event(_log, "media.transcribe", ms=round(transcribe_ms, 1),
                      chars=len(transcript or ""), ok=transcript is not None)
        return transcript

    async def prepare(self, text: str, *, max_chars: int | None = None) -> PreparedMedia:
        """Replace an attachment-only message with its annotation; other text is returned unchanged.

        Text longer than ``max_chars`` (the input guard's limit) is returned unchanged without any
        download, so the guard blocks it as too long."""
        if max_chars is not None and len(text) > max_chars:
            return PreparedMedia(text)
        urls = attachment_urls(text, self.host_suffix)
        if not urls:
            return PreparedMedia(text)

        image_data: dict[str, str] = {}
        annotations: list[str] = []
        has_media = False
        budget = MAX_MESSAGE_MEDIA_BYTES
        for url in dict.fromkeys(urls):
            annotation, ok, used = await self._prepare_attachment(url, image_data, budget)
            budget -= used
            annotations.append(annotation)
            has_media |= ok
        return PreparedMedia("\n".join(annotations), list(image_data), image_data, unavailable=not has_media)

    async def _prepare_attachment(self, url: str, image_data: dict[str, str], budget: int) -> tuple[str, bool, int]:
        """(annotation, readable, bytes downloaded) for one attachment URL."""
        if not self.enabled:
            return MEDIA_ATTACHMENT_FAILURE, False, 0
        used = 0
        if _TRANSCRIPT_CACHE.get(url) is not None or url in _TRANSCRIPT_INFLIGHT:
            transcript = await self.transcribe(url)
        else:
            try:
                fetched = await fetch_media(url, kind="auto", host_suffix=self.host_suffix,
                                            client=self.http_client, max_bytes=budget)
            except MediaError:
                return MEDIA_ATTACHMENT_FAILURE, False, 0
            used = len(fetched.data)
            if fetched.content_type in _IMAGE_TYPES:
                encoded = base64.b64encode(fetched.data).decode("ascii")
                image_data[url] = f"data:{fetched.content_type};base64,{encoded}"
                return IMAGE_ATTACHMENT, True, used
            # The kind of a bare URL is known only after the download; reuse those bytes.
            transcript = await self.transcribe(url, fetched=fetched)

        if transcript is None:
            return AUDIO_TRANSCRIPT_FAILURE, False, used
        return AUDIO_TRANSCRIPT_PREFIX + transcript, True, used
