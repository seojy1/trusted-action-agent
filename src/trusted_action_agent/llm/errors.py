"""Error classification helpers shared by providers.

``kind_from_status`` maps an HTTP status (+ the error text) to an ``LLMErrorKind``; the router decides
what to do with each kind (see llm.router). ``transport_error_kind`` recognises timeout / connection
exceptions from any HTTP stack (httpx, httpx2, aiohttp, asyncio) by class name, so providers do not
have to import those libraries. Nothing here performs I/O.
"""
from __future__ import annotations

from typing import Any

from trusted_action_agent.interfaces import LLMErrorKind

__all__ = [
    "kind_from_status",
    "SPEND_LIMIT_MARKERS",
    "QUOTA_429_MARKERS",
    "AUTH_400_MARKERS",
    "transport_error_kind",
    "retry_after_seconds",
    "short_message",
]

#: Substrings (lower-case) in a 400 body that mean "money/limits", which must trigger a provider switch.
SPEND_LIMIT_MARKERS: tuple[str, ...] = (
    "spend limit", "usage limit", "credit balance", "insufficient_quota", "billing", "quota",
)
#: A 429 is normally transient (breaker, next provider). Only these unambiguous "out of money" markers
#: turn it into BILLING (e.g. OpenAI ``insufficient_quota``). Gemini's ordinary per-minute 429 also says
#: "quota", so the generic word is deliberately not in this list.
QUOTA_429_MARKERS: tuple[str, ...] = ("insufficient_quota", "spend limit", "spend_limit", "credit balance")
#: Gemini answers a bad API key with 400 INVALID_ARGUMENT; that is an AUTH problem (block the provider).
AUTH_400_MARKERS: tuple[str, ...] = ("api key not valid", "api_key_invalid", "invalid api key", "invalid x-api-key")

_NETWORK_CLASS_NAMES = frozenset({
    "APIConnectionError", "TransportError", "NetworkError", "ConnectError", "ReadError", "WriteError",
    "RemoteProtocolError", "ProtocolError", "ClientConnectionError", "ClientConnectorError",
    "ServerDisconnectedError", "ClientOSError", "ClientPayloadError",
})


def _has_any(text: str, markers: tuple[str, ...]) -> bool:
    return any(marker in text for marker in markers)


def kind_from_status(status: int | None, message: str = "") -> LLMErrorKind:
    """400 -> BAD_REQUEST (BILLING when a SPEND_LIMIT_MARKERS substring is present, AUTH for an invalid
    API key), 401/403 -> AUTH, 402 -> BILLING, 408 -> TIMEOUT, 429 -> RATE_LIMIT (BILLING for
    QUOTA_429_MARKERS), 409 and >=500 (incl. 529) -> SERVER, other 4xx (404 unknown model, 413, 422)
    -> BAD_REQUEST, None -> NETWORK."""
    if status is None:
        return LLMErrorKind.NETWORK
    text = (message or "").lower()
    if status == 400:
        if _has_any(text, SPEND_LIMIT_MARKERS):
            return LLMErrorKind.BILLING
        if _has_any(text, AUTH_400_MARKERS):
            return LLMErrorKind.AUTH
        return LLMErrorKind.BAD_REQUEST
    if status in (401, 403):
        return LLMErrorKind.AUTH
    if status == 402:
        return LLMErrorKind.BILLING
    if status == 408:
        return LLMErrorKind.TIMEOUT
    if status == 429:
        return LLMErrorKind.BILLING if _has_any(text, QUOTA_429_MARKERS) else LLMErrorKind.RATE_LIMIT
    if status == 409 or status >= 500:
        return LLMErrorKind.SERVER
    if 400 <= status < 500:
        return LLMErrorKind.BAD_REQUEST
    return LLMErrorKind.UNKNOWN


def transport_error_kind(exc: BaseException) -> LLMErrorKind | None:
    """TIMEOUT for timeout-like exceptions, NETWORK for connection-like ones, else None."""
    if isinstance(exc, TimeoutError):
        return LLMErrorKind.TIMEOUT
    names = [cls.__name__ for cls in type(exc).__mro__]
    if any("Timeout" in name for name in names):
        return LLMErrorKind.TIMEOUT
    if isinstance(exc, OSError) or any(name in _NETWORK_CLASS_NAMES for name in names):
        return LLMErrorKind.NETWORK
    return None


def retry_after_seconds(headers: Any) -> float | None:
    """Parse ``retry-after-ms`` / ``retry-after`` (seconds) from response headers; None if absent.
    Informational only: the router never sleeps on it (no retry storms)."""
    if headers is None:
        return None
    for name, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        try:
            raw = headers.get(name)
        except Exception:  # noqa: BLE001 - odd header containers must not break error mapping
            return None
        if raw is None:
            continue
        try:
            value = float(raw) * scale
        except (TypeError, ValueError):
            continue  # HTTP-date form: ignored
        if value >= 0:
            return value
    return None


def short_message(text: Any, limit: int = 300) -> str:
    """One-line, length-capped error text for logs and LLMError messages."""
    flat = " ".join(str(text or "").split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."
