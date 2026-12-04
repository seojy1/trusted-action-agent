"""Fallback router with circuit breakers and a turn budget.

Algorithm:
  complete(request, role, deadline, sticky):
    chain = settings.guard_chain if role == "guard" else settings.main_chain
    min_needed = settings.min_remaining_for_fallback_s for "main"; GUARD_MIN_REMAINING_S for "guard"
      (the classifier is advisory and short; the main-answer threshold would starve it when the caller
      passes a short deadline).
    if sticky=(provider, model): try ONLY that entry once; any LLMError propagates (caller restarts the
      turn without provider_blocks). Breaker state is still updated. A blocked provider / open breaker
      raises LLMError at once without calling it; too little budget raises AllProvidersFailed("budget");
      an image-blind provider (see Images) asked to take an image turn raises LLMError BAD_REQUEST.
    else: for each ModelSpec in chain (skipping absent providers, open breakers, blocked providers,
      models that already answered 400 in this call and, on image turns, image-blind providers):
      remaining = deadline - clock(); if remaining < min_needed: raise AllProvidersFailed(errors, "budget").
      req.timeout_s = min(spec.timeout_s, remaining - 1); role "main": effort/max_tokens from the spec;
      role "guard": the request values win (the classifier sets them); json_schema requests get
      max_tokens >= STRUCTURED_MIN_MAX_TOKENS (thinking/reasoning tokens count toward the cap).
      req.thinking = spec.thinking for both roles (chain ``+nothink`` -> "off").
      A response with stop_reason "max_tokens" is returned (not an error) and logged as ``llm.max_tokens``
      (WARNING: provider, model, role, max_tokens, effort, thinking, output/reasoning tokens).
      provider.complete runs under asyncio.wait_for(timeout_s + HARD_TIMEOUT_GRACE_S): SDK timeouts are
      per read, not total, so this is the hard per-call cap.
      success -> breaker.ok(); accumulate usage; LLMResponse.provider/model normalised to the chain entry
        (so ``sticky=(resp.provider, resp.model)`` always names a router key); return.
      except LLMError as e (raw exceptions are wrapped as UNKNOWN): record; classify:
        AUTH / BILLING (402, or 400/429 with a spend/credit message) -> block the provider for
          provider_block_on_auth_billing_s; continue to next entry
        BAD_REQUEST (other 4xx) -> log at ERROR (code bug), stop trying this model, continue
        RATE_LIMIT / SERVER / TIMEOUT / NETWORK / UNKNOWN -> breaker.fail(); continue
    raise AllProvidersFailed(errors, "exhausted")  ("unavailable" when nothing could be tried)
  Refusals are NOT errors: the provider returns stop_reason="refusal" and the caller renders a template.
  No retry-after sleeping; no same-model retries (SDK max_retries=0). Breaker (per provider/model):
  N failures within window -> open for breaker_open_s; afterwards ONE trial call at a time (half-open;
  concurrent turns keep skipping it meanwhile): success closes it, failure re-opens it at once.

Images: a provider declares ``accepts_images`` (``LLMProvider`` protocol; a provider without the
attribute counts as True). GeminiProvider sets it False because its adapter sends text only. A request
is an image turn when its last user message with ``image_urls`` has downloaded ``image_data``; such a
request never goes to an image-blind provider, because that model would answer without seeing the
picture. ``accepts_images(role)`` reports, without changing any state, whether some chain entry could
take an image right now (configured, image-capable, not blocked, breaker allowing a call); the turn
handler checks it before the LLM step and answers with a fixed "media unavailable" reply when it is
False.
"""
from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

from trusted_action_agent.interfaces import (
    JSON,
    AllProvidersFailed,
    Clock,
    LLMError,
    LLMErrorKind,
    LLMProvider,
    LLMRequest,
    LLMResponse,
    LLMSettings,
    ModelSpec,
    Usage,
)
from trusted_action_agent.llm.errors import short_message

__all__ = ["LLMRouter", "HARD_TIMEOUT_GRACE_S", "GUARD_MIN_REMAINING_S", "STRUCTURED_MIN_MAX_TOKENS", "emit"]

log = logging.getLogger("trusted_action_agent.llm")

#: Extra seconds on top of the per-call timeout before the router cancels a provider call itself.
HARD_TIMEOUT_GRACE_S = 1.0
#: Minimum remaining budget for a guard-classifier call (see module docstring).
GUARD_MIN_REMAINING_S = 1.0
#: Floor for max_tokens on structured-output (json_schema) requests: adaptive thinking (Haiku/Sonnet 5.5)
#: and reasoning tokens (OpenAI) count toward the cap, so a 300-token guard cap can stop with
#: "max_tokens" before any JSON. A cap is not billed unless used, so the floor only costs on long outputs.
STRUCTURED_MIN_MAX_TOKENS = 1024

_BLOCK_KINDS = frozenset({LLMErrorKind.AUTH, LLMErrorKind.BILLING})
_BREAKER_KINDS = frozenset({
    LLMErrorKind.RATE_LIMIT, LLMErrorKind.SERVER, LLMErrorKind.TIMEOUT, LLMErrorKind.NETWORK, LLMErrorKind.UNKNOWN,
})


def _carries_image(request: LLMRequest) -> bool:
    """True when providers would attach image data (the last user message with image URLs has some)."""
    for msg in reversed(request.messages):
        if msg.role == "user" and msg.image_urls:
            return any(url in msg.image_data for url in msg.image_urls)
    return False


def _accepts_images(provider: LLMProvider) -> bool:
    # A provider that drops image input declares ``accepts_images = False``.
    return bool(getattr(provider, "accepts_images", True))


def emit(event: str, msg: str = "", *, level: int = logging.INFO, **fields: Any) -> None:
    """``logging_setup.log_event`` with a plain-logging fallback (import failure or formatter bug):
    logging must never break an LLM call."""
    try:
        from trusted_action_agent.logging_setup import log_event

        log_event(log, event, msg, level=level, **fields)
    except Exception:  # noqa: BLE001
        try:
            log.log(level, msg or event, extra={"event": event, "fields": fields})
        except Exception:  # noqa: BLE001
            pass


@dataclass(slots=True)
class _Breaker:
    failures: deque[float] = field(default_factory=deque)
    open_until: float = 0.0
    half_open: bool = False  # armed when opened; the first call after the open period is a trial
    probing: bool = False  # a half-open trial call is in flight: everyone else keeps skipping
    last_kind: LLMErrorKind | None = None

    def allows(self, now: float) -> bool:
        return now >= self.open_until and not (self.half_open and self.probing)

    def state(self, now: float) -> str:
        if now < self.open_until:
            return "open"
        return "half_open" if self.half_open else "closed"

    def fail(self, now: float, kind: LLMErrorKind, settings: LLMSettings) -> bool:
        """Record a failure; True when this failure opened the breaker."""
        self.last_kind = kind
        if not self.half_open:
            while self.failures and now - self.failures[0] > settings.breaker_window_s:
                self.failures.popleft()
            self.failures.append(now)
            if len(self.failures) < settings.breaker_failures:
                return False
        self.open_until = now + settings.breaker_open_s
        self.half_open = True
        self.failures.clear()
        return True

    def ok(self) -> bool:
        """Record a success; True when it closed a half-open breaker."""
        closed = self.half_open
        self.failures.clear()
        self.half_open = False
        self.open_until = 0.0
        return closed


@dataclass(slots=True)
class _Block:
    until: float
    kind: LLMErrorKind


@dataclass(slots=True)
class _Stats:
    calls: int = 0
    errors: int = 0
    last_error: str | None = None
    last_latency_ms: float | None = None


class LLMRouter:
    def __init__(self, providers: Mapping[str, LLMProvider], settings: LLMSettings, *, clock: Clock = time.monotonic) -> None:
        self.providers = dict(providers)
        self.settings = settings
        self.clock = clock
        self._breakers: dict[tuple[str, str], _Breaker] = {}
        self._blocks: dict[str, _Block] = {}
        self._stats: dict[tuple[str, str], _Stats] = {}
        self._usage = Usage()

    async def complete(
        self,
        request: LLMRequest,
        *,
        role: Literal["main", "guard"] = "main",
        deadline: float,
        sticky: tuple[str, str] | None = None,
        avoid: frozenset[tuple[str, str]] | set[tuple[str, str]] = frozenset(),
    ) -> LLMResponse:
        """``avoid``: (provider, model) keys tried only after every other chain entry (the handler
        passes the model whose sticky step just failed, so a healthy fallback answers first).
        A request that carries image data skips providers that do not accept images."""
        chain = self._chain(role)
        if avoid:
            chain = [s for s in chain if (s.provider, s.model) not in avoid] + \
                    [s for s in chain if (s.provider, s.model) in avoid]
        min_needed = GUARD_MIN_REMAINING_S if role == "guard" else self.settings.min_remaining_for_fallback_s
        if sticky is not None:
            return await self._complete_sticky(request, role, deadline, sticky, chain, min_needed)

        errors: list[LLMError] = []
        if not self._has_budget(deadline, min_needed):
            raise self._budget_exhausted(errors, role, deadline)
        bad_models: set[tuple[str, str]] = set()
        images = _carries_image(request)
        for spec in chain:
            key = (spec.provider, spec.model)
            provider = self.providers.get(spec.provider)
            now = self.clock()
            if provider is None or key in bad_models or self._active_block(spec.provider, now) is not None:
                continue
            if images and not _accepts_images(provider):
                continue  # it would answer without seeing the image
            if not self._breaker(key).allows(now):
                continue
            if not self._has_budget(deadline, min_needed):
                raise self._budget_exhausted(errors, role, deadline)
            try:
                return await self._attempt(provider, spec, request, role, deadline)
            except LLMError as err:
                errors.append(err)
                if err.kind is LLMErrorKind.BAD_REQUEST:
                    bad_models.add(key)
        reason = "exhausted" if errors else "unavailable"
        emit("llm.error", "all providers failed", level=logging.ERROR, role=role, reason=reason,
             kinds=[e.kind.value for e in errors])
        raise AllProvidersFailed(errors, reason)

    def status(self) -> JSON:
        """Breaker/provider-block state for /healthz and logs: {"<provider>/<model>": {...}}."""
        now = self.clock()
        keys: list[tuple[str, str]] = []
        chain_keys = [(s.provider, s.model) for s in (*self.settings.main_chain, *self.settings.guard_chain)]
        for key in (*chain_keys, *self._breakers, *self._stats):
            if key not in keys:
                keys.append(key)
        out: JSON = {}
        for provider, model in keys:
            breaker = self._breakers.get((provider, model))
            stats = self._stats.get((provider, model)) or _Stats()
            block = self._active_block(provider, now)
            out[f"{provider}/{model}"] = {
                "configured": provider in self.providers,
                "state": breaker.state(now) if breaker else "closed",
                "recent_failures": len(breaker.failures) if breaker else 0,
                "open_for_s": round(max(0.0, breaker.open_until - now), 1) if breaker else 0.0,
                "blocked_for_s": round(block.until - now, 1) if block else 0.0,
                "block_reason": block.kind.value if block else None,
                "calls": stats.calls,
                "errors": stats.errors,
                "last_error": stats.last_error,
                "last_latency_ms": stats.last_latency_ms,
            }
        return out

    def usage_totals(self) -> Usage:
        return dataclasses.replace(self._usage)

    def accepts_images(self, role: Literal["main", "guard"] = "main") -> bool:
        """True when a chain entry could take an image now: its provider is configured, accepts images,
        is not blocked and its breaker allows a call. Nothing is changed."""
        now = self.clock()
        for spec in self._chain(role):
            provider = self.providers.get(spec.provider)
            breaker = self._breakers.get((spec.provider, spec.model))
            if (provider is not None and _accepts_images(provider) and self._active_block(spec.provider, now) is None
                    and (breaker is None or breaker.allows(now))):
                return True
        return False

    # -- internals -------------------------------------------------------------------------------

    def _chain(self, role: str) -> list[ModelSpec]:
        return list(self.settings.guard_chain if role == "guard" else self.settings.main_chain)

    def _has_budget(self, deadline: float, min_needed: float) -> bool:
        remaining = deadline - self.clock()
        return remaining >= min_needed and remaining > 1.0

    def _budget_exhausted(self, errors: list[LLMError], role: str, deadline: float) -> AllProvidersFailed:
        emit("llm.error", "turn budget exhausted", level=logging.WARNING, role=role, reason="budget",
             remaining_s=round(deadline - self.clock(), 2), kinds=[e.kind.value for e in errors])
        return AllProvidersFailed(errors, "budget")

    def _breaker(self, key: tuple[str, str]) -> _Breaker:
        breaker = self._breakers.get(key)
        if breaker is None:
            breaker = self._breakers[key] = _Breaker()
        return breaker

    def _active_block(self, provider: str, now: float) -> _Block | None:
        block = self._blocks.get(provider)
        return block if block is not None and now < block.until else None

    def _find_spec(self, chain: list[ModelSpec], provider: str, model: str, request: LLMRequest) -> ModelSpec:
        for spec in (*chain, *self.settings.main_chain, *self.settings.guard_chain):
            if spec.provider == provider and spec.model == model:
                return spec
        return ModelSpec(provider, model, request.effort, request.max_tokens, request.timeout_s,
                         getattr(request, "thinking", "auto"))

    async def _complete_sticky(
        self,
        request: LLMRequest,
        role: str,
        deadline: float,
        sticky: tuple[str, str],
        chain: list[ModelSpec],
        min_needed: float,
    ) -> LLMResponse:
        provider_name, model = sticky
        provider = self.providers.get(provider_name)
        if provider is None:
            raise LLMError(LLMErrorKind.UNKNOWN, provider_name, model, "sticky provider is not configured")
        if _carries_image(request) and not _accepts_images(provider):
            raise LLMError(LLMErrorKind.BAD_REQUEST, provider_name, model, "provider does not accept images")
        if not self._has_budget(deadline, min_needed):
            raise self._budget_exhausted([], role, deadline)
        now = self.clock()
        block = self._active_block(provider_name, now)
        if block is not None:
            raise LLMError(block.kind, provider_name, model, "provider blocked (auth/billing)")
        breaker = self._breaker((provider_name, model))
        if not breaker.allows(now):
            raise LLMError(breaker.last_kind or LLMErrorKind.SERVER, provider_name, model, "circuit open")
        spec = self._find_spec(chain, provider_name, model, request)
        return await self._attempt(provider, spec, request, role, deadline)

    def _shape(self, request: LLMRequest, spec: ModelSpec, role: str, timeout_s: float) -> LLMRequest:
        effort, max_tokens = (request.effort, request.max_tokens) if role == "guard" else (spec.effort, spec.max_tokens)
        if request.json_schema is not None:
            max_tokens = max(max_tokens, STRUCTURED_MIN_MAX_TOKENS)
        # thinking off is a property of the chain entry (``+nothink``), for both roles
        thinking = getattr(spec, "thinking", "auto") or "auto"
        return dataclasses.replace(request, timeout_s=timeout_s, effort=effort, max_tokens=max_tokens,
                                   thinking=thinking)

    async def _attempt(
        self, provider: LLMProvider, spec: ModelSpec, request: LLMRequest, role: str, deadline: float
    ) -> LLMResponse:
        started = self.clock()
        limit_s = spec.timeout_s
        if role == "guard" and request.timeout_s > 0:
            # the classifier's own timeout (GUARD_CLASSIFIER_TIMEOUT_S): the router must time the call
            # out itself - not be cancelled from outside - so breaker/stats/log record the failure
            limit_s = min(limit_s, request.timeout_s)
        timeout_s = max(0.1, min(limit_s, deadline - started - 1.0))
        shaped = self._shape(request, spec, role, timeout_s)
        self._stats_for(spec).calls += 1
        breaker = self._breaker((spec.provider, spec.model))
        probe = breaker.half_open  # only reached when allowed, so this is the half-open trial call
        breaker.probing = breaker.probing or probe
        try:
            response = await asyncio.wait_for(
                provider.complete(shaped, model=spec.model), timeout=timeout_s + HARD_TIMEOUT_GRACE_S
            )
        except LLMError as err:
            self._on_failure(spec, err, role, started)
            raise
        except TimeoutError:
            err = LLMError(LLMErrorKind.TIMEOUT, spec.provider, spec.model, f"no answer within {timeout_s:.1f}s")
            self._on_failure(spec, err, role, started)
            raise err from None
        except Exception as exc:  # a provider bug must never escape as a raw exception
            err = LLMError(LLMErrorKind.UNKNOWN, spec.provider, spec.model,
                           f"{type(exc).__name__}: {short_message(exc)}")
            self._on_failure(spec, err, role, started)
            raise err from exc
        finally:
            if probe:
                breaker.probing = False
        if response.provider != spec.provider or response.model != spec.model:
            response = dataclasses.replace(response, provider=spec.provider, model=spec.model)
        self._on_success(spec, response, role, started, shaped)
        return response

    def _stats_for(self, spec: ModelSpec) -> _Stats:
        key = (spec.provider, spec.model)
        stats = self._stats.get(key)
        if stats is None:
            stats = self._stats[key] = _Stats()
        return stats

    def _on_success(self, spec: ModelSpec, response: LLMResponse, role: str, started: float,
                    shaped: LLMRequest | None = None) -> None:
        latency_ms = round((self.clock() - started) * 1000.0, 1)
        stats = self._stats_for(spec)
        stats.last_latency_ms = latency_ms
        usage = response.usage
        self._usage.input_tokens += usage.input_tokens
        self._usage.output_tokens += usage.output_tokens
        self._usage.cache_read_tokens += usage.cache_read_tokens
        self._usage.cache_write_tokens += usage.cache_write_tokens
        self._usage.reasoning_tokens += getattr(usage, "reasoning_tokens", 0) or 0
        if self._breaker((spec.provider, spec.model)).ok():
            emit("llm.breaker", "circuit closed", provider=spec.provider, model=spec.model)
        emit("llm.call", "", provider=spec.provider, model=spec.model, role=role, latency_ms=latency_ms,
             usage=dataclasses.asdict(usage), stop_reason=response.stop_reason,
             tool_calls=len(response.tool_calls), refusal_category=response.refusal_category,
             request_id=response.request_id)
        if response.stop_reason == "max_tokens":
            # the output cap was hit (thinking / reasoning count toward it): the text is cut or empty and
            # tool calls were dropped. The caller never sends a cut answer as complete (handler -> fixed text).
            emit("llm.max_tokens", "output cap reached; answer cut", level=logging.WARNING,
                 provider=spec.provider, model=spec.model, role=role,
                 max_tokens=shaped.max_tokens if shaped is not None else spec.max_tokens,
                 effort=shaped.effort if shaped is not None else spec.effort,
                 thinking=getattr(shaped, "thinking", "auto") if shaped is not None else spec.thinking,
                 output_tokens=usage.output_tokens, reasoning_tokens=getattr(usage, "reasoning_tokens", 0),
                 text_chars=len(response.text or ""), request_id=response.request_id)

    def _on_failure(self, spec: ModelSpec, err: LLMError, role: str, started: float) -> None:
        now = self.clock()
        latency_ms = round((now - started) * 1000.0, 1)
        stats = self._stats_for(spec)
        stats.errors += 1
        stats.last_error = err.kind.value
        stats.last_latency_ms = latency_ms
        level = logging.ERROR if err.kind is LLMErrorKind.BAD_REQUEST else logging.WARNING
        emit("llm.error", short_message(err.message), level=level, provider=spec.provider, model=spec.model,
             role=role, kind=err.kind.value, status=err.status, latency_ms=latency_ms,
             retry_after_s=err.retry_after_s, request_id=err.request_id)
        if err.kind in _BLOCK_KINDS:
            block_s = self.settings.provider_block_on_auth_billing_s
            self._blocks[spec.provider] = _Block(until=now + block_s, kind=err.kind)
            emit("llm.breaker", "provider blocked", level=logging.ERROR, provider=spec.provider,
                 kind=err.kind.value, blocked_for_s=block_s)
        elif err.kind in _BREAKER_KINDS:
            if self._breaker((spec.provider, spec.model)).fail(now, err.kind, self.settings):
                emit("llm.breaker", "circuit opened", level=logging.WARNING, provider=spec.provider,
                     model=spec.model, kind=err.kind.value, open_for_s=self.settings.breaker_open_s)
