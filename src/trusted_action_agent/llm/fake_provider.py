"""Deterministic LLM provider driven by local rules or queued responses."""
from __future__ import annotations

import asyncio
import dataclasses
import itertools
import re
import time
from typing import Any

from trusted_action_agent.interfaces import (
    FakeRule,
    FakeScript,
    LLMError,
    LLMErrorKind,
    LLMMessage,
    LLMRequest,
    LLMResponse,
    ProviderBlocks,
    StopReason,
    ToolCall,
    Usage,
)

__all__ = ["FakeLLMProvider", "DEFAULT_TEST_SCRIPT", "GUARD_ALLOW_JSON"]

GUARD_ALLOW_JSON = '{"verdict":"allow","category":"normal","complexity":"simple"}'
_FLAGS = re.DOTALL | re.IGNORECASE
_PLACEHOLDER = re.compile(r"\{(\w+)\}")
_INTEGER = re.compile(r"[+-]?\d+")
#: agent.prompts.evidence_note: a "[시스템 알림]" header line + the source="earlier_turns" data block.
_EVIDENCE_BLOCK = re.compile(
    r"\n*\[시스템 알림\][^\n]*\n<action_server_data[^>\n]*source=\"earlier_turns\"[^>\n]*>.*?</action_server_data>",
    re.DOTALL)
_STATUS: dict[LLMErrorKind, int] = {
    LLMErrorKind.BAD_REQUEST: 400, LLMErrorKind.AUTH: 401, LLMErrorKind.BILLING: 402,
    LLMErrorKind.RATE_LIMIT: 429, LLMErrorKind.SERVER: 529,
}


DEFAULT_TEST_SCRIPT = FakeScript(default_text="안녕하세요. 요청을 말씀해 주세요.")


def _fill(value: Any, groups: dict[str, str]) -> Any:
    """Replace "{name}" placeholders with named regex groups (recursively in dicts/lists)."""
    if isinstance(value, str):
        whole = _PLACEHOLDER.fullmatch(value)
        if whole and whole.group(1) in groups and _INTEGER.fullmatch(groups[whole.group(1)]):
            return int(groups[whole.group(1)])
        return _PLACEHOLDER.sub(lambda m: groups.get(m.group(1), m.group(0)), value)
    if isinstance(value, dict):
        return {key: _fill(item, groups) for key, item in value.items()}
    if isinstance(value, list):
        return [_fill(item, groups) for item in value]
    return value


def _match_target(messages: list[LLMMessage]) -> str:
    """Text the rules are matched against: the joined tool results, or the last user message without the
    handler's earlier-turns evidence note (it quotes old tool results; a rule like "<action_server_data"
    must keep meaning "a tool result just came back")."""
    if not messages:
        return ""
    last = messages[-1]
    if last.role == "tool":
        return "\n".join(("[tool_error] " + r.content) if r.is_error else r.content for r in last.tool_results)
    return _EVIDENCE_BLOCK.sub("", last.content or "")


def _input_chars(request: LLMRequest) -> int:
    total = len(request.system)
    for msg in request.messages:
        total += len(msg.content or "") + sum(len(r.content) for r in msg.tool_results)
    return total


class FakeLLMProvider:
    name = "fake"

    def __init__(self, script: FakeScript | None = None) -> None:
        self.script = script or DEFAULT_TEST_SCRIPT
        self.calls: list[LLMRequest] = []
        self.models: list[str] = []
        self._queue: list[LLMResponse | LLMError] = []
        self._ids = itertools.count(1)

    def enqueue(self, item: LLMResponse | LLMError) -> None:
        self._queue.append(item)

    async def complete(self, request: LLMRequest, *, model: str) -> LLMResponse:
        index = len(self.calls)
        self.calls.append(request)
        self.models.append(model)
        started = time.monotonic()
        if self._queue:
            item = self._queue.pop(0)
            if isinstance(item, LLMError):
                raise item
            return dataclasses.replace(item, provider=self.name, model=model)

        rule, match = self._find_rule(request)
        if rule is None or match is None:
            if request.json_schema is not None:
                text = GUARD_ALLOW_JSON
            else:
                hint = self.script.default_quick_hint
                text = self.script.default_text + (f"\n{hint}" if hint else "")
            return self._response(request, model, index, started, text, [], "end_turn", None)

        if rule.delay_s > 0:
            if rule.delay_s > request.timeout_s:
                await asyncio.sleep(request.timeout_s)
                raise LLMError(LLMErrorKind.TIMEOUT, self.name, model, f"scripted delay {rule.delay_s}s > timeout")
            await asyncio.sleep(rule.delay_s)
        if rule.raise_kind is not None:
            raise LLMError(rule.raise_kind, self.name, model, f"scripted failure ({rule.pattern})",
                           status=_STATUS.get(rule.raise_kind))

        groups = {key: value for key, value in match.groupdict().items() if value is not None}
        calls = [
            ToolCall(id=f"fake-call-{next(self._ids)}", name=str(spec["name"]),
                     arguments=_fill(dict(spec.get("arguments") or {}), groups))
            for spec in rule.tool_calls
        ]
        stop: StopReason = rule.stop_reason
        if stop in ("refusal", "max_tokens"):
            calls = []
        elif calls:
            stop = "tool_use"
        category = rule.refusal_category if stop == "refusal" else None
        return self._response(request, model, index, started, _fill(rule.text, groups), calls, stop, category)

    def _find_rule(self, request: LLMRequest) -> tuple[FakeRule | None, re.Match[str] | None]:
        target = _match_target(request.messages)
        for rule in self.script.rules:
            if rule.tool_calls and (not request.tools or request.tools_disabled):
                continue
            match = re.search(rule.pattern, target, _FLAGS)
            if match is not None:
                return rule, match
        return None, None

    def _response(
        self,
        request: LLMRequest,
        model: str,
        index: int,
        started: float,
        text: str,
        calls: list[ToolCall],
        stop: StopReason,
        category: str | None,
    ) -> LLMResponse:
        assistant = LLMMessage(
            role="assistant", content=text, tool_calls=list(calls),
            provider_blocks=ProviderBlocks(self.name, model, {"n": index}),
        )
        return LLMResponse(
            text=text,
            tool_calls=calls,
            stop_reason=stop,
            provider=self.name,
            model=model,
            usage=Usage(input_tokens=_input_chars(request) // 4, output_tokens=max(1, len(text) // 4)),
            latency_ms=(time.monotonic() - started) * 1000.0,
            assistant_message=assistant,
            refusal_category=category,
            request_id=f"fake-{index}",
        )
