"""Provider-neutral LLM layer.

``build_providers`` is the only factory app.py uses. In TEST_MODE it returns {"fake": FakeLLMProvider}
and the router chains are rewritten by app.py to use provider "fake".

Importing this package is cheap: provider modules (and their SDKs) are imported lazily by
``build_providers``; ``trusted_action_agent.llm.router`` depends only on the standard library and interfaces.
"""
from __future__ import annotations

import logging
from typing import Mapping

from trusted_action_agent.interfaces import FakeScript, LLMProvider, LLMSettings

__all__ = ["build_providers"]

_KEY_ENV = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY"}


def build_providers(
    settings: LLMSettings,
    env: Mapping[str, str],
    *,
    test_mode: bool,
    fake_script: FakeScript | None = None,
) -> dict[str, LLMProvider]:
    """Return providers keyed by name. Real mode: create only providers whose key is present in env
    (ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY); missing ones are skipped (router skips chain
    entries whose provider is absent). SDK clients get timeout=settings max timeout and
    max_retries=settings.sdk_max_retries (created lazily on first call; no network here).
    Test mode: {"fake": FakeLLMProvider(fake_script)}."""
    from trusted_action_agent.llm.router import emit

    providers: dict[str, LLMProvider] = {}
    if test_mode:
        from trusted_action_agent.llm.fake_provider import FakeLLMProvider

        providers["fake"] = FakeLLMProvider(fake_script)
    else:
        keys = {name: (env.get(var) or "").strip() for name, var in _KEY_ENV.items()}
        if keys["anthropic"]:
            from trusted_action_agent.llm.anthropic_provider import AnthropicProvider

            providers["anthropic"] = AnthropicProvider(keys["anthropic"], settings)
        if keys["openai"]:
            from trusted_action_agent.llm.openai_provider import OpenAIProvider

            providers["openai"] = OpenAIProvider(keys["openai"], settings)
        if keys["gemini"]:
            from trusted_action_agent.llm.gemini_provider import GeminiProvider

            providers["gemini"] = GeminiProvider(keys["gemini"], settings)

    wanted = {spec.provider for spec in (*settings.main_chain, *settings.guard_chain)}
    missing = [] if test_mode else sorted(wanted - set(providers))  # app.py rewrites chains to "fake" in TEST_MODE
    level = logging.WARNING if (missing or not providers) else logging.INFO
    emit("llm.providers", "llm providers built", level=level, providers=sorted(providers),
         missing_for_chain=missing, test_mode=test_mode)
    return providers
