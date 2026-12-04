"""Config-driven action-server tool layer.

  openapi_loader  OpenAPI 3.x / Swagger 2.0 / registry YAML (+ overrides) -> EndpointSpec list
  schema          strict-mode schema sanitiser, argument validation, schema/arg surgery helpers
  registry        ToolRegistry: tool specs for the LLM, resolve/validate calls, WRITE summaries,
                  describe()/lint (CLI: python -m trusted_action_agent.tools.registry SPEC [OVERRIDES])
  http_client     ActionClient: httpx calls with timeouts, retries (READ only), idempotency keys,
                  injected identity, 429 cool-down and untrusted-response sanitising

Exports are lazy (PEP 562) so ``python -m trusted_action_agent.tools.registry`` does not import the module twice.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from trusted_action_agent.tools.http_client import ActionClient
    from trusted_action_agent.tools.registry import ToolRegistry

__all__ = ["ActionClient", "ToolRegistry"]


def __getattr__(name: str) -> Any:
    if name == "ActionClient":
        from trusted_action_agent.tools.http_client import ActionClient

        return ActionClient
    if name == "ToolRegistry":
        from trusted_action_agent.tools.registry import ToolRegistry

        return ToolRegistry
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
