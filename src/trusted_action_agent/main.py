"""Module entry point for the messaging agent."""
from __future__ import annotations

import sys

from trusted_action_agent.app import (
    EXIT_CONFIG,
    EXIT_ERROR,
    EXIT_GATEWAY_FATAL,
    EXIT_OK,
    Runtime,
    RuntimeOverrides,
    build_runtime,
    main,
)

__all__ = [
    "EXIT_CONFIG",
    "EXIT_ERROR",
    "EXIT_GATEWAY_FATAL",
    "EXIT_OK",
    "Runtime",
    "RuntimeOverrides",
    "build_runtime",
    "main",
]

if __name__ == "__main__":
    sys.exit(main())
