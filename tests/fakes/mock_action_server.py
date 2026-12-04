"""Settings for the local library fixture."""

from pathlib import Path
from typing import Any

from trusted_action_agent.interfaces import ToolsSettings

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "library"


def mock_tools_settings(**changes: Any) -> ToolsSettings:
    settings = {
        "spec_path": str(EXAMPLE / "openapi.yaml"),
        "overrides_path": str(EXAMPLE / "actions.yaml"),
        "api_key": "local-demo-key",
    }
    settings.update(changes)
    return ToolsSettings(**settings)
