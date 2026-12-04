"""Entry points stay a thin alias of the single composition root in trusted_action_agent.app."""
from __future__ import annotations

import pytest

from trusted_action_agent import app, main as main_module


def test_main_module_reexports_the_app_composition_root() -> None:
    assert main_module.main is app.main
    assert main_module.build_runtime is app.build_runtime
    assert main_module.RuntimeOverrides is app.RuntimeOverrides
    assert (main_module.EXIT_OK, main_module.EXIT_ERROR, main_module.EXIT_CONFIG, main_module.EXIT_GATEWAY_FATAL) == (0, 1, 2, 3)


def test_dunder_main_uses_the_same_main() -> None:
    import trusted_action_agent.__main__ as dunder

    assert dunder.main is app.main


def test_version_flag_exits_cleanly(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main_module.main(["--version"])
    assert exc.value.code == 0
    assert "trusted-action-agent" in capsys.readouterr().out
