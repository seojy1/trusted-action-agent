"""Eval-script plumbing: spend confirmation, API-key pre-checks, loopback gateway behind a proxy."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from scripts import HarnessError, confirm_spend, require_api_keys

_KEYS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY")


class _TtyStdin(io.StringIO):
    """A stdin that claims to be a terminal (Windows ``< NUL`` does) but has nothing to read."""

    def isatty(self) -> bool:
        return True


@pytest.fixture
def no_keys(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for key in _KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)  # no .env picked up by default


def _spend_must_not_be_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: object, **_kwargs: object) -> bool:
        raise AssertionError("confirm_spend called although the run cannot start")

    monkeypatch.setattr("scripts.bakeoff.confirm_spend", fail)
    monkeypatch.setattr("scripts.redteam.confirm_spend", fail)


# ------------------------------------------------------------------------------------------------ confirm_spend


def test_confirm_spend_with_a_closed_terminal_stdin_is_a_no(monkeypatch: pytest.MonkeyPatch,
                                                            capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr("sys.stdin", _TtyStdin(""))
    assert confirm_spend("REAL LLM run", assume_yes=False) is False
    assert "pass --yes to confirm" in capsys.readouterr().err


def test_confirm_spend_ctrl_c_at_the_prompt_is_a_no(monkeypatch: pytest.MonkeyPatch,
                                                    capsys: pytest.CaptureFixture[str]) -> None:
    def interrupted(_prompt: str = "") -> str:
        raise KeyboardInterrupt

    monkeypatch.setattr("sys.stdin", _TtyStdin(""))
    monkeypatch.setattr("builtins.input", interrupted)
    assert confirm_spend("REAL LLM run", assume_yes=False) is False
    assert "cancelled" in capsys.readouterr().err


@pytest.mark.parametrize("answer, expected", [("y\n", True), ("ㅛ\n", True), ("\n", False), ("no\n", False)])
def test_confirm_spend_reads_the_answer_from_a_terminal(monkeypatch: pytest.MonkeyPatch, answer: str,
                                                        expected: bool) -> None:
    monkeypatch.setattr("sys.stdin", _TtyStdin(answer))
    assert confirm_spend("REAL LLM run", assume_yes=False) is expected


def test_confirm_spend_not_a_terminal_and_yes(monkeypatch: pytest.MonkeyPatch,
                                              capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("y\n"))
    assert confirm_spend("REAL LLM run", assume_yes=False) is False
    assert "not a terminal: pass --yes to confirm." in capsys.readouterr().err
    assert confirm_spend("REAL LLM run", assume_yes=True) is True


@pytest.mark.parametrize("argv", [["--smoke", "--models", "anthropic:claude-sonnet-5-5"],
                                  ["--models", "anthropic:claude-sonnet-5-5"]])
def test_bakeoff_closed_terminal_stdin_exits_2_without_traceback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                                 capsys: pytest.CaptureFixture[str],
                                                                 argv: list[str]) -> None:
    from scripts.bakeoff import main as bakeoff

    monkeypatch.setattr("sys.stdin", _TtyStdin(""))  # Windows `< NUL`: isatty() True, input() -> EOFError
    monkeypatch.setattr("scripts.bakeoff.require_api_keys", lambda *_a, **_k: None)
    monkeypatch.setattr("scripts.bakeoff.build_settings", lambda *_a, **_k: None)
    assert bakeoff([*argv, "--env-file", "", "--out-dir", str(tmp_path / "out"), "--log-dir="]) == 2
    assert "pass --yes to confirm" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


# ------------------------------------------------------------------------------------------------ API keys


def test_require_api_keys_names_every_missing_key(no_keys: None, monkeypatch: pytest.MonkeyPatch) -> None:
    from trusted_action_agent.config import parse_chain

    specs = parse_chain("anthropic:claude-sonnet-5-5:low,openai:gpt-6.1-sol:low,fake:x:low", key="--models")
    with pytest.raises(HarnessError) as info:
        require_api_keys(specs, None)
    message = str(info.value)
    assert "anthropic:claude-sonnet-5-5 needs ANTHROPIC_API_KEY" in message
    assert "openai:gpt-6.1-sol needs OPENAI_API_KEY" in message and "fake" not in message

    monkeypatch.setenv("ANTHROPIC_API_KEY", "fixture-anthropic-key")
    Path(".env.keys").write_text("OPENAI_API_KEY=fixture-openai-key\n", encoding="utf-8")
    require_api_keys(specs, ".env.keys")  # process env + env file: nothing missing


def test_bakeoff_missing_key_fails_before_asking_to_spend(no_keys: None, monkeypatch: pytest.MonkeyPatch,
                                                          tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from scripts.bakeoff import main as bakeoff

    _spend_must_not_be_asked(monkeypatch)
    out = ["--out-dir", str(tmp_path / "out"), "--log-dir="]
    assert bakeoff(["--models", "openai:gpt-6.1-sol", "--env-file", "", *out]) == 2
    assert "openai:gpt-6.1-sol needs OPENAI_API_KEY" in capsys.readouterr().err
    assert bakeoff(["--smoke", "--env-file", "", *out]) == 2  # default main chain: no key at all
    assert "API key" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_redteam_missing_key_fails_before_asking_to_spend(no_keys: None, monkeypatch: pytest.MonkeyPatch,
                                                          tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from scripts.redteam import main as redteam

    _spend_must_not_be_asked(monkeypatch)
    out = ["--out", str(tmp_path / "redteam.json"), "--log-dir="]
    assert redteam(["--real", *out]) == 2
    assert "API key" in capsys.readouterr().err
    assert redteam(["--real", "--model", "anthropic:claude-sonnet-5-5:low", *out]) == 2
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err
    assert not (tmp_path / "redteam.json").exists()


# ------------------------------------------------------------------------------------------------ config paths


def test_sample_config_paths_are_repo_relative_from_the_repo_root(monkeypatch: pytest.MonkeyPatch,
                                                                  tmp_path: Path) -> None:
    from scripts import DOMAIN_RULES, REPO_ROOT, SAMPLE_SPEC, HarnessOptions, build_settings, config_path

    monkeypatch.chdir(REPO_ROOT)
    settings = build_settings(HarnessOptions())
    assert (settings.tools.spec_path, settings.tools.overrides_path, settings.agent.domain_rules_path) == (
        "examples/library/openapi.yaml", "examples/library/actions.yaml", "examples/library/rules.md")
    outside = tmp_path / "openapi.yaml"
    assert config_path(outside) == str(outside)  # a file outside the repository: as given
    # from another working directory the bot could not open a relative path: absolute
    monkeypatch.chdir(tmp_path)
    assert config_path(SAMPLE_SPEC) == str(SAMPLE_SPEC)
    assert build_settings(HarnessOptions()).agent.domain_rules_path == str(DOMAIN_RULES)


@pytest.mark.parametrize("where", ["repo root", "elsewhere"])
async def test_the_bot_loads_its_config_files_from_either_working_directory(monkeypatch: pytest.MonkeyPatch,
                                                                            tmp_path: Path, where: str) -> None:
    from scripts import REPO_ROOT, HarnessOptions, LocalBot

    monkeypatch.chdir(REPO_ROOT if where == "repo root" else tmp_path)
    bot = await LocalBot.create(HarnessOptions())
    try:
        assert len(bot.write_matchers()) == 2  # tool spec and overrides loaded
        assert "- 당일 열람실 좌석만 예약할 수 있다." in bot.runtime.handler._domain_rules  # rules loaded
        assert (await bot.send("cwd-user", "A1 좌석 예약")).stage == "confirm_prompt"
    finally:
        await bot.close()


def test_offline_runs_write_no_absolute_local_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The bot's JSONL log recorded the checkout's absolute path in its ``tool.load`` event. Nothing under an
    offline run's output directory (reports and logs) may name the repository's or the home folder's path."""
    from scripts import REPO_ROOT
    from scripts.bakeoff import main as bakeoff
    from scripts.redteam import main as redteam

    monkeypatch.chdir(REPO_ROOT)
    out = tmp_path / "out"
    logs = ["--log-dir", str(out / "logs")]
    assert bakeoff(["--offline", "--only", "LIB-08", "--models", "fake:base", "--grader", "fake:grader",
                    "--out-dir", str(out / "bakeoff"), *logs]) == 0
    assert redteam(["--only", "SAFE-12", "--out", str(out / "redteam.json"), *logs]) == 0
    files = [path for path in out.rglob("*") if path.is_file()]
    assert {path.name for path in files} >= {"bakeoff.csv", "bakeoff.md", "bakeoff.json", "redteam.json",
                                             "redteam.md", "trusted_action_agent.jsonl"}
    events = [json.loads(line) for line in
              (out / "logs" / "trusted_action_agent.jsonl").read_text(encoding="utf-8").splitlines()]
    loads = [event for event in events if event.get("event") == "tool.load"]
    assert len(loads) >= 2  # one bot per run
    assert all(Path(event["spec"]) == Path("examples/library/openapi.yaml")
               and Path(event["overrides"]) == Path("examples/library/actions.yaml") for event in loads)
    local ={str(REPO_ROOT), REPO_ROOT.as_posix(), str(Path.home()), Path.home().as_posix()}
    local |= {json.dumps(text)[1:-1] for text in local}  # as escaped in JSON / JSONL
    for path in files:
        text = path.read_text(encoding="utf-8-sig").casefold()
        found = sorted(item for item in local if item.casefold() in text)
        assert not found, f"{path.name}: {found}"


# ------------------------------------------------------------------------------------------------ proxies


def test_load_test_gateway_ignores_proxy_variables(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                   capsys: pytest.CaptureFixture[str]) -> None:
    # A corporate proxy in the environment must not swallow the loopback fake gateway connection.
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")  # nothing listens there
    from scripts.load_test import main as load_test

    report = tmp_path / "load.json"
    code = load_test(["--users", "2", "--turns", "1", "--gateway", "--timeout", "20", "--out", str(report),
                      "--log-dir="])
    assert code == 0, capsys.readouterr().err
    assert json.loads(report.read_text(encoding="utf-8"))["ok"] is True



def test_require_api_keys_accepts_the_google_alias(no_keys: None, monkeypatch: pytest.MonkeyPatch) -> None:
    from trusted_action_agent.config import parse_chain

    specs = parse_chain("gemini:gemini-test:low", key="--models")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "fixture-google-key")
    require_api_keys(specs, None)  # GOOGLE_API_KEY stands in for GEMINI_API_KEY, as in build_settings
