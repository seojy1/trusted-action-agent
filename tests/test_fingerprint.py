"""trusted_action_agent/fingerprint.py - code_hash / config_hash (fingerprint of the source and effective settings)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from trusted_action_agent import fingerprint as fp
from trusted_action_agent.config import load_settings

SECRETS = {
    "KAKAO_BOT_TOKEN": "kakao-bot-token-AAAA1111BBBB2222",
    "ANTHROPIC_API_KEY": "fixture-380",
    "OPENAI_API_KEY": "fixture-437",
    "ACTION_API_KEY": "action-key-ZZZZ9999YYYY8888",
    "CUSTOMER_REF_SALT": "salt-7d1c2e9f0a3b4c5d",
    "CANARY_TOKEN": "CANARY-QX81-ZP27",
    "HEALTHCHECK_URL": "https://monitor.example.com/1f2e3d4c-5b6a-7980-1a2b-3c4d5e6f7a8b",
    "ALERT_WEBHOOK_URL": "https://alerts.example.com/api/webhooks/123456/abcdefSECRETpath",
    "WEBHOOK_HEADERS": "X-Kakao-Secret=hdr-value-SECRET-42",
    "WEBHOOK_PATH": "/kakao/webhook-r4nd0mS3gment",
}
OTHER_SECRETS = {
    "KAKAO_BOT_TOKEN": "kakao-bot-token-CCCC3333DDDD4444",
    "ANTHROPIC_API_KEY": "fixture-1001",
    "OPENAI_API_KEY": "fixture-1058",
    "ACTION_API_KEY": "action-key-QQQQ0000RRRR1111",
    "CUSTOMER_REF_SALT": "salt-0000ffff1111eeee",
    "CANARY_TOKEN": "CANARY-AB12-CD34",
    "HEALTHCHECK_URL": "https://monitor.example.com/aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
    "ALERT_WEBHOOK_URL": "https://alerts.example.com/api/webhooks/999/zzzOTHERpath",
    "WEBHOOK_HEADERS": "X-Kakao-Secret=another-header-value",
    "WEBHOOK_PATH": "/kakao/webhook-0therS3gment",
    "APP_VERSION": "20300601-1200",  # deploy stamp: logged in app.start, not part of config_hash
}


def _settings(**env: str):
    return load_settings({"TEST_MODE": "1", **env}, env_file=None)


# ---------------------------------------------------------------------------------------------
# code_hash
# ---------------------------------------------------------------------------------------------


def test_normalise_line_endings_and_bom() -> None:
    assert fp.normalise(b"a\r\nb\rc\n") == b"a\nb\nc\n"
    assert fp.normalise(b"\xef\xbb\xbfx = 1\r\n") == b"x = 1\n"
    assert fp.normalise(b"no change\n") == b"no change\n"


def _copy_package(dst: Path, *, crlf: bool) -> Path:
    shutil.copytree(fp.PACKAGE_ROOT, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if crlf:
        for path in dst.rglob("*.py"):
            text = path.read_bytes().replace(b"\r\n", b"\n")
            path.write_bytes(text.replace(b"\n", b"\r\n"))
    return dst


def test_code_hash_is_stable_across_line_endings_and_copies(tmp_path: Path) -> None:
    live = fp.code_fingerprint()
    lf = fp.code_fingerprint(_copy_package(tmp_path / "lf", crlf=False))
    crlf = fp.code_fingerprint(_copy_package(tmp_path / "crlf", crlf=True))
    assert live == lf == crlf
    assert len(live["code_hash"]) == 32 and int(live["code_hash"], 16) >= 0
    assert live["code_files"] == len(fp.source_files()) > 20
    assert fp.code_fingerprint() == live  # deterministic


def test_code_hash_detects_changes_but_ignores_caches(tmp_path: Path) -> None:
    root = _copy_package(tmp_path / "pkg", crlf=False)
    base = fp.code_fingerprint(root)["code_hash"]
    cache = root / "__pycache__"
    cache.mkdir(exist_ok=True)
    (cache / "stale.py").write_text("x = 1\n", encoding="utf-8")
    (root / "notes.txt").write_text("not python", encoding="utf-8")
    assert fp.code_fingerprint(root)["code_hash"] == base

    target = root / "scenarios.py"
    original = target.read_bytes()
    target.write_bytes(original.replace(b"\r\n", b"\n") + b"# one more line\n")
    assert fp.code_fingerprint(root)["code_hash"] != base
    target.write_bytes(original)
    assert fp.code_fingerprint(root)["code_hash"] == base

    (root / "extra.py").write_text("", encoding="utf-8")  # a new (even empty) module counts
    assert fp.code_fingerprint(root)["code_hash"] != base
    (root / "extra.py").unlink()
    (root / "guard" / "templates.py").rename(root / "guard" / "templates2.py")  # a rename counts
    assert fp.code_fingerprint(root)["code_hash"] != base


def test_file_hashes_list_every_source_file(tmp_path: Path) -> None:
    files = fp.file_hashes()
    assert len(files) == fp.code_fingerprint()["code_files"]
    assert "app.py" in files and "guard/input_guard.py" in files
    assert all("__pycache__" not in name and len(h) == 16 for name, h in files.items())
    assert list(files) == sorted(files)


def test_module_cli_prints_code_hash(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    assert fp.main(["--files"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["code_hash"] == fp.code_fingerprint()["code_hash"] and out["files"] == fp.file_hashes()
    root = _copy_package(tmp_path / "pkg", crlf=True)
    assert fp.main(["--root", str(root)]) == 0
    assert json.loads(capsys.readouterr().out)["code_hash"] == out["code_hash"]
    assert fp.main(["--root", str(tmp_path / "missing")]) == 2


# ---------------------------------------------------------------------------------------------
# config_hash
# ---------------------------------------------------------------------------------------------


def test_config_hash_ignores_every_secret_and_never_contains_one() -> None:
    a = _settings(**SECRETS)
    b = _settings(**OTHER_SECRETS)
    plain = _settings()
    fa, fb, fplain = fp.fingerprint(a), fp.fingerprint(b), fp.fingerprint(plain)
    assert fa["config_hash"] == fb["config_hash"] == fplain["config_hash"]
    dumped = json.dumps({"view": fp.config_view(a), "fp": fa}, ensure_ascii=False, default=str)
    for value in (*SECRETS.values(), "hdr-value-SECRET-42", "r4nd0mS3gment", "1f2e3d4c-5b6a"):
        assert value not in dumped, value
    view = fp.config_view(a)
    assert "env" not in view and "secrets_set" not in view
    assert "token" not in view["gateway"] and "bot_token" not in view["callback"]
    assert "api_key" not in view["tools"] and "customer_ref_salt" not in view["tools"]
    assert "canary" not in view["guard"] and "path" not in view["webhook"]
    assert "required_headers" not in view["webhook"] and "app_version" not in view["ops"]
    assert "healthcheck_url" not in view["ops"] and "alert_webhook_url" not in view["ops"]
    # non-secret names that look similar stay in
    assert view["tools"]["api_key_header"] == "X-API-Key"
    assert all("max_tokens" in spec for spec in view["llm"]["main_chain"])
    assert "global_daily_tokens" in view["guard"]


@pytest.mark.parametrize("change", [
    {"LLM_MAIN_CHAIN": "anthropic:claude-sonnet-5-5:medium"},
    {"LLM_GUARD_CHAIN": "anthropic:claude-haiku-5-5:low:300:9"},
    {"ACTION_TIMEOUT_S": "9"},
    {"AGENT_FINAL_ANSWER_S": "70"},
    {"GREETING_ENABLED": "0"},
    {"GUARD_CLASSIFIER_ENABLED": "0"},
    {"CONFIRM_CARD_BUTTONS": "always"},
    {"BUTTON_STYLE": "card"},
    {"ACTION_API_BASE_URL": "http://127.0.0.1:8001"},
    {"REFERENCE_DATE": "2030-06-02"},
    {"MENU_QUICK_REPLIES": "재고 현황|처음으로"},
    {"LOOP_WATCHDOG_S": "45"},
    {"AUDIO_TRANSCRIBE_MODEL": "whisper-1"},
    {"MASK_PII": "0"},
    {"GATEWAY_4004_RETRY": "1"},
    {"BOT_MENTION_NAME": "별관봇"},
    {"BOT_MENTION_NAME": "다른도우미"},
    {"USER_DAILY_TOKENS": "400000"},
    {"TEST_MODE": "0", "KAKAO_GATEWAY_URL": "wss://gateway.example.com/gateway",
     "KAKAO_API_BASE": "https://callbacks.example.com", "ANTHROPIC_API_KEY": "fixture-7262", "KAKAO_BOT_TOKEN": "t" * 20, "CANARY_TOKEN": "CANARY-Z9",
     "CUSTOMER_REF_SALT": "s" * 16},
])
def test_config_hash_covers_non_secret_settings(change: dict[str, str]) -> None:
    base = fp.fingerprint(_settings())["config_hash"]
    try:
        changed = load_settings({"TEST_MODE": "1", **change}, env_file=None)
    except ValueError as exc:  # pragma: no cover - a renamed key would make this test meaningless
        pytest.fail(f"settings rejected {change}: {exc}")
    assert fp.fingerprint(changed)["config_hash"] != base, change


def test_config_hash_covers_the_content_of_config_files(tmp_path: Path) -> None:
    rules = tmp_path / "rules.md"
    rules.write_bytes("- 규칙 1\r\n".encode("utf-8"))
    first = fp.fingerprint(_settings(DOMAIN_RULES_PATH=str(rules)))
    rules.write_bytes(b"- \xea\xb7\x9c\xec\xb9\x99 1\n")  # same text, LF instead of CRLF
    assert fp.fingerprint(_settings(DOMAIN_RULES_PATH=str(rules)))["config_hash"] == first["config_hash"]
    rules.write_text("- 규칙 2\n", encoding="utf-8")
    second = fp.fingerprint(_settings(DOMAIN_RULES_PATH=str(rules)))
    assert second["config_hash"] != first["config_hash"]
    assert second["config_files"]["agent.domain_rules_path"] != first["config_files"]["agent.domain_rules_path"]
    rules.unlink()
    assert fp.fingerprint(_settings(DOMAIN_RULES_PATH=str(rules)))["config_files"]["agent.domain_rules_path"] == "missing"


def test_secret_name_safety_net_and_scrub() -> None:
    cleaned = fp._strip_secret_names({"a": {"session_token": "x", "max_tokens": 1, "api_key": "k",
                                            "api_key_header": "X", "new_secret": "s", "items": [{"salt": 1}]}})
    assert cleaned == {"a": {"max_tokens": 1, "api_key_header": "X", "items": [{}]}}

    # a secret value that ended up in a non-secret field is replaced before hashing
    settings = _settings(**SECRETS)
    settings.agent.bot_name = SECRETS["CANARY_TOKEN"]
    other = _settings(**OTHER_SECRETS)
    other.agent.bot_name = OTHER_SECRETS["CANARY_TOKEN"]
    assert fp.fingerprint(settings)["config_hash"] == fp.fingerprint(other)["config_hash"]


def test_fingerprint_never_raises() -> None:
    out = fp.fingerprint(object(), root=Path("/definitely/not/here"))
    assert out["format"] == fp.FORMAT and "config_error" in out
    assert out.get("code_files") == 0 or "code_error" in out


def test_app_fingerprint_flag_prints_both_hashes(capsys: pytest.CaptureFixture[str],
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    from trusted_action_agent.app import EXIT_OK, main

    monkeypatch.setenv("BOT_SCENARIO", "customer")
    for key, value in SECRETS.items():
        monkeypatch.setenv(key, value)
    assert main(["--test-mode", "--fingerprint", "--env-file", ""]) == EXIT_OK
    text = capsys.readouterr().out
    out = json.loads(text)
    assert out["code_hash"] == fp.code_fingerprint()["code_hash"]
    assert out["scenario"] == "customer" and len(out["config_hash"]) == 32
    assert not any(value in text for value in SECRETS.values())
