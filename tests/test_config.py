"""Settings loader tests: the env var table, defaults, validation rules and .env parsing."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

import pytest

from trusted_action_agent.config import (
    DEFAULT_CANARY,
    ENV_KEYS,
    EXTRA_ENV_KEYS,
    SECRET_ENV_KEYS,
    ConfigError,
    Settings,
    config_warnings,
    is_local_host,
    load_settings,
    mask_url,
    parse_chain,
    read_env_file,
    secret_values,
    unknown_env_file_keys,
)
from trusted_action_agent.interfaces import (
    AgentSettings,
    CallbackSettings,
    GatewaySettings,
    GuardSettings,
    LLMSettings,
    ModelSpec,
    OpsSettings,
    StoreSettings,
    ToolsSettings,
    WebhookSettings,
)

TOKEN = "kakao-bot-token-0123456789abcdef"
CANARY = "CNRY-0123456789abcdef"
ANTHROPIC_KEY = "fixture-878"

#: Minimal valid production environment (TEST_MODE off).
PROD_MIN = {"KAKAO_GATEWAY_URL": "wss://gateway.example.com/gateway",
            "KAKAO_API_BASE": "https://callbacks.example.com", "KAKAO_BOT_TOKEN": TOKEN, "CANARY_TOKEN": CANARY, "ANTHROPIC_API_KEY": ANTHROPIC_KEY,
            "CUSTOMER_REF_SALT": "salt-prod-0123456789abcdef"}

#: Every supported env key with a NON-default value (production mode so mode-dependent defaults do not apply).
FULL_ENV: dict[str, str] = {
    "EVENT_MODE": "webhook",
    "TEST_MODE": "0",
    "LOG_DIR": "var/log/runtime",
    "LOG_LEVEL": "warning",
    "LOG_STDOUT": "0",
    "HEALTHCHECK_URL": "https://monitor.example.com/0b7e3c1a-1111-2222-3333-444455556666",
    "HEALTHCHECK_INTERVAL_S": "30",
    "ALERT_WEBHOOK_URL": "https://alerts.example.com/api/webhooks/123/ABCDEFGHIJKLMNOPQRSTUVWX0123",
    "APP_VERSION": "v1.2.3",
    "KAKAO_BOT_TOKEN": TOKEN,
    "KAKAO_GATEWAY_URL": "wss://gw.example.com/gateway",
    "GW_HEARTBEAT_RATIO": "0.8",
    "GW_BACKOFF_MAX_S": "20",
    "GW_MISSED_ACKS": "2",
    "KAKAO_API_BASE": "https://kapi.example.com/",
    "CALLBACK_TIMEOUT_S": "7.5",
    "CALLBACK_MAX_ATTEMPTS": "2",
    "WEBHOOK_PATH": "/kakao/webhook/s3cr3t-path-0123456789",
    "WEBHOOK_HOST": "127.0.0.1",
    "WEBHOOK_PORT": "9090",
    "WEBHOOK_HEADERS": "X-Hook-Secret=hook-secret-value-1;X-Other=other-secret-value-2=",
    "DB_PATH": "state/bot.db",
    "HISTORY_MAX_MESSAGES": "30",
    "HISTORY_MAX_CHARS": "9000",
    "PENDING_TTL_S": "300",
    "LLM_MAIN_CHAIN": "openai:gpt-6.1-sol:medium:2000:50, anthropic:claude-sonnet-5-5:high",
    "LLM_GUARD_CHAIN": "gemini:gemini-3.8-flash:low:200:5",
    "ANTHROPIC_API_KEY": ANTHROPIC_KEY,
    "OPENAI_API_KEY": "fixture-2496",
    "GEMINI_API_KEY": "fixture-2557",
    "LLM_TURN_BUDGET_S": "200",
    "LLM_MIN_REMAINING_S": "10",
    "LLM_SDK_MAX_RETRIES": "1",
    "LLM_BREAKER_FAILURES": "5",
    "LLM_BREAKER_WINDOW_S": "90",
    "LLM_BREAKER_OPEN_S": "60",
    "ANTHROPIC_SERVER_FALLBACKS": "true",
    "ANTHROPIC_CACHE_TTL": "5m",
    "TOOLS_SPEC_PATH": "config/day.yaml",
    "TOOLS_OVERRIDES_PATH": "none",
    "ACTION_API_BASE_URL": "https://actions.example.com/api/",
    "ACTION_API_KEY": "action-api-key-0123456789",
    "ACTION_API_KEY_HEADER": "Authorization",
    "ACTION_CUSTOMER_REF_HEADER": "X-Customer-Id",
    "ACTION_IDEMPOTENCY_HEADER": "X-Idempotency-Key",
    "CUSTOMER_REF_SALT": "salt-0123456789abcdef",
    "ACTION_TIMEOUT_S": "5",
    "ACTION_READ_RETRIES": "0",
    "ACTION_MAX_RESPONSE_CHARS": "4000",
    "TOOLS_GENERIC_THRESHOLD": "12",
    "ALLOWED_URL_HOSTS": "Example.COM, https://library.example.com/path ,*.kakao.com",
    "GUARD_MAX_INPUT_CHARS": "1500",
    "GUARD_BLOCK_THRESHOLD": "0.9",
    "GUARD_CAUTION_THRESHOLD": "0.5",
    "GUARD_CLASSIFIER_ENABLED": "off",
    "GUARD_CLASSIFIER_TIMEOUT_S": "4",
    "CANARY_TOKEN": CANARY,
    "PUBLIC_PHONES": "02-0000-1234, 02-0000-0000",
    "RATE_PER_MINUTE": "10",
    "RATE_PER_DAY": "300",
    "USER_DAILY_TOKENS": "200000",
    "GLOBAL_DAILY_TOKENS": "10000000",
    "REFERENCE_DATE": "2030-06-02",
    "BOT_NAME": "테스트 도우미",
    "AGENT_MAX_LLM_STEPS": "3",
    "AGENT_MAX_TOOL_CALLS": "4",
    "CONFIRM_TTL_S": "300",
    "HISTORY_WINDOW": "10",
    "GLOBAL_CONCURRENCY": "4",
    "PER_USER_QUEUE_MAX": "3",
    "GREETING_ENABLED": "no",
    "DOMAIN_RULES_PATH": "config/rules.md",
    "MENU_QUICK_REPLIES": "빈자리 조회|좌석 예약|처음으로",
    "BOT_SCENARIO": "Customer",
    "AGENT_FINAL_ANSWER_S": "60",
}

Check = Callable[[Settings], Any]
#: key -> (accessor, expected) - every supported env key must appear here (asserted below).
ROUND_TRIP: dict[str, tuple[Check, Any]] = {
    "EVENT_MODE": (lambda s: s.ops.event_mode, "webhook"),
    "TEST_MODE": (lambda s: s.ops.test_mode, False),
    "LOG_DIR": (lambda s: s.ops.log_dir, "var/log/runtime"),
    "LOG_LEVEL": (lambda s: s.ops.log_level, "WARNING"),
    "LOG_STDOUT": (lambda s: s.ops.log_stdout, False),
    "HEALTHCHECK_URL": (lambda s: s.ops.healthcheck_url, FULL_ENV["HEALTHCHECK_URL"]),
    "HEALTHCHECK_INTERVAL_S": (lambda s: s.ops.healthcheck_interval_s, 30.0),
    "ALERT_WEBHOOK_URL": (lambda s: s.ops.alert_webhook_url, FULL_ENV["ALERT_WEBHOOK_URL"]),
    "APP_VERSION": (lambda s: s.ops.app_version, "v1.2.3"),
    "KAKAO_BOT_TOKEN": (lambda s: (s.gateway.token, s.callback.bot_token), (TOKEN, TOKEN)),
    "KAKAO_GATEWAY_URL": (lambda s: s.gateway.url, "wss://gw.example.com/gateway"),
    "GW_HEARTBEAT_RATIO": (lambda s: s.gateway.heartbeat_ratio, 0.8),
    "GW_BACKOFF_MAX_S": (lambda s: s.gateway.backoff_max_s, 20.0),
    "GW_MISSED_ACKS": (lambda s: s.gateway.missed_acks_to_reconnect, 2),
    "KAKAO_API_BASE": (lambda s: s.callback.api_base, "https://kapi.example.com"),
    "CALLBACK_TIMEOUT_S": (lambda s: s.callback.timeout_s, 7.5),
    "CALLBACK_MAX_ATTEMPTS": (lambda s: s.callback.max_attempts, 2),
    "WEBHOOK_PATH": (lambda s: s.webhook.path, "/kakao/webhook/s3cr3t-path-0123456789"),
    "WEBHOOK_HOST": (lambda s: s.webhook.host, "127.0.0.1"),
    "WEBHOOK_PORT": (lambda s: s.webhook.port, 9090),
    "WEBHOOK_HEADERS": (
        lambda s: s.webhook.required_headers,
        {"X-Hook-Secret": "hook-secret-value-1", "X-Other": "other-secret-value-2="},
    ),
    "DB_PATH": (lambda s: s.store.path, "state/bot.db"),
    "HISTORY_MAX_MESSAGES": (lambda s: s.store.history_max_messages, 30),
    "HISTORY_MAX_CHARS": (lambda s: s.store.history_max_chars, 9000),
    "PENDING_TTL_S": (lambda s: s.store.pending_ttl_s, 300.0),
    "LLM_MAIN_CHAIN": (
        lambda s: s.llm.main_chain,
        [ModelSpec("openai", "gpt-6.1-sol", "medium", 2000, 50.0), ModelSpec("anthropic", "claude-sonnet-5-5", "high", 8000, 45.0)],
    ),
    "LLM_GUARD_CHAIN": (lambda s: s.llm.guard_chain, [ModelSpec("gemini", "gemini-3.8-flash", "low", 200, 5.0)]),
    "ANTHROPIC_API_KEY": (lambda s: s.env["ANTHROPIC_API_KEY"], ANTHROPIC_KEY),
    "OPENAI_API_KEY": (lambda s: s.env["OPENAI_API_KEY"], FULL_ENV["OPENAI_API_KEY"]),
    "GEMINI_API_KEY": (lambda s: s.env["GEMINI_API_KEY"], FULL_ENV["GEMINI_API_KEY"]),
    "LLM_TURN_BUDGET_S": (lambda s: (s.llm.turn_budget_s, s.agent.turn_budget_s), (200.0, 200.0)),
    "LLM_MIN_REMAINING_S": (lambda s: s.llm.min_remaining_for_fallback_s, 10.0),
    "LLM_SDK_MAX_RETRIES": (lambda s: s.llm.sdk_max_retries, 1),
    "LLM_BREAKER_FAILURES": (lambda s: s.llm.breaker_failures, 5),
    "LLM_BREAKER_WINDOW_S": (lambda s: s.llm.breaker_window_s, 90.0),
    "LLM_BREAKER_OPEN_S": (lambda s: s.llm.breaker_open_s, 60.0),
    "ANTHROPIC_SERVER_FALLBACKS": (lambda s: s.llm.anthropic_server_fallbacks, True),
    "ANTHROPIC_CACHE_TTL": (lambda s: s.llm.anthropic_cache_ttl, "5m"),
    "TOOLS_SPEC_PATH": (lambda s: s.tools.spec_path, "config/day.yaml"),
    "TOOLS_OVERRIDES_PATH": (lambda s: s.tools.overrides_path, None),
    "ACTION_API_BASE_URL": (lambda s: s.tools.base_url, "https://actions.example.com/api"),
    "ACTION_API_KEY": (lambda s: s.tools.api_key, "action-api-key-0123456789"),
    "ACTION_API_KEY_HEADER": (lambda s: s.tools.api_key_header, "Authorization"),
    "ACTION_CUSTOMER_REF_HEADER": (lambda s: s.tools.customer_ref_header, "X-Customer-Id"),
    "ACTION_IDEMPOTENCY_HEADER": (lambda s: s.tools.idempotency_header, "X-Idempotency-Key"),
    "CUSTOMER_REF_SALT": (lambda s: s.tools.customer_ref_salt, "salt-0123456789abcdef"),
    "ACTION_TIMEOUT_S": (lambda s: s.tools.timeout_s, 5.0),
    "ACTION_READ_RETRIES": (lambda s: s.tools.read_retries, 0),
    "ACTION_MAX_RESPONSE_CHARS": (lambda s: s.tools.max_response_chars, 4000),
    "TOOLS_GENERIC_THRESHOLD": (lambda s: s.tools.generic_tool_threshold, 12),
    "ALLOWED_URL_HOSTS": (
        lambda s: (s.tools.allowed_url_hosts, s.guard.allowed_url_hosts),
        (["example.com", "library.example.com", "*.kakao.com"], ["example.com", "library.example.com", "*.kakao.com"]),
    ),
    "GUARD_MAX_INPUT_CHARS": (lambda s: s.guard.max_input_chars, 1500),
    "GUARD_BLOCK_THRESHOLD": (lambda s: s.guard.block_threshold, 0.9),
    "GUARD_CAUTION_THRESHOLD": (lambda s: s.guard.caution_threshold, 0.5),
    "GUARD_CLASSIFIER_ENABLED": (lambda s: s.guard.classifier_enabled, False),
    "GUARD_CLASSIFIER_TIMEOUT_S": (lambda s: s.guard.classifier_timeout_s, 4.0),
    "CANARY_TOKEN": (lambda s: s.guard.canary, CANARY),
    "PUBLIC_PHONES": (lambda s: s.guard.public_phones, ["02-0000-1234", "02-0000-0000"]),
    "RATE_PER_MINUTE": (lambda s: s.guard.per_user_per_minute, 10),
    "RATE_PER_DAY": (lambda s: s.guard.per_user_per_day, 300),
    "USER_DAILY_TOKENS": (lambda s: s.guard.per_user_daily_tokens, 200_000),
    "GLOBAL_DAILY_TOKENS": (lambda s: s.guard.global_daily_tokens, 10_000_000),
    "REFERENCE_DATE": (lambda s: s.agent.reference_date, date(2030, 6, 2)),
    "BOT_NAME": (lambda s: s.agent.bot_name, "테스트 도우미"),
    "AGENT_MAX_LLM_STEPS": (lambda s: s.agent.max_llm_steps, 3),
    "AGENT_MAX_TOOL_CALLS": (lambda s: (s.agent.max_tool_calls_per_turn, s.tools.max_tool_calls_per_turn), (4, 4)),
    "CONFIRM_TTL_S": (lambda s: s.agent.confirm_ttl_s, 300.0),
    "HISTORY_WINDOW": (lambda s: s.agent.history_window, 10),
    "GLOBAL_CONCURRENCY": (lambda s: s.agent.global_concurrency, 4),
    "PER_USER_QUEUE_MAX": (lambda s: s.agent.per_user_queue_max, 3),
    "GREETING_ENABLED": (lambda s: s.agent.greeting_enabled, False),
    "DOMAIN_RULES_PATH": (lambda s: s.agent.domain_rules_path, "config/rules.md"),
    "MENU_QUICK_REPLIES": (lambda s: s.agent.menu_quick_replies, ["빈자리 조회", "좌석 예약", "처음으로"]),
    "BOT_SCENARIO": (lambda s: s.agent.scenario, "customer"),
    "AGENT_FINAL_ANSWER_S": (lambda s: s.agent.final_answer_s, 60.0),
}


def _err(env: dict[str, str]) -> ConfigError:
    with pytest.raises(ConfigError) as info:
        load_settings(env, env_file=None)
    return info.value


# ------------------------------------------------------------------------------------------------
# defaults / TEST_MODE
# ------------------------------------------------------------------------------------------------


def test_defaults_load_with_empty_env_in_test_mode() -> None:
    s = load_settings({"TEST_MODE": "1"}, env_file=None)
    assert s.ops.test_mode is True and s.ops.event_mode == "gateway"
    assert s.store.path == ":memory:"
    assert s.gateway.token == "" and s.callback.bot_token == ""
    assert s.callback.api_base == "http://127.0.0.1:1"
    assert is_local_host(urlsplit(s.gateway.url).hostname)
    # chains rewritten to the fake provider, model names kept for logging
    assert [(m.provider, m.model) for m in s.llm.main_chain] == [("fake", "claude-sonnet-5-5"), ("fake", "gpt-6.1-sol")]
    assert s.llm.guard_chain == [ModelSpec("fake", "claude-haiku-5-5", "low", 300, 6.0)]
    # everything else is exactly the interface defaults
    assert s.webhook == WebhookSettings()
    assert s.tools == ToolsSettings()
    assert s.guard == GuardSettings()
    assert s.agent == AgentSettings(button_style="text")
    assert s.env == {"TEST_MODE": "1"}


def test_process_env_is_used_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_MODE", "1")  # whatever the shell has
    monkeypatch.setenv("BOT_NAME", "환경 변수 봇")
    s = load_settings(env_file=None)  # os.environ
    assert s.ops.test_mode is True and s.agent.bot_name == "환경 변수 봇"


def test_test_mode_rewrites_explicit_chains_to_fake() -> None:
    s = load_settings(
        {"TEST_MODE": "1", "LLM_MAIN_CHAIN": "openai:gpt-6.1-sol:high:900:30,gemini:gemini-3.8-flash:low"},
        env_file=None,
    )
    assert s.llm.main_chain == [
        ModelSpec("fake", "gpt-6.1-sol", "high", 900, 30.0),
        ModelSpec("fake", "gemini-3.8-flash", "low", 8000, 45.0),
    ]


def test_settings_default_constructor_still_works() -> None:
    s = Settings()
    assert s.ops == OpsSettings() and s.llm == LLMSettings() and s.env == {}


# ------------------------------------------------------------------------------------------------
# round trip of every supported env key
# ------------------------------------------------------------------------------------------------


def test_round_trip_table_covers_every_spec_key() -> None:
    assert set(ROUND_TRIP) == set(ENV_KEYS) == set(FULL_ENV)


@pytest.mark.parametrize("key", list(ENV_KEYS))
def test_every_key_round_trips(key: str) -> None:
    s = load_settings(FULL_ENV, env_file=None)
    accessor, expected = ROUND_TRIP[key]
    assert accessor(s) == expected


def test_empty_values_mean_default() -> None:
    env = {key: "" for key in ENV_KEYS} | {"TEST_MODE": "1"}
    s = load_settings(env, env_file=None)
    assert s.webhook == WebhookSettings() and s.agent == AgentSettings(button_style="text") and s.guard == GuardSettings()
    assert s.store.path == ":memory:"


# ------------------------------------------------------------------------------------------------
# parse_chain
# ------------------------------------------------------------------------------------------------


def test_parse_chain_three_four_five_field_forms() -> None:
    assert parse_chain("anthropic:claude-sonnet-5-5:low") == [ModelSpec("anthropic", "claude-sonnet-5-5", "low", 8000, 45.0)]
    assert parse_chain("openai:gpt-6.1-sol:medium:2000") == [ModelSpec("openai", "gpt-6.1-sol", "medium", 2000, 45.0)]
    assert parse_chain("anthropic:claude-haiku-5-5:low:300:6") == [ModelSpec("anthropic", "claude-haiku-5-5", "low", 300, 6.0)]
    assert parse_chain("OpenAI:gpt-6.1-sol:LOW::30") == [ModelSpec("openai", "gpt-6.1-sol", "low", 8000, 30.0)]
    chain = parse_chain(" anthropic:claude-sonnet-5-5:low , openai:gpt-6.1-sol:low:1500:45 ,")
    assert [m.provider for m in chain] == ["anthropic", "openai"]


def test_parse_chain_default_matches_interface_defaults() -> None:
    assert parse_chain("anthropic:claude-sonnet-5-5:low:8000,openai:gpt-6.1-sol:low:8000") == LLMSettings().main_chain
    assert parse_chain("anthropic:claude-haiku-5-5:low:300:6", key="LLM_GUARD_CHAIN") == LLMSettings().guard_chain


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "   ",
        ",,,",
        "anthropic:claude",
        "anthropic:claude-sonnet-5-5:low:1500:45:extra",
        "acme:model-x:low",
        "anthropic:claude-sonnet-5-5:extreme",
        "anthropic::low",
        "anthropic:claude sonnet:low",
        "anthropic:claude-sonnet-5-5:low:many",
        "anthropic:claude-sonnet-5-5:low:0",
        "anthropic:claude-sonnet-5-5:low:1500:never",
        "anthropic:claude-sonnet-5-5:low:1500:0.1",
        "anthropic:claude-sonnet-5-5:low:1500:inf",
    ],
)
def test_parse_chain_bad_input_names_the_key(bad: str) -> None:
    with pytest.raises(ValueError) as info:
        parse_chain(bad)
    assert "LLM_MAIN_CHAIN" in str(info.value)
    with pytest.raises(ValueError) as info2:
        parse_chain(bad, key="LLM_GUARD_CHAIN")
    assert "LLM_GUARD_CHAIN" in str(info2.value)


def test_bad_chain_in_env_names_the_key() -> None:
    err = _err({"TEST_MODE": "1", "LLM_MAIN_CHAIN": "anthropic:claude"})
    assert "LLM_MAIN_CHAIN" in str(err)
    err = _err({"TEST_MODE": "1", "LLM_GUARD_CHAIN": "nope"})
    assert "LLM_GUARD_CHAIN" in str(err)


# ------------------------------------------------------------------------------------------------
# production requirements
# ------------------------------------------------------------------------------------------------


def test_gateway_mode_without_token_raises_outside_test_mode() -> None:
    env = {k: v for k, v in PROD_MIN.items() if k != "KAKAO_BOT_TOKEN"}
    err = _err(env)
    assert "KAKAO_BOT_TOKEN" in str(err)
    assert isinstance(err, ValueError)


def test_webhook_mode_also_needs_the_token_for_callbacks() -> None:
    env = {k: v for k, v in PROD_MIN.items() if k != "KAKAO_BOT_TOKEN"} | {"EVENT_MODE": "webhook"}
    assert "KAKAO_BOT_TOKEN" in str(_err(env))


def test_production_webhook_mode_refuses_to_start_without_custom_headers() -> None:
    """Without WEBHOOK_HEADERS anyone who finds the URL could post events (e.g. a "확정" for someone else)."""
    env = PROD_MIN | {"EVENT_MODE": "webhook"}
    for headers in (None, "", "  "):
        err = _err(env if headers is None else env | {"WEBHOOK_HEADERS": headers})
        assert [e for e in err.errors if e.startswith("WEBHOOK_HEADERS: required in webhook mode")], headers
    s = load_settings(env | {"WEBHOOK_HEADERS": "X-Hook-Secret=hook-secret-value-1"}, env_file=None)
    assert s.webhook.required_headers == {"X-Hook-Secret": "hook-secret-value-1"}
    assert not any(w.startswith("WEBHOOK_HEADERS") for w in config_warnings(s))
    assert load_settings(PROD_MIN, env_file=None).webhook.required_headers == {}  # gateway mode: not needed
    assert load_settings({"TEST_MODE": "1", "EVENT_MODE": "webhook"}, env_file=None).ops.event_mode == "webhook"


def test_cli_webhook_mode_without_headers_exits_with_the_config_code(monkeypatch: pytest.MonkeyPatch,
                                                                     capsys: pytest.CaptureFixture[str]) -> None:
    from trusted_action_agent.app import EXIT_CONFIG, main

    for key, value in (PROD_MIN | {"TEST_MODE": "0"}).items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("WEBHOOK_HEADERS", raising=False)
    assert main(["--once", "--mode", "webhook", "--env-file", ""]) == EXIT_CONFIG
    err = capsys.readouterr().err
    assert "WEBHOOK_HEADERS" in err and TOKEN not in err


def test_minimal_production_env_loads() -> None:
    s = load_settings(PROD_MIN, env_file=None)
    assert s.ops.test_mode is False
    assert s.gateway.url == PROD_MIN["KAKAO_GATEWAY_URL"] and s.callback.api_base == PROD_MIN["KAKAO_API_BASE"]
    assert s.store.path == StoreSettings().path
    assert s.llm == LLMSettings()


@pytest.mark.parametrize("canary", ["", DEFAULT_CANARY, "short"])
def test_production_requires_a_real_canary(canary: str) -> None:
    assert "CANARY_TOKEN" in str(_err(PROD_MIN | {"CANARY_TOKEN": canary}))


def test_production_rejects_fake_provider_and_keyless_chain() -> None:
    assert "LLM_MAIN_CHAIN" in str(_err(PROD_MIN | {"LLM_MAIN_CHAIN": "fake:x:low"}))
    assert "LLM_GUARD_CHAIN" in str(_err(PROD_MIN | {"LLM_GUARD_CHAIN": "fake:x:low"}))
    err = _err({"KAKAO_BOT_TOKEN": TOKEN, "CANARY_TOKEN": CANARY})
    assert "LLM_MAIN_CHAIN" in str(err) and "ANTHROPIC_API_KEY" in str(err)
    # one keyed provider is enough
    s = load_settings(PROD_MIN | {"KAKAO_BOT_TOKEN": TOKEN, "CANARY_TOKEN": CANARY, "OPENAI_API_KEY": "fixture-17537" * 3,
                       "CUSTOMER_REF_SALT": PROD_MIN["CUSTOMER_REF_SALT"]}, env_file=None)
    assert s.env["OPENAI_API_KEY"]


@pytest.mark.parametrize("salt", [None, "change-me", "short"])
def test_production_rejects_default_or_short_customer_ref_salt(salt: str | None) -> None:
    """The public default salt lets anyone with a botUserKey compute its X-Customer-Ref."""
    env = {k: v for k, v in PROD_MIN.items() if k != "CUSTOMER_REF_SALT"}
    if salt is not None:
        env["CUSTOMER_REF_SALT"] = salt
    assert "CUSTOMER_REF_SALT" in str(_err(env))


def test_systemd_managed_directories_become_the_defaults() -> None:
    env = PROD_MIN | {"STATE_DIRECTORY": "/var/lib/trusted-action-agent", "LOGS_DIRECTORY": "/var/log/trusted-action-agent:/var/log/other"}
    s = load_settings(env, env_file=None)
    assert s.store.path == "/var/lib/trusted-action-agent/trusted_action_agent.db"
    assert s.ops.log_dir == "/var/log/trusted-action-agent"
    explicit = load_settings(env | {"DB_PATH": "/srv/bot.db", "LOG_DIR": "/srv/logs"}, env_file=None)
    assert explicit.store.path == "/srv/bot.db" and explicit.ops.log_dir == "/srv/logs"
    test = load_settings({"TEST_MODE": "1", "STATE_DIRECTORY": "/var/lib/trusted-action-agent"}, env_file=None)
    assert test.store.path == ":memory:"
    assert "STATE_DIRECTORY" not in s.env  # systemd plumbing is not kept in Settings.env


def test_google_api_key_is_an_alias_for_gemini() -> None:
    s = load_settings({"TEST_MODE": "1", "GOOGLE_API_KEY": "fixture-19008"}, env_file=None)
    assert s.env["GEMINI_API_KEY"] == "fixture-19008"
    s2 = load_settings({"TEST_MODE": "1", "GOOGLE_API_KEY": "a" * 20, "GEMINI_API_KEY": "b" * 20}, env_file=None)
    assert s2.env["GEMINI_API_KEY"] == "b" * 20


# ------------------------------------------------------------------------------------------------

# ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("ACTION_API_BASE_URL", "https://outside.example.com"),
        ("KAKAO_API_BASE", "https://callbacks.example.com"),
        ("KAKAO_GATEWAY_URL", "wss://gateway.example.com/gateway"),
    ],
)
def test_test_mode_refuses_remote_urls(key: str, value: str) -> None:
    err = _err({"TEST_MODE": "1", key: value})
    assert key in str(err) and "TEST_MODE" in str(err)
    # the same URL is fine in production
    load_settings(PROD_MIN | {key: value}, env_file=None)


@pytest.mark.parametrize(
    "url",
    ["http://127.0.0.1", "http://127.0.0.1:8000", "http://localhost:9000/v1", "http://localhost", "http://192.0.2.12:8000",
     "http://[::1]:8000"],
)
def test_test_mode_accepts_local_action_urls(url: str) -> None:
    assert load_settings({"TEST_MODE": "1", "ACTION_API_BASE_URL": url}, env_file=None).tools.base_url == url.rstrip("/")


def test_is_local_host() -> None:
    for host in ("127.0.0.1", "localhost", "::1", "127.0.0.1", "127.0.0.1", "localhost", "mock", "192.0.2.13", "192.0.2.11"):
        assert is_local_host(host), host
    for host in (None, "", "callbacks.example.com", "gateway.example.com", "outside.example.com", "outside.example.com"):
        assert not is_local_host(host), host


def test_test_mode_drops_remote_monitor_urls_with_a_warning() -> None:
    s = load_settings(
        {"TEST_MODE": "1", "HEALTHCHECK_URL": "https://monitor.example.com/abc-uuid", "ALERT_WEBHOOK_URL": "http://127.0.0.1:9/hook"},
        env_file=None,
    )
    assert s.ops.healthcheck_url is None
    assert s.ops.alert_webhook_url == "http://127.0.0.1:9/hook"
    assert any("HEALTHCHECK_URL" in w for w in config_warnings(s))


# ------------------------------------------------------------------------------------------------
# validation messages
# ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("EVENT_MODE", "both"),
        ("TEST_MODE", "maybe"),
        ("LOG_LEVEL", "LOUD"),
        ("LOG_STDOUT", "2"),
        ("WEBHOOK_PORT", "70000"),
        ("WEBHOOK_PORT", "http"),
        ("WEBHOOK_PATH", "kakao/webhook"),
        ("WEBHOOK_HEADERS", "A=1;B=2;C=3;D=4"),
        ("WEBHOOK_HEADERS", "no-value-here"),
        ("WEBHOOK_HEADERS", "X-A=1;x-a=2"),
        ("GW_HEARTBEAT_RATIO", "1.0"),
        ("GW_HEARTBEAT_RATIO", "0"),
        ("GW_MISSED_ACKS", "0"),
        ("REFERENCE_DATE", "2030/06/01"),
        ("REFERENCE_DATE", "2030-13-01"),
        ("MENU_QUICK_REPLIES", "아주아주아주아주긴라벨입니다요|처음으로"),
        ("MENU_QUICK_REPLIES", "|".join(f"m{i}" for i in range(11))),
        ("MENU_QUICK_REPLIES", "|||"),
        ("ALLOWED_URL_HOSTS", "bad host!"),
        ("ACTION_API_KEY_HEADER", "Bad Header"),
        ("ANTHROPIC_CACHE_TTL", "2h"),
        ("HEALTHCHECK_URL", "ftp://localhost/x"),
        ("KAKAO_GATEWAY_URL", "https://127.0.0.1/gw"),
        ("ACTION_API_BASE_URL", "not a url"),
        ("LLM_TURN_BUDGET_S", "400"),
        ("HEALTHCHECK_INTERVAL_S", "nan"),
        ("GUARD_BLOCK_THRESHOLD", "1.5"),
        ("RATE_PER_MINUTE", "ten"),
        ("LOOP_WATCHDOG_S", "-1"),
    ],
)
def test_validation_errors_name_the_key(key: str, value: str) -> None:
    err = _err({"TEST_MODE": "1", key: value})
    assert any(e.startswith(f"{key}:") for e in err.errors), err.errors


def test_cross_field_checks() -> None:
    assert "GUARD_CAUTION_THRESHOLD" in str(_err({"TEST_MODE": "1", "GUARD_CAUTION_THRESHOLD": "0.9", "GUARD_BLOCK_THRESHOLD": "0.5"}))
    assert "RATE_PER_MINUTE" in str(_err({"TEST_MODE": "1", "RATE_PER_MINUTE": "50", "RATE_PER_DAY": "40"}))
    assert "USER_DAILY_TOKENS" in str(_err({"TEST_MODE": "1", "USER_DAILY_TOKENS": "5000", "GLOBAL_DAILY_TOKENS": "4000"}))
    assert "LLM_MIN_REMAINING_S" in str(_err({"TEST_MODE": "1", "LLM_MIN_REMAINING_S": "100", "LLM_TURN_BUDGET_S": "60"}))
    assert "CONFIRM_TTL_S" in str(_err({"TEST_MODE": "1", "CONFIRM_TTL_S": "900", "PENDING_TTL_S": "600"}))


def test_all_problems_are_reported_at_once() -> None:
    err = _err({"TEST_MODE": "1", "WEBHOOK_PORT": "0", "LOG_LEVEL": "LOUD", "EVENT_MODE": "x"})
    assert len(err.errors) == 3
    assert all(k in str(err) for k in ("WEBHOOK_PORT", "LOG_LEVEL", "EVENT_MODE"))


def test_errors_never_echo_secret_values() -> None:
    err = _err({"TEST_MODE": "1", "HEALTHCHECK_URL": "ftp://localhost/secret-uuid-123", "WEBHOOK_HEADERS": "bad header=hook-secret-xyz"})
    assert "secret-uuid-123" not in str(err) and "hook-secret-xyz" not in str(err)


def test_tools_overrides_path_none_and_bool_spellings() -> None:
    s = load_settings({"TEST_MODE": "yes", "TOOLS_OVERRIDES_PATH": "None", "GREETING_ENABLED": "OFF", "LOG_STDOUT": "On"}, env_file=None)
    assert s.ops.test_mode is True and s.tools.overrides_path is None
    assert s.agent.greeting_enabled is False and s.ops.log_stdout is True


# ------------------------------------------------------------------------------------------------
# redaction / secrets
# ------------------------------------------------------------------------------------------------


def test_redacted_contains_no_secret_substrings() -> None:
    s = load_settings(FULL_ENV, env_file=None)
    red = s.redacted()
    dumped = json.dumps(red, ensure_ascii=False)
    secrets = [FULL_ENV[k] for k in SECRET_ENV_KEYS if FULL_ENV.get(k) and k not in ("HEALTHCHECK_URL", "ALERT_WEBHOOK_URL", "WEBHOOK_HEADERS")]
    secrets += ["hook-secret-value-1", "other-secret-value-2=", "0b7e3c1a-1111-2222-3333-444455556666", "ABCDEFGHIJKLMNOPQRSTUVWX0123",
                "s3cr3t-path-0123456789"]
    for secret in secrets:
        assert secret not in dumped, secret
        assert secret[:-4] not in dumped, secret
        assert secret[:10] not in dumped, secret
    assert red["gateway"]["token"].startswith("***") and red["callback"]["bot_token"].startswith("***")
    assert red["ops"]["healthcheck_url"].startswith("https://monitor.example.com/***")
    assert red["secrets_set"]["KAKAO_BOT_TOKEN"] is True and red["secrets_set"]["GOOGLE_API_KEY"] is False
    assert "ANTHROPIC_API_KEY" in red["env_keys"]
    # non-secret values stay readable
    assert red["agent"]["reference_date"] == "2030-06-02"
    assert red["llm"]["main_chain"][0]["model"] == "gpt-6.1-sol"
    json.loads(dumped)  # JSON-serialisable


def test_secret_values_and_mask_url() -> None:
    s = load_settings(FULL_ENV, env_file=None)
    values = secret_values(s)
    for expected in (TOKEN, ANTHROPIC_KEY, "action-api-key-0123456789", "salt-0123456789abcdef", CANARY, "hook-secret-value-1",
                     "0b7e3c1a-1111-2222-3333-444455556666"):
        assert expected in values
    assert CANARY not in secret_values(s, include_canary=False)
    assert FULL_ENV["HEALTHCHECK_URL"] not in secret_values(s, include_urls=False)
    assert secret_values(load_settings({"TEST_MODE": "1"}, env_file=None)) == []  # defaults are not secrets
    assert mask_url("https://monitor.example.com/0b7e3c1a-1111-2222-3333-444455556666") == "https://monitor.example.com/***6666"
    assert mask_url(None) is None and mask_url("https://monitor.example.com") == "https://monitor.example.com"


# ------------------------------------------------------------------------------------------------
# .env file handling
# ------------------------------------------------------------------------------------------------


def test_env_file_parsing_and_precedence(tmp_path: Path) -> None:
    path = tmp_path / ".env"
    content = (
        "\ufeff# comment\r\n; another comment\r\n\r\nexport TEST_MODE=1\r\nBOT_NAME=\"따옴표 \\\"봇\\\"\"\r\n"
        "LOG_LEVEL='debug'\r\nMENU_QUICK_REPLIES=빈자리 조회|처음으로\r\nRATE_PER_MINUTE=5\r\nRATE_PER_MINUTE=7\r\n"
        "CANARY_TOKEN=a#b;c d\r\nEMPTY=\r\n"
    )
    path.write_bytes(content.encode("utf-8"))
    values = read_env_file(path)
    assert values == {
        "TEST_MODE": "1",
        "BOT_NAME": '따옴표 "봇"',
        "LOG_LEVEL": "debug",
        "MENU_QUICK_REPLIES": "빈자리 조회|처음으로",
        "RATE_PER_MINUTE": "7",
        "CANARY_TOKEN": "a#b;c d",
        "EMPTY": "",
    }
    s = load_settings({"RATE_PER_MINUTE": "9"}, env_file=str(path))
    assert s.ops.test_mode is True  # from the file
    assert s.guard.per_user_per_minute == 9  # process env wins over the file
    assert s.agent.bot_name == '따옴표 "봇"' and s.ops.log_level == "DEBUG"
    assert s.agent.menu_quick_replies == ["빈자리 조회", "처음으로"]
    assert s.guard.canary == "a#b;c d"  # no inline comments (systemd EnvironmentFile semantics)


def test_env_file_errors_and_missing_file(tmp_path: Path) -> None:
    assert read_env_file(tmp_path / "missing.env") == {}
    bad = tmp_path / "bad.env"
    bad.write_text("TEST_MODE=1\nTHIS IS A SECRET LINE\n", encoding="utf-8")
    with pytest.raises(ConfigError) as info:
        read_env_file(bad)
    assert "bad.env:2" in str(info.value) and "SECRET" not in str(info.value)


def test_unknown_env_file_keys(tmp_path: Path) -> None:
    path = tmp_path / ".env"
    path.write_text("TEST_MODE=1\nKAKAO_TOKEN=typo\nLOOP_WATCHDOG_S=60\n", encoding="utf-8")
    assert unknown_env_file_keys(path) == ["KAKAO_TOKEN"]
    assert unknown_env_file_keys(None) == []


def test_app_version_falls_back_to_version_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert load_settings({"TEST_MODE": "1"}, env_file=None).ops.app_version == "dev"
    (tmp_path / "VERSION").write_text("v1-20300601T1350-abc1234\nextra\n", encoding="utf-8")
    assert load_settings({"TEST_MODE": "1"}, env_file=None).ops.app_version == "v1-20300601T1350-abc1234"
    assert load_settings({"TEST_MODE": "1", "APP_VERSION": "manual"}, env_file=None).ops.app_version == "manual"


def test_config_warnings_in_production() -> None:
    s = load_settings(PROD_MIN | {"CUSTOMER_REF_SALT": "salt-12chars"}, env_file=None)  # accepted, but short
    text = "\n".join(config_warnings(s))
    for key in ("HEALTHCHECK_URL", "CUSTOMER_REF_SALT", "ACTION_API_BASE_URL", "ACTION_API_KEY", "LLM_MAIN_CHAIN"):
        assert key in text, key
    assert TOKEN not in text and ANTHROPIC_KEY not in text


def test_empty_domain_rules_path_means_not_set(tmp_path: Path) -> None:
    def rules_warnings(env: dict[str, str]) -> list[str]:
        return [w for w in config_warnings(load_settings(env, env_file=None)) if w.startswith("DOMAIN_RULES_PATH")]

    for value in ("", "   "):
        s = load_settings({"TEST_MODE": "1", "DOMAIN_RULES_PATH": value}, env_file=None)
        assert s.agent.domain_rules_path == ""
        assert rules_warnings({"TEST_MODE": "1", "DOMAIN_RULES_PATH": value}) == []
        assert rules_warnings(PROD_MIN | {"DOMAIN_RULES_PATH": value}) == [
            "DOMAIN_RULES_PATH: not set - the prompt has no domain rules"]
    missing = str(tmp_path / "missing.md")
    assert rules_warnings({"TEST_MODE": "1", "DOMAIN_RULES_PATH": missing}) == [
        f"DOMAIN_RULES_PATH: {missing!r} not found (prompt uses the placeholder)"]


def test_final_answer_threshold_default_and_bounds() -> None:
    assert load_settings({"TEST_MODE": "1"}, env_file=None).agent.final_answer_s == 80.0
    assert load_settings({"TEST_MODE": "1", "AGENT_FINAL_ANSWER_S": "0"}, env_file=None).agent.final_answer_s == 0.0
    for bad in ("15", "10", "240", "-1", "abc"):
        err = _err({"TEST_MODE": "1", "AGENT_FINAL_ANSWER_S": bad})
        assert any(e.startswith("AGENT_FINAL_ANSWER_S") for e in err.errors), bad
    ok = load_settings({"TEST_MODE": "1", "AGENT_FINAL_ANSWER_S": "16", "LLM_MIN_REMAINING_S": "15"}, env_file=None)
    assert ok.agent.final_answer_s == 16.0


def test_confirm_card_buttons_default_and_choices() -> None:
    assert load_settings({"TEST_MODE": "1"}, env_file=None).agent.confirm_card_buttons == "group"
    for value in ("group", "always", "off", "OFF"):
        s = load_settings({"TEST_MODE": "1", "CONFIRM_CARD_BUTTONS": value}, env_file=None)
        assert s.agent.confirm_card_buttons == value.lower()
    err = _err({"TEST_MODE": "1", "CONFIRM_CARD_BUTTONS": "yes"})
    assert any(e.startswith("CONFIRM_CARD_BUTTONS") for e in err.errors)


def test_gateway_4004_retry_switch() -> None:
    assert load_settings({"TEST_MODE": "1"}, env_file=None).gateway.superseded_retry is False  # 4004 stops
    assert load_settings({"TEST_MODE": "1", "GATEWAY_4004_RETRY": "0"}, env_file=None).gateway.superseded_retry is False
    assert load_settings({"TEST_MODE": "1", "GATEWAY_4004_RETRY": "1"}, env_file=None).gateway.superseded_retry is True
    gw = GatewaySettings()
    assert (gw.superseded_retry_s, gw.superseded_retry_long_s, gw.superseded_repeat_window_s,
            gw.superseded_stable_s) == (120.0, 600.0, 600.0, 1800.0)
    err = _err({"TEST_MODE": "1", "GATEWAY_4004_RETRY": "sometimes"})
    assert any(e.startswith("GATEWAY_4004_RETRY") for e in err.errors)


def test_mask_pii_switch() -> None:
    assert load_settings({"TEST_MODE": "1"}, env_file=None).guard.mask_pii is True
    assert load_settings({"TEST_MODE": "1", "MASK_PII": "0"}, env_file=None).guard.mask_pii is False
    err = _err({"TEST_MODE": "1", "MASK_PII": "maybe"})
    assert any(e.startswith("MASK_PII") for e in err.errors)


def test_bot_mention_name_default_empty_and_validation() -> None:
    def name(value: str | None) -> str:
        env = {"TEST_MODE": "1"} if value is None else {"TEST_MODE": "1", "BOT_MENTION_NAME": value}
        return load_settings(env, env_file=None).agent.bot_mention_name

    assert name(None) == "업무도우미" == AgentSettings().bot_mention_name
    assert name("") == "" and name("   ") == ""  # set but empty -> no group hint
    assert name("@별관봇") == "별관봇" and name(" 업무도우미 ") == "업무도우미"
    for bad in ("가" * 21, "봇{x}"):
        err = _err({"TEST_MODE": "1", "BOT_MENTION_NAME": bad})
        assert any(e.startswith("BOT_MENTION_NAME") for e in err.errors), bad


def test_token_budget_and_response_defaults_match_the_server_env() -> None:
    s = load_settings({"TEST_MODE": "1"}, env_file=None)
    assert s.guard.per_user_daily_tokens == 5_000_000 and s.guard.global_daily_tokens == 60_000_000
    assert s.tools.max_response_chars == 9000
    # the server values are accepted explicitly too (range checks leave room above them)
    explicit = load_settings({"TEST_MODE": "1", "USER_DAILY_TOKENS": "5000000", "GLOBAL_DAILY_TOKENS": "60000000",
                              "ACTION_MAX_RESPONSE_CHARS": "9000"}, env_file=None)
    assert explicit.guard == s.guard and explicit.tools == s.tools


def test_button_style_default_and_choices() -> None:
    from trusted_action_agent.config import BUTTON_STYLES
    from trusted_action_agent.kakao import skill

    assert BUTTON_STYLES == skill.BUTTON_STYLES == ("card", "quick", "both", "text")
    assert load_settings({"TEST_MODE": "1"}, env_file=None).agent.button_style == "text"
    for value in ("card", "quick", "both", "text", "Card", "TEXT"):
        s = load_settings({"TEST_MODE": "1", "BUTTON_STYLE": value}, env_file=None)
        assert s.agent.button_style == value.lower()
    err = _err({"TEST_MODE": "1", "BUTTON_STYLE": "cards"})
    assert any(e.startswith("BUTTON_STYLE") for e in err.errors)


def test_bad_button_style_exits_with_the_config_code(monkeypatch: pytest.MonkeyPatch,
                                                     capsys: pytest.CaptureFixture[str]) -> None:
    from trusted_action_agent.app import EXIT_CONFIG, main

    monkeypatch.setenv("BUTTON_STYLE", "buttons")
    assert main(["--env-file", ""]) == EXIT_CONFIG == 2
    err = capsys.readouterr().err
    assert "BUTTON_STYLE" in err and "Traceback" not in err


def test_config_errors_end_with_the_env_example_hint(monkeypatch: pytest.MonkeyPatch,
                                                     capsys: pytest.CaptureFixture[str]) -> None:
    from trusted_action_agent.app import EXIT_CONFIG, main

    err = _err({"TEST_MODE": "1", "EVENT_MODE": "both"})
    assert err.errors == ["EVENT_MODE: must be one of gateway, webhook, got 'both'"]  # the list stays clean
    assert str(err).endswith("(hint: copy .env.example to .env and edit it)")
    monkeypatch.setenv("EVENT_MODE", "both")
    assert main(["--once", "--env-file", ""]) == EXIT_CONFIG
    assert capsys.readouterr().err.rstrip().endswith("(hint: copy .env.example to .env and edit it)")


def test_example_environment_has_empty_secrets(repo_root: Path) -> None:
    values = read_env_file(repo_root / ".env.example")
    assert values["TEST_MODE"] == "1"
    assert values["KAKAO_BOT_TOKEN"] == values["ACTION_API_KEY"] == values["OPENAI_API_KEY"] == ""
    assert Path(repo_root / values["TOOLS_SPEC_PATH"]).is_file()
    assert Path(repo_root / values["TOOLS_OVERRIDES_PATH"]).is_file()
