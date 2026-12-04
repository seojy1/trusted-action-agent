"""Settings loader (flat env vars -> typed sub-settings dataclasses).

Env var table: ``ENV_KEYS`` + ``EXTRA_ENV_KEYS`` below. ``.env.example`` lists the keys a deployment usually
sets; every other key is optional and falls back to the default given in ``load_settings``.
Loading order: CLI flags (app.main) > process environment > ``.env`` file. The file format is the
systemd ``EnvironmentFile=`` subset so one file works for both: ``KEY=VALUE`` lines, ``#``/``;``
comment lines, optional ``export`` prefix, optional matching quotes, NO inline comments, NO variable
expansion. Empty values mean "use the default". Unknown keys are ignored (``unknown_env_file_keys``
lets app.main warn about typos). Secrets are never logged; ``Settings.redacted()`` is what goes to logs.

Validation is fail-fast at startup: ``ConfigError`` (a ``ValueError``) lists every problem as
"KEY: problem" and never echoes a secret value.
  - EVENT_MODE in {gateway, webhook}; KAKAO_BOT_TOKEN required unless TEST_MODE (gateway IDENTIFY and
    the callback API both need it)
  - LLM chains "provider:model:effort[+nothink][:max_tokens[:timeout_s]]" comma lists (``parse_chain``);
    "+nothink" (thinking off) only on claude-sonnet-5-5 / claude-haiku-5-5
  - numeric ranges, booleans (1/0, true/false, yes/no, on/off), REFERENCE_DATE YYYY-MM-DD or auto
    (auto = the Asia/Seoul date of each turn, trusted_action_agent/refdate.py), URLs,
    header names, quick-reply labels (<= 14 chars, <= 10), WEBHOOK_HEADERS (<= 3)
  - BOT_SCENARIO names a wording preset in trusted_action_agent/scenarios.py (only "customer" ships) and the
    chosen preset passes ``scenarios.problems`` (an editing mistake in the preset table is a config error, exit 2).
    MENU_QUICK_REPLIES empty -> the preset's menu.
  - AGENT_FINAL_ANSWER_S (forced final answer threshold, default 80 s) is 0 or strictly between
    LLM_MIN_REMAINING_S and LLM_TURN_BUDGET_S
  - production (TEST_MODE=0): CANARY_TOKEN set to a non-default value of >= 8 chars,
    CUSTOMER_REF_SALT set to a non-default value of >= 8 chars, no "fake"
    provider in a chain, at least one main-chain provider with an API key, WEBHOOK_HEADERS set in
    webhook mode (without it anyone who finds the URL can post events)
Defaults that depend on the environment: DB_PATH = $STATE_DIRECTORY/trusted_action_agent.db and LOG_DIR =
$LOGS_DIRECTORY when systemd provides them (StateDirectory=/LogsDirectory= in service manager configuration),
else data/trusted_action_agent.db and logs (relative to the working directory).
TEST_MODE=1 switches every chain entry's provider -> "fake" (model names kept for logs); DB_PATH
default ":memory:"; KAKAO_BOT_TOKEN may be empty; KAKAO_API_BASE default http://127.0.0.1:1 and
KAKAO_GATEWAY_URL default ws://127.0.0.1:1/gateway (never reached; tests inject fakes). In TEST_MODE the
Kakao and action-server URLs MUST be local/test hosts (loopback, private IPs, *.test, *.localhost,
single-label names...) - the process refuses to start otherwise, so a test run can never talk to
Kakao or the action server (local harness policy). Non-local HEALTHCHECK_URL / ALERT_WEBHOOK_URL
are dropped in TEST_MODE so tests never ping the production monitor.

Optional keys and cross-wiring worth knowing: LLM_TURN_BUDGET_S also sets AgentSettings.turn_budget_s;
AGENT_MAX_TOOL_CALLS also sets ToolsSettings.max_tool_calls_per_turn; GOOGLE_API_KEY is an alias of
GEMINI_API_KEY; APP_VERSION falls back to the first line of ./VERSION (e.g. written by a deploy script);
LOOP_WATCHDOG_S (event-loop watchdog in app.py, default 120 s, 0 = off); TOOLS_OVERRIDES_PATH=none
disables the overrides file; BUTTON_STYLE (card | quick | both | text, default text) renders reply buttons as
textCard message buttons, quick replies, both, or not at all ("text": plain SimpleText bubbles, choices such as
[확정] are typed; the same in every chat type) (AgentSettings.button_style; 1:1 channel chat does not
render quick replies, depending on the client); CONFIRM_CARD_BUTTONS (group | always | off, default group) is only
read when BUTTON_STYLE=quick and then adds the [확정][취소] textCard in group rooms / everywhere / never
(card and both always add it); GATEWAY_4004_RETRY (default 0) decides a gateway 4004: 0 stops like
4001/4003 (exit 3), 1 reconnects slowly instead (GatewaySettings.superseded_retry); BOT_MENTION_NAME
(default 업무도우미, the Kakao bot name people type after @; empty = no hint) adds the group-room
"@name" hint to the greeting and menu replies (AgentSettings.bot_mention_name); MASK_PII (default 1)
masks phone numbers and street addresses in replies and confirmation summaries - 0 shows them, while
RRN / card / bank-account numbers stay masked and log masking is unaffected (GuardSettings.mask_pii).
"""
from __future__ import annotations

import dataclasses
import ipaddress
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from trusted_action_agent.interfaces import (
    CALLBACK_TOKEN_TTL_S,
    DEFAULT_MAX_TOKENS,
    JSON,
    MAX_QUICK_REPLIES,
    QUICK_REPLY_LABEL_MAX,
    AgentSettings,
    CallbackSettings,
    GatewaySettings,
    GuardSettings,
    LLMSettings,
    ModelSpec,
    OpsSettings,
    THINKING_OFF_REQUESTS,
    StoreSettings,
    ToolsSettings,
    WebhookSettings,
    thinking_off_request,
)
from trusted_action_agent.logging_setup import mask_value
from trusted_action_agent.refdate import REFERENCE_DATE_AUTO
from trusted_action_agent.refdate import is_auto as is_auto_reference
from trusted_action_agent.scenarios import DEFAULT_SCENARIO, SCENARIOS
from trusted_action_agent.scenarios import problems as scenario_problems

__all__ = [
    "Settings",
    "load_settings",
    "parse_chain",
    "format_chain_entry",
    "NOTHINK_SUFFIX",
    "ConfigError",
    "read_env_file",
    "unknown_env_file_keys",
    "config_warnings",
    "secret_values",
    "is_local_host",
    "mask_url",
    "ENV_KEYS",
    "EXTRA_ENV_KEYS",
    "SECRET_ENV_KEYS",
    "PROVIDER_KEY_ENV",
    "PUBLIC_SUFFIXES",
    "TEXT_ONLY_PROVIDERS",
    "DEFAULT_MAIN_CHAIN",
    "DEFAULT_GUARD_CHAIN",
    "DEFAULT_CANARY",
    "DEFAULT_SALT",
]


ENV_KEYS: tuple[str, ...] = (
    # ops
    "EVENT_MODE", "TEST_MODE", "LOG_DIR", "LOG_LEVEL", "LOG_STDOUT",
    "HEALTHCHECK_URL", "HEALTHCHECK_INTERVAL_S", "ALERT_WEBHOOK_URL", "APP_VERSION",
    # kakao gateway / callback / webhook
    "KAKAO_BOT_TOKEN", "KAKAO_GATEWAY_URL", "GW_HEARTBEAT_RATIO", "GW_BACKOFF_MAX_S", "GW_MISSED_ACKS",
    "KAKAO_API_BASE", "CALLBACK_TIMEOUT_S", "CALLBACK_MAX_ATTEMPTS",
    "WEBHOOK_PATH", "WEBHOOK_HOST", "WEBHOOK_PORT", "WEBHOOK_HEADERS",
    # store
    "DB_PATH", "HISTORY_MAX_MESSAGES", "HISTORY_MAX_CHARS", "PENDING_TTL_S",
    # llm
    "LLM_MAIN_CHAIN", "LLM_GUARD_CHAIN", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY",
    "LLM_TURN_BUDGET_S", "LLM_MIN_REMAINING_S", "LLM_SDK_MAX_RETRIES",
    "LLM_BREAKER_FAILURES", "LLM_BREAKER_WINDOW_S", "LLM_BREAKER_OPEN_S",
    "ANTHROPIC_SERVER_FALLBACKS", "ANTHROPIC_CACHE_TTL",
    # tools / action server
    "TOOLS_SPEC_PATH", "TOOLS_OVERRIDES_PATH", "ACTION_API_BASE_URL", "ACTION_API_KEY",
    "ACTION_API_KEY_HEADER", "ACTION_CUSTOMER_REF_HEADER", "ACTION_IDEMPOTENCY_HEADER", "CUSTOMER_REF_SALT",
    "ACTION_TIMEOUT_S", "ACTION_READ_RETRIES", "ACTION_MAX_RESPONSE_CHARS", "TOOLS_GENERIC_THRESHOLD",
    "ALLOWED_URL_HOSTS",
    # guard
    "GUARD_MAX_INPUT_CHARS", "GUARD_BLOCK_THRESHOLD", "GUARD_CAUTION_THRESHOLD",
    "GUARD_CLASSIFIER_ENABLED", "GUARD_CLASSIFIER_TIMEOUT_S", "CANARY_TOKEN", "PUBLIC_PHONES",
    "RATE_PER_MINUTE", "RATE_PER_DAY", "USER_DAILY_TOKENS", "GLOBAL_DAILY_TOKENS",
    # agent
    "REFERENCE_DATE", "BOT_NAME", "AGENT_MAX_LLM_STEPS", "AGENT_MAX_TOOL_CALLS", "CONFIRM_TTL_S",
    "HISTORY_WINDOW", "GLOBAL_CONCURRENCY", "PER_USER_QUEUE_MAX", "GREETING_ENABLED",
    "DOMAIN_RULES_PATH", "MENU_QUICK_REPLIES", "BOT_SCENARIO", "AGENT_FINAL_ANSWER_S",
)
#: Optional keys on top of ENV_KEYS (documented in the module docstring).
EXTRA_ENV_KEYS: tuple[str, ...] = (
    "GOOGLE_API_KEY", "LOOP_WATCHDOG_S", "GW_RESUME_PROBE", "CONFIRM_CARD_BUTTONS", "BUTTON_STYLE",
    "GATEWAY_4004_RETRY", "BOT_MENTION_NAME", "MASK_PII", "AUDIO_TRANSCRIBE_MODEL", "MEDIA_HOST_SUFFIX",
)
#: BUTTON_STYLE values (= kakao.skill.BUTTON_STYLES): textCard buttons only / quick replies only / both.
BUTTON_STYLES: tuple[str, ...] = ("card", "quick", "both", "text")
#: CONFIRM_CARD_BUTTONS values: textCard [확정][취소] buttons in group rooms only / everywhere / never.
CONFIRM_CARD_MODES: tuple[str, ...] = ("group", "always", "off")
SECRET_ENV_KEYS: frozenset[str] = frozenset(
    {
        "KAKAO_BOT_TOKEN", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY",
        "ACTION_API_KEY", "CUSTOMER_REF_SALT", "CANARY_TOKEN", "WEBHOOK_HEADERS", "HEALTHCHECK_URL",
        "ALERT_WEBHOOK_URL",
    }
)
#: Which env key holds the API key of each real provider (used by validation and llm.build_providers).
PROVIDER_KEY_ENV: dict[str, str] = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
}
_KNOWN_KEYS = frozenset(ENV_KEYS) | frozenset(EXTRA_ENV_KEYS)
#: Prefixed keys copied into Settings.env as well (provider SDK knobs etc.); nothing else is kept.
_ENV_PREFIXES = ("TRUSTED_ACTION_AGENT_", "ANTHROPIC_", "OPENAI_", "GEMINI_", "GOOGLE_", "KAKAO_", "ACTION_", "LLM_")

# per-call cap 8000 (DEFAULT_MAX_TOKENS): thinking / reasoning tokens count toward it on every provider
DEFAULT_MAIN_CHAIN = (f"anthropic:claude-sonnet-5-5:low:{DEFAULT_MAX_TOKENS},"
                      f"openai:gpt-6.1-sol:low:{DEFAULT_MAX_TOKENS}")
DEFAULT_GUARD_CHAIN = "anthropic:claude-haiku-5-5:low:300:6"
DEFAULT_CANARY = GuardSettings().canary  # "CANARY-CHANGE-ME"
DEFAULT_SALT = ToolsSettings().customer_ref_salt  # "change-me"
DEFAULT_LOOP_WATCHDOG_S = 120.0
#: 4004 = replaced by another connection with the same token: stop (official docs) unless GATEWAY_4004_RETRY=1
DEFAULT_GATEWAY_4004_RETRY = False
#: Ends every ConfigError message from load_settings (app.main prints it).
CONFIG_HINT = "hint: copy .env.example to .env and edit it"
TEST_KAKAO_API_BASE = "http://127.0.0.1:1"
TEST_GATEWAY_URL = "ws://127.0.0.1:1/gateway"

_PROVIDERS = ("anthropic", "openai", "gemini", "fake")
_EFFORTS = ("low", "medium", "high")
#: Effort-field suffix for "thinking off" (``low+nothink``): ModelSpec.thinking = "off".
NOTHINK_SUFFIX = "+nothink"
_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
_TRUE = frozenset({"1", "true", "yes", "on", "y", "t"})
_FALSE = frozenset({"0", "false", "no", "off", "n", "f"})
_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-/@]*$")
_HEADER_RE = re.compile(r"^[A-Za-z0-9!#$%&'*+.^_`|~\-]+$")
_HOST_RE = re.compile(r"^(\*\.)?[a-z0-9]([a-z0-9\-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9\-]*[a-z0-9])?)*$")
_DNS_LABEL_RE = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_LOCAL_SUFFIXES = (".localhost", ".test", ".invalid", ".example", ".local", ".internal")
#: Multi-label public suffixes (registries open to anyone) refused as MEDIA_HOST_SUFFIX: trusting
#: "co.kr" would trust every *.co.kr site. A short built-in list, not the full Public Suffix List.
PUBLIC_SUFFIXES = frozenset({
    "co.kr", "or.kr", "go.kr", "ne.kr", "re.kr", "pe.kr", "ac.kr", "ms.kr", "hs.kr", "es.kr", "kg.kr",
    "sc.kr", "mil.kr",
    "co.jp", "ne.jp", "or.jp", "ac.jp", "go.jp",
    "co.uk", "org.uk", "ac.uk", "gov.uk",
    "com.au", "net.au", "org.au", "com.cn", "com.tw", "com.hk", "com.sg", "com.br",
    "co.in", "co.nz", "co.za",
})
#: Main-chain providers whose adapter sends text only (``accepts_images = False`` on the provider class,
#: e.g. GeminiProvider); kept here by name so config does not import provider SDKs.
TEXT_ONLY_PROVIDERS = frozenset({"gemini"})


class ConfigError(ValueError):
    """Invalid configuration. ``errors`` holds one "KEY: problem" string per problem; ``hint`` (if any)
    ends the message."""

    def __init__(self, errors: list[str], *, hint: str = "") -> None:
        self.errors = list(errors)
        self.hint = hint
        super().__init__("invalid configuration: " + "; ".join(self.errors) + (f" ({hint})" if hint else ""))


# ------------------------------------------------------------------------------------------------
# Settings
# ------------------------------------------------------------------------------------------------

_SECTIONS = ("ops", "gateway", "webhook", "callback", "store", "llm", "tools", "guard", "agent")


@dataclass(slots=True)
class Settings:
    ops: OpsSettings = field(default_factory=OpsSettings)
    gateway: GatewaySettings = field(default_factory=GatewaySettings)
    webhook: WebhookSettings = field(default_factory=WebhookSettings)
    callback: CallbackSettings = field(default_factory=CallbackSettings)
    store: StoreSettings = field(default_factory=StoreSettings)
    llm: LLMSettings = field(default_factory=LLMSettings)
    tools: ToolsSettings = field(default_factory=ToolsSettings)
    guard: GuardSettings = field(default_factory=GuardSettings)
    agent: AgentSettings = field(default_factory=AgentSettings)
    env: dict[str, str] = field(default_factory=dict)  # raw (masked in redacted()); providers read API keys here

    def redacted(self) -> JSON:
        """Dict for logging with every secret masked (tokens, api keys, salts, canary, header values,
        monitor URLs). ``env`` is reduced to the sorted key names plus ``secrets_set`` booleans."""
        try:
            out: JSON = {name: _plain(getattr(self, name)) for name in _SECTIONS}
            out["gateway"]["token"] = mask_value(self.gateway.token)
            out["callback"]["bot_token"] = mask_value(self.callback.bot_token)
            out["tools"]["api_key"] = mask_value(self.tools.api_key)
            out["tools"]["customer_ref_salt"] = mask_value(self.tools.customer_ref_salt)
            out["guard"]["canary"] = mask_value(self.guard.canary)
            out["webhook"]["required_headers"] = {
                name: mask_value(value) for name, value in self.webhook.required_headers.items()
            }
            out["webhook"]["path"] = _mask_path(self.webhook.path)
            out["ops"]["healthcheck_url"] = mask_url(self.ops.healthcheck_url)
            out["ops"]["alert_webhook_url"] = mask_url(self.ops.alert_webhook_url)
            out["env_keys"] = sorted(self.env)
            out["secrets_set"] = {key: bool((self.env.get(key) or "").strip()) for key in sorted(SECRET_ENV_KEYS)}
            return out
        except Exception as exc:  # never let logging the config take the process down
            return {"error": f"redaction failed: {type(exc).__name__}"}


def _plain(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_plain(v) for v in value]
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, date):
        return value.isoformat()
    return value


def mask_url(url: str | None) -> str | None:
    """Keep scheme://host[:port]; mask everything after it (Healthchecks UUIDs, webhook tokens)."""
    if not url:
        return url
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        port = f":{parts.port}" if parts.port else ""
    except ValueError:
        return mask_value(url)
    if not parts.scheme or not host:
        return mask_value(url)
    rest = (parts.path or "").strip("/") + (f"?{parts.query}" if parts.query else "")
    base = f"{parts.scheme}://{host}{port}"
    return f"{base}/{mask_value(rest)}" if rest else base


def _mask_path(path: str) -> str:
    return "/".join(mask_value(seg) if len(seg) >= 16 else seg for seg in path.split("/"))  # type: ignore[misc]


def is_local_host(host: str | None) -> bool:
    """True for hosts that can never be Kakao or the action server: loopback / private /
    unspecified IPs, localhost, RFC 2606/6761 test TLDs (.test .localhost .invalid .example), .local,
    .internal and single-label names (e.g. a docker service or httpx's "localhost")."""
    if not host:
        return False
    h = host.strip("[]").lower().rstrip(".")
    if h == "localhost" or h.endswith(_LOCAL_SUFFIXES):
        return True
    try:
        ip = ipaddress.ip_address(h)
    except ValueError:
        return "." not in h
    return ip.is_loopback or ip.is_private or ip.is_unspecified or ip.is_link_local


# ------------------------------------------------------------------------------------------------
# .env file
# ------------------------------------------------------------------------------------------------


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        inner = value[1:-1]
        if value[0] == '"':
            inner = inner.replace('\\"', '"').replace("\\\\", "\\")
        return inner
    return value


def read_env_file(path: str | os.PathLike[str]) -> dict[str, str]:
    """Parse a systemd-EnvironmentFile-compatible ``.env``. Missing file -> {}. A malformed line
    raises ConfigError naming the file and line number (never the line content: it may be a secret).
    BOM and CRLF are tolerated; the last occurrence of a key wins."""
    p = Path(path)
    if not p.is_file():
        return {}
    out: dict[str, str] = {}
    for lineno, line in enumerate(p.read_text(encoding="utf-8-sig").splitlines(), 1):
        text = line.strip()
        if not text or text.startswith(("#", ";")):
            continue
        if text.startswith("export "):
            text = text[len("export "):].lstrip()
        key, sep, value = text.partition("=")
        key = key.strip()
        if not sep or not _ENV_KEY_RE.match(key):
            raise ConfigError([f"{p.name}:{lineno}: expected KEY=VALUE"])
        out[key] = _unquote(value.strip())
    return out


def unknown_env_file_keys(path: str | os.PathLike[str] | None) -> list[str]:
    """Keys in the env file that this program does not know (typo detector for app.main)."""
    if not path:
        return []
    try:
        values = read_env_file(path)
    except ConfigError:
        return []
    return sorted(k for k in values if k not in _KNOWN_KEYS)


# ------------------------------------------------------------------------------------------------
# Parsing helpers
# ------------------------------------------------------------------------------------------------


def parse_chain(value: str, *, key: str = "LLM_MAIN_CHAIN") -> list[ModelSpec]:
    """'anthropic:claude-sonnet-5-5:low,openai:gpt-6.1-sol:low:8000:45' -> list[ModelSpec].

    Each comma-separated entry is ``provider:model:effort[+nothink][:max_tokens[:timeout_s]]`` (3, 4 or 5
    fields; empty optional fields keep the ModelSpec defaults DEFAULT_MAX_TOKENS (8000) / 45). provider in
    anthropic|openai|gemini|fake, effort in low|medium|high. Model ids cannot contain ':'.
    ``+nothink`` after the effort (e.g. ``low+nothink``) sets ModelSpec.thinking = "off": Claude Sonnet 5.5
    sends thinking {"type":"between_tools"}, Claude Haiku 5.5 thinking {"type":"disabled"}
    (interfaces.THINKING_OFF_REQUESTS). Any other model (Opus 5.5, gpt-6.1-sol, gemini-3.8-flash, ...) cannot
    turn thinking off and is rejected here. Any problem raises ValueError whose message starts with ``key``."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key}: empty model chain (expected provider:model:effort[,...])")
    defaults = ModelSpec("fake", "x")
    specs: list[ModelSpec] = []
    for index, raw in enumerate(value.split(","), 1):
        entry = raw.strip()
        if not entry:
            continue
        parts = [p.strip() for p in entry.split(":")]
        if not 3 <= len(parts) <= 5:
            raise ValueError(
                f"{key}: entry {index} {entry!r} must be provider:model:effort[+nothink][:max_tokens[:timeout_s]]"
            )
        provider, model, effort_field = parts[0].lower(), parts[1], parts[2].lower().replace(" ", "")
        if provider not in _PROVIDERS:
            raise ValueError(f"{key}: entry {index}: unknown provider {parts[0]!r} (use {'|'.join(_PROVIDERS)})")
        if not _MODEL_RE.match(model):
            raise ValueError(f"{key}: entry {index}: invalid model id {model!r}")
        effort, plus, modifier = effort_field.partition("+")
        if effort not in _EFFORTS:
            raise ValueError(f"{key}: entry {index}: effort must be low|medium|high[+nothink], got {parts[2]!r}")
        thinking = "auto"
        if plus:
            if "+" + modifier != NOTHINK_SUFFIX:
                raise ValueError(f"{key}: entry {index}: unknown effort modifier {'+' + modifier!r} "
                                 f"(only {NOTHINK_SUFFIX!r}, e.g. low{NOTHINK_SUFFIX})")
            if provider not in ("anthropic", "fake") or thinking_off_request(model, effort) is None:
                supported = ", ".join(f"{m} (thinking {r['type']})" for m, r in THINKING_OFF_REQUESTS.items())
                raise ValueError(
                    f"{key}: entry {index}: {provider}:{model} cannot turn thinking off ({NOTHINK_SUFFIX}); "
                    f"only anthropic {supported} at effort low|medium|high. Opus 5.5, gpt-6.1-sol and "
                    f"gemini-3.8-flash always think - drop {NOTHINK_SUFFIX} and use effort low"
                )
            thinking = "off"
        max_tokens = defaults.max_tokens
        timeout_s = defaults.timeout_s
        if len(parts) >= 4 and parts[3]:
            try:
                max_tokens = int(parts[3])
            except ValueError:
                raise ValueError(f"{key}: entry {index}: max_tokens must be an integer, got {parts[3]!r}") from None
            if not 16 <= max_tokens <= 200_000:
                raise ValueError(f"{key}: entry {index}: max_tokens must be 16..200000, got {max_tokens}")
        if len(parts) == 5 and parts[4]:
            try:
                timeout_s = float(parts[4])
            except ValueError:
                raise ValueError(f"{key}: entry {index}: timeout_s must be a number, got {parts[4]!r}") from None
            if not (math.isfinite(timeout_s) and 1.0 <= timeout_s <= 600.0):
                raise ValueError(f"{key}: entry {index}: timeout_s must be 1..600, got {parts[4]!r}")
        specs.append(ModelSpec(provider, model, effort, max_tokens, timeout_s, thinking))  # type: ignore[arg-type]
    if not specs:
        raise ValueError(f"{key}: empty model chain (expected provider:model:effort[,...])")
    return specs


def format_chain_entry(spec: ModelSpec, *, full: bool = True) -> str:
    """Inverse of one ``parse_chain`` entry: ``provider:model:effort[+nothink][:max_tokens:timeout_s]``
    (``full=False`` -> the label without max_tokens / timeout)."""
    effort = f"{spec.effort}{NOTHINK_SUFFIX if getattr(spec, 'thinking', 'auto') == 'off' else ''}"
    label = f"{spec.provider}:{spec.model}:{effort}"
    return f"{label}:{spec.max_tokens}:{spec.timeout_s:g}" if full else label


class _Reader:
    """Typed accessors over the merged env mapping; problems are collected, not raised one by one."""

    def __init__(self, values: Mapping[str, str]) -> None:
        self.values = values
        self.errors: list[str] = []

    def error(self, key: str, problem: str) -> None:
        self.errors.append(f"{key}: {problem}")

    def raw(self, key: str) -> str | None:
        value = self.values.get(key)
        if value is None:
            return None
        value = str(value).strip()
        return value or None

    def text(self, key: str, default: str) -> str:
        value = self.raw(key)
        return default if value is None else value

    def secret(self, key: str) -> str:
        return self.raw(key) or ""

    def mention_name(self, key: str, default: str) -> str:
        """Kakao bot name for the group-room "@name" hint. Unset -> ``default``; set but empty -> ""
        (no hint). A leading "@" is dropped; at most 20 characters (Kakao console name limit), one line."""
        value = self.values.get(key)
        if value is None:
            return default
        name = str(value).strip().lstrip("@").strip()
        if len(name) > 20 or any(ch in name for ch in "\r\n{}"):
            self.error(key, f"must be one line of at most 20 characters without braces, got {len(name)} characters")
            return default
        return name

    def integer(self, key: str, default: int, lo: int | None = None, hi: int | None = None) -> int:
        value = self.raw(key)
        if value is None:
            return default
        try:
            number = int(value)
        except ValueError:
            self.error(key, f"expected an integer, got {value!r}")
            return default
        if (lo is not None and number < lo) or (hi is not None and number > hi):
            self.error(key, f"must be between {lo} and {hi}, got {number}")
            return default
        return number

    def number(
        self, key: str, default: float, lo: float | None = None, hi: float | None = None, *, hi_open: bool = False
    ) -> float:
        value = self.raw(key)
        if value is None:
            return float(default)
        try:
            number = float(value)
        except ValueError:
            self.error(key, f"expected a number, got {value!r}")
            return float(default)
        too_high = hi is not None and (number >= hi if hi_open else number > hi)
        if not math.isfinite(number) or (lo is not None and number < lo) or too_high:
            upper = f"< {hi}" if hi_open else f"<= {hi}"
            self.error(key, f"must be >= {lo} and {upper}, got {value!r}")
            return float(default)
        return number

    def flag(self, key: str, default: bool) -> bool:
        value = self.raw(key)
        if value is None:
            return default
        lowered = value.lower()
        if lowered in _TRUE:
            return True
        if lowered in _FALSE:
            return False
        self.error(key, f"expected a boolean (1/0, true/false, yes/no, on/off), got {value!r}")
        return default

    def choice(self, key: str, default: str, choices: tuple[str, ...], *, upper: bool = False) -> str:
        value = self.raw(key)
        if value is None:
            return default
        normalized = value.upper() if upper else value.lower()
        if normalized not in choices:
            self.error(key, f"must be one of {', '.join(choices)}, got {value!r}")
            return default
        return normalized

    def url(self, key: str, default: str, schemes: tuple[str, ...], *, secret: bool = False) -> str:
        value = self.raw(key)
        if value is None:
            return default
        return value if self._valid_url(key, value, schemes, secret) else default

    def opt_url(self, key: str, schemes: tuple[str, ...], *, secret: bool = False) -> str | None:
        value = self.raw(key)
        if value is None:
            return None
        return value if self._valid_url(key, value, schemes, secret) else None

    def _valid_url(self, key: str, value: str, schemes: tuple[str, ...], secret: bool) -> bool:
        try:
            parts = urlsplit(value)
            ok = parts.scheme.lower() in schemes and bool(parts.hostname)
            _ = parts.port  # raises ValueError on a bad port
        except ValueError:
            ok = False
        if not ok:
            shown = "" if secret else f", got {value!r}"
            self.error(key, f"must be a {'/'.join(schemes)} URL{shown}")
        return ok

    def items(self, key: str, sep: str = ",") -> list[str]:
        value = self.raw(key)
        if value is None:
            return []
        return [part.strip() for part in value.split(sep) if part.strip()]

    def reference_day(self, key: str, default: date | str) -> date | str:
        """YYYY-MM-DD -> date, "auto" (any case) -> REFERENCE_DATE_AUTO, empty -> default."""
        value = self.raw(key)
        if value is None:
            return default
        if is_auto_reference(value):
            return REFERENCE_DATE_AUTO
        try:
            if not _DATE_RE.match(value):
                raise ValueError
            return date.fromisoformat(value)
        except ValueError:
            self.error(key, f"expected YYYY-MM-DD or auto, got {value!r}")
            return default

    def header_name(self, key: str, default: str) -> str:
        value = self.raw(key)
        if value is None:
            return default
        if not _HEADER_RE.match(value):
            self.error(key, f"invalid HTTP header name {value!r}")
            return default
        return value

    def headers(self, key: str) -> dict[str, str]:
        """'Name=value;Name2=value2' -> dict (<= 3 headers). Values are secrets: never echoed."""
        value = self.raw(key)
        if value is None:
            return {}
        out: dict[str, str] = {}
        for index, part in enumerate(value.split(";"), 1):
            part = part.strip()
            if not part:
                continue
            name, sep, header_value = part.partition("=")
            name, header_value = name.strip(), header_value.strip()
            if not sep or not header_value or not _HEADER_RE.match(name):
                self.error(key, f"entry {index} must be Name=value (valid header name, non-empty value)")
                continue
            if name.lower() in {existing.lower() for existing in out}:
                self.error(key, f"duplicate header {name!r}")
                continue
            out[name] = header_value
        if len(out) > 3:
            self.error(key, f"at most 3 custom headers can be registered in Kakao, got {len(out)}")
        return out

    def hosts(self, key: str) -> list[str]:
        out: list[str] = []
        for item in self.items(key):
            host = item.lower()
            if "://" in host:
                host = urlsplit(host).hostname or ""
            host = host.strip().strip("/").rstrip(".")
            if not host or not _HOST_RE.match(host):
                self.error(key, f"invalid host {item!r}")
                continue
            if host not in out:
                out.append(host)
        return out

    def domain_suffix(self, key: str) -> str:
        """A domain whose HTTPS subdomains are trusted (MEDIA_HOST_SUFFIX), lower-cased; one leading dot is
        dropped. At least two labels and a non-numeric last label (no bare TLD or IP address); no scheme,
        path or port; not a public suffix in PUBLIC_SUFFIXES (co.kr, co.uk, ...). Unset -> ""."""
        value = self.raw(key)
        if value is None:
            return ""
        labels = value.lower().removeprefix(".").split(".")
        if len(labels) < 2 or labels[-1].isdigit() or not all(_DNS_LABEL_RE.fullmatch(label) for label in labels):
            self.error(key, f"must be a domain with at least two labels such as example.com "
                            f"(no scheme, path or port), got {value!r}")
            return ""
        domain = ".".join(labels)
        if domain in PUBLIC_SUFFIXES:
            self.error(key, f"{domain!r} is a public suffix shared by unrelated sites (every *.{domain} host "
                            f"would be trusted); use your own domain such as media.example.{domain}")
            return ""
        return domain

    def labels(self, key: str, default: list[str]) -> list[str]:
        value = self.raw(key)
        if value is None:
            return list(default)
        labels: list[str] = []
        for label in (part.strip() for part in value.split("|")):
            if label and label not in labels:
                labels.append(label)
        if not labels:
            self.error(key, "needs at least one label (labels are separated by '|')")
            return list(default)
        too_long = [label for label in labels if len(label) > QUICK_REPLY_LABEL_MAX]
        if too_long:
            self.error(key, f"labels must be <= {QUICK_REPLY_LABEL_MAX} chars: {too_long}")
        if len(labels) > MAX_QUICK_REPLIES:
            self.error(key, f"at most {MAX_QUICK_REPLIES} labels, got {len(labels)}")
        return labels

    def chain(self, key: str, default: str) -> list[ModelSpec]:
        value = self.raw(key) or default
        try:
            return parse_chain(value, key=key)
        except ValueError as exc:
            self.errors.append(str(exc))
            return parse_chain(default, key=key)

    def optional_path(self, key: str, default: str | None) -> str | None:
        value = self.raw(key)
        if value is None:
            return default
        return None if value.lower() in ("none", "-", "off") else value


def _first_dir(value: str | None) -> str | None:
    """systemd passes $STATE_DIRECTORY / $LOGS_DIRECTORY as ':'-separated absolute paths."""
    first = (value or "").split(":")[0].strip()
    return first or None


def _read_version_file() -> str | None:
    try:
        first = Path("VERSION").read_text(encoding="utf-8").strip().splitlines()[0].strip()
    except (OSError, IndexError, UnicodeDecodeError):
        return None
    return first[:64] or None


# ------------------------------------------------------------------------------------------------
# load_settings
# ------------------------------------------------------------------------------------------------


def load_settings(environ: Mapping[str, str] | None = None, *, env_file: str | None = ".env") -> Settings:
    """Build Settings from ``environ`` (default: ``os.environ``) layered over ``env_file``.

    Pass ``env_file=None`` to ignore any ``.env`` (tests). Raises ConfigError (ValueError)."""
    file_values = read_env_file(env_file) if env_file else {}
    source = os.environ if environ is None else environ
    merged: dict[str, str] = dict(file_values)
    merged.update({str(k): str(v) for k, v in source.items()})
    if not (merged.get("GEMINI_API_KEY") or "").strip() and (merged.get("GOOGLE_API_KEY") or "").strip():
        merged["GEMINI_API_KEY"] = merged["GOOGLE_API_KEY"]

    r = _Reader(merged)
    test_mode = r.flag("TEST_MODE", False)
    event_mode = r.choice("EVENT_MODE", "gateway", ("gateway", "webhook"))
    # Under systemd (StateDirectory= / LogsDirectory=) the defaults follow the managed directories, so a
    # server never writes state into the (replaceable) code directory.
    state_dir = _first_dir(merged.get("STATE_DIRECTORY"))
    logs_dir = _first_dir(merged.get("LOGS_DIRECTORY"))

    healthcheck_url = r.opt_url("HEALTHCHECK_URL", ("http", "https"), secret=True)
    alert_webhook_url = r.opt_url("ALERT_WEBHOOK_URL", ("http", "https"), secret=True)
    if test_mode:  # tests must never ping the production monitor
        if healthcheck_url and not is_local_host(urlsplit(healthcheck_url).hostname):
            healthcheck_url = None
        if alert_webhook_url and not is_local_host(urlsplit(alert_webhook_url).hostname):
            alert_webhook_url = None
    ops = OpsSettings(
        event_mode=event_mode,  # type: ignore[arg-type]
        test_mode=test_mode,
        log_dir=r.text("LOG_DIR", logs_dir or "logs"),
        log_level=r.choice("LOG_LEVEL", "INFO", _LOG_LEVELS, upper=True),
        log_stdout=r.flag("LOG_STDOUT", True),
        healthcheck_url=healthcheck_url,
        healthcheck_interval_s=r.number("HEALTHCHECK_INTERVAL_S", 60.0, 5.0, 3600.0),
        alert_webhook_url=alert_webhook_url,
        app_version=r.raw("APP_VERSION") or _read_version_file() or "dev",
    )

    token = r.secret("KAKAO_BOT_TOKEN")
    gateway = GatewaySettings(
        url=r.url("KAKAO_GATEWAY_URL", TEST_GATEWAY_URL if test_mode else GatewaySettings().url, ("ws", "wss")),
        token=token,
        heartbeat_ratio=r.number("GW_HEARTBEAT_RATIO", 0.9, 0.2, 1.0, hi_open=True),
        backoff_max_s=r.number("GW_BACKOFF_MAX_S", 30.0, 1.0, 600.0),
        missed_acks_to_reconnect=r.integer("GW_MISSED_ACKS", 1, 1, 10),
        resume_probe_heartbeat=r.flag("GW_RESUME_PROBE", GatewaySettings().resume_probe_heartbeat),
        superseded_retry=r.flag("GATEWAY_4004_RETRY", DEFAULT_GATEWAY_4004_RETRY),
    )
    callback = CallbackSettings(
        api_base=r.url(
            "KAKAO_API_BASE", TEST_KAKAO_API_BASE if test_mode else CallbackSettings().api_base, ("http", "https")
        ).rstrip("/"),
        bot_token=token,
        timeout_s=r.number("CALLBACK_TIMEOUT_S", 10.0, 1.0, 60.0),
        max_attempts=r.integer("CALLBACK_MAX_ATTEMPTS", 3, 1, 10),
    )
    webhook_path = r.text("WEBHOOK_PATH", "/kakao/webhook")
    if not webhook_path.startswith("/"):
        r.error("WEBHOOK_PATH", "must start with '/'")
        webhook_path = "/kakao/webhook"
    webhook = WebhookSettings(
        path=webhook_path,
        host=r.text("WEBHOOK_HOST", "127.0.0.1"),
        port=r.integer("WEBHOOK_PORT", 8080, 1, 65535),
        required_headers=r.headers("WEBHOOK_HEADERS"),
    )
    if test_mode:
        default_db = ":memory:"
    else:
        default_db = f"{state_dir.rstrip('/')}/trusted_action_agent.db" if state_dir else StoreSettings().path
    store = StoreSettings(
        path=r.text("DB_PATH", default_db),
        history_max_messages=r.integer("HISTORY_MAX_MESSAGES", 24, 2, 1000),
        history_max_chars=r.integer("HISTORY_MAX_CHARS", 12000, 500, 2_000_000),
        pending_ttl_s=r.number("PENDING_TTL_S", 600.0, 10.0, 86400.0),
    )

    main_chain = r.chain("LLM_MAIN_CHAIN", DEFAULT_MAIN_CHAIN)
    guard_chain = r.chain("LLM_GUARD_CHAIN", DEFAULT_GUARD_CHAIN)
    if test_mode:
        main_chain = [dataclasses.replace(spec, provider="fake") for spec in main_chain]
        guard_chain = [dataclasses.replace(spec, provider="fake") for spec in guard_chain]
    turn_budget_s = r.number("LLM_TURN_BUDGET_S", 240.0, 30.0, CALLBACK_TOKEN_TTL_S - 15.0)
    llm = LLMSettings(
        main_chain=main_chain,
        guard_chain=guard_chain,
        turn_budget_s=turn_budget_s,
        min_remaining_for_fallback_s=r.number("LLM_MIN_REMAINING_S", 15.0, 0.0, 200.0),
        sdk_max_retries=r.integer("LLM_SDK_MAX_RETRIES", 0, 0, 3),
        breaker_failures=r.integer("LLM_BREAKER_FAILURES", 3, 1, 100),
        breaker_window_s=r.number("LLM_BREAKER_WINDOW_S", 60.0, 1.0, 3600.0),
        breaker_open_s=r.number("LLM_BREAKER_OPEN_S", 120.0, 1.0, 3600.0),
        anthropic_server_fallbacks=r.flag("ANTHROPIC_SERVER_FALLBACKS", False),
        anthropic_cache_ttl=r.choice("ANTHROPIC_CACHE_TTL", "1h", ("5m", "1h")),  # type: ignore[arg-type]
    )

    allowed_hosts = r.hosts("ALLOWED_URL_HOSTS")
    max_tool_calls = r.integer("AGENT_MAX_TOOL_CALLS", 6, 0, 50)
    tools = ToolsSettings(
        spec_path=r.text("TOOLS_SPEC_PATH", ToolsSettings().spec_path),
        overrides_path=r.optional_path("TOOLS_OVERRIDES_PATH", ToolsSettings().overrides_path),
        base_url=r.url("ACTION_API_BASE_URL", ToolsSettings().base_url, ("http", "https")).rstrip("/"),
        api_key=r.secret("ACTION_API_KEY"),
        api_key_header=r.header_name("ACTION_API_KEY_HEADER", "X-API-Key"),
        customer_ref_header=r.header_name("ACTION_CUSTOMER_REF_HEADER", "X-Customer-Ref"),
        idempotency_header=r.header_name("ACTION_IDEMPOTENCY_HEADER", "Idempotency-Key"),
        customer_ref_salt=r.secret("CUSTOMER_REF_SALT") or DEFAULT_SALT,
        timeout_s=r.number("ACTION_TIMEOUT_S", 8.0, 0.5, 120.0),
        read_retries=r.integer("ACTION_READ_RETRIES", 1, 0, 3),
        max_response_chars=r.integer("ACTION_MAX_RESPONSE_CHARS", ToolsSettings().max_response_chars, 500, 200_000),
        generic_tool_threshold=r.integer("TOOLS_GENERIC_THRESHOLD", 20, 1, 1000),
        max_tool_calls_per_turn=max_tool_calls,
        allowed_url_hosts=list(allowed_hosts),
    )

    scenario = r.choice("BOT_SCENARIO", DEFAULT_SCENARIO, tuple(SCENARIOS))
    for problem in scenario_problems(scenario):
        r.error("BOT_SCENARIO", f"{problem} (fix it in src/trusted_action_agent/scenarios.py)")

    canary = r.secret("CANARY_TOKEN") or DEFAULT_CANARY
    guard = GuardSettings(
        max_input_chars=r.integer("GUARD_MAX_INPUT_CHARS", 2000, 100, 100_000),
        block_threshold=r.number("GUARD_BLOCK_THRESHOLD", 0.8, 0.0, 1.0),
        caution_threshold=r.number("GUARD_CAUTION_THRESHOLD", 0.4, 0.0, 1.0),
        classifier_enabled=r.flag("GUARD_CLASSIFIER_ENABLED", True),
        classifier_timeout_s=r.number("GUARD_CLASSIFIER_TIMEOUT_S", 6.0, 0.5, 60.0),
        canary=canary,
        allowed_url_hosts=list(allowed_hosts),
        public_phones=r.items("PUBLIC_PHONES"),
        mask_pii=r.flag("MASK_PII", GuardSettings().mask_pii),
        per_user_per_minute=r.integer("RATE_PER_MINUTE", 20, 1, 100_000),
        per_user_per_day=r.integer("RATE_PER_DAY", 400, 1, 10_000_000),
        per_user_daily_tokens=r.integer("USER_DAILY_TOKENS", GuardSettings().per_user_daily_tokens, 1_000, 10**12),
        global_daily_tokens=r.integer("GLOBAL_DAILY_TOKENS", GuardSettings().global_daily_tokens, 1_000, 10**13),
    )

    agent = AgentSettings(
        reference_date=r.reference_day("REFERENCE_DATE", AgentSettings().reference_date),
        bot_name=r.text("BOT_NAME", AgentSettings().bot_name),
        bot_mention_name=r.mention_name("BOT_MENTION_NAME", AgentSettings().bot_mention_name),
        turn_budget_s=turn_budget_s,
        max_llm_steps=r.integer("AGENT_MAX_LLM_STEPS", 4, 1, 20),
        final_answer_s=r.number("AGENT_FINAL_ANSWER_S", AgentSettings().final_answer_s, 0.0, CALLBACK_TOKEN_TTL_S - 15.0),
        max_tool_calls_per_turn=max_tool_calls,
        confirm_ttl_s=r.number("CONFIRM_TTL_S", 600.0, 10.0, 86400.0),
        history_window=r.integer("HISTORY_WINDOW", 16, 0, 1000),
        global_concurrency=r.integer("GLOBAL_CONCURRENCY", 8, 1, 512),
        per_user_queue_max=r.integer("PER_USER_QUEUE_MAX", 5, 1, 1000),
        greeting_enabled=r.flag("GREETING_ENABLED", True),
        domain_rules_path=r.text("DOMAIN_RULES_PATH", AgentSettings().domain_rules_path),
        menu_quick_replies=r.labels("MENU_QUICK_REPLIES", list(SCENARIOS[scenario].menu)),
        scenario=scenario,
        button_style=r.choice("BUTTON_STYLE", AgentSettings().button_style, BUTTON_STYLES),
        confirm_card_buttons=r.choice("CONFIRM_CARD_BUTTONS", "group", CONFIRM_CARD_MODES),
    )

    r.number("LOOP_WATCHDOG_S", DEFAULT_LOOP_WATCHDOG_S, 0.0, 3600.0)  # validated here, read by app.py
    # media settings are read by app.py from Settings.env; the suffix is stored normalised
    media_suffix = r.domain_suffix("MEDIA_HOST_SUFFIX")
    if media_suffix:
        merged["MEDIA_HOST_SUFFIX"] = media_suffix
    transcribe_model = r.raw("AUDIO_TRANSCRIBE_MODEL")
    if transcribe_model is not None and not _MODEL_RE.match(transcribe_model):
        r.error("AUDIO_TRANSCRIBE_MODEL", f"invalid model name {transcribe_model!r}")

    _cross_checks(r, test_mode=test_mode, token=token, ops=ops, gateway=gateway, webhook=webhook,
                  callback=callback, llm=llm, tools=tools, guard=guard, merged=merged)
    if agent.confirm_ttl_s > store.pending_ttl_s:
        # the prompt promises "N분" from CONFIRM_TTL_S, but the stored request expires after PENDING_TTL_S
        r.error("CONFIRM_TTL_S", "must be <= PENDING_TTL_S (the stored request expires after PENDING_TTL_S)")
    if agent.final_answer_s and not llm.min_remaining_for_fallback_s < agent.final_answer_s < turn_budget_s:
        # at or below LLM_MIN_REMAINING_S the router refuses the final call anyway (budget) -> pointless
        r.error("AGENT_FINAL_ANSWER_S", "must be 0 (step limit only) or between LLM_MIN_REMAINING_S and "
                                        "LLM_TURN_BUDGET_S (exclusive)")
    if r.errors:
        raise ConfigError(r.errors, hint=CONFIG_HINT)

    env = {k: str(v).strip() for k, v in merged.items() if k in _KNOWN_KEYS or k.startswith(_ENV_PREFIXES)}
    return Settings(ops=ops, gateway=gateway, webhook=webhook, callback=callback, store=store, llm=llm,
                    tools=tools, guard=guard, agent=agent, env=env)


def _cross_checks(
    r: _Reader,
    *,
    test_mode: bool,
    token: str,
    ops: OpsSettings,
    gateway: GatewaySettings,
    webhook: WebhookSettings,
    callback: CallbackSettings,
    llm: LLMSettings,
    tools: ToolsSettings,
    guard: GuardSettings,
    merged: Mapping[str, str],
) -> None:
    if guard.caution_threshold > guard.block_threshold:
        r.error("GUARD_CAUTION_THRESHOLD", "must be <= GUARD_BLOCK_THRESHOLD")
    if guard.per_user_per_minute > guard.per_user_per_day:
        r.error("RATE_PER_MINUTE", "must be <= RATE_PER_DAY")
    if guard.per_user_daily_tokens > guard.global_daily_tokens:
        r.error("USER_DAILY_TOKENS", "must be <= GLOBAL_DAILY_TOKENS")
    if llm.min_remaining_for_fallback_s >= llm.turn_budget_s:
        r.error("LLM_MIN_REMAINING_S", "must be smaller than LLM_TURN_BUDGET_S")

    if test_mode:
        for key, url in (
            ("KAKAO_GATEWAY_URL", gateway.url),
            ("KAKAO_API_BASE", callback.api_base),
            ("ACTION_API_BASE_URL", tools.base_url),
        ):
            host = urlsplit(url).hostname
            if not is_local_host(host):
                r.error(key, f"TEST_MODE=1 only talks to local fakes/mocks, but the host is {host!r}; "
                             "point it at 127.0.0.1 (or a *.test host) or unset TEST_MODE")
        return

    if ops.event_mode == "gateway" and not gateway.url:
        r.error("KAKAO_GATEWAY_URL", "required in gateway mode")
    if ops.event_mode == "webhook" and not webhook.required_headers:
        r.error("WEBHOOK_HEADERS", "required in webhook mode unless TEST_MODE=1 (without it anyone who finds "
                                   "the URL can post events); set Name=<random value> and register the same "
                                   "header in the Kakao console")
    if not callback.api_base:
        r.error("KAKAO_API_BASE", "required in production")

    if not token:
        r.error("KAKAO_BOT_TOKEN", "required unless TEST_MODE=1 (gateway IDENTIFY and the callback API need it)")
    if guard.canary == DEFAULT_CANARY or len(guard.canary) < 8:
        r.error("CANARY_TOKEN", "set a unique random value of 8+ chars in production, e.g. "
                                "python -c \"import secrets; print('CNRY-' + secrets.token_hex(8))\"")
    if tools.customer_ref_salt == DEFAULT_SALT or len(tools.customer_ref_salt) < 8:
        # the public default lets anyone who learns a botUserKey compute its X-Customer-Ref; set it
        # BEFORE the first real request (changing it later changes every user's ref)
        r.error("CUSTOMER_REF_SALT", "set a random value of 16+ chars in production, e.g. "
                                     "python -c \"import secrets; print(secrets.token_hex(16))\"")
    for key, chain in (("LLM_MAIN_CHAIN", llm.main_chain), ("LLM_GUARD_CHAIN", llm.guard_chain)):
        if any(spec.provider == "fake" for spec in chain):
            r.error(key, "provider 'fake' is only allowed with TEST_MODE=1")
    keyed = [s for s in llm.main_chain if (merged.get(PROVIDER_KEY_ENV.get(s.provider, ""), "") or "").strip()]
    if llm.main_chain and not keyed and not any(s.provider == "fake" for s in llm.main_chain):
        needed = sorted({PROVIDER_KEY_ENV[s.provider] for s in llm.main_chain if s.provider in PROVIDER_KEY_ENV})
        r.error("LLM_MAIN_CHAIN", f"no provider in the chain has an API key (set one of {', '.join(needed)})")


# ------------------------------------------------------------------------------------------------
# Helpers used by app.py (logging/alerts) and the preflight check
# ------------------------------------------------------------------------------------------------


def secret_values(settings: Settings, *, include_canary: bool = True, include_urls: bool = True) -> list[str]:
    """Every configured secret value (for ``logging_setup.register_secrets`` and the OutputGuard's
    ``extra_secrets``). Empty and default placeholder values are skipped."""
    values: list[str] = [
        settings.gateway.token,
        settings.callback.bot_token,
        settings.tools.api_key,
        *(settings.env.get(key, "") for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY")),
        *settings.webhook.required_headers.values(),
    ]
    if settings.tools.customer_ref_salt != DEFAULT_SALT:
        values.append(settings.tools.customer_ref_salt)
    if include_canary and settings.guard.canary != DEFAULT_CANARY:
        values.append(settings.guard.canary)
    if include_urls:
        for url in (settings.ops.healthcheck_url, settings.ops.alert_webhook_url):
            if url:
                values.append(url)
                values.extend(seg for seg in urlsplit(url).path.split("/") if len(seg) >= 16)
    out: list[str] = []
    for value in values:
        value = (value or "").strip()
        if value and value not in out:
            out.append(value)
    return out


def config_warnings(settings: Settings) -> list[str]:
    """Non-fatal problems worth a WARNING line at startup (production-oriented)."""
    warnings: list[str] = []
    s = settings
    if s.agent.domain_rules_path and not Path(s.agent.domain_rules_path).is_file():
        warnings.append(f"DOMAIN_RULES_PATH: {s.agent.domain_rules_path!r} not found (prompt uses the placeholder)")
    if not Path(s.tools.spec_path).is_file():
        warnings.append(f"TOOLS_SPEC_PATH: {s.tools.spec_path!r} not found")
    if s.tools.overrides_path and not Path(s.tools.overrides_path).is_file():
        warnings.append(f"TOOLS_OVERRIDES_PATH: {s.tools.overrides_path!r} not found")
    if s.ops.test_mode:
        for key in ("HEALTHCHECK_URL", "ALERT_WEBHOOK_URL"):
            raw = (s.env.get(key) or "").strip()
            if raw and not (s.ops.healthcheck_url if key == "HEALTHCHECK_URL" else s.ops.alert_webhook_url):
                warnings.append(f"{key}: ignored in TEST_MODE (non-local URL)")
        return warnings
    if not s.ops.healthcheck_url:
        warnings.append("HEALTHCHECK_URL: not set - nobody is told when the bot stops answering")
    if not s.agent.domain_rules_path:
        warnings.append("DOMAIN_RULES_PATH: not set - the prompt has no domain rules")
    if len(s.tools.customer_ref_salt) < 16:
        warnings.append("CUSTOMER_REF_SALT: shorter than 16 chars")
    if is_local_host(urlsplit(s.tools.base_url).hostname):
        warnings.append("ACTION_API_BASE_URL: points to a local mock in production")
    if not s.tools.api_key:
        warnings.append("ACTION_API_KEY: empty (fine only if the action server needs no key)")
    media_on = bool((s.env.get("MEDIA_HOST_SUFFIX") or "").strip())
    if media_on and not (s.env.get("OPENAI_API_KEY") or "").strip():
        warnings.append("MEDIA_HOST_SUFFIX: set without OPENAI_API_KEY - voice messages will not be transcribed")
    keyed = [spec.provider for spec in s.llm.main_chain
             if (s.env.get(PROVIDER_KEY_ENV.get(spec.provider, ""), "") or "").strip()]
    if media_on and all(provider in TEXT_ONLY_PROVIDERS for provider in keyed):
        warnings.append("MEDIA_HOST_SUFFIX: set but no LLM_MAIN_CHAIN model with an API key accepts images "
                        f"({', '.join(sorted(TEXT_ONLY_PROVIDERS))} reads text only) - photos will not be read")
    for spec in s.llm.main_chain:
        key = PROVIDER_KEY_ENV.get(spec.provider)
        if key and not (s.env.get(key) or "").strip():
            warnings.append(f"LLM_MAIN_CHAIN: {spec.provider}:{spec.model} has no {key}; it will be skipped")
    if s.guard.classifier_enabled:
        if not any((s.env.get(PROVIDER_KEY_ENV.get(g.provider, ""), "") or "").strip() for g in s.llm.guard_chain):
            warnings.append("LLM_GUARD_CHAIN: no API key for the guard classifier; heuristics only")
    if s.ops.log_level == "DEBUG":
        warnings.append("LOG_LEVEL: DEBUG in production (verbose logs)")
    if not s.gateway.url.startswith("wss://") and s.ops.event_mode == "gateway":
        warnings.append("KAKAO_GATEWAY_URL: not a wss:// URL")
    return warnings
