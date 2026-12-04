"""MEDIA_HOST_SUFFIX / AUDIO_TRANSCRIBE_MODEL validation and the media config warning."""
from __future__ import annotations

import pytest

from trusted_action_agent.config import PUBLIC_SUFFIXES, TEXT_ONLY_PROVIDERS, ConfigError, config_warnings, load_settings

#: Minimal valid production environment (TEST_MODE off).
PROD = {
    "TEST_MODE": "0",
    "KAKAO_GATEWAY_URL": "wss://gateway.example.com/gateway",
    "KAKAO_API_BASE": "https://callbacks.example.com",
    "KAKAO_BOT_TOKEN": "bot-token-0123456789abcdef",
    "CANARY_TOKEN": "CNRY-0123456789abcdef",
    "CUSTOMER_REF_SALT": "salt-prod-0123456789abcdef",
    "ANTHROPIC_API_KEY": "fixture-anthropic-key",
}


def _errors(env: dict[str, str]) -> list[str]:
    with pytest.raises(ConfigError) as info:
        load_settings(env, env_file=None)
    return info.value.errors


@pytest.mark.parametrize("value, expected", [
    ("example.com", "example.com"),
    ("Media.Example.COM", "media.example.com"),
    (".example.com", "example.com"),
    ("  cdn-1.example.com  ", "cdn-1.example.com"),
    ("xn--9n2bp8q.example", "xn--9n2bp8q.example"),
])
@pytest.mark.parametrize("mode", [{"TEST_MODE": "1"}, PROD])
def test_media_host_suffix_is_normalised(value: str, expected: str, mode: dict[str, str]):
    settings = load_settings(mode | {"MEDIA_HOST_SUFFIX": value}, env_file=None)
    assert settings.env["MEDIA_HOST_SUFFIX"] == expected


@pytest.mark.parametrize("value", [
    "net", "com", ".", "..", "a..b", ".net", "example.com.",
    "https://example.com", "example.com/media", "example.com:443", "user@example.com",
    "*.example.com", "exa mple.com", "-cdn.example.com", "cdn-.example.com", "cdn_1.example.com",
    "192.0.2.8", "0.2.8", "미디어.example.com", "a" * 64 + ".example.com",
])
def test_media_host_suffix_rejects_non_domains(value: str):
    errors = _errors({"TEST_MODE": "1", "MEDIA_HOST_SUFFIX": value})
    assert len(errors) == 1 and errors[0].startswith("MEDIA_HOST_SUFFIX: ")


@pytest.mark.parametrize("value", ["co.kr", "CO.KR", ".go.kr", "or.kr", "ac.kr", "co.jp", "co.uk", "com.au", "co.za"])
@pytest.mark.parametrize("mode", [{"TEST_MODE": "1"}, PROD])
def test_media_host_suffix_rejects_public_suffixes(value: str, mode: dict[str, str]):
    # "co.kr" would trust https://attacker.co.kr/... as an attachment host
    errors = _errors(mode | {"MEDIA_HOST_SUFFIX": value})
    domain = value.lower().removeprefix(".")
    assert errors == [f"MEDIA_HOST_SUFFIX: {domain!r} is a public suffix shared by unrelated sites "
                      f"(every *.{domain} host would be trusted); use your own domain such as media.example.{domain}"]


def test_public_suffix_list_covers_the_common_registries():
    assert {"co.kr", "or.kr", "go.kr", "ne.kr", "re.kr", "pe.kr", "ac.kr", "ms.kr", "hs.kr", "es.kr", "kg.kr",
            "sc.kr", "mil.kr", "co.jp", "ne.jp", "or.jp", "ac.jp", "go.jp", "co.uk", "org.uk", "ac.uk", "gov.uk",
            "com.au", "net.au", "org.au", "com.cn", "com.tw", "com.hk", "com.sg", "com.br", "co.in", "co.nz",
            "co.za"} <= PUBLIC_SUFFIXES


@pytest.mark.parametrize("value", ["example.co.kr", "media.example.co.kr", "library.go.kr", "example.co.uk"])
def test_media_host_suffix_accepts_own_domain_under_a_public_suffix(value: str):
    settings = load_settings({"TEST_MODE": "1", "MEDIA_HOST_SUFFIX": value}, env_file=None)
    assert settings.env["MEDIA_HOST_SUFFIX"] == value


def test_empty_media_host_suffix_means_no_attachments():
    settings = load_settings({"TEST_MODE": "1", "MEDIA_HOST_SUFFIX": "  "}, env_file=None)
    assert settings.env.get("MEDIA_HOST_SUFFIX", "") == ""


@pytest.mark.parametrize("model", ["whisper-1", "gpt-4o-transcribe", "gpt-transcribe"])
def test_audio_transcribe_model_accepts_model_names(model: str):
    settings = load_settings({"TEST_MODE": "1", "AUDIO_TRANSCRIBE_MODEL": model}, env_file=None)
    assert settings.env["AUDIO_TRANSCRIBE_MODEL"] == model


@pytest.mark.parametrize("model", ["gpt 4o", "-model", "model;rm"])
def test_audio_transcribe_model_rejects_malformed_names(model: str):
    errors = _errors({"TEST_MODE": "1", "AUDIO_TRANSCRIBE_MODEL": model})
    assert len(errors) == 1 and errors[0].startswith("AUDIO_TRANSCRIBE_MODEL: ")


def _media_warnings(env: dict[str, str]) -> list[str]:
    return [w for w in config_warnings(load_settings(env, env_file=None)) if w.startswith("MEDIA_HOST_SUFFIX")]


def test_media_without_openai_key_warns_that_voice_is_not_transcribed():
    warnings = _media_warnings(PROD | {"MEDIA_HOST_SUFFIX": "example.com"})
    assert len(warnings) == 1 and "voice messages will not be transcribed" in warnings[0]
    assert "fixture-anthropic-key" not in warnings[0]


@pytest.mark.parametrize("env", [
    PROD,
    PROD | {"MEDIA_HOST_SUFFIX": "example.com", "OPENAI_API_KEY": "fixture-openai-key"},
    {"TEST_MODE": "1", "MEDIA_HOST_SUFFIX": "example.com"},
])
def test_no_media_warning_when_voice_can_be_transcribed_or_media_is_off(env: dict[str, str]):
    assert _media_warnings(env) == []


PHOTOS_NOT_READ = ("MEDIA_HOST_SUFFIX: set but no LLM_MAIN_CHAIN model with an API key accepts images "
                   "(gemini reads text only) - photos will not be read")


@pytest.mark.parametrize("env", [
    # gemini-only chain: GeminiProvider sends text only
    PROD | {"MEDIA_HOST_SUFFIX": "example.com", "OPENAI_API_KEY": "fixture-openai-key",
            "GEMINI_API_KEY": "fixture-gemini-key", "LLM_MAIN_CHAIN": "gemini:gemini-3.8-flash:low"},
    # an image-capable model is listed but has no key, so only gemini is actually called
    {k: v for k, v in PROD.items() if k != "ANTHROPIC_API_KEY"}
    | {"MEDIA_HOST_SUFFIX": "example.com", "OPENAI_API_KEY": "fixture-openai-key",
       "GEMINI_API_KEY": "fixture-gemini-key",
       "LLM_MAIN_CHAIN": "gemini:gemini-3.8-flash:low,anthropic:claude-sonnet-5-5:low"},
])
def test_media_with_text_only_main_chain_warns_that_photos_are_not_read(env: dict[str, str]):
    assert _media_warnings(env) == [PHOTOS_NOT_READ]


@pytest.mark.parametrize("env", [
    PROD | {"MEDIA_HOST_SUFFIX": "example.com", "OPENAI_API_KEY": "fixture-openai-key",
            "GEMINI_API_KEY": "fixture-gemini-key",
            "LLM_MAIN_CHAIN": "gemini:gemini-3.8-flash:low,anthropic:claude-sonnet-5-5:low"},
    PROD | {"GEMINI_API_KEY": "fixture-gemini-key", "LLM_MAIN_CHAIN": "gemini:gemini-3.8-flash:low"},  # media off
])
def test_no_photo_warning_when_an_image_model_is_keyed_or_media_is_off(env: dict[str, str]):
    assert PHOTOS_NOT_READ not in _media_warnings(env)


def test_text_only_providers_match_provider_classes():
    from trusted_action_agent.llm.anthropic_provider import AnthropicProvider
    from trusted_action_agent.llm.gemini_provider import GeminiProvider
    from trusted_action_agent.llm.openai_provider import OpenAIProvider

    for cls in (AnthropicProvider, OpenAIProvider, GeminiProvider):
        assert (cls.name in TEXT_ONLY_PROVIDERS) is (getattr(cls, "accepts_images", True) is False)
