"""Multimodal provider wire formats through real SDKs and in-memory transports."""
from __future__ import annotations

import base64
import json

import anthropic
import httpx2
import openai
import pytest

from trusted_action_agent.agent.prompts import IMAGE_ATTACHMENT
from trusted_action_agent.interfaces import (
    AllProvidersFailed,
    LLMError,
    LLMErrorKind,
    LLMMessage,
    LLMRequest,
    LLMSettings,
    ModelSpec,
    ToolResult,
)
from trusted_action_agent.llm.anthropic_provider import AnthropicProvider
from trusted_action_agent.llm.fake_provider import FakeLLMProvider
from trusted_action_agent.llm.gemini_provider import GeminiProvider
from trusted_action_agent.llm.openai_provider import OpenAIProvider
from trusted_action_agent.llm.router import LLMRouter
from tests.test_llm_providers import anthropic_message, openai_response, text_message

IMAGE = "https://t1.example.com/media/current.jpg"
OLD_IMAGE = "https://t1.example.com/media/old.jpg"
IMAGE_BYTES = b"bounded-image-bytes"
IMAGE_BASE64 = base64.b64encode(IMAGE_BYTES).decode("ascii")
IMAGE_DATA = "data:image/jpeg;base64," + IMAGE_BASE64
# The handler appends notes to the attachment marker of the current turn.
CURRENT_TEXT = IMAGE_ATTACHMENT + "\n\n(참고: 열람실 좌석 사진)"


def image_request(*, with_data=True, **kwargs):
    return LLMRequest(system="SYS", messages=[
        # Even accidentally retained attachment metadata must not replay an earlier turn's image.
        LLMMessage(role="user", content=IMAGE_ATTACHMENT, image_urls=[OLD_IMAGE],
                   image_data={OLD_IMAGE: IMAGE_DATA}),
        LLMMessage(role="assistant", content="지난 답변"),
        LLMMessage(role="user", content=CURRENT_TEXT, image_urls=[IMAGE],
                   image_data={IMAGE: IMAGE_DATA} if with_data else {}),
        # Tool-loop continuations still attach to the current real user turn, not the tool result.
        LLMMessage(role="tool", tool_results=[ToolResult("call_1", "DATA")]),
        # Handler may append a final-answer reminder as user text after the actual current turn.
        LLMMessage(role="user", content="이제 답변을 작성해 주세요."),
    ], **kwargs)


def response_body(name):
    if name == "anthropic":
        return anthropic_message([{"type": "text", "text": "사진 내용을 확인했어요."}]).model_dump(mode="json")
    return openai_response([text_message("사진 내용을 확인했어요.")]).model_dump(mode="json")


def provider_for(name, http):
    if name == "anthropic":
        client = anthropic.AsyncAnthropic(api_key="test", base_url="https://llm.example.com", max_retries=0,
                                         http_client=http)
        return AnthropicProvider(None, LLMSettings(), client=client)
    client = openai.AsyncOpenAI(api_key="test", base_url="https://llm.example.com/v1", max_retries=0, http_client=http)
    return OpenAIProvider(None, LLMSettings(), client=client)


@pytest.mark.parametrize("name", ["anthropic", "openai"])
@pytest.mark.parametrize("with_data", [True, False])
async def test_image_wire_format_is_current_user_only(name, with_data):
    calls = []

    def respond(req):
        calls.append(json.loads(req.content))
        return httpx2.Response(200, json=response_body(name))

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http:
        await provider_for(name, http).complete(image_request(with_data=with_data), model="model")
    messages = calls[0]["messages" if name == "anthropic" else "input"]
    assert messages[0]["content"] == IMAGE_ATTACHMENT
    assert isinstance(messages[1]["content"], list if name == "anthropic" else str)
    content = messages[2]["content"]
    if not with_data:
        assert content == CURRENT_TEXT
        return
    if name == "anthropic":
        source = ({"type": "base64", "media_type": "image/jpeg", "data": IMAGE_BASE64}
                  if with_data else {"type": "url", "url": IMAGE})
        assert content == [{"type": "image", "source": source},
                           {"type": "text", "text": CURRENT_TEXT}]
    else:
        assert content == [{"type": "input_image", "image_url": IMAGE_DATA if with_data else IMAGE, "detail": "low"},
                           {"type": "input_text", "text": CURRENT_TEXT}]


@pytest.mark.parametrize("name", ["anthropic", "openai"])
async def test_provider_reuses_prepared_base64_without_fetching(name, monkeypatch):
    calls = []

    def respond(req):
        calls.append(json.loads(req.content))
        return httpx2.Response(200, json=response_body(name))

    async def unexpected_download(*args, **kwargs):
        pytest.fail("provider must reuse the already prepared image")

    monkeypatch.setattr("trusted_action_agent.agent.media.fetch_media", unexpected_download)
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http:
        provider = provider_for(name, http)
        request = image_request()
        await provider.complete(request, model="model")
        response = await provider.complete(request, model="model")
    assert response.text == "사진 내용을 확인했어요."
    assert len(calls) == 2
    assert calls[0] == calls[1]
    if name == "anthropic":
        assert calls[0]["messages"][2]["content"][0]["source"] == {
            "type": "base64", "media_type": "image/jpeg", "data": IMAGE_BASE64,
        }
    else:
        assert calls[0]["input"][2]["content"][0]["image_url"] == IMAGE_DATA
    assert calls[1]["messages" if name == "anthropic" else "input"][0]["content"] == IMAGE_ATTACHMENT


@pytest.mark.parametrize("name", ["anthropic", "openai"])
@pytest.mark.parametrize("status,kind", [(400, LLMErrorKind.BAD_REQUEST), (401, LLMErrorKind.AUTH)])
async def test_image_errors_do_not_leak_urls_or_retry(name, status, kind, monkeypatch):
    calls = []

    def respond(req):
        calls.append(req)
        return httpx2.Response(status, json={"type": "error", "error": {
            "type": "invalid_request_error", "message": f"Could not process image: {IMAGE} {IMAGE_DATA}"}})

    async def unexpected_download(*args, **kwargs):
        pytest.fail("a provider error must not trigger another image download")

    monkeypatch.setattr("trusted_action_agent.agent.media.fetch_media", unexpected_download)
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http:
        with pytest.raises(LLMError) as info:
            await provider_for(name, http).complete(image_request(), model="model")
    assert info.value.kind == kind
    assert IMAGE not in str(info.value)
    assert IMAGE_BASE64 not in str(info.value)
    assert "kakaocdn" not in str(info.value)
    assert len(calls) == 1


@pytest.mark.parametrize("with_image", [True, False])
async def test_openai_failed_response_hides_attachment_details_only_with_image(with_image):
    detail = f"Could not process {IMAGE}"

    def respond(req):
        body = openai_response([], status="failed", error={"code": "server_error", "message": detail})
        return httpx2.Response(200, json=body.model_dump(mode="json"))

    request = image_request() if with_image else LLMRequest(system="", messages=[LLMMessage("user", "text")])
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http:
        with pytest.raises(LLMError) as info:
            await provider_for("openai", http).complete(request, model="model")
    assert info.value.kind == LLMErrorKind.SERVER
    assert (IMAGE in str(info.value)) is not with_image
    if with_image:
        assert info.value.message == "image request failed"


@pytest.mark.parametrize("name", ["anthropic", "openai"])
@pytest.mark.parametrize("with_image", [True, False])
async def test_response_parse_exception_is_sanitized_only_for_image_requests(name, with_image, monkeypatch):
    original = ValueError(f"Invalid response for {IMAGE}")

    def broken_parse(*args):
        raise original

    def respond(req):
        return httpx2.Response(200, json=response_body(name))

    request = image_request() if with_image else LLMRequest(system="", messages=[LLMMessage("user", "text")])
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http:
        provider = provider_for(name, http)
        monkeypatch.setattr(provider, "_parse", broken_parse)
        with pytest.raises(LLMError if with_image else ValueError) as info:
            await provider.complete(request, model="model")
    if with_image:
        assert info.value.kind == LLMErrorKind.UNKNOWN
        assert IMAGE not in str(info.value)
    else:
        assert info.value is original


@pytest.mark.parametrize("name", ["anthropic", "openai"])
def test_providers_ignore_unapproved_image_hosts(name):
    provider = (AnthropicProvider if name == "anthropic" else OpenAIProvider)(None, LLMSettings())
    request = LLMRequest(system="", messages=[LLMMessage(role="user", content="사진", image_urls=[
        "http://t1.example.com/no.jpg", "https://outside.example.com/image.jpg",
        "https://t1.example.com.outside.example.com/image.jpg",
    ])])
    kwargs = provider._build_kwargs(request, "model")
    assert kwargs["messages" if name == "anthropic" else "input"] == [{"role": "user", "content": "사진"}]


# ---------------------------------------------------------------------------------------------
# router: image turns skip providers that drop images
# ---------------------------------------------------------------------------------------------


class NoImages(FakeLLMProvider):
    name = "noimg"
    accepts_images = False


def image_router(*chain: str, now: list[float]) -> tuple[LLMRouter, dict]:
    providers = {"noimg": NoImages(), "fake": FakeLLMProvider(),
                 "gemini": GeminiProvider(None, LLMSettings())}
    settings = LLMSettings(main_chain=[ModelSpec(name, f"{name}-model") for name in chain],
                           guard_chain=[], breaker_failures=1, breaker_open_s=60.0)
    return LLMRouter({name: providers[name] for name in chain}, settings, clock=lambda: now[0]), providers


def test_gemini_declares_that_it_drops_images():
    assert GeminiProvider.accepts_images is False
    assert getattr(AnthropicProvider, "accepts_images", True) is True
    assert getattr(OpenAIProvider, "accepts_images", True) is True


@pytest.mark.parametrize("skipped", ["noimg", "gemini"])
async def test_router_skips_providers_without_image_input_on_image_turns(skipped):
    now = [1000.0]
    router, providers = image_router(skipped, "fake", now=now)
    response = await router.complete(image_request(), deadline=now[0] + 100)
    assert response.provider == "fake" and len(providers["fake"].calls) == 1
    assert router.status()[f"{skipped}/{skipped}-model"]["calls"] == 0


async def test_text_turns_and_images_without_data_still_use_them():
    now = [1000.0]
    router, providers = image_router("noimg", "fake", now=now)
    text = LLMRequest(system="", messages=[LLMMessage("user", "열람실 위치를 알려 주세요")])
    assert (await router.complete(text, deadline=now[0] + 100)).provider == "noimg"
    assert (await router.complete(image_request(with_data=False), deadline=now[0] + 100)).provider == "noimg"
    assert len(providers["noimg"].calls) == 2 and not providers["fake"].calls


async def test_no_image_capable_provider_fails_without_calling_the_rest():
    now = [1000.0]
    router, providers = image_router("noimg", now=now)
    assert not router.accepts_images()
    with pytest.raises(AllProvidersFailed) as info:
        await router.complete(image_request(), deadline=now[0] + 100)
    assert info.value.reason == "unavailable" and not providers["noimg"].calls


async def test_failed_image_model_does_not_fall_back_to_one_without_images():
    now = [1000.0]
    router, providers = image_router("fake", "noimg", now=now)
    providers["fake"].enqueue(LLMError(LLMErrorKind.SERVER, "fake", "fake-model", "overloaded", status=529))
    assert router.accepts_images()
    with pytest.raises(AllProvidersFailed) as info:
        await router.complete(image_request(), deadline=now[0] + 100)
    assert info.value.reason == "exhausted" and not providers["noimg"].calls
    assert not router.accepts_images()  # the only image-capable model's breaker is open
    now[0] += 61.0
    assert router.accepts_images()  # half-open: one trial call is allowed again


async def test_blocked_image_provider_is_not_counted():
    now = [1000.0]
    router, providers = image_router("fake", "noimg", now=now)
    providers["fake"].enqueue(LLMError(LLMErrorKind.AUTH, "fake", "fake-model", "bad key", status=401))
    with pytest.raises(AllProvidersFailed):
        await router.complete(image_request(), deadline=now[0] + 100)
    assert not router.accepts_images()


async def test_sticky_image_step_on_a_provider_without_images_is_refused():
    now = [1000.0]
    router, providers = image_router("noimg", "fake", now=now)
    with pytest.raises(LLMError) as info:
        await router.complete(image_request(), deadline=now[0] + 100, sticky=("noimg", "noimg-model"))
    assert info.value.kind is LLMErrorKind.BAD_REQUEST and not providers["noimg"].calls
    assert router.status()["noimg/noimg-model"]["state"] == "closed"
