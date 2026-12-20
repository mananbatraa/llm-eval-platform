from __future__ import annotations

import httpx2
import pytest

from llm_eval.errors import ProviderError
from llm_eval.providers import CompletionRequest, build_provider
from llm_eval.providers.anthropic_provider import AnthropicProvider, build_request
from llm_eval.providers.mock import MockProvider
from llm_eval.suite import AnthropicModelSpec, MockModelSpec

from .conftest import message_json

REQ = CompletionRequest(case_id="c1", prompt="say hi to Ana", system="be brief", expected="hi Ana")


@pytest.mark.parametrize(
    ("spec", "expected_text"),
    [
        ({"mode": "expected"}, "hi Ana"),
        ({"mode": "echo"}, "say hi to Ana"),
        ({"mode": "static", "text": "fixed"}, "fixed"),
        ({"mode": "static", "responses": {"c1": "override"}}, "override"),
    ],
)
async def test_mock_provider_modes(spec, expected_text):
    p = MockProvider(MockModelSpec(id="m", provider="mock", **spec))
    c = await p.complete(REQ)
    assert c.text == expected_text
    assert c.model == "mock:m"
    assert c.input_tokens == 4


async def test_mock_provider_serialises_structured_expected_and_none():
    p = MockProvider(MockModelSpec(id="m", provider="mock"))
    assert (
        await p.complete(CompletionRequest(case_id="x", prompt="", expected={"a": 1}))
    ).text == '{"a": 1}'
    assert (await p.complete(CompletionRequest(case_id="x", prompt=""))).text == ""


async def test_mock_provider_latency():
    p = MockProvider(MockModelSpec(id="m", provider="mock", latency_ms=20))
    assert (await p.complete(REQ)).latency_ms >= 15


def test_build_request_omits_unset_options():
    kw = build_request(model="m", max_tokens=5, messages=[])
    assert kw == {"model": "m", "max_tokens": 5, "messages": []}


async def test_anthropic_provider_request_and_response(fake_anthropic):
    fake = fake_anthropic(
        lambda body, req: httpx2.Response(200, json=message_json("hi Ana", usage=(20, 3)))
    )
    spec = AnthropicModelSpec(
        id="opus", provider="anthropic", model="claude-opus-5-5", max_tokens=300, effort="medium"
    )
    c = await AnthropicProvider(spec, fake.client()).complete(REQ)
    assert c.text == "hi Ana"
    assert (c.input_tokens, c.output_tokens) == (20, 3)
    assert c.stop_reason == "end_turn"
    assert c.model == "claude-opus-5-5"
    body = fake.requests[0]
    assert body == {
        "model": "claude-opus-5-5",
        "max_tokens": 300,
        "messages": [{"role": "user", "content": "say hi to Ana"}],
        "system": "be brief",
        "output_config": {"effort": "medium"},
    }
    # fallbacks are opt-in for models under test
    assert "anthropic-beta" not in fake.headers[0]


async def test_anthropic_provider_opt_in_fallbacks_and_text_joining(fake_anthropic):
    payload = message_json("")
    payload["content"] = [
        {"type": "thinking", "thinking": "", "signature": "sig"},
        {"type": "text", "text": "a"},
        {"type": "text", "text": "b"},
    ]
    fake = fake_anthropic(lambda body, req: httpx2.Response(200, json=payload))
    spec = AnthropicModelSpec(
        id="o", provider="anthropic", model="claude-opus-5-5", fallbacks="default"
    )
    c = await AnthropicProvider(spec, fake.client()).complete(REQ)
    assert c.text == "ab"
    assert fake.requests[0]["fallbacks"] == "default"
    assert fake.headers[0]["anthropic-beta"] == "server-side-fallback-2026-07-01"


async def test_anthropic_provider_refusal(fake_anthropic):
    fake = fake_anthropic(
        lambda body, req: httpx2.Response(
            200,
            json=message_json(
                "",
                stop_reason="refusal",
                stop_details={"type": "refusal", "category": None, "explanation": None},
            ),
        )
    )
    spec = AnthropicModelSpec(id="o", provider="anthropic", model="claude-opus-5-5")
    with pytest.raises(ProviderError, match="unspecified"):
        await AnthropicProvider(spec, fake.client()).complete(REQ)


async def test_anthropic_provider_connection_error():
    import anthropic

    def boom(request):
        raise httpx2.ConnectError("down")

    client = anthropic.AsyncAnthropic(
        api_key="k",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(boom)),
        max_retries=0,
    )
    spec = AnthropicModelSpec(id="o", provider="anthropic", model="claude-opus-5-5")
    with pytest.raises(ProviderError, match="cannot reach"):
        await AnthropicProvider(spec, client).complete(REQ)


def test_build_provider_dispatch(fake_anthropic):
    fake = fake_anthropic(lambda b, r: httpx2.Response(200, json=message_json()))
    assert isinstance(build_provider(MockModelSpec(id="m", provider="mock")), MockProvider)
    p = build_provider(AnthropicModelSpec(id="o", provider="anthropic", model="x"), fake.client)
    assert isinstance(p, AnthropicProvider)
