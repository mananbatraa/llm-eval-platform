from __future__ import annotations

from collections.abc import Callable

import anthropic

from llm_eval.providers.anthropic_provider import AnthropicProvider
from llm_eval.providers.base import Provider
from llm_eval.providers.mock import MockProvider
from llm_eval.suite import AnthropicModelSpec, MockModelSpec, ModelSpec

ClientFactory = Callable[[], anthropic.AsyncAnthropic]


def default_client_factory() -> anthropic.AsyncAnthropic:
    # Credentials resolve from the environment (ANTHROPIC_API_KEY or an `ant auth login`
    # profile); the SDK retries 429/5xx itself.
    return anthropic.AsyncAnthropic()


def build_provider(spec: ModelSpec, client_factory: ClientFactory | None = None) -> Provider:
    if isinstance(spec, MockModelSpec):
        return MockProvider(spec)
    if isinstance(spec, AnthropicModelSpec):
        return AnthropicProvider(spec, (client_factory or default_client_factory)())
    raise TypeError(f"unsupported model spec: {type(spec).__name__}")  # pragma: no cover
