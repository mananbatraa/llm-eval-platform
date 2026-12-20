"""Claude via the official Anthropic SDK."""

from __future__ import annotations

import time
from typing import Any

import anthropic

from llm_eval.errors import ProviderError
from llm_eval.providers.base import Completion, CompletionRequest
from llm_eval.suite import AnthropicModelSpec

FALLBACK_BETA = "server-side-fallback-2026-07-01"


def build_request(
    *,
    model: str,
    max_tokens: int,
    messages: list[dict[str, Any]],
    system: str | None = None,
    effort: str | None = None,
    fallbacks: str | None = None,
    output_format: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Keyword arguments for ``client.beta.messages.create``.

    Sampling parameters (temperature/top_p) are deliberately absent: current Claude models
    reject them; ``effort`` is the knob that trades depth for cost.
    """
    kwargs: dict[str, Any] = {"model": model, "max_tokens": max_tokens, "messages": messages}
    if system:
        kwargs["system"] = system
    output_config: dict[str, Any] = {}
    if effort:
        output_config["effort"] = effort
    if output_format:
        output_config["format"] = output_format
    if output_config:
        kwargs["output_config"] = output_config
    if fallbacks:
        kwargs["betas"] = [FALLBACK_BETA]
        kwargs["fallbacks"] = fallbacks
    return kwargs


def response_text(message: Any) -> str:
    """Concatenate the text blocks of a response (thinking/fallback blocks are skipped)."""
    return "".join(block.text for block in message.content if block.type == "text")


def check_refusal(message: Any) -> None:
    if message.stop_reason == "refusal":
        details = getattr(message, "stop_details", None)
        category = getattr(details, "category", None) if details else None
        raise ProviderError(f"model refused (category: {category or 'unspecified'})")


async def create_message(client: anthropic.AsyncAnthropic, **kwargs: Any) -> Any:
    """Call the Messages API, mapping SDK errors onto ``ProviderError`` with a clear message."""
    try:
        return await client.beta.messages.create(**kwargs)
    except anthropic.AuthenticationError as exc:
        raise ProviderError("Anthropic authentication failed: set ANTHROPIC_API_KEY") from exc
    except anthropic.NotFoundError as exc:
        raise ProviderError(f"unknown model {kwargs.get('model')!r}") from exc
    except anthropic.RateLimitError as exc:
        raise ProviderError("rate limited by the Anthropic API (after SDK retries)") from exc
    except anthropic.BadRequestError as exc:
        raise ProviderError(f"bad request: {exc.message}") from exc
    except anthropic.APIStatusError as exc:
        raise ProviderError(f"Anthropic API error {exc.status_code}: {exc.message}") from exc
    except anthropic.APIConnectionError as exc:
        raise ProviderError(f"cannot reach the Anthropic API: {exc}") from exc


class AnthropicProvider:
    def __init__(self, spec: AnthropicModelSpec, client: anthropic.AsyncAnthropic) -> None:
        self.spec = spec
        self.client = client

    def cache_identity(self) -> dict[str, Any]:
        """Everything about this provider that shapes an output (the label ``id`` doesn't)."""
        return {
            "provider": "anthropic",
            "model": self.spec.model,
            "max_tokens": self.spec.max_tokens,
            "effort": self.spec.effort,
            "fallbacks": self.spec.fallbacks,
        }

    async def complete(self, request: CompletionRequest) -> Completion:
        kwargs = build_request(
            model=self.spec.model,
            max_tokens=self.spec.max_tokens,
            messages=[{"role": "user", "content": request.prompt}],
            system=request.system,
            effort=self.spec.effort,
            fallbacks=self.spec.fallbacks,
        )
        start = time.perf_counter()
        message = await create_message(self.client, **kwargs)
        latency_ms = (time.perf_counter() - start) * 1000
        check_refusal(message)
        return Completion(
            text=response_text(message),
            model=message.model,
            latency_ms=latency_ms,
            input_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
            stop_reason=message.stop_reason,
            extra={"request_id": getattr(message, "_request_id", None)},
        )
