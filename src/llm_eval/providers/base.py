from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class CompletionRequest:
    case_id: str
    prompt: str
    system: str | None = None
    expected: Any = None
    sample: int = 0  # repeat index when a suite samples each case several times


@dataclass(frozen=True)
class Completion:
    text: str
    model: str
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    stop_reason: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class Provider(Protocol):
    """Anything that can complete a prompt. Implementations must be safe to call concurrently."""

    async def complete(self, request: CompletionRequest) -> Completion: ...


class CacheableProvider(Provider, Protocol):
    """A provider whose outputs may be replayed from the response cache.

    ``cache_identity`` returns everything besides the prompt that shapes the output; the
    mock provider is not cacheable (its output depends on the case, and it is free).
    """

    def cache_identity(self) -> dict[str, Any]: ...
