"""Token prices and cost accounting.

Prices are USD per million tokens. The built-in table covers current Claude models at
Anthropic first-party API rates (as published November 2026); a suite can override or
add a price per model with ``pricing:`` (needed for anything not in the table, including
partner-platform rates). Costs are estimates from the token counts the API reports.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class Price(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    input_per_mtok: float = Field(ge=0, description="USD per million input tokens")
    output_per_mtok: float = Field(ge=0, description="USD per million output tokens")

    def cost(self, input_tokens: int | None, output_tokens: int | None) -> float:
        return (
            (input_tokens or 0) * self.input_per_mtok + (output_tokens or 0) * self.output_per_mtok
        ) / 1_000_000


def _p(inp: float, out: float) -> Price:
    return Price(input_per_mtok=inp, output_per_mtok=out)


BUILTIN_PRICES: dict[str, Price] = {
    "claude-fable-5-2": _p(8.0, 40.0),
    "claude-fable-5-1": _p(10.0, 50.0),
    "claude-fable-5": _p(10.0, 50.0),
    "claude-opus-5-5": _p(4.0, 20.0),
    "claude-opus-5": _p(5.0, 25.0),
    "claude-opus-4-8": _p(5.0, 25.0),
    "claude-opus-4-7": _p(5.0, 25.0),
    "claude-opus-4-6": _p(5.0, 25.0),
    "claude-sonnet-5-5": _p(2.0, 10.0),
    "claude-sonnet-5": _p(2.0, 10.0),
    "claude-sonnet-4-6": _p(3.0, 15.0),
    # Haiku 5.5: prompts up to 100K tokens (longer prompts are billed higher).
    "claude-haiku-5-5": _p(0.10, 0.50),
    "claude-haiku-4-5": _p(1.0, 5.0),
}


def lookup_price(model: str, override: Price | None = None) -> Price | None:
    """The price for ``model``: an explicit override wins, then the built-in table.

    Dated snapshot ids (``claude-x-y-20260101``) resolve to their base id. Unknown
    models return ``None`` so their cost shows as unknown rather than as $0.
    """
    if override is not None:
        return override
    if model in BUILTIN_PRICES:
        return BUILTIN_PRICES[model]
    base, _, suffix = model.rpartition("-")
    if base and suffix.isdigit() and len(suffix) == 8:
        return BUILTIN_PRICES.get(base)
    return None


def cost_usd(
    price: Price | None, input_tokens: int | None, output_tokens: int | None
) -> float | None:
    if price is None or (input_tokens is None and output_tokens is None):
        return None
    return price.cost(input_tokens, output_tokens)
