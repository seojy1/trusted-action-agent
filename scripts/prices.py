"""Unit prices for the cost columns of the bake-off report (scripts/bakeoff.py).

The table holds illustrative values in USD per 1M tokens. Replace them with the providers' current list
prices before using the cost figures for a decision; a model missing from the table is reported as "n/a".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

__all__ = ["Price", "PRICES", "PRICES_SOURCE", "price_for", "call_cost_usd"]

PRICES_SOURCE = "the illustrative table in scripts/prices.py"


@dataclass(frozen=True, slots=True)
class Price:
    input: float
    output: float
    cache_read: float
    cache_write: Mapping[str, float] | None = None  # TTL ("5m" / "1h") -> USD per 1M; None = no write price

    def write_price(self, ttl: str) -> float:
        if not self.cache_write:
            return self.input
        return self.cache_write.get(ttl, max(self.cache_write.values()))


PRICES: dict[str, Price] = {
    "claude-opus-5-5": Price(4.0, 20.0, 0.20, {"5m": 5.0, "1h": 8.0}),
    "claude-sonnet-5-5": Price(2.0, 10.0, 0.10, {"5m": 2.50, "1h": 4.0}),
    "claude-haiku-5-5": Price(0.10, 0.50, 0.01, {"5m": 0.125, "1h": 0.20}),
    "claude-fable-5-1": Price(10.0, 50.0, 0.25, {"5m": 12.50, "1h": 20.0}),
    # OpenAI cache writes: 30-min TTL price under both keys (write_price looks up Anthropic TTL names)
    "gpt-6.2-astra": Price(8.0, 40.0, 0.40, {"5m": 10.0, "1h": 10.0}),
    "gpt-6.2-sol": Price(2.0, 10.0, 0.10, {"5m": 2.50, "1h": 2.50}),
    "gpt-6.1-sol": Price(2.0, 10.0, 0.10, {"5m": 2.50, "1h": 2.50}),
    "gpt-6.1-terra": Price(1.0, 5.0, 0.05, {"5m": 1.25, "1h": 1.25}),
    "gpt-6-luna": Price(0.10, 0.50, 0.01, {"5m": 0.125, "1h": 0.125}),
    "gemini-3.8-flash": Price(0.75, 3.75, 0.075),
    "gemini-3.6-flash": Price(0.75, 3.75, 0.075),
    "gemini-3.5-flash-lite": Price(0.30, 2.50, 0.03),
}


def price_for(model: str) -> Price | None:
    """Exact model id, or a dated snapshot ``<id>-YYYYMMDD``; None when unknown."""
    if model in PRICES:
        return PRICES[model]
    for base, price in PRICES.items():
        if model.startswith(base + "-"):
            return price
    return None


def call_cost_usd(model: str, *, input_tokens: int = 0, output_tokens: int = 0, cache_read_tokens: int = 0,
                  cache_write_tokens: int = 0, cache_ttl: str = "1h") -> float | None:
    """USD for one call from its recorded usage; None for a model without a price."""
    price = price_for(model)
    if price is None:
        return None
    total = (input_tokens * price.input + output_tokens * price.output
             + cache_read_tokens * price.cache_read + cache_write_tokens * price.write_price(cache_ttl))
    return total / 1_000_000.0
