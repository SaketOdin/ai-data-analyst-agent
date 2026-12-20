"""Per-question cost accounting.

List prices in USD per million tokens (Anthropic first-party API). Keep in sync with
https://platform.claude.com/docs/en/about-claude/pricing. Unknown models (including
the offline fake LLM) are costed at 0 rather than guessed.
"""

from __future__ import annotations

from dataclasses import dataclass

from daa.domain import Usage


@dataclass(frozen=True)
class ModelPrice:
    input: float
    output: float
    cache_read: float
    cache_write_multiplier: float = 1.25  # 5-minute ephemeral cache write


PRICES: dict[str, ModelPrice] = {
    "claude-opus-5-5": ModelPrice(input=4.00, output=20.00, cache_read=0.20),
    "claude-sonnet-5-5": ModelPrice(input=2.00, output=10.00, cache_read=0.10),
}


def cost_usd(model: str | None, usage: Usage) -> float:
    """``usage.input_tokens`` excludes cached tokens, matching the API's usage fields."""
    if not model or model not in PRICES:
        return 0.0
    p = PRICES[model]
    return (
        usage.input_tokens * p.input
        + usage.output_tokens * p.output
        + usage.cache_read_tokens * p.cache_read
        + usage.cache_write_tokens * p.input * p.cache_write_multiplier
    ) / 1_000_000
