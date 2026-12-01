"""Token pricing table (USD per 1M tokens) for cost accounting."""

from __future__ import annotations

from traceval.core.models import TokenUsage

# Approximate USD per 1M input / output tokens. Unknown or local models default to $0.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "o3-mini": (1.10, 4.40),
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-7-sonnet": (3.00, 15.00),
    "claude-3-5-haiku": (0.80, 4.00),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.0-flash": (0.10, 0.40),
    "mock-frontier": (1.50, 6.00),
    "mock-balanced": (0.30, 1.20),
    "mock-flaky": (0.10, 0.40),
}


def estimate_cost_usd(model_id: str, usage: TokenUsage) -> float:
    """Estimate USD cost for a single generation call based on model prefix match."""
    lowered = model_id.lower()
    in_rate, out_rate = 0.0, 0.0
    for key, rates in MODEL_PRICING_PER_1M.items():
        if key in lowered:
            in_rate, out_rate = rates
            break
    cost = (usage.prompt_tokens / 1_000_000) * in_rate + (
        usage.completion_tokens / 1_000_000
    ) * out_rate
    return round(cost, 8)
