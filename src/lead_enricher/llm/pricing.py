"""Per-model token pricing catalog and per-domain cost accumulation."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from lead_enricher.schemas import DomainCostReport

# USD per 1,000,000 tokens: (input_rate, output_rate)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    # Gemini
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    # OpenAI
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1": (2.00, 8.00),
    # Anthropic
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "claude-sonnet-4-0": (3.00, 15.00),
    # Groq / Together open-weight models
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "meta-llama/Llama-3.3-70B-Instruct-Turbo": (0.88, 0.88),
}

DEFAULT_FALLBACK_RATE = (0.20, 0.80)


def lookup_model_rates(provider: str, model: str) -> tuple[float, float]:
    """Look up (input_usd_per_1m, output_usd_per_1m) for a provider/model pair."""
    if provider == "ollama":
        return (0.0, 0.0)
    normalized = model.removeprefix("models/").strip()
    if normalized in MODEL_PRICING_PER_1M:
        return MODEL_PRICING_PER_1M[normalized]
    for prefix, rates in MODEL_PRICING_PER_1M.items():
        if normalized.startswith(prefix):
            return rates
    return DEFAULT_FALLBACK_RATE


def estimate_cost_usd(
    provider: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    """Compute estimated USD spend for given input and output token counts."""
    in_rate, out_rate = lookup_model_rates(provider, model)
    cost = (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0
    return round(cost, 6)


@dataclass
class CostTracker:
    """Accumulates token usage, call counts, cost, and elapsed time for one domain."""

    provider: str
    model: str
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    started_at: float = field(default_factory=time.monotonic)

    def record(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.llm_calls += 1
        self.prompt_tokens += max(0, prompt_tokens)
        self.completion_tokens += max(0, completion_tokens)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_report(self) -> DomainCostReport:
        elapsed = round(max(0.0, time.monotonic() - self.started_at), 2)
        return DomainCostReport(
            provider=self.provider,
            model=self.model,
            llm_calls=self.llm_calls,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            total_tokens=self.total_tokens,
            estimated_cost_usd=estimate_cost_usd(
                self.provider,
                self.model,
                self.prompt_tokens,
                self.completion_tokens,
            ),
            duration_seconds=elapsed,
        )
