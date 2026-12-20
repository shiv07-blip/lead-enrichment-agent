"""Tests for token accounting and API cost estimation."""

from __future__ import annotations

from lead_enricher.llm.pricing import CostTracker, estimate_cost_usd


def test_estimate_cost_usd_known_and_local_models() -> None:
    assert estimate_cost_usd("ollama", "qwen2.5:7b", 100_000, 20_000) == 0.0
    # gemini-3.5-flash-lite: $0.10 / 1M input, $0.40 / 1M output
    assert estimate_cost_usd("gemini", "gemini-3.5-flash-lite", 1_000_000, 500_000) == 0.3
    # gpt-4o-mini: $0.15 / 1M input, $0.60 / 1M output
    assert estimate_cost_usd("openai", "gpt-4o-mini", 1_000_000, 1_000_000) == 0.75


def test_cost_tracker_accumulates_calls() -> None:
    tracker = CostTracker(provider="gemini", model="gemini-3.5-flash-lite")
    tracker.record(prompt_tokens=2000, completion_tokens=500)
    tracker.record(prompt_tokens=3000, completion_tokens=1000)
    report = tracker.to_report()

    assert report.llm_calls == 2
    assert report.prompt_tokens == 5000
    assert report.completion_tokens == 1500
    assert report.total_tokens == 6500
    assert report.estimated_cost_usd == 0.0011
