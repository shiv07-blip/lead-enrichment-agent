"""Tests for domain normalization and subpage link scoring."""

from __future__ import annotations

from lead_enricher.browser.discovery import (
    discover_relevant_subpages,
    normalize_domain,
    score_subpage_url,
)


def test_normalize_domain_variants() -> None:
    assert normalize_domain("https://www.Postman.com/pricing/") == "postman.com"
    assert normalize_domain("http://supabase.com") == "supabase.com"
    assert normalize_domain("  VAPI.AI  ") == "vapi.ai"


def test_discover_relevant_subpages_ranks_and_filters() -> None:
    links = [
        "https://acme.io/",
        "https://acme.io/about",
        "https://acme.io/company/team",
        "https://acme.io/pricing",
        "https://acme.io/contact-us",
        "https://acme.io/docs/getting-started",
        "https://acme.io/blog/2026-release",
        "https://acme.io/login",
        "https://acme.io/assets/deck.pdf",
        "https://acme.io/pricing?utm_source=nav",
        "https://twitter.com/acme",
    ]
    ranked = discover_relevant_subpages(links, root_domain="acme.io", include_fallbacks=False)

    assert "https://acme.io/about" in ranked
    assert "https://acme.io/company/team" in ranked
    assert "https://acme.io/pricing" in ranked
    assert "https://acme.io/contact-us" in ranked
    assert all("/docs/" not in u for u in ranked)
    assert all("/blog/" not in u for u in ranked)
    assert all("/login" not in u for u in ranked)
    assert all(".pdf" not in u for u in ranked)
    assert all("twitter.com" not in u for u in ranked)
    assert all("utm_source" not in u for u in ranked)


def test_score_subpage_url_penalizes_off_domain_and_deep_paths() -> None:
    assert score_subpage_url("https://other.com/about", "acme.io") == 0
    assert score_subpage_url("https://acme.io/a/b/c/d/about", "acme.io") == 0
    assert score_subpage_url("https://acme.io/about", "acme.io") > score_subpage_url(
        "https://sub.acme.io/about", "acme.io"
    )
