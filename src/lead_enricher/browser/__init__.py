"""Headless browser fetching and subpage link discovery."""

from lead_enricher.browser.discovery import (
    canonical_probe_urls,
    discover_relevant_subpages,
    normalize_domain,
)
from lead_enricher.browser.fetcher import WebFetcher

__all__ = [
    "WebFetcher",
    "canonical_probe_urls",
    "discover_relevant_subpages",
    "normalize_domain",
]
