"""External web search integrations for founder and leadership enrichment."""

from lead_enricher.search.base import SearchProvider, SearchResult, format_search_results
from lead_enricher.search.providers import (
    DuckDuckGoSearchProvider,
    NoOpSearchProvider,
    SerpApiSearchProvider,
    TavilySearchProvider,
    build_search_provider,
)

__all__ = [
    "DuckDuckGoSearchProvider",
    "NoOpSearchProvider",
    "SearchProvider",
    "SearchResult",
    "SerpApiSearchProvider",
    "TavilySearchProvider",
    "build_search_provider",
    "format_search_results",
]
