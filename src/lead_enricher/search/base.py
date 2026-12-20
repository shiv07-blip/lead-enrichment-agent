"""Search provider protocol and result formatting helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from lead_enricher.schemas import normalize_linkedin_url


@dataclass(slots=True)
class SearchResult:
    """A single organic search result entry."""

    title: str
    url: str
    snippet: str


class SearchProvider(Protocol):
    """Protocol implemented by all external search adapters."""

    @property
    def name(self) -> str: ...

    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]: ...


def format_search_results(query: str, results: list[SearchResult]) -> str:
    """Format search results concisely for LLM context, highlighting LinkedIn profiles."""
    if not results:
        return f"Search query: {query}\nNo results returned."
    lines = [f"Search query: {query}"]
    for idx, item in enumerate(results, start=1):
        linkedin = normalize_linkedin_url(item.url)
        url_label = f"{linkedin} [LinkedIn Profile]" if linkedin else item.url
        snippet = " ".join(item.snippet.split())[:260]
        lines.append(f"{idx}. {item.title}\n   URL: {url_label}\n   Snippet: {snippet}")
    return "\n".join(lines)
