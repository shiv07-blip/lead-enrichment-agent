"""Concrete search adapters: DuckDuckGo, Tavily, SerpAPI, and No-Op."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import httpx
from ddgs import DDGS

from lead_enricher.config import Settings
from lead_enricher.search.base import SearchProvider, SearchResult

logger = logging.getLogger(__name__)


class NoOpSearchProvider:
    """Disabled search provider."""

    @property
    def name(self) -> str:
        return "none"

    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        _ = (query, max_results)
        return []


class DuckDuckGoSearchProvider:
    """Zero-key web search powered by ddgs with concurrency throttling and retry."""

    def __init__(self, timeout_s: float = 12.0, min_interval_s: float = 1.5) -> None:
        self._timeout_s = timeout_s
        self._min_interval_s = min_interval_s
        self._lock = asyncio.Lock()
        self._last_call_at = 0.0

    @property
    def name(self) -> str:
        return "duckduckgo"

    def _sync_search(self, query: str, max_results: int) -> list[SearchResult]:
        results: list[SearchResult] = []
        with DDGS(timeout=int(self._timeout_s)) as ddgs:
            raw = ddgs.text(query, max_results=max_results)
            for item in raw or []:
                title = str(item.get("title", "")).strip()
                url = str(item.get("href", "") or item.get("link", "")).strip()
                snippet = str(item.get("body", "") or item.get("snippet", "")).strip()
                if url:
                    results.append(SearchResult(title=title, url=url, snippet=snippet))
        return results

    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        for attempt in range(2):
            async with self._lock:
                wait = self._min_interval_s - (time.monotonic() - self._last_call_at)
                if wait > 0:
                    await asyncio.sleep(wait)
                try:
                    results = await asyncio.wait_for(
                        asyncio.to_thread(self._sync_search, query, max_results),
                        timeout=self._timeout_s + 2.0,
                    )
                    self._last_call_at = time.monotonic()
                    if results:
                        return results
                except Exception as exc:
                    self._last_call_at = time.monotonic()
                    logger.warning(
                        "DuckDuckGo search attempt %d failed for %r: %s",
                        attempt + 1,
                        query,
                        exc,
                    )
            if attempt == 0:
                await asyncio.sleep(1.5)
        return []


class TavilySearchProvider:
    """Tavily Search API adapter."""

    def __init__(self, api_key: str, timeout_s: float = 15.0) -> None:
        self._api_key = api_key
        self._timeout_s = timeout_s

    @property
    def name(self) -> str:
        return "tavily"

    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        if not self._api_key:
            logger.warning("Tavily selected without TAVILY_API_KEY; skipping external search.")
            return []
        payload = {
            "api_key": self._api_key,
            "query": query,
            "max_results": max_results,
            "search_depth": "basic",
        }
        try:
            async with httpx.AsyncClient(timeout=self._timeout_s) as client:
                resp = await client.post("https://api.tavily.com/search", json=payload)
                resp.raise_for_status()
                data: dict[str, Any] = resp.json()
            out: list[SearchResult] = []
            for item in data.get("results", []):
                url = str(item.get("url", "")).strip()
                if url:
                    out.append(
                        SearchResult(
                            title=str(item.get("title", "")).strip(),
                            url=url,
                            snippet=str(item.get("content", "")).strip(),
                        )
                    )
            return out
        except Exception as exc:
            logger.warning("Tavily search failed for %r: %s", query, exc)
            return []


class SerpApiSearchProvider:
    """SerpAPI Google Search adapter."""

    def __init__(self, api_key: str, timeout_s: float = 15.0) -> None:
        self._api_key = api_key
        self._timeout_s = timeout_s

    @property
    def name(self) -> str:
        return "serpapi"

    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        if not self._api_key:
            logger.warning("SerpAPI selected without SERPAPI_API_KEY; skipping external search.")
            return []
        params = {
            "engine": "google",
            "q": query,
            "num": str(max_results),
            "api_key": self._api_key,
        }
        try:
            async with httpx.AsyncClient(timeout=self._timeout_s) as client:
                resp = await client.get("https://serpapi.com/search.json", params=params)
                resp.raise_for_status()
                data: dict[str, Any] = resp.json()
            out: list[SearchResult] = []
            for item in data.get("organic_results", [])[:max_results]:
                url = str(item.get("link", "")).strip()
                if url:
                    out.append(
                        SearchResult(
                            title=str(item.get("title", "")).strip(),
                            url=url,
                            snippet=str(item.get("snippet", "")).strip(),
                        )
                    )
            return out
        except Exception as exc:
            logger.warning("SerpAPI search failed for %r: %s", query, exc)
            return []


def build_search_provider(settings: Settings) -> SearchProvider:
    """Instantiate the configured external search provider."""
    if settings.search_provider == "none":
        return NoOpSearchProvider()
    if settings.search_provider == "tavily":
        if settings.tavily_api_key.strip():
            return TavilySearchProvider(settings.tavily_api_key.strip())
        logger.warning("TAVILY_API_KEY not set; falling back to DuckDuckGo search.")
        return DuckDuckGoSearchProvider()
    if settings.search_provider == "serpapi":
        if settings.serpapi_api_key.strip():
            return SerpApiSearchProvider(settings.serpapi_api_key.strip())
        logger.warning("SERPAPI_API_KEY not set; falling back to DuckDuckGo search.")
        return DuckDuckGoSearchProvider()
    return DuckDuckGoSearchProvider()
