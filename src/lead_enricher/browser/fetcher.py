"""Async Playwright headless browser fetcher with httpx fallback and resilience."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from types import TracebackType
from typing import Literal

import httpx
from playwright.async_api import (
    Browser,
    Playwright,
    Route,
    async_playwright,
)
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import TimeoutError as PlaywrightTimeoutError

from lead_enricher.processing.cleaner import clean_html
from lead_enricher.schemas import PageDocument

logger = logging.getLogger(__name__)

BLOCKED_RESOURCE_TYPES = {"image", "media", "font", "stylesheet"}

BOT_BLOCK_MARKERS = (
    "just a moment...",
    "checking your browser before accessing",
    "attention required! | cloudflare",
    "verify you are human",
    "access denied",
    "please enable cookies",
    "enable javascript and cookies to continue",
    "px-captcha",
)

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


def _looks_bot_blocked(status_code: int | None, title: str, html: str) -> bool:
    if status_code in {403, 429, 503}:
        lower_sample = f"{title}\n{html[:4000]}".lower()
        if any(marker in lower_sample for marker in BOT_BLOCK_MARKERS):
            return True
        if len(html.strip()) < 2500 and status_code in {403, 429}:
            return True
    lower_title = title.lower()
    return any(marker in lower_title for marker in BOT_BLOCK_MARKERS)


class WebFetcher:
    """Manages a headless Chromium instance with clean fallback to direct HTTP."""

    def __init__(
        self,
        *,
        headless: bool = True,
        page_timeout_ms: int = 20000,
        max_page_tokens: int = 3500,
        max_retries: int = 2,
    ) -> None:
        self._headless = headless
        self._page_timeout_ms = page_timeout_ms
        self._max_page_tokens = max_page_tokens
        self._max_retries = max_retries
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._http: httpx.AsyncClient | None = None

    async def __aenter__(self) -> WebFetcher:
        self._http = httpx.AsyncClient(
            timeout=httpx.Timeout(self._page_timeout_ms / 1000.0),
            follow_redirects=True,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
            },
        )
        try:
            self._playwright = await async_playwright().start()
            self._browser = await self._playwright.chromium.launch(
                headless=self._headless,
                args=[
                    "--disable-gpu",
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                ],
            )
        except Exception as exc:
            logger.warning("Playwright launch failed (%s); falling back to httpx only.", exc)
            self._browser = None
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._browser is not None:
            await self._browser.close()
            self._browser = None
        if self._playwright is not None:
            await self._playwright.stop()
            self._playwright = None
        if self._http is not None:
            await self._http.aclose()
            self._http = None

    async def _fetch_playwright(self, url: str) -> tuple[int | None, str, str]:
        assert self._browser is not None
        context = await self._browser.new_context(
            user_agent=USER_AGENT,
            viewport={"width": 1280, "height": 800},
            java_script_enabled=True,
            ignore_https_errors=True,
        )

        async def _abort_heavy_assets(route: Route) -> None:
            if route.request.resource_type in BLOCKED_RESOURCE_TYPES:
                await route.abort()
            else:
                await route.continue_()

        page = await context.new_page()
        try:
            await page.route("**/*", _abort_heavy_assets)
            response = await page.goto(
                url,
                wait_until="domcontentloaded",
                timeout=self._page_timeout_ms,
            )
            status_code = response.status if response is not None else None
            # Allow brief hydration for client-rendered React/Next.js apps
            with contextlib.suppress(PlaywrightTimeoutError):
                await page.wait_for_load_state(
                    "networkidle", timeout=min(4000, self._page_timeout_ms // 3)
                )
            html = await page.content()
            final_url = page.url or url
            return status_code, final_url, html
        finally:
            await context.close()

    async def _fetch_httpx(self, url: str) -> tuple[int | None, str, str]:
        assert self._http is not None
        resp = await self._http.get(url)
        return resp.status_code, str(resp.url), resp.text

    async def fetch(self, url: str) -> PageDocument:
        """Fetch and clean a single URL without raising on network, HTTP, or render errors."""
        last_error: str | None = None
        method: Literal["playwright", "httpx"] = (
            "playwright" if self._browser is not None else "httpx"
        )

        for attempt in range(self._max_retries + 1):
            try:
                if self._browser is not None:
                    method = "playwright"
                    status_code, final_url, html = await self._fetch_playwright(url)
                else:
                    method = "httpx"
                    status_code, final_url, html = await self._fetch_httpx(url)

                if status_code is not None and status_code in {404, 410}:
                    return PageDocument(
                        url=url,
                        final_url=final_url,
                        status_code=status_code,
                        fetch_method=method,
                        warning=f"HTTP {status_code} (not found): {url}",
                    )

                cleaned = clean_html(html, final_url, max_tokens=self._max_page_tokens)

                if _looks_bot_blocked(status_code, cleaned.title, html):
                    return PageDocument(
                        url=url,
                        final_url=final_url,
                        status_code=status_code,
                        title=cleaned.title,
                        fetch_method=method,
                        warning=f"Bot/access restriction detected (HTTP {status_code}) on {url}",
                    )

                warning: str | None = None
                if status_code is not None and status_code >= 400:
                    warning = f"HTTP {status_code} returned for {url}"

                return PageDocument(
                    url=url,
                    final_url=final_url,
                    status_code=status_code,
                    title=cleaned.title,
                    markdown=cleaned.markdown,
                    token_estimate=cleaned.token_estimate,
                    emails_found=cleaned.emails,
                    linkedin_urls_found=cleaned.linkedin_urls,
                    discovered_links=cleaned.links,
                    fetch_method=method,
                    warning=warning,
                )
            except (PlaywrightTimeoutError, PlaywrightError, httpx.HTTPError, OSError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                logger.debug(
                    "Fetch attempt %d failed for %s (%s): %s", attempt + 1, url, method, last_error
                )

                # If Playwright fails on a page, try a lightweight HTTP fallback before giving up
                if method == "playwright" and self._http is not None:
                    try:
                        status_code, final_url, html = await self._fetch_httpx(url)
                        if status_code in {404, 410}:
                            return PageDocument(
                                url=url,
                                final_url=final_url,
                                status_code=status_code,
                                fetch_method="httpx",
                                warning=f"HTTP {status_code} (not found via httpx fallback): {url}",
                            )
                        cleaned = clean_html(html, final_url, max_tokens=self._max_page_tokens)
                        if _looks_bot_blocked(status_code, cleaned.title, html):
                            return PageDocument(
                                url=url,
                                final_url=final_url,
                                status_code=status_code,
                                title=cleaned.title,
                                fetch_method="httpx",
                                warning=f"Bot/access restriction detected (HTTP {status_code}) on {url}",
                            )
                        return PageDocument(
                            url=url,
                            final_url=final_url,
                            status_code=status_code,
                            title=cleaned.title,
                            markdown=cleaned.markdown,
                            token_estimate=cleaned.token_estimate,
                            emails_found=cleaned.emails,
                            linkedin_urls_found=cleaned.linkedin_urls,
                            discovered_links=cleaned.links,
                            fetch_method="httpx",
                            warning=f"Playwright failed ({last_error}); succeeded via httpx fallback.",
                        )
                    except (httpx.HTTPError, OSError) as http_exc:
                        last_error = f"Playwright ({last_error}); httpx ({type(http_exc).__name__}: {http_exc})"

                if attempt < self._max_retries:
                    await asyncio.sleep(0.8 * (2**attempt))

        return PageDocument(
            url=url,
            final_url=url,
            status_code=None,
            fetch_method=method,
            warning=f"Failed to fetch {url} after retries: {last_error}",
        )
