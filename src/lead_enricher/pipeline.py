"""Async batch orchestration and JSON/CSV report exporters."""

from __future__ import annotations

import asyncio
import csv
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

from lead_enricher.agent.workflow import FetcherProtocol, LeadEnrichmentAgent, LLMProtocol
from lead_enricher.browser.fetcher import WebFetcher
from lead_enricher.config import Settings
from lead_enricher.llm.client import StructuredLLMClient
from lead_enricher.llm.pricing import CostTracker
from lead_enricher.schemas import BatchRunReport, DomainEnrichmentResult
from lead_enricher.search.base import SearchProvider
from lead_enricher.search.providers import build_search_provider

logger = logging.getLogger(__name__)


async def enrich_domains_with_components(
    domains: list[str],
    *,
    fetcher: FetcherProtocol,
    llm: LLMProtocol,
    search_provider: SearchProvider,
    settings: Settings,
) -> BatchRunReport:
    """Run enrichment across domains with bounded concurrency and per-domain isolation."""
    agent = LeadEnrichmentAgent(
        fetcher=fetcher,
        llm=llm,
        search_provider=search_provider,
        settings=settings,
    )
    semaphore = asyncio.Semaphore(settings.max_concurrent_domains)

    async def _run_one(domain: str) -> DomainEnrichmentResult:
        async with semaphore:
            logger.info("Starting enrichment for %s", domain)
            try:
                result = await agent.enrich_domain(domain)
            except Exception as exc:
                logger.exception("Unexpected error in batch worker for %s", domain)
                result = DomainEnrichmentResult(
                    domain=domain,
                    status="failed",
                    data=None,
                    cost=CostTracker(provider=llm.provider, model=llm.model).to_report(),
                    error=f"{type(exc).__name__}: {exc}",
                )
            logger.info(
                "Finished %s | status=%s | pages=%d | tokens=%d | cost=$%.5f",
                result.domain,
                result.status,
                len(result.pages_visited),
                result.cost.total_tokens,
                result.cost.estimated_cost_usd,
            )
            return result

    results = list(await asyncio.gather(*(_run_one(d) for d in domains)))

    succeeded = sum(1 for r in results if r.status == "success")
    partial = sum(1 for r in results if r.status == "partial")
    failed = sum(1 for r in results if r.status == "failed")
    total_tokens = sum(r.cost.total_tokens for r in results)
    total_cost = round(sum(r.cost.estimated_cost_usd for r in results), 6)

    return BatchRunReport(
        generated_at_utc=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        total_domains=len(results),
        succeeded=succeeded,
        partial=partial,
        failed=failed,
        total_tokens=total_tokens,
        total_estimated_cost_usd=total_cost,
        results=results,
    )


async def enrich_domains(domains: list[str], settings: Settings) -> BatchRunReport:
    """Instantiate production browser, LLM, and search clients and enrich all domains."""
    llm = StructuredLLMClient(settings)
    search_provider = build_search_provider(settings)
    try:
        async with WebFetcher(
            headless=settings.headless,
            page_timeout_ms=settings.page_timeout_ms,
            max_page_tokens=settings.max_page_tokens,
        ) as fetcher:
            return await enrich_domains_with_components(
                domains,
                fetcher=fetcher,
                llm=llm,
                search_provider=search_provider,
                settings=settings,
            )
    finally:
        await llm.close()


def write_json_report(report: BatchRunReport, path: Path) -> None:
    """Serialize BatchRunReport as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")


def write_csv_report(report: BatchRunReport, path: Path) -> None:
    """Export flattened per-domain rows to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "domain",
        "status",
        "company_overview",
        "target_audience_icp",
        "contact_points",
        "key_leadership",
        "data_confidence_score",
        "pages_visited",
        "external_searches_run",
        "llm_provider",
        "llm_model",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "estimated_cost_usd",
        "duration_seconds",
        "warnings",
        "error",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for res in report.results:
            data = res.data
            leaders_str = "; ".join(
                f"{m.name} ({m.role})" + (f" [{m.linkedin_url}]" if m.linkedin_url else "")
                for m in (data.key_leadership if data else [])
            )
            writer.writerow(
                {
                    "domain": res.domain,
                    "status": res.status,
                    "company_overview": data.company_overview if data else "",
                    "target_audience_icp": data.target_audience_icp if data else "",
                    "contact_points": "; ".join(data.contact_points) if data else "",
                    "key_leadership": leaders_str,
                    "data_confidence_score": data.data_confidence_score if data else 0.0,
                    "pages_visited": "; ".join(res.pages_visited),
                    "external_searches_run": "; ".join(res.external_searches_run),
                    "llm_provider": res.cost.provider,
                    "llm_model": res.cost.model,
                    "prompt_tokens": res.cost.prompt_tokens,
                    "completion_tokens": res.cost.completion_tokens,
                    "total_tokens": res.cost.total_tokens,
                    "estimated_cost_usd": res.cost.estimated_cost_usd,
                    "duration_seconds": res.cost.duration_seconds,
                    "warnings": " | ".join(res.warnings),
                    "error": res.error or "",
                }
            )
