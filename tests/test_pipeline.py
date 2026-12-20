"""Tests for batch fault isolation and JSON/CSV export."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from lead_enricher.config import Settings
from lead_enricher.llm.pricing import CostTracker
from lead_enricher.pipeline import (
    enrich_domains_with_components,
    write_csv_report,
    write_json_report,
)
from lead_enricher.schemas import AgentAction, LeadIntelligence, PageDocument
from lead_enricher.search.providers import NoOpSearchProvider


class PartialFailFetcher:
    async def fetch(self, url: str) -> PageDocument:
        if "broken.invalid" in url:
            raise RuntimeError("Simulated hard crash")
        return PageDocument(
            url=url,
            final_url=url,
            status_code=200,
            title="GoodCo",
            markdown="GoodCo builds developer databases. Contact hello@goodco.io.",
            token_estimate=25,
            emails_found=["hello@goodco.io"],
        )


class StubLLM:
    @property
    def provider(self) -> str:
        return "gemini"

    @property
    def model(self) -> str:
        return "gemini-3.5-flash-lite"

    async def complete_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[Any],
        cost_tracker: CostTracker,
    ) -> Any:
        _ = (system_prompt, user_prompt)
        cost_tracker.record(300, 80)
        if response_model is AgentAction:
            return AgentAction(action="extract_final", reason="Enough context")
        return LeadIntelligence(
            company_overview="GoodCo builds managed Postgres databases for modern web apps. Engineering teams rely on it for scalable backends.",
            target_audience_icp="Full-stack developers",
            contact_points=["hello@goodco.io"],
            key_leadership=[],
            data_confidence_score=0.7,
        )


async def test_batch_isolates_domain_failure_and_writes_exports(tmp_path: Path) -> None:
    settings = Settings(
        gemini_api_key="test",
        search_provider="none",
        max_subpages_per_domain=0,
        max_concurrent_domains=2,
    )
    report = await enrich_domains_with_components(
        ["goodco.io", "broken.invalid"],
        fetcher=PartialFailFetcher(),
        llm=StubLLM(),
        search_provider=NoOpSearchProvider(),
        settings=settings,
    )

    assert report.total_domains == 2
    assert report.succeeded == 1
    assert report.failed == 1
    assert report.results[0].domain == "goodco.io"
    assert report.results[0].status == "success"
    assert report.results[1].domain == "broken.invalid"
    assert report.results[1].status == "failed"

    out_json = tmp_path / "output.json"
    out_csv = tmp_path / "output.csv"
    write_json_report(report, out_json)
    write_csv_report(report, out_csv)

    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["total_domains"] == 2
    assert len(loaded["results"]) == 2

    with out_csv.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert rows[0]["domain"] == "goodco.io"
    assert rows[0]["contact_points"] == "hello@goodco.io"
    assert rows[1]["status"] == "failed"
