"""Tests for the LangGraph multi-step enrichment workflow and resilience."""

from __future__ import annotations

from typing import Any

from lead_enricher.agent.workflow import LeadEnrichmentAgent
from lead_enricher.config import Settings
from lead_enricher.llm.pricing import CostTracker
from lead_enricher.schemas import AgentAction, LeadershipMember, LeadIntelligence, PageDocument
from lead_enricher.search.base import SearchResult


class FakeFetcher:
    def __init__(self, pages: dict[str, PageDocument]) -> None:
        self._pages = pages
        self.requested: list[str] = []

    async def fetch(self, url: str) -> PageDocument:
        self.requested.append(url)
        if url in self._pages:
            return self._pages[url]
        return PageDocument(
            url=url,
            final_url=url,
            status_code=404,
            warning=f"HTTP 404 (not found): {url}",
        )


class FakeSearchProvider:
    def __init__(self, results: list[SearchResult], provider_name: str = "duckduckgo") -> None:
        self._results = results
        self._name = provider_name
        self.queries: list[str] = []

    @property
    def name(self) -> str:
        return self._name

    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        _ = max_results
        self.queries.append(query)
        return self._results


class FakeLLM:
    def __init__(self, actions: list[AgentAction], extracted: LeadIntelligence) -> None:
        self._actions = list(actions)
        self._extracted = extracted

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
        cost_tracker.record(prompt_tokens=400, completion_tokens=100)
        if response_model is AgentAction:
            if self._actions:
                return self._actions.pop(0)
            return AgentAction(action="extract_final", reason="Done.")
        return self._extracted


async def test_workflow_crawls_subpage_searches_linkedin_and_strips_hallucinations() -> None:
    pages = {
        "https://acme.dev": PageDocument(
            url="https://acme.dev",
            final_url="https://acme.dev",
            status_code=200,
            title="Acme Dev | Cloud APIs",
            markdown="Acme Dev builds API testing software for developers.",
            token_estimate=20,
            discovered_links=["https://acme.dev/about", "https://acme.dev/contact"],
        ),
        "https://acme.dev/about": PageDocument(
            url="https://acme.dev/about",
            final_url="https://acme.dev/about",
            status_code=200,
            title="About Acme",
            markdown="Founded by Alice Smith (CEO) and Bob Jones (CTO).",
            token_estimate=20,
            emails_found=["contact@acme.dev"],
        ),
    }
    search_results = [
        SearchResult(
            title="Alice Smith - CEO at Acme Dev | LinkedIn",
            url="https://www.linkedin.com/in/alice-smith-acme",
            snippet="Co-Founder & CEO at Acme Dev",
        )
    ]
    extracted = LeadIntelligence(
        company_overview="Acme Dev builds API testing and workflow tools for software teams. It streamlines API lifecycle management across organizations.",
        target_audience_icp="Backend developers and API engineering teams",
        contact_points=[],
        key_leadership=[
            LeadershipMember(
                name="Alice Smith",
                role="CEO",
                linkedin_url="https://www.linkedin.com/in/alice-smith-acme",
                source="external_search",
            ),
            LeadershipMember(
                name="Bob Jones",
                role="CTO",
                # Hallucinated URL not present in crawled pages or search results
                linkedin_url="https://www.linkedin.com/in/fake-unverified-bob",
                source="website",
            ),
        ],
        data_confidence_score=0.98,
    )

    fetcher = FakeFetcher(pages)
    search = FakeSearchProvider(search_results)
    llm = FakeLLM(
        actions=[
            AgentAction(
                action="visit_subpage",
                target_url="https://acme.dev/about",
                reason="Get team and company details",
            ),
            AgentAction(action="extract_final", reason="Ready"),
        ],
        extracted=extracted,
    )
    settings = Settings(gemini_api_key="test", max_subpages_per_domain=3, max_agent_steps=5)

    agent = LeadEnrichmentAgent(fetcher=fetcher, llm=llm, search_provider=search, settings=settings)
    result = await agent.enrich_domain("acme.dev")

    assert result.status == "success"
    assert result.data is not None
    # Deterministic cleaner email merged even though LLM left contact_points empty
    assert result.data.contact_points == ["contact@acme.dev"]
    # Safeguard ran external search since website lacked LinkedIn URLs
    assert len(result.external_searches_run) >= 1
    by_name = {m.name: m for m in result.data.key_leadership}
    assert by_name["Alice Smith"].linkedin_url == "https://www.linkedin.com/in/alice-smith-acme"
    # Hallucinated URL stripped
    assert by_name["Bob Jones"].linkedin_url is None
    assert result.cost.total_tokens > 0


async def test_workflow_handles_blocked_homepage_gracefully() -> None:
    pages = {
        "https://blocked.example": PageDocument(
            url="https://blocked.example",
            final_url="https://blocked.example",
            status_code=403,
            warning="Bot/access restriction detected (HTTP 403)",
        )
    }
    fetcher = FakeFetcher(pages)
    search = FakeSearchProvider([], provider_name="none")
    llm = FakeLLM(
        actions=[],
        extracted=LeadIntelligence(
            company_overview="Placeholder overview sentence one. Placeholder sentence two.",
            target_audience_icp="Developers",
            data_confidence_score=0.5,
        ),
    )
    settings = Settings(gemini_api_key="test", search_provider="none")
    agent = LeadEnrichmentAgent(fetcher=fetcher, llm=llm, search_provider=search, settings=settings)
    result = await agent.enrich_domain("blocked.example")

    assert result.status == "failed"
    assert result.data is None
    assert result.error is not None
    assert any("403" in w for w in result.warnings)
