"""LangGraph state-machine agent for multi-step web browsing, search, and extraction."""

from __future__ import annotations

import logging
from typing import Any, Literal, Protocol, TypedDict
from urllib.parse import urlparse

from langgraph.graph import END, START, StateGraph

from lead_enricher.browser.discovery import (
    discover_relevant_subpages,
    normalize_domain,
    normalize_url,
)
from lead_enricher.config import Settings
from lead_enricher.llm.pricing import CostTracker
from lead_enricher.processing.cleaner import estimate_tokens, truncate_to_token_budget
from lead_enricher.schemas import (
    AgentAction,
    DomainEnrichmentResult,
    LeadershipMember,
    LeadIntelligence,
    PageDocument,
    normalize_linkedin_url,
)
from lead_enricher.search.base import SearchProvider, format_search_results

logger = logging.getLogger(__name__)

ROUTER_SYSTEM_PROMPT = """You are an autonomous web research planner for B2B lead enrichment.
Your goal is to collect enough verified evidence to populate:
1. Company Overview (concise 2-sentence summary)
2. Target Audience / ICP
3. Public Contact Points (generic or public emails like contact@, sales@, support@, press@)
4. Key Leadership / Founders (names, roles, and LinkedIn profile URLs)

Rules:
- Prefer visiting discovered on-site subpages (such as /about, /company, /contact, /support, /pricing) before running external leadership searches.
- Pick 'visit_subpage' with one URL from the provided Candidate Subpages list if important info (about/company, team/leadership, contact emails, pricing/ICP) is still missing.
- Pick 'search_leadership' with a concise search query (e.g. '<Company> founders CEO LinkedIn site:linkedin.com/in') if founder names or LinkedIn URLs are not yet verified from the website.
- Pick 'extract_final' once you have solid coverage across overview, ICP, contacts, and leadership, OR when remaining candidates are unlikely to add new facts.
- Never invent URLs; target_url MUST come verbatim from Candidate Subpages."""

EXTRACTION_SYSTEM_PROMPT = """You are a strict B2B company intelligence extraction engine.
Extract structured intelligence grounded ONLY in the provided cleaned web pages and search snippets.

Strict rules:
- company_overview: Write exactly 2 concise, factual sentences summarizing what the company builds and does.
- target_audience_icp: Concise description of who the product is built for (roles, company types, use cases).
- contact_points: Include ONLY real public/generic emails explicitly present in the provided text or detected signals. Never fabricate emails.
- key_leadership: Include ONLY real founders, executives, or key leaders explicitly supported by the provided pages or search snippets. Include a linkedin_url ONLY if that exact linkedin.com/in/... URL appears in the evidence. Set source='external_search' when the person or LinkedIn URL came from search results, otherwise 'website'.
- data_confidence_score: Score from 0.0 to 1.0 reflecting completeness and verification quality (e.g., 0.90+ only when overview, ICP, contact emails, and leadership with LinkedIn URLs are all grounded; 0.65-0.85 if one area like emails or LinkedIn is missing; <0.50 if site access was limited)."""


class FetcherProtocol(Protocol):
    """Minimal interface needed from the browser fetcher for easy testing."""

    async def fetch(self, url: str) -> PageDocument: ...


class LLMProtocol(Protocol):
    """Minimal structured-completion interface needed from the LLM client."""

    @property
    def provider(self) -> str: ...

    @property
    def model(self) -> str: ...

    async def complete_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[Any],
        cost_tracker: CostTracker,
    ) -> Any: ...


class EnrichmentState(TypedDict, total=False):
    """Mutable state passed between LangGraph nodes."""

    domain: str
    company_hint: str
    pages: list[PageDocument]
    visited_urls: list[str]
    candidate_urls: list[str]
    emails: list[str]
    linkedin_urls: list[str]
    search_notes: list[str]
    searches_run: list[str]
    warnings: list[str]
    steps_taken: int
    subpages_visited: int
    pending_action: AgentAction | None
    extracted: LeadIntelligence | None
    fatal_error: str | None


def _dedupe_extend(existing: list[str], incoming: list[str]) -> list[str]:
    seen = set(existing)
    merged = list(existing)
    for item in incoming:
        if item and item not in seen:
            seen.add(item)
            merged.append(item)
    return merged


def _infer_company_name(domain: str, pages: list[PageDocument]) -> str:
    stem = domain.split(".", 1)[0]
    if pages and pages[0].title:
        for sep in ("|", " - ", " — ", ":"):
            if sep in pages[0].title:
                for part in pages[0].title.split(sep):
                    cleaned = part.strip()
                    if stem.lower() in cleaned.lower() and len(cleaned) <= 32:
                        return cleaned
    return stem.capitalize()


class LeadEnrichmentAgent:
    """Orchestrates multi-step crawling, external search, and structured extraction via LangGraph."""

    def __init__(
        self,
        *,
        fetcher: FetcherProtocol,
        llm: LLMProtocol,
        search_provider: SearchProvider,
        settings: Settings,
    ) -> None:
        self._fetcher = fetcher
        self._llm = llm
        self._search = search_provider
        self._settings = settings

    def _build_graph(self, cost_tracker: CostTracker) -> Any:
        graph: StateGraph[EnrichmentState] = StateGraph(EnrichmentState)

        async def fetch_homepage(state: EnrichmentState) -> EnrichmentState:
            domain = state["domain"]
            homepage_url = f"https://{domain}"
            doc = await self._fetcher.fetch(homepage_url)

            warnings = list(state.get("warnings", []))
            if doc.warning:
                warnings.append(doc.warning)

            visited = [normalize_url(homepage_url)]
            if doc.final_url:
                visited = _dedupe_extend(visited, [normalize_url(doc.final_url)])

            pages: list[PageDocument] = [doc] if doc.markdown else []
            parsed_final = urlparse(doc.final_url or homepage_url)
            origin = (
                f"{parsed_final.scheme}://{parsed_final.netloc}"
                if parsed_final.scheme and parsed_final.netloc
                else homepage_url
            )

            candidates = discover_relevant_subpages(
                doc.discovered_links,
                root_domain=domain,
                base_origin=origin,
                limit=10,
                include_fallbacks=True,
            )
            candidates = [u for u in candidates if u not in set(visited)]

            return {
                "pages": pages,
                "visited_urls": visited,
                "candidate_urls": candidates,
                "emails": list(doc.emails_found),
                "linkedin_urls": list(doc.linkedin_urls_found),
                "warnings": warnings,
                "company_hint": _infer_company_name(domain, pages),
                "steps_taken": 0,
                "subpages_visited": 0,
                "searches_run": [],
                "search_notes": [],
            }

        async def router_decide(state: EnrichmentState) -> EnrichmentState:
            steps = state.get("steps_taken", 0)
            subpages = state.get("subpages_visited", 0)
            pages = state.get("pages", [])
            candidates = state.get("candidate_urls", [])
            searches_run = state.get("searches_run", [])
            linkedin_urls = state.get("linkedin_urls", [])
            emails = state.get("emails", [])
            domain = state["domain"]
            company_hint = state.get("company_hint", domain)

            total_context_tokens = sum(p.token_estimate for p in pages)
            search_available = self._search.name != "none"

            # Hard budget guards
            if steps >= self._settings.max_agent_steps:
                return {
                    "pending_action": AgentAction(
                        action="extract_final",
                        reason="Reached max agent step budget.",
                    )
                }

            # If homepage failed completely, try external search once so we can still degrade gracefully
            if not pages and search_available and not searches_run:
                return {
                    "steps_taken": steps + 1,
                    "pending_action": AgentAction(
                        action="search_leadership",
                        search_query=f"{company_hint} ({domain}) company overview founders CEO LinkedIn",
                        reason="Homepage yielded no text; using external search fallback.",
                    ),
                }

            if not pages:
                return {
                    "pending_action": AgentAction(
                        action="extract_final",
                        reason="No crawlable pages or search fallback remaining.",
                    )
                }

            # Enforce subpage & context caps
            can_visit = (
                subpages < self._settings.max_subpages_per_domain
                and bool(candidates)
                and total_context_tokens < self._settings.max_context_tokens
            )
            can_search = search_available and len(searches_run) < 2

            if not can_visit and not can_search:
                return {
                    "pending_action": AgentAction(
                        action="extract_final",
                        reason="Crawl and search budgets exhausted.",
                    )
                }

            page_digests = [
                f"- {p.final_url} ({p.token_estimate} tokens, title={p.title!r}):\n"
                f"  {p.markdown[:700].replace(chr(10), ' ')}"
                for p in pages
            ]
            user_prompt = (
                f"Target domain: {domain} (Company: {company_hint})\n"
                f"Steps taken: {steps}/{self._settings.max_agent_steps} | "
                f"Subpages visited: {subpages}/{self._settings.max_subpages_per_domain} | "
                f"Context tokens: {total_context_tokens}/{self._settings.max_context_tokens}\n"
                f"Emails discovered so far: {emails or 'None'}\n"
                f"LinkedIn profiles discovered so far: {linkedin_urls or 'None'}\n"
                f"External searches run so far: {searches_run or 'None'}\n"
                f"External search allowed: {can_search}\n\n"
                f"Visited page summaries:\n" + "\n".join(page_digests) + "\n\n"
                f"Candidate Subpages (allowed={can_visit}):\n"
                + ("\n".join(f"- {u}" for u in candidates[:8]) if can_visit else "None")
            )

            try:
                decision: AgentAction = await self._llm.complete_structured(
                    system_prompt=ROUTER_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    response_model=AgentAction,
                    cost_tracker=cost_tracker,
                )
            except Exception as exc:
                warnings = list(state.get("warnings", []))
                warnings.append(f"Router LLM error ({exc}); proceeding to extraction.")
                return {
                    "warnings": warnings,
                    "pending_action": AgentAction(
                        action="extract_final",
                        reason="Fallback to extraction after router error.",
                    ),
                }

            # Validate and guard the LLM's selected action
            if decision.action == "visit_subpage":
                if not can_visit:
                    decision = AgentAction(action="extract_final", reason="Subpage budget reached.")
                else:
                    chosen = normalize_url(decision.target_url) if decision.target_url else ""
                    if chosen not in candidates:
                        chosen = candidates[0]
                    decision = AgentAction(
                        action="visit_subpage",
                        target_url=chosen,
                        reason=decision.reason,
                    )
            elif decision.action == "search_leadership":
                if not can_search:
                    if can_visit:
                        decision = AgentAction(
                            action="visit_subpage",
                            target_url=candidates[0],
                            reason="Search budget reached; visiting next relevant subpage.",
                        )
                    else:
                        decision = AgentAction(
                            action="extract_final", reason="Search budget reached."
                        )
                else:
                    query = (decision.search_query or "").strip()
                    if not query or query in searches_run:
                        query = f"{company_hint} founders CEO LinkedIn site:linkedin.com/in"
                    decision = AgentAction(
                        action="search_leadership",
                        search_query=query,
                        reason=decision.reason,
                    )

            # Guarantee one leadership LinkedIn lookup if website pages lacked LinkedIn profiles
            if (
                decision.action == "extract_final"
                and can_search
                and not searches_run
                and not linkedin_urls
            ):
                decision = AgentAction(
                    action="search_leadership",
                    search_query=f"{company_hint} ({domain}) founders CEO site:linkedin.com/in",
                    reason="No LinkedIn profiles found on site; running external leadership lookup.",
                )

            target_detail = decision.target_url or decision.search_query or decision.reason
            logger.info(
                "%s | step %d -> %s (%s)",
                domain,
                steps + 1,
                decision.action,
                target_detail,
            )

            return {
                "steps_taken": steps + 1,
                "pending_action": decision,
            }

        async def fetch_subpage(state: EnrichmentState) -> EnrichmentState:
            action = state.get("pending_action")
            target_url = action.target_url if action and action.target_url else ""
            candidates = [u for u in state.get("candidate_urls", []) if u != target_url]
            visited = _dedupe_extend(
                state.get("visited_urls", []), [target_url] if target_url else []
            )

            if not target_url:
                return {"candidate_urls": candidates, "visited_urls": visited}

            doc = await self._fetcher.fetch(target_url)
            warnings = list(state.get("warnings", []))
            if doc.warning:
                warnings.append(doc.warning)

            visited = _dedupe_extend(
                visited, [normalize_url(doc.final_url)] if doc.final_url else []
            )
            pages = list(state.get("pages", []))
            emails = _dedupe_extend(state.get("emails", []), doc.emails_found)
            linkedin_urls = _dedupe_extend(state.get("linkedin_urls", []), doc.linkedin_urls_found)

            if doc.markdown and doc.status_code not in {404, 410}:
                pages.append(doc)
                # Merge any newly discovered high-value subpages (e.g. /company/team)
                new_candidates = discover_relevant_subpages(
                    doc.discovered_links,
                    root_domain=state["domain"],
                    limit=6,
                    include_fallbacks=False,
                )
                visited_set = set(visited)
                for u in new_candidates:
                    if u not in visited_set and u not in candidates:
                        candidates.append(u)

            return {
                "pages": pages,
                "visited_urls": visited,
                "candidate_urls": candidates,
                "emails": emails,
                "linkedin_urls": linkedin_urls,
                "warnings": warnings,
                "subpages_visited": state.get("subpages_visited", 0) + 1,
            }

        async def search_leadership(state: EnrichmentState) -> EnrichmentState:
            action = state.get("pending_action")
            domain = state["domain"]
            company_hint = state.get("company_hint", domain)
            query = (
                action.search_query.strip()
                if action and action.search_query
                else f"{company_hint} founders CEO site:linkedin.com/in"
            )
            results = await self._search.search(query, max_results=6)

            linkedin_hits = [
                norm for item in results if (norm := normalize_linkedin_url(item.url)) is not None
            ]

            # Fallback broader query if site-restricted query yielded zero LinkedIn hits
            searches_run = _dedupe_extend(state.get("searches_run", []), [query])
            search_notes = list(state.get("search_notes", []))
            if results:
                search_notes.append(format_search_results(query, results))

            if not linkedin_hits:
                fallback_q = f"{company_hint} co-founder CEO LinkedIn"
                if fallback_q not in searches_run:
                    fb_results = await self._search.search(fallback_q, max_results=6)
                    searches_run.append(fallback_q)
                    if fb_results:
                        search_notes.append(format_search_results(fallback_q, fb_results))
                        for item in fb_results:
                            norm = normalize_linkedin_url(item.url)
                            if norm and norm not in linkedin_hits:
                                linkedin_hits.append(norm)

            linkedin_urls = _dedupe_extend(state.get("linkedin_urls", []), linkedin_hits)
            warnings = list(state.get("warnings", []))
            if not search_notes and not linkedin_hits:
                warnings.append(f"External search returned no results for query: {query}")

            return {
                "searches_run": searches_run,
                "search_notes": search_notes,
                "linkedin_urls": linkedin_urls,
                "warnings": warnings,
            }

        async def extract_structured(state: EnrichmentState) -> EnrichmentState:
            pages = state.get("pages", [])
            search_notes = state.get("search_notes", [])
            if not pages and not search_notes:
                return {
                    "extracted": None,
                    "fatal_error": "Unable to retrieve website content or external search evidence.",
                }

            domain = state["domain"]
            emails = state.get("emails", [])
            linkedin_urls = state.get("linkedin_urls", [])

            sections: list[str] = [
                f"Target Domain: {domain}",
                f"Directly Detected Emails: {', '.join(emails) if emails else 'None'}",
                f"Directly Detected LinkedIn Profile URLs: {', '.join(linkedin_urls) if linkedin_urls else 'None'}",
            ]

            remaining_tokens = self._settings.max_context_tokens - estimate_tokens(
                "\n".join(sections)
            )
            search_block = "\n\n".join(search_notes)
            if search_block:
                search_budget = min(1800, max(500, remaining_tokens // 4))
                trimmed_search = truncate_to_token_budget(search_block, search_budget)
                remaining_tokens -= estimate_tokens(trimmed_search)
            else:
                trimmed_search = ""

            if pages:
                per_page_budget = max(800, remaining_tokens // len(pages))
                for doc in pages:
                    clipped = truncate_to_token_budget(doc.markdown, per_page_budget)
                    sections.append(f"=== PAGE: {doc.final_url} ===\n{clipped}")

            if trimmed_search:
                sections.append(f"=== EXTERNAL SEARCH RESULTS ===\n{trimmed_search}")

            user_prompt = "\n\n".join(sections)

            try:
                extracted: LeadIntelligence = await self._llm.complete_structured(
                    system_prompt=EXTRACTION_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    response_model=LeadIntelligence,
                    cost_tracker=cost_tracker,
                )
                return {"extracted": extracted}
            except Exception as exc:
                return {"extracted": None, "fatal_error": f"LLM extraction failed: {exc}"}

        async def calibrate_output(state: EnrichmentState) -> EnrichmentState:
            extracted = state.get("extracted")
            if extracted is None:
                return {}

            domain = state["domain"]
            verified_linkedin_set = set(state.get("linkedin_urls", []))
            # Also collect any linkedin.com/in/ URLs present in raw search text or page markdown
            corpus = "\n".join(
                [p.markdown for p in state.get("pages", [])] + state.get("search_notes", [])
            ).lower()

            # Merge domain-specific public emails captured deterministically by cleaner
            merged_emails = list(extracted.contact_points)
            for email in state.get("emails", []):
                if email not in merged_emails and (
                    email.endswith(f"@{domain}")
                    or email.startswith(
                        ("contact@", "sales@", "support@", "hello@", "info@", "press@")
                    )
                ):
                    merged_emails.append(email)

            # Deduplicate leadership and strip any LinkedIn URL not backed by crawled/searched evidence
            deduped_leaders: dict[str, LeadershipMember] = {}
            for member in extracted.key_leadership:
                norm_url = member.linkedin_url
                if (
                    norm_url
                    and norm_url not in verified_linkedin_set
                    and norm_url.lower() not in corpus
                ):
                    norm_url = None
                clean_member = member.model_copy(update={"linkedin_url": norm_url})
                key = clean_member.name.lower()
                existing = deduped_leaders.get(key)
                if existing is None or (
                    existing.linkedin_url is None and clean_member.linkedin_url is not None
                ):
                    deduped_leaders[key] = clean_member

            leaders = list(deduped_leaders.values())

            # Ground confidence score against objective field completeness
            completeness = 0.0
            if len(extracted.company_overview) >= 40:
                completeness += 0.30
            if len(extracted.target_audience_icp) >= 15:
                completeness += 0.25
            if merged_emails:
                completeness += 0.15
            if leaders:
                completeness += 0.15
                if any(m.linkedin_url for m in leaders):
                    completeness += 0.15

            if not state.get("pages"):
                completeness = min(completeness, 0.55)

            calibrated_score = round(
                min(extracted.data_confidence_score, max(0.25, completeness)), 2
            )

            return {
                "extracted": extracted.model_copy(
                    update={
                        "contact_points": merged_emails[:10],
                        "key_leadership": leaders[:8],
                        "data_confidence_score": calibrated_score,
                    }
                )
            }

        def route_next(
            state: EnrichmentState,
        ) -> Literal["fetch_subpage", "search_leadership", "extract_structured"]:
            action = state.get("pending_action")
            if action is None or action.action == "extract_final":
                return "extract_structured"
            if action.action == "visit_subpage":
                return "fetch_subpage"
            return "search_leadership"

        graph.add_node("fetch_homepage", fetch_homepage)
        graph.add_node("router_decide", router_decide)
        graph.add_node("fetch_subpage", fetch_subpage)
        graph.add_node("search_leadership", search_leadership)
        graph.add_node("extract_structured", extract_structured)
        graph.add_node("calibrate_output", calibrate_output)

        graph.add_edge(START, "fetch_homepage")
        graph.add_edge("fetch_homepage", "router_decide")
        graph.add_conditional_edges(
            "router_decide",
            route_next,
            {
                "fetch_subpage": "fetch_subpage",
                "search_leadership": "search_leadership",
                "extract_structured": "extract_structured",
            },
        )
        graph.add_edge("fetch_subpage", "router_decide")
        graph.add_edge("search_leadership", "router_decide")
        graph.add_edge("extract_structured", "calibrate_output")
        graph.add_edge("calibrate_output", END)

        return graph.compile()

    async def enrich_domain(self, raw_domain: str) -> DomainEnrichmentResult:
        """Run the autonomous enrichment graph for one domain, never raising unhandled exceptions."""
        domain = normalize_domain(raw_domain)
        cost_tracker = CostTracker(provider=self._llm.provider, model=self._llm.model)

        if not domain or "." not in domain:
            return DomainEnrichmentResult(
                domain=raw_domain,
                status="failed",
                data=None,
                cost=cost_tracker.to_report(),
                error=f"Invalid domain input: {raw_domain!r}",
            )

        try:
            compiled = self._build_graph(cost_tracker)
            final_state: EnrichmentState = await compiled.ainvoke({"domain": domain})
            extracted = final_state.get("extracted")
            warnings = final_state.get("warnings", [])
            pages_visited = [p.final_url for p in final_state.get("pages", [])]
            searches_run = final_state.get("searches_run", [])
            fatal_error = final_state.get("fatal_error")

            if extracted is None:
                return DomainEnrichmentResult(
                    domain=domain,
                    status="failed",
                    data=None,
                    pages_visited=pages_visited,
                    external_searches_run=searches_run,
                    cost=cost_tracker.to_report(),
                    warnings=warnings,
                    error=fatal_error or "Extraction returned no structured output.",
                )

            status: Literal["success", "partial"] = (
                "success"
                if pages_visited and extracted.data_confidence_score >= 0.65
                else "partial"
            )
            return DomainEnrichmentResult(
                domain=domain,
                status=status,
                data=extracted,
                pages_visited=pages_visited,
                external_searches_run=searches_run,
                cost=cost_tracker.to_report(),
                warnings=warnings,
            )
        except Exception as exc:
            logger.exception("Unhandled error enriching domain %s", domain)
            return DomainEnrichmentResult(
                domain=domain,
                status="failed",
                data=None,
                cost=cost_tracker.to_report(),
                error=f"{type(exc).__name__}: {exc}",
            )
