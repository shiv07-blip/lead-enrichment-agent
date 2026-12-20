"""Typed Pydantic schemas for extraction outputs, agent decisions, and reports."""

from __future__ import annotations

import re
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field, field_validator

EMAIL_RE = re.compile(r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$")
LINKEDIN_PROFILE_RE = re.compile(
    r"^https?://(?:[a-z]{2,3}\.)?linkedin\.com/in/[A-Za-z0-9\-_%]+/?$",
    re.IGNORECASE,
)


def normalize_linkedin_url(url: str | None) -> str | None:
    """Return a clean canonical LinkedIn profile URL, or None if invalid."""
    if not url:
        return None
    cleaned = url.strip().split("?", 1)[0].split("#", 1)[0].rstrip("/")
    if not cleaned.startswith(("http://", "https://")):
        if "linkedin.com/in/" in cleaned.lower():
            cleaned = "https://" + cleaned.lstrip("/")
        else:
            return None
    parsed = urlparse(cleaned)
    host = parsed.netloc.lower()
    if not (host == "linkedin.com" or host.endswith(".linkedin.com")):
        return None
    if not parsed.path.lower().startswith("/in/"):
        return None
    canonical = f"https://www.linkedin.com{parsed.path.rstrip('/')}"
    return canonical if LINKEDIN_PROFILE_RE.match(canonical) else None


class LeadershipMember(BaseModel):
    """A company founder, executive, or key team member."""

    name: str = Field(..., min_length=1, description="Full name of the leader or team member.")
    role: str = Field(..., min_length=1, description="Title or role at the company.")
    linkedin_url: str | None = Field(
        default=None,
        description="Public LinkedIn profile URL (linkedin.com/in/...) if verified.",
    )
    source: Literal["website", "external_search"] = Field(
        default="website",
        description="Where this person or LinkedIn URL was discovered.",
    )

    @field_validator("name", "role", mode="before")
    @classmethod
    def _strip_text(cls, value: object) -> str:
        if not isinstance(value, str):
            return str(value)
        return " ".join(value.split())

    @field_validator("linkedin_url", mode="before")
    @classmethod
    def _clean_linkedin(cls, value: object) -> str | None:
        if value is None or not isinstance(value, str):
            return None
        return normalize_linkedin_url(value)


class LeadIntelligence(BaseModel):
    """Structured intelligence extracted for a single company domain."""

    company_overview: str = Field(
        ...,
        min_length=10,
        description="Concise 2-sentence summary of what the company builds and does.",
    )
    target_audience_icp: str = Field(
        ...,
        min_length=3,
        description="Primary target audience or ideal customer profile.",
    )
    contact_points: list[str] = Field(
        default_factory=list,
        description="Public or generic email addresses found for the company.",
    )
    key_leadership: list[LeadershipMember] = Field(
        default_factory=list,
        description="Founders, executives, or key team members with optional LinkedIn URLs.",
    )
    data_confidence_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Estimated confidence score between 0.0 and 1.0.",
    )

    @field_validator("contact_points", mode="before")
    @classmethod
    def _normalize_emails(cls, value: object) -> list[str]:
        if not isinstance(value, list):
            return []
        seen: set[str] = set()
        cleaned: list[str] = []
        for item in value:
            if not isinstance(item, str):
                continue
            email = item.strip().lower().removeprefix("mailto:").split("?", 1)[0]
            if EMAIL_RE.match(email) and email not in seen:
                seen.add(email)
                cleaned.append(email)
        return cleaned

    @field_validator("data_confidence_score")
    @classmethod
    def _round_score(cls, value: float) -> float:
        return round(max(0.0, min(1.0, float(value))), 2)


class AgentAction(BaseModel):
    """Next navigation or search decision returned by the routing agent."""

    action: Literal["visit_subpage", "search_leadership", "extract_final"] = Field(
        ...,
        description="Next action for the enrichment workflow.",
    )
    target_url: str | None = Field(
        default=None,
        description="Candidate subpage URL to visit when action is 'visit_subpage'.",
    )
    search_query: str | None = Field(
        default=None,
        description="Search query when action is 'search_leadership'.",
    )
    reason: str = Field(
        default="",
        description="Short rationale for selecting this step.",
    )


class PageDocument(BaseModel):
    """Cleaned representation of a single fetched web page."""

    url: str
    final_url: str
    status_code: int | None = None
    title: str = ""
    markdown: str = ""
    token_estimate: int = 0
    emails_found: list[str] = Field(default_factory=list)
    linkedin_urls_found: list[str] = Field(default_factory=list)
    discovered_links: list[str] = Field(default_factory=list)
    fetch_method: Literal["playwright", "httpx"] = "playwright"
    warning: str | None = None


class DomainCostReport(BaseModel):
    """Token consumption and estimated API cost for a domain run."""

    provider: str
    model: str
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    duration_seconds: float = 0.0


class DomainEnrichmentResult(BaseModel):
    """Complete result envelope for one company domain."""

    domain: str
    status: Literal["success", "partial", "failed"]
    data: LeadIntelligence | None = None
    pages_visited: list[str] = Field(default_factory=list)
    external_searches_run: list[str] = Field(default_factory=list)
    cost: DomainCostReport
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None


class BatchRunReport(BaseModel):
    """Top-level report emitted to output.json."""

    generated_at_utc: str
    total_domains: int
    succeeded: int
    partial: int
    failed: int
    total_tokens: int
    total_estimated_cost_usd: float
    results: list[DomainEnrichmentResult]
