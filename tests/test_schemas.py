"""Tests for Pydantic schema validation and field normalization."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from lead_enricher.schemas import LeadershipMember, LeadIntelligence, normalize_linkedin_url


def test_normalize_linkedin_url() -> None:
    assert (
        normalize_linkedin_url("https://in.linkedin.com/in/abhinav-asthana/?originalSubdomain=in")
        == "https://www.linkedin.com/in/abhinav-asthana"
    )
    assert normalize_linkedin_url("https://www.linkedin.com/company/postman-platform") is None
    assert normalize_linkedin_url("not-a-url") is None


def test_lead_intelligence_sanitizes_emails_and_rounds_confidence() -> None:
    model = LeadIntelligence(
        company_overview="Acme builds cloud databases for developers. Teams use it to ship apps quickly.",
        target_audience_icp="Backend and full-stack software engineers",
        contact_points=["MAILTO:Sales@Acme.IO?subject=hi", "sales@acme.io", "invalid-email"],
        key_leadership=[
            LeadershipMember(
                name="  Jane   Doe ",
                role=" Co-Founder & CEO ",
                linkedin_url="linkedin.com/in/jane-doe/",
            )
        ],
        data_confidence_score=0.876,
    )
    assert model.contact_points == ["sales@acme.io"]
    assert model.key_leadership[0].name == "Jane Doe"
    assert model.key_leadership[0].role == "Co-Founder & CEO"
    assert model.key_leadership[0].linkedin_url == "https://www.linkedin.com/in/jane-doe"
    assert model.data_confidence_score == 0.88


def test_confidence_out_of_bounds_raises() -> None:
    with pytest.raises(ValidationError):
        LeadIntelligence(
            company_overview="Acme builds cloud databases for developers. Teams use it to ship apps quickly.",
            target_audience_icp="Developers",
            data_confidence_score=1.5,
        )
