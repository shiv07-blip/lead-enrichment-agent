"""Tests for HTML cleaning, signal extraction, and token budgeting."""

from __future__ import annotations

from lead_enricher.processing.cleaner import clean_html, estimate_tokens, truncate_to_token_budget


def test_clean_html_strips_noise_and_keeps_signals() -> None:
    html = """
    <html>
      <head>
        <title>Acme Corp | Developer Platform</title>
        <meta name="description" content="Acme builds developer infrastructure." />
        <style>.hero { color: red; }</style>
        <script>console.log("ignore-me-script");</script>
      </head>
      <body>
        <div id="onetrust-cookie-banner">Accept all cookies</div>
        <nav>
          <a href="/about">About</a>
          <a href="/pricing">Pricing</a>
          <a href="mailto:sales@acme.dev?subject=Demo">Sales</a>
        </nav>
        <main>
          <h1>Build faster APIs</h1>
          <p>Acme provides managed API gateways and observability for engineering teams.</p>
          <svg><path d="M0 0 L10 10" /></svg>
          <div style="display: none">hidden-secret-text</div>
          <p>
            Co-founder Jane Doe
            <a href="https://in.linkedin.com/in/janedoe-acme/?trk=public_profile">LinkedIn</a>
          </p>
          <p>Reach support at support@acme.dev or ignore fake@example.com and logo@2x.png.</p>
        </main>
      </body>
    </html>
    """
    cleaned = clean_html(html, "https://acme.dev", max_tokens=2000)

    assert cleaned.title == "Acme Corp | Developer Platform"
    assert "ignore-me-script" not in cleaned.markdown
    assert "Accept all cookies" not in cleaned.markdown
    assert "hidden-secret-text" not in cleaned.markdown
    assert "Build faster APIs" in cleaned.markdown
    assert cleaned.emails == ["sales@acme.dev", "support@acme.dev"]
    assert cleaned.linkedin_urls == ["https://www.linkedin.com/in/janedoe-acme"]
    assert "https://acme.dev/about" in cleaned.links
    assert "https://acme.dev/pricing" in cleaned.links


def test_truncate_to_token_budget_respects_limit() -> None:
    text = "\n\n".join(f"Paragraph {i}: " + ("word " * 80) for i in range(20))
    truncated = truncate_to_token_budget(text, max_tokens=200)
    assert estimate_tokens(truncated) <= 220
    assert "[truncated to fit token budget]" in truncated
