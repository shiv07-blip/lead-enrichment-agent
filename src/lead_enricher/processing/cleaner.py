"""Convert raw HTML into compact, token-efficient Markdown for LLM extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import urljoin

from bs4 import BeautifulSoup, Comment, Tag

from lead_enricher.schemas import EMAIL_RE, normalize_linkedin_url

STRIP_TAGS = {
    "script",
    "style",
    "svg",
    "noscript",
    "iframe",
    "canvas",
    "template",
    "object",
    "embed",
    "audio",
    "video",
    "source",
    "picture",
    "map",
    "area",
    "button",
    "input",
    "select",
    "textarea",
    "form",
}

NOISE_CLASS_OR_ID_RE = re.compile(
    r"(cookie|consent|gdpr|onetrust|cybot|intercom|drift|zendesk|hubspot-messages|"
    r"announcement-bar|promo-banner|skip-to-content|sr-only|visually-hidden)",
    re.IGNORECASE,
)

INLINE_EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
LINKEDIN_HREF_RE = re.compile(
    r"https?://(?:[a-z]{2,3}\.)?linkedin\.com/in/[A-Za-z0-9\-_%]+",
    re.IGNORECASE,
)

IGNORED_EMAIL_DOMAINS = {
    "example.com",
    "example.org",
    "domain.com",
    "email.com",
    "sentry.io",
    "sentry-next.wixpress.com",
    "wixpress.com",
    "w3.org",
}

IGNORED_EMAIL_EXTENSIONS = (".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".css", ".js")


@dataclass(slots=True)
class CleanedPage:
    """Structured output of HTML cleaning before LLM ingestion."""

    title: str
    meta_description: str
    markdown: str
    token_estimate: int
    emails: list[str] = field(default_factory=list)
    linkedin_urls: list[str] = field(default_factory=list)
    links: list[str] = field(default_factory=list)


def estimate_tokens(text: str) -> int:
    """Fast heuristic token estimate (~4 characters per token for English/Markdown)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def truncate_to_token_budget(text: str, max_tokens: int) -> str:
    """Truncate text cleanly at paragraph boundaries to stay within max_tokens."""
    if estimate_tokens(text) <= max_tokens:
        return text
    char_budget = max_tokens * 4
    paragraphs = text.split("\n\n")
    kept: list[str] = []
    used = 0
    for para in paragraphs:
        addition = len(para) + (2 if kept else 0)
        if used + addition > char_budget:
            remaining = char_budget - used
            if not kept and remaining > 80:
                kept.append(para[:remaining].rsplit(" ", 1)[0] + "...")
            break
        kept.append(para)
        used += addition
    return "\n\n".join(kept) + "\n\n[truncated to fit token budget]"


def _is_valid_public_email(raw: str) -> str | None:
    email = raw.strip().lower().removeprefix("mailto:").split("?", 1)[0].rstrip(".,;:")
    if not EMAIL_RE.match(email):
        return None
    if email.endswith(IGNORED_EMAIL_EXTENSIONS):
        return None
    domain = email.rsplit("@", 1)[1]
    if domain in IGNORED_EMAIL_DOMAINS or domain.endswith(".local"):
        return None
    return email


def _extract_signals(soup: BeautifulSoup, base_url: str) -> tuple[list[str], list[str], list[str]]:
    """Harvest emails, LinkedIn profile URLs, and absolute links before stripping chrome."""
    emails: list[str] = []
    seen_emails: set[str] = set()
    linkedin_urls: list[str] = []
    seen_linkedin: set[str] = set()
    links: list[str] = []
    seen_links: set[str] = set()

    def add_email(candidate: str) -> None:
        valid = _is_valid_public_email(candidate)
        if valid and valid not in seen_emails:
            seen_emails.add(valid)
            emails.append(valid)

    def add_linkedin(candidate: str) -> None:
        norm = normalize_linkedin_url(candidate)
        if norm and norm not in seen_linkedin:
            seen_linkedin.add(norm)
            linkedin_urls.append(norm)

    for anchor in soup.find_all("a", href=True):
        href_val = anchor.get("href")
        if not isinstance(href_val, str):
            continue
        href = href_val.strip()
        if not href or href.startswith(("#", "javascript:", "tel:")):
            continue
        if href.lower().startswith("mailto:"):
            add_email(href)
            continue
        absolute = urljoin(base_url, href)
        if "linkedin.com/in/" in absolute.lower():
            add_linkedin(absolute)
        if absolute.startswith(("http://", "https://")) and absolute not in seen_links:
            seen_links.add(absolute)
            links.append(absolute)

    full_text = soup.get_text(" ", strip=True)
    for match in INLINE_EMAIL_RE.findall(full_text):
        add_email(match)
    for match in LINKEDIN_HREF_RE.findall(full_text):
        add_linkedin(match)

    return emails, linkedin_urls, links


def _is_hidden_or_noise(tag: Tag) -> bool:
    if not isinstance(tag.attrs, dict):
        return False
    if tag.get("hidden") is not None:
        return True
    aria_hidden = tag.get("aria-hidden")
    if isinstance(aria_hidden, str) and aria_hidden.lower() == "true":
        return True
    style = tag.get("style")
    if isinstance(style, str):
        compact_style = style.replace(" ", "").lower()
        if "display:none" in compact_style or "visibility:hidden" in compact_style:
            return True
    ident_parts: list[str] = []
    tag_id = tag.get("id")
    if isinstance(tag_id, str):
        ident_parts.append(tag_id)
    tag_classes = tag.get("class")
    if isinstance(tag_classes, list):
        ident_parts.extend(str(c) for c in tag_classes)
    elif isinstance(tag_classes, str):
        ident_parts.append(tag_classes)
    ident = " ".join(ident_parts)
    return bool(ident and NOISE_CLASS_OR_ID_RE.search(ident))


def _render_blocks(root: Tag, base_url: str) -> list[str]:
    """Extract clean Markdown blocks from semantic DOM elements."""
    blocks: list[str] = []
    seen_lines: set[str] = set()

    def push(line: str) -> None:
        normalized = " ".join(line.split())
        if len(normalized) < 2:
            return
        if normalized in seen_lines:
            return
        seen_lines.add(normalized)
        blocks.append(normalized)

    target_tags = ["h1", "h2", "h3", "h4", "p", "li", "blockquote", "figcaption", "dt", "dd", "tr"]
    for el in root.find_all(target_tags):
        if not isinstance(el, Tag):
            continue
        # Skip nested block containers already emitted by a child or parent
        if el.name == "li" and el.find(["p", "h1", "h2", "h3", "h4"]):
            continue
        if el.name == "tr":
            cells = [
                " ".join(td.get_text(" ", strip=True).split())
                for td in el.find_all(["th", "td"])
                if isinstance(td, Tag)
            ]
            row_text = " | ".join(c for c in cells if c)
            if row_text:
                push(f"| {row_text} |")
            continue

        text = " ".join(el.get_text(" ", strip=True).split())
        if not text:
            continue

        # Preserve explicit LinkedIn URLs attached to names/roles inside cards
        linked_profiles: list[str] = []
        for a in el.find_all("a", href=True):
            href = a.get("href")
            if isinstance(href, str) and "linkedin.com/in/" in href.lower():
                norm = normalize_linkedin_url(urljoin(base_url, href))
                if norm and norm not in linked_profiles:
                    linked_profiles.append(norm)
        if linked_profiles:
            text = f"{text} ({', '.join(linked_profiles)})"

        if el.name in {"h1", "h2", "h3", "h4"}:
            level = int(el.name[1])
            push(f"{'#' * level} {text}")
        elif el.name == "li":
            push(f"- {text}")
        else:
            push(text)

    if not blocks:
        # Fallback for JS-heavy pages composed purely of nested <div>/<span> nodes
        raw_lines = [
            " ".join(line.split()) for line in root.get_text("\n", strip=True).splitlines()
        ]
        for line in raw_lines:
            if len(line) >= 3:
                push(line)

    return blocks


def clean_html(html: str, base_url: str, max_tokens: int = 3500) -> CleanedPage:
    """Clean raw HTML into token-budgeted Markdown while preserving contact/LinkedIn signals."""
    soup = BeautifulSoup(html, "lxml")

    title = ""
    if soup.title and soup.title.string:
        title = " ".join(soup.title.string.split())

    meta_description = ""
    for attrs in ({"name": "description"}, {"property": "og:description"}):
        meta = soup.find("meta", attrs=attrs)
        if isinstance(meta, Tag):
            content = meta.get("content")
            if isinstance(content, str) and content.strip():
                meta_description = " ".join(content.split())
                break

    # Remove comments and non-content elements first
    for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
        comment.extract()
    for tag in soup.find_all(list(STRIP_TAGS)):
        tag.decompose()

    # Harvest emails, LinkedIn profile links, and same-site links before stripping nav/footer
    emails, linkedin_urls, links = _extract_signals(soup, base_url)

    # Remove hidden elements and cookie/chat widget overlays
    for tag in list(soup.find_all(True)):
        if isinstance(tag, Tag) and tag.attrs is not None and _is_hidden_or_noise(tag):
            tag.decompose()

    # Prefer <main> or <article> when rich; otherwise strip repetitive nav/header/footer chrome
    content_root: Tag | None = None
    main_tag = soup.find("main")
    if isinstance(main_tag, Tag) and len(main_tag.get_text(" ", strip=True)) >= 200:
        content_root = main_tag
    else:
        for chrome in soup.find_all(["nav", "header", "footer", "aside"]):
            if isinstance(chrome, Tag):
                chrome.decompose()
        body_tag = soup.body
        content_root = body_tag if isinstance(body_tag, Tag) else soup

    header_lines: list[str] = []
    if title:
        header_lines.append(f"Title: {title}")
    if meta_description:
        header_lines.append(f"Description: {meta_description}")
    if emails:
        header_lines.append(f"Detected Emails: {', '.join(emails[:10])}")
    if linkedin_urls:
        header_lines.append(f"Detected LinkedIn Profiles: {', '.join(linkedin_urls[:10])}")

    body_blocks = _render_blocks(content_root, base_url)
    sections: list[str] = []
    if header_lines:
        sections.append("\n".join(header_lines))
    if body_blocks:
        sections.append("\n\n".join(body_blocks))

    markdown = truncate_to_token_budget("\n\n".join(sections).strip(), max_tokens)
    return CleanedPage(
        title=title,
        meta_description=meta_description,
        markdown=markdown,
        token_estimate=estimate_tokens(markdown),
        emails=emails,
        linkedin_urls=linkedin_urls,
        links=links,
    )
