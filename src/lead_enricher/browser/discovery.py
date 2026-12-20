"""Domain normalization and relevant subpage link discovery."""

from __future__ import annotations

from urllib.parse import urlparse, urlunparse

HIGH_VALUE_PATH_SCORES: list[tuple[str, int]] = [
    ("/about", 12),
    ("/company", 12),
    ("/team", 11),
    ("/leadership", 11),
    ("/founders", 11),
    ("/people", 10),
    ("/contact", 10),
    ("/pricing", 9),
    ("/sales", 7),
    ("/enterprise", 7),
    ("/customers", 6),
    ("/careers", 5),
    ("/press", 5),
    ("/newsroom", 5),
    ("/security", 4),
    ("/support", 4),
    ("/privacy", 4),
    ("/legal", 3),
    ("/terms", 3),
]

EXCLUDED_PATH_PREFIXES = (
    "/docs",
    "/documentation",
    "/blog/",
    "/changelog",
    "/login",
    "/signin",
    "/sign-in",
    "/signup",
    "/sign-up",
    "/register",
    "/auth",
    "/oauth",
    "/status",
    "/api/",
    "/cdn-cgi/",
    "/wp-json",
    "/feed",
    "/tag/",
    "/category/",
)

STATIC_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".webp",
    ".ico",
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".mp4",
    ".webm",
    ".mp3",
    ".css",
    ".js",
    ".xml",
    ".json",
    ".woff",
    ".woff2",
)

CANONICAL_FALLBACK_PATHS = (
    "/about",
    "/company",
    "/team",
    "/contact",
    "/pricing",
)


def normalize_domain(raw_domain: str) -> str:
    """Normalize a domain or URL string into a bare lowercase hostname."""
    cleaned = raw_domain.strip().lower()
    if "://" not in cleaned:
        cleaned = f"https://{cleaned}"
    parsed = urlparse(cleaned)
    host = (parsed.netloc or parsed.path.split("/", 1)[0]).strip()
    if ":" in host:
        host = host.split(":", 1)[0]
    return host.removeprefix("www.").strip("/")


def _same_root_domain(host: str, root_domain: str) -> bool:
    host_norm = host.lower().removeprefix("www.")
    return host_norm == root_domain or host_norm.endswith(f".{root_domain}")


def normalize_url(url: str) -> str:
    """Strip fragments and trailing slashes for URL deduplication."""
    parsed = urlparse(url.strip())
    path = parsed.path.rstrip("/") or "/"
    return urlunparse((parsed.scheme.lower(), parsed.netloc.lower(), path, "", "", ""))


def score_subpage_url(url: str, root_domain: str) -> int:
    """Return a positive relevance score for useful company subpages, or 0 to skip."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return 0
    if not _same_root_domain(parsed.netloc, root_domain):
        return 0
    path = (parsed.path or "/").lower().rstrip("/")
    if not path or path == "/":
        return 0
    if parsed.query:
        return 0
    if path.endswith(STATIC_EXTENSIONS):
        return 0
    if any(
        path == prefix.rstrip("/") or path.startswith(prefix) for prefix in EXCLUDED_PATH_PREFIXES
    ):
        return 0
    # Avoid deep nested marketing/article paths
    depth = len([seg for seg in path.split("/") if seg])
    if depth > 3:
        return 0

    best_score = 0
    for keyword, weight in HIGH_VALUE_PATH_SCORES:
        if path == keyword or path == f"{keyword}-us":
            best_score = max(best_score, weight + 3)
        elif path.startswith(f"{keyword}/") or keyword in path:
            best_score = max(best_score, weight)

    if best_score > 0 and parsed.netloc.lower().removeprefix("www.") != root_domain:
        # Prefer apex/www domain over peripheral subdomains (e.g. docs.example.com)
        best_score = max(1, best_score - 4)

    return best_score


def canonical_probe_urls(root_domain: str, base_origin: str | None = None) -> list[str]:
    """Generate common company subpage URLs as fallback candidates."""
    origin = (base_origin or f"https://{root_domain}").rstrip("/")
    return [f"{origin}{path}" for path in CANONICAL_FALLBACK_PATHS]


def discover_relevant_subpages(
    links: list[str],
    root_domain: str,
    base_origin: str | None = None,
    limit: int = 10,
    include_fallbacks: bool = True,
) -> list[str]:
    """Rank and deduplicate same-domain subpages relevant for lead enrichment."""
    scored: dict[str, int] = {}

    # Verified DOM links get a priority boost over guessed canonical fallback paths
    for link in links:
        norm = normalize_url(link)
        score = score_subpage_url(norm, root_domain)
        if score > 0:
            scored[norm] = max(scored.get(norm, 0), score + 20)

    if include_fallbacks and len(scored) < 5:
        for fallback in canonical_probe_urls(root_domain, base_origin):
            norm = normalize_url(fallback)
            if norm not in scored:
                scored[norm] = max(1, score_subpage_url(norm, root_domain))

    ranked = sorted(scored.items(), key=lambda item: (-item[1], len(item[0]), item[0]))
    return [url for url, _ in ranked[:limit]]
