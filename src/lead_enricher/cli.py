"""Command-line entry point for the autonomous lead enrichment pipeline."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import cast

from lead_enricher.config import LLMProvider, SearchProviderName, Settings
from lead_enricher.pipeline import enrich_domains, write_csv_report, write_json_report
from lead_enricher.schemas import BatchRunReport

DEFAULT_TEST_DOMAINS = ["postman.com", "supabase.com", "vapi.ai"]


def _load_domains_from_file(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8").strip()
    if path.suffix.lower() == ".json":
        loaded = json.loads(text)
        if not isinstance(loaded, list):
            raise ValueError(f"Expected JSON array of domains in {path}")
        return [str(item).strip() for item in loaded if str(item).strip()]
    return [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def _print_summary(report: BatchRunReport) -> None:
    print("\nLead Enrichment Summary")
    print("=" * 92)
    header = (
        f"{'Domain':<18} {'Status':<9} {'Conf':>5} {'Pages':>5} "
        f"{'Emails':>6} {'Leaders':>7} {'Tokens':>8} {'Cost (USD)':>11} {'Time':>7}"
    )
    print(header)
    print("-" * 92)
    for res in report.results:
        conf = f"{res.data.data_confidence_score:.2f}" if res.data else "0.00"
        emails = len(res.data.contact_points) if res.data else 0
        leaders = len(res.data.key_leadership) if res.data else 0
        print(
            f"{res.domain:<18} {res.status:<9} {conf:>5} {len(res.pages_visited):>5} "
            f"{emails:>6} {leaders:>7} {res.cost.total_tokens:>8} "
            f"${res.cost.estimated_cost_usd:>10.5f} {res.cost.duration_seconds:>6.1f}s"
        )
    print("-" * 92)
    print(
        f"Totals: {report.succeeded} succeeded, {report.partial} partial, {report.failed} failed | "
        f"Tokens: {report.total_tokens} | Estimated Cost: ${report.total_estimated_cost_usd:.5f}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lead-enrich",
        description="Crawl target company domains and extract structured lead intelligence.",
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        default=None,
        help="One or more target company domains (default: postman.com supabase.com vapi.ai).",
    )
    parser.add_argument(
        "--domains-file",
        type=Path,
        default=None,
        help="Optional newline-delimited text file or JSON array file of domains.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("output.json"),
        help="Path for JSON output report (default: output.json).",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=Path("output.csv"),
        help="Path for CSV output report (default: output.csv).",
    )
    parser.add_argument(
        "--provider",
        choices=["gemini", "openai", "anthropic", "groq", "together", "ollama"],
        default=None,
        help="Override LLM_PROVIDER from .env.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override LLM_MODEL from .env.",
    )
    parser.add_argument(
        "--search-provider",
        choices=["duckduckgo", "tavily", "serpapi", "none"],
        default=None,
        help="Override SEARCH_PROVIDER from .env.",
    )
    parser.add_argument(
        "--max-subpages",
        type=int,
        default=None,
        help="Maximum subpages visited per domain.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Maximum agent loop steps per domain.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Number of domains processed concurrently.",
    )
    parser.add_argument(
        "--no-headless",
        action="store_true",
        help="Run Chromium with a visible browser window for debugging.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    if not args.verbose:
        for noisy in ("httpx", "httpx2", "httpcore", "google_genai", "primp", "ddgs"):
            logging.getLogger(noisy).setLevel(logging.WARNING)

    settings = Settings()
    updates: dict[str, object] = {}
    if args.provider is not None:
        updates["llm_provider"] = cast(LLMProvider, args.provider)
    if args.model is not None:
        updates["llm_model"] = args.model
    if args.search_provider is not None:
        updates["search_provider"] = cast(SearchProviderName, args.search_provider)
    if args.max_subpages is not None:
        updates["max_subpages_per_domain"] = args.max_subpages
    if args.max_steps is not None:
        updates["max_agent_steps"] = args.max_steps
    if args.concurrency is not None:
        updates["max_concurrent_domains"] = args.concurrency
    if args.no_headless:
        updates["headless"] = False

    if updates:
        settings = settings.model_copy(update=updates)

    domains: list[str] = []
    if args.domains_file is not None:
        domains.extend(_load_domains_from_file(args.domains_file))
    if args.domains is not None:
        domains.extend(args.domains)
    if not domains:
        domains = list(DEFAULT_TEST_DOMAINS)

    try:
        report = asyncio.run(enrich_domains(domains, settings))
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    write_json_report(report, args.out_json)
    write_csv_report(report, args.out_csv)
    _print_summary(report)
    print(f"\nSaved JSON report -> {args.out_json.resolve()}")
    print(f"Saved CSV report  -> {args.out_csv.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
