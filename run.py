#!/usr/bin/env python3
"""Convenience entry point to run the lead enrichment pipeline locally."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lead_enricher.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
