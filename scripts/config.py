"""Shared configuration and path resolution for the ViHoRec dataset-release pipeline.

All scripts read the original crawled files from the existing project ``data``
directory and write reproducible artifacts into ``dataset_release/``.
Paths are resolved relative to this file so the pipeline runs from anywhere.
"""

from __future__ import annotations

import os
from pathlib import Path

# scripts/config.py -> package root is one level up (ViHoRec/).
REPO_ROOT = Path(__file__).resolve().parents[1]

# Original crawled data shipped with the project.
def _find_report_dir() -> Path | None:
    """Locate the private raw crawl, or ``None`` when only the release exists.

    The raw crawl (display names, raw HTML-derived fields) is not public. Only
    ``quality_control.py`` needs it. Every benchmark script runs from the public
    ``release/`` files, so a missing raw crawl must not break imports.
    """
    search_roots = (REPO_ROOT, REPO_ROOT.parent)
    for root in search_roots:
        for cand in root.rglob("data_raw"):
            if (cand / "data_content_based_raw.csv").exists():
                return cand.parent.parent  # .../data/data_raw -> .../Report...-Master
    return None


_REPORT_DIR = _find_report_dir()
RAW_AVAILABLE = _REPORT_DIR is not None
DATA_DIR = (_REPORT_DIR / "data") if RAW_AVAILABLE else (REPO_ROOT / "data")
RAW_DIR = DATA_DIR / "data_raw"
DATASET_DIR = DATA_DIR / "dataset"

# Raw per-site rating files (schema: CustomerName, Address, NameHotel, Rating, Date).
SITE_FILES = {
    "booking": RAW_DIR / "data_booking.csv",
    "traveloka": RAW_DIR / "data_travel.csv",
    "ivivu": RAW_DIR / "data_ivivu.csv",
}

# Merged interaction file with assigned IDs (IDuser, CustomerName, Location, IDhotel, ...).
MERGED_RATING_FILE = RAW_DIR / "data_crawl_rating.csv"
# Outputs of this pipeline (package-local release layout).
OUT_RELEASE = REPO_ROOT / "release"

# Content-based hotel metadata (309 hotels, 11 attributes). The public copy in
# release/content.csv has the same columns as the raw file and is what every
# benchmark script reads when the private crawl is absent.
CONTENT_RAW_FILE = (
    RAW_DIR / "data_content_based_raw.csv"
    if RAW_AVAILABLE and (RAW_DIR / "data_content_based_raw.csv").exists()
    else OUT_RELEASE / "content.csv"
)
OUT_REPORTS = REPO_ROOT / "reports"
OUT_ANNOTATION = REPO_ROOT / "annotation"

for _d in (OUT_RELEASE, OUT_REPORTS, OUT_ANNOTATION):
    _d.mkdir(parents=True, exist_ok=True)


# LaTeX paper directory (holds acl_latex.tex / sn-article.tex + Image/).
# Prefer the workspace paper templates when present so figures land where
# the manuscript actually compiles from.
def _find_paper_dir() -> Path:
    workspace = REPO_ROOT.parent
    # Springer Nature manuscript first when that directory is present.
    for cand in (
        workspace / "SN_ViHoRec",
        workspace / "ViHoRec-SN",
        workspace / "sn-article-template",
        workspace / "ViHoRec-paper",
        workspace / "ViHoRec-Arxiv",
        REPO_ROOT,
    ):
        if (cand / "sn-article.tex").exists() or (cand / "acl_latex.tex").exists() or (cand / "Image").is_dir():
            return cand
    return workspace / "ViHoRec-SN"


PAPER_DIR = _find_paper_dir()
PAPER_IMG_DIR = PAPER_DIR / "Image"
PAPER_IMG_DIR.mkdir(parents=True, exist_ok=True)

# Valid domain ranges used by consistency checks.
RATING_MIN, RATING_MAX = 0.0, 10.0
DATE_MIN, DATE_MAX = "2010-01-01", "2024-12-31"

# Reproducibility.
RANDOM_SEED = 42

# Annotation panel size. Odd, so a majority vote resolves every binary item;
# non-unanimous items still go to a human adjudicator. See annotation/GUIDELINES.md.
N_ANNOTATORS = 3

# HMAC secret for pseudonymisation. Override in production via environment
# variable and keep it OUT of the public release (see anonymize.py / DATASHEET).
DEFAULT_SALT = "vihorec-public-demo-salt-v1"
PSEUDONYM_SALT = os.environ.get("VIHOREC_SALT", DEFAULT_SALT)
