"""Paths via env vars. Data is never relative to this file."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

DATA_DIR = Path(os.environ.get("CRCPOLAR_DATA_DIR", str(Path.home() / ".cache" / "crcpolarcms"))).expanduser()

_OUTPUT_BASE = Path(os.environ.get("CRCPOLAR_OUTPUT_DIR", str(Path.cwd() / "output"))).expanduser()
_RUN_DIR = os.environ.get("CRCPOLAR_RUN_DIR", "")
if _RUN_DIR:
    OUTPUT_DIR = _OUTPUT_BASE / _RUN_DIR
else:
    RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUTPUT_DIR = _OUTPUT_BASE / f"run_{RUN_TIMESTAMP}"

PATH_EXPRESSION = DATA_DIR / "df.csv.gz"
PATH_CORRELATION = DATA_DIR / "directional_pearson_correlation.csv"
PATH_BIOMART = DATA_DIR / "biomart.txt.gz"
PATH_GSEA_PICKLE = DATA_DIR / "gsea_custom_genes_103121.pkl"


def _rebuild_paths() -> None:
    global PATH_EXPRESSION, PATH_CORRELATION, PATH_BIOMART, PATH_GSEA_PICKLE
    PATH_EXPRESSION = DATA_DIR / "df.csv.gz"
    PATH_CORRELATION = DATA_DIR / "directional_pearson_correlation.csv"
    PATH_BIOMART = DATA_DIR / "biomart.txt.gz"
    PATH_GSEA_PICKLE = DATA_DIR / "gsea_custom_genes_103121.pkl"


def ensure_output_dir(subdir: str = "") -> Path:
    """Create and return the timestamped output directory."""
    d = OUTPUT_DIR / subdir if subdir else OUTPUT_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def set_data_dir(path: str | Path) -> None:
    """Runtime override for the figshare cache directory."""
    global DATA_DIR
    DATA_DIR = Path(path).expanduser()
    _rebuild_paths()


def set_output_dir(path: str | Path) -> None:
    """Runtime override. Skips timestamping."""
    global OUTPUT_DIR, _OUTPUT_BASE
    OUTPUT_DIR = Path(path).expanduser()
    _OUTPUT_BASE = OUTPUT_DIR
