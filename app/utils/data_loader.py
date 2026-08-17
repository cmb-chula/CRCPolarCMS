"""Cached loaders. Fetch uses the crcpolarcms package. No second downloader."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import streamlit as st

from crcpolarcms._params import FIGSHARE_FILES, PRECOMPUTED_TERMS
from crcpolarcms.data import (
    data_files_ok,
    fetch_data,
    load_biomart,
    load_correlation,
    load_expression,
    load_gsea_pickle,
)
from crcpolarcms.genes import available_gene_symbols


@dataclass(frozen=True)
class DataBundle:
    """In-memory tables for one app session. Do not print rows."""

    expression: pd.DataFrame
    correlation: pd.DataFrame
    entrez_to_symbol: dict[str, str]
    symbol_to_entrez: dict[str, str]
    gsea_results: dict
    symbols: tuple[str, ...]
    n_samples: int
    n_expression_columns: int
    n_angles: int


def cache_ready() -> bool:
    """True when the four figshare files are present and match md5."""
    return data_files_ok()


def download_figshare() -> dict[str, str]:
    """Download via crcpolarcms.data.fetch_data. Returns per-file status."""
    return fetch_data()


@st.cache_resource(show_spinner="Loading CRCPolarCMS tables (one-time)…")
def load_bundle() -> DataBundle:
    """Load the four public tables once per process. Shapes only in logs."""
    expression = load_expression()
    correlation = load_correlation()
    entrez_to_symbol, symbol_to_entrez = load_biomart()
    gsea_results = load_gsea_pickle()
    symbols = tuple(available_gene_symbols(expression, entrez_to_symbol))
    gene_cols = [c for c in expression.columns if c in entrez_to_symbol]
    return DataBundle(
        expression=expression,
        correlation=correlation,
        entrez_to_symbol=entrez_to_symbol,
        symbol_to_entrez=symbol_to_entrez,
        gsea_results=gsea_results,
        symbols=symbols,
        n_samples=int(expression.shape[0]),
        n_expression_columns=len(gene_cols),
        n_angles=int(correlation.shape[1]),
    )


def precomputed_terms() -> tuple[str, ...]:
    return PRECOMPUTED_TERMS


def figshare_file_names() -> tuple[str, ...]:
    return tuple(str(spec["name"]) for spec in FIGSHARE_FILES)
