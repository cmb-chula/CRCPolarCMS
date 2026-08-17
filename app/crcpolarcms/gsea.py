"""gseapy API adapters. Science values stay the same. Only names and keys change."""

from __future__ import annotations

import inspect
from typing import Any

import pandas as pd

from crcpolarcms._log import logger
from crcpolarcms._params import GSEA_PERMUTATIONS, GSEA_SEED, GSEA_THREADS

FDR_ALIASES = ("fdr", "FDR q-val", "FDR qval", "fdr_q_val")
NES_ALIASES = ("nes", "NES")
GENES_ALIASES = ("genes", "Lead_genes", "lead_genes", "Lead_Gene")
TERM_ALIASES = ("Term", "term", "Name", "name")


def _first_present(columns: Any, aliases: tuple[str, ...]) -> str | None:
    available = set(columns)
    for name in aliases:
        if name in available:
            return name
    return None


def normalize_res2d(res2d: pd.DataFrame) -> pd.DataFrame:
    """Return a table indexed by term with columns fdr, nes, genes.

    Accepts both gseapy 0.x (index=term, columns fdr/nes/genes) and
    gseapy 1.x (Term column, FDR q-val / NES / Lead_genes).
    """
    df = res2d.copy()
    term_col = _first_present(df.columns, TERM_ALIASES)
    if term_col is not None:
        df = df.set_index(term_col)
    fdr_col = _first_present(df.columns, FDR_ALIASES)
    nes_col = _first_present(df.columns, NES_ALIASES)
    genes_col = _first_present(df.columns, GENES_ALIASES)
    if fdr_col is None or nes_col is None:
        raise KeyError(f"res2d is missing FDR/NES columns: {list(df.columns)}")
    genes = df[genes_col].astype(str) if genes_col is not None else pd.Series("", index=df.index)
    return pd.DataFrame(
        {
            "fdr": pd.to_numeric(df[fdr_col], errors="coerce"),
            "nes": pd.to_numeric(df[nes_col], errors="coerce"),
            "genes": genes,
        },
        index=df.index,
    )


def term_in_res2d(res2d: pd.DataFrame, term: str) -> bool:
    """True when ``term`` is a precomputed (or computed) gene-set name."""
    normalized = normalize_res2d(res2d)
    return term in normalized.index


def res2d_row(res2d: pd.DataFrame, term: str) -> pd.Series:
    """Return the fdr/nes/genes row for ``term``."""
    normalized = normalize_res2d(res2d)
    return normalized.loc[term]


def first_result(gsea_results: dict[Any, Any]) -> Any:
    """Return one prerank result without depending on a hard-coded float key."""
    if not gsea_results:
        raise KeyError("empty GSEA result dict")
    return next(iter(gsea_results.values()))


def gsea_at_angle(gsea_results: dict[Any, Any], angle: float, atol: float = 1e-9) -> Any:
    """Look up a prerank result by angle. Tolerate float-key drift."""
    if angle in gsea_results:
        return gsea_results[angle]
    nearest = None
    best = None
    for key in gsea_results:
        try:
            delta = abs(float(key) - float(angle))
        except (TypeError, ValueError):
            continue
        if best is None or delta < best:
            best = delta
            nearest = key
    if nearest is not None and best is not None and best <= atol:
        return gsea_results[nearest]
    raise KeyError(f"no GSEA result for angle {angle}")


def prerank_kwargs(**base: Any) -> dict[str, Any]:
    """Build gp.prerank kwargs for the installed gseapy version."""
    import gseapy as gp

    params = inspect.signature(gp.prerank).parameters
    kwargs = dict(base)
    if "threads" in params:
        kwargs["threads"] = GSEA_THREADS
    elif "processes" in params:
        kwargs["processes"] = GSEA_THREADS
    if "permutation_num" not in params:
        for alt in ("nperm", "permutation"):
            if alt in params and "permutation_num" in kwargs:
                kwargs[alt] = kwargs.pop("permutation_num")
                break
    return kwargs


def run_prerank(rnk: pd.DataFrame, gene_sets: dict[str, list[str]]) -> Any:
    """Call gseapy.prerank with a 2-column ranking table."""
    import gseapy as gp

    kwargs = prerank_kwargs(
        rnk=rnk,
        gene_sets=gene_sets,
        permutation_num=GSEA_PERMUTATIONS,
        outdir=None,
        seed=GSEA_SEED,
    )
    logger.debug(f"gp.prerank kwargs keys={sorted(kwargs)}")
    return gp.prerank(**kwargs)
