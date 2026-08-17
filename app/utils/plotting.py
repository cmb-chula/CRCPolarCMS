"""Thin wrapper around crcpolarcms.plot. Do not reimplement the figure."""

from __future__ import annotations

import io
import os
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt

from crcpolarcms.plot import DirectionalInputs, plot_directional_gsea, resolve_directional_inputs


def figure_to_png_bytes(fig) -> bytes:
    """Serialize a matplotlib Figure to PNG bytes."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    return buf.getvalue()


def render_polar(
    term: str,
    target_genes: list[str],
    *,
    df,
    correlation,
    entrez_to_symbol: dict[str, str],
    gsea_results: dict[Any, Any] | None,
    compute_gsea: bool,
) -> tuple[bytes, DirectionalInputs]:
    """Resolve the published branch, draw the cover figure, return PNG bytes."""
    resolved = resolve_directional_inputs(
        term,
        target_genes,
        df=df,
        correlation=correlation,
        entrez_to_symbol=entrez_to_symbol,
        gsea_results=gsea_results,
        compute_gsea=compute_gsea,
    )
    fig = plot_directional_gsea(
        resolved.gsea_results,
        resolved.term,
        resolved.target_genes,
        df=df,
        correlation=correlation,
        display=False,
        return_fig=True,
    )
    png = figure_to_png_bytes(fig)
    plt.close(fig)
    return png, resolved
