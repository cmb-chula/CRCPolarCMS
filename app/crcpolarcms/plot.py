"""Directional GSEA polar figure. Appearance matches the 2023 MCR cover."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import StandardScaler

from crcpolarcms._log import logger
from crcpolarcms._params import (
    CMS_CMAP,
    CMS_SCATTER_SIZE,
    ENRICHED_ARC_LINEWIDTH,
    ENRICHED_ARC_RADIUS,
    EXPRESSION_ALPHA,
    EXPRESSION_CMAP,
    EXPRESSION_SCATTER_SIZE,
    EXPRESSION_VMAX,
    EXPRESSION_VMIN,
    FDR_TARGET,
    FIG_DPI,
    FIG_SIZE,
    MIN_GENES_FOR_GSEA,
    SINGLE_ANGLE_HALFWIDTH,
)
from crcpolarcms.data import load_biomart, load_correlation, load_expression, load_gsea_pickle
from crcpolarcms.gsea import first_result, gsea_at_angle, res2d_row, run_prerank, term_in_res2d


class bcolors:
    """ANSI colours from the original script. Defined before use."""

    HEADER = "\033[95m"
    OKBLUE = "\033[94m"
    OKGREEN = "\033[92m"
    WARNING = "\033[91m"
    FAIL = "\033[91m"
    ENDC = "\033[0m"
    BOLD = "\033[1m"
    UNDERLINE = "\033[4m"


def bwr_cmap():
    """Return the bwr colormap on matplotlib 3.7+ and older 3.x."""
    try:
        from matplotlib import colormaps

        return colormaps[EXPRESSION_CMAP]
    except (AttributeError, TypeError, KeyError):
        return plt.get_cmap(EXPRESSION_CMAP)


def _resolve_target_genes(df: pd.DataFrame, entrez_to_symbol: dict[str, str], target_genes: list[str]) -> list[str]:
    """Keep entrez columns whose symbol is in the requested list. Original filter."""
    wanted = set(target_genes)
    return [x for x in df.columns if x in entrez_to_symbol and entrez_to_symbol[x] in wanted]


@dataclass(frozen=True)
class DirectionalInputs:
    """Resolved inputs for one polar figure. Branch names are part of the contract."""

    term: str
    target_genes: list[str]
    gsea_results: dict[Any, Any] | None
    branch: str
    warning: str | None


def plot_directional_gsea(
    gsea: dict[Any, Any] | None,
    term: str,
    target_genes: list[str],
    fdr: float = FDR_TARGET,
    linewidth: float = ENRICHED_ARC_LINEWIDTH,
    display: bool = False,
    df: pd.DataFrame | None = None,
    correlation: pd.DataFrame | None = None,
    save_path: str | Path | None = None,
    return_fig: bool = False,
):
    """Draw two polar panels: CMS colours (left) and target-gene mean (right).

    When ``return_fig`` is True, the matplotlib Figure is returned and is not
    closed. Notebook callers keep ``display=True`` (the published default on
    ``directional_gsea``). The CLI keeps ``display=False`` and writes ``save_path``.
    """
    if df is None:
        df = load_expression()
    if gsea is not None and correlation is None:
        correlation = load_correlation()

    if display:
        entrez_to_symbol, _symbol_to_entrez = load_biomart()
        logger.info(str([entrez_to_symbol[x] for x in target_genes if x in entrez_to_symbol]))

    fig = plt.figure(figsize=FIG_SIZE)
    plt.subplot(1, 2, 1, polar=True)

    for cms in CMS_CMAP:
        plt.scatter(
            df.loc[df["new_cms"] == cms, "densMAP_62_angle"],
            df.loc[df["new_cms"] == cms, "densMAP_62_radius"],
            c=CMS_CMAP[cms],
            s=CMS_SCATTER_SIZE,
            label=cms,
        )

    plt.legend(markerscale=2)
    index = 0

    if gsea is not None:
        while index < correlation.shape[1]:
            angle = correlation.columns.values[index]
            row = res2d_row(gsea_at_angle(gsea, angle).res2d, term)
            if row["fdr"] <= fdr and row["nes"] > 0:
                angles = [angle]
                end = index + 1
                while end < correlation.shape[1]:
                    next_angle = correlation.columns.values[end]
                    next_row = res2d_row(gsea_at_angle(gsea, next_angle).res2d, term)
                    if next_row["fdr"] <= fdr and next_row["nes"] > 0:
                        angles.append(next_angle)
                        end += 1
                    else:
                        break
                if len(angles) == 1:
                    plt.plot(
                        [angles[0] - SINGLE_ANGLE_HALFWIDTH, angles[0] + SINGLE_ANGLE_HALFWIDTH],
                        [ENRICHED_ARC_RADIUS, ENRICHED_ARC_RADIUS],
                        linewidth=linewidth,
                        c="tab:blue",
                    )
                else:
                    plt.plot(angles, [ENRICHED_ARC_RADIUS] * len(angles), linewidth=linewidth, c="tab:blue")
                index = end
            else:
                index += 1

    plt.title(term)
    plt.subplot(1, 2, 2, polar=True)

    genes = target_genes
    mean = df[genes].mean(axis=1).to_numpy().reshape([-1, 1])
    values = StandardScaler().fit_transform(mean)
    cm = bwr_cmap()
    plt.scatter(
        df["densMAP_62_angle"],
        df["densMAP_62_radius"],
        c=values,
        cmap=cm,
        vmin=EXPRESSION_VMIN,
        vmax=EXPRESSION_VMAX,
        alpha=EXPRESSION_ALPHA,
        s=EXPRESSION_SCATTER_SIZE,
    )
    plt.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
        logger.info(f"wrote figure {out} ({out.stat().st_size} bytes)")

    if return_fig:
        return fig
    if display:
        plt.show()
    else:
        plt.close(fig)
    return None


SHORT_PATH_WARNING = (
    "The number of matched genes is less than 15. "
    "The GSEA angle will not be computed. The right panel still shows expression."
)


def resolve_directional_inputs(
    term: str,
    target_genes: list[str],
    df: pd.DataFrame | None = None,
    correlation: pd.DataFrame | None = None,
    entrez_to_symbol: dict[str, str] | None = None,
    gsea_results: dict[Any, Any] | None = None,
    compute_gsea: bool = True,
) -> DirectionalInputs:
    """Resolve the three published branches without drawing.

    Branch order matches the original script:
    1. precomputed term in the pickle
    2. fewer than 15 genes (scatter only, no GSEA)
    3. compute prerank at every correlation angle
    """
    if df is None:
        df = load_expression()
    if correlation is None:
        correlation = load_correlation()
    if entrez_to_symbol is None:
        entrez_to_symbol, _symbol_to_entrez = load_biomart()

    if gsea_results is None and compute_gsea:
        gsea_results = load_gsea_pickle()

    if gsea_results is not None and term_in_res2d(first_result(gsea_results).res2d, term):
        logger.info(term)
        logger.info(f"Given term ({term}) is in precompute geneset. Using precompute data.")
        lead = res2d_row(first_result(gsea_results).res2d, term)["genes"]
        return DirectionalInputs(
            term=term,
            target_genes=str(lead).split(";"),
            gsea_results=gsea_results,
            branch="precomputed",
            warning=None,
        )

    if len(target_genes) < MIN_GENES_FOR_GSEA:
        logger.warning(f"{bcolors.WARNING}WARNING: {SHORT_PATH_WARNING} {bcolors.ENDC}")
        return DirectionalInputs(
            term=term,
            target_genes=_resolve_target_genes(df, entrez_to_symbol, target_genes),
            gsea_results=None,
            branch="short",
            warning=SHORT_PATH_WARNING,
        )

    logger.info(f"Compute {term}")
    resolved = _resolve_target_genes(df, entrez_to_symbol, target_genes)
    gsea_genesets = {term: resolved}
    computed: dict[Any, Any] = {}
    for angle in correlation.columns.values:
        temp = pd.concat(
            [
                pd.DataFrame(correlation.index.values, index=correlation.index),
                correlation[angle],
            ],
            axis=1,
        )
        computed[angle] = run_prerank(temp, gsea_genesets)
    return DirectionalInputs(
        term=term,
        target_genes=resolved,
        gsea_results=computed,
        branch="prerank",
        warning=None,
    )


def directional_gsea(
    term: str,
    target_genes: list[str],
    fdr: float = FDR_TARGET,
    linewidth: float = ENRICHED_ARC_LINEWIDTH,
    display: bool = True,
    df: pd.DataFrame | None = None,
    correlation: pd.DataFrame | None = None,
    entrez_to_symbol: dict[str, str] | None = None,
    gsea_results: dict[Any, Any] | None = None,
    save_path: str | Path | None = None,
    compute_gsea: bool = True,
    return_fig: bool = False,
):
    """Reproduce the published polarCMS figure for one term.

    This is the published callable. Defaults match the 2022 notebook
    (``display=True``). Pass ``return_fig=True`` to keep the Figure for an app.
    Pass ``display=False`` and ``save_path`` for the CLI.

    Branch order matches the original script:
    1. precomputed term in the pickle
    2. fewer than 15 genes (scatter only, no GSEA)
    3. compute prerank at every correlation angle
    """
    if df is None:
        df = load_expression()
    if correlation is None:
        correlation = load_correlation()
    if entrez_to_symbol is None:
        entrez_to_symbol, _symbol_to_entrez = load_biomart()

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
        fdr=fdr,
        linewidth=linewidth,
        display=display and not return_fig,
        df=df,
        correlation=correlation,
        save_path=save_path,
        return_fig=return_fig,
    )
    if return_fig:
        return fig
    return save_path
