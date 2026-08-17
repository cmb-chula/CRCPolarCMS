"""CRCPolarCMS v2 — gene-selection polar densMAP app."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="CRCPolarCMS",
    page_icon=":large_blue_circle:",
    layout="wide",
    initial_sidebar_state="expanded",
)

from crcpolarcms._params import GSEA_PERMUTATIONS, MIN_GENES_FOR_GSEA, PRECOMPUTED_TERMS
from utils.data_loader import cache_ready, download_figshare, load_bundle, precomputed_terms
from utils.genes import decode_upload, map_requested, merge_gene_sources
from utils.plotting import render_polar
from utils.sidebar import render_sidebar

render_sidebar()

MODE_PRECOMPUTED = "Precomputed term (fast — recommended)"
MODE_CUSTOM = "Custom gene list"


@st.cache_data(show_spinner="Drawing the polar figure…")
def _cached_precomputed(term: str) -> tuple[bytes, str, str | None]:
    data = load_bundle()
    png_bytes, resolved = render_polar(
        term,
        [],
        df=data.expression,
        correlation=data.correlation,
        entrez_to_symbol=data.entrez_to_symbol,
        gsea_results=data.gsea_results,
        compute_gsea=False,
    )
    return png_bytes, resolved.branch, resolved.warning


@st.cache_data(show_spinner="Drawing the polar figure…")
def _cached_custom(term: str, genes: tuple[str, ...]) -> tuple[bytes, str, str | None]:
    data = load_bundle()
    png_bytes, resolved = render_polar(
        term,
        list(genes),
        df=data.expression,
        correlation=data.correlation,
        entrez_to_symbol=data.entrez_to_symbol,
        gsea_results=None,
        compute_gsea=False,
    )
    return png_bytes, resolved.branch, resolved.warning


@st.cache_data(show_spinner="Running directional GSEA (1000 permutations × every angle)…")
def _cached_prerank(term: str, genes: tuple[str, ...]) -> tuple[bytes, str, str | None]:
    data = load_bundle()
    png_bytes, resolved = render_polar(
        term,
        list(genes),
        df=data.expression,
        correlation=data.correlation,
        entrez_to_symbol=data.entrez_to_symbol,
        gsea_results=None,
        compute_gsea=True,
    )
    return png_bytes, resolved.branch, resolved.warning


def _store_figure(png: bytes, branch: str, warning: str | None, term: str) -> None:
    st.session_state["figure_png"] = png
    st.session_state["figure_branch"] = branch
    st.session_state["figure_warning"] = warning
    st.session_state["figure_term"] = term


st.title("CRCPolarCMS")
st.markdown(
    "Interactive polar densMAP for colorectal CMS subtypes. "
    "**Bhukdee D, Nuwongsri P, Israsena N, Sriswasdi S.** "
    "Improved delineation of colorectal cancer molecular subtypes and functional "
    "profiles with a 62-gene panel. *Mol Cancer Res* 2023;21(3):240–252. "
    "DOI [10.1158/1541-7786.MCR-22-0476](https://doi.org/10.1158/1541-7786.MCR-22-0476)."
)
st.caption("Version 0.2.0 — Streamlit front-end. The published figure appearance is unchanged.")

if not cache_ready():
    st.warning(
        "The four public figshare files are not in the cache yet "
        "(CRCPOLAR_DATA_DIR, default `~/.cache/crcpolarcms`). "
        "Download is about 200 MB (CC BY 4.0)."
    )
    if st.button("Download figshare data", type="primary"):
        with st.spinner("Downloading and verifying md5…"):
            results = download_figshare()
        st.success("Fetch complete: " + ", ".join(f"{k}={v}" for k, v in results.items()))
        st.rerun()
    st.stop()

bundle = load_bundle()
st.caption(
    f"Loaded tables: n_samples={bundle.n_samples}, "
    f"mapped_gene_columns={bundle.n_expression_columns}, "
    f"angles={bundle.n_angles}, symbols={len(bundle.symbols)}."
)

mode = st.radio(
    "How do you want to select genes?",
    (MODE_PRECOMPUTED, MODE_CUSTOM),
    index=0,
    help="The 13 published terms skip live GSEA. A custom list of 15 or more genes runs prerank at every angle.",
)

if mode == MODE_PRECOMPUTED:
    st.subheader("Published terms")
    st.info("These 13 terms are stored in the figshare pickle. They need no live GSEA run and render in seconds.")
    term_name = st.selectbox("Term", list(precomputed_terms()), index=0)
    png, branch, warning = _cached_precomputed(term_name)
    _store_figure(png, branch, warning, term_name)
else:
    st.subheader("Custom gene list")
    st.markdown(
        "Use any mix of search, paste, and file upload. Unmatched symbols are listed. They are not dropped in silence."
    )
    selected = st.multiselect(
        "Search gene symbols",
        options=list(bundle.symbols),
        default=[],
        help="Type to filter. Symbols come from the biomart map onto expression columns.",
    )
    pasted = st.text_area(
        "Paste a list (newline, comma, or semicolon)",
        height=120,
        placeholder="AXIN2\nEPB41L5\nBMP7",
    )
    uploaded = st.file_uploader("Upload a target_genes.txt file", type=["txt", "tsv", "csv"])
    uploaded_text = decode_upload(uploaded.getvalue() if uploaded is not None else None)
    custom_term = st.text_input("Figure title / term name", value="custom")
    requested = merge_gene_sources(selected, pasted, uploaded_text)
    mapping = map_requested(
        requested,
        bundle.entrez_to_symbol,
        bundle.expression.columns,
        bundle.symbol_to_entrez,
    )
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Requested", mapping.n_matched + mapping.n_unmatched)
    col_b.metric("Matched", mapping.n_matched)
    col_c.metric("Unmatched", mapping.n_unmatched)

    if mapping.remapped:
        st.caption("Case-folded to the biomart symbol: " + ", ".join(f"{src} → {dst}" for src, dst in mapping.remapped))
    if mapping.unmatched:
        st.error("Unmatched symbols (not used in the figure): " + ", ".join(mapping.unmatched))
    if mapping.matched_symbols:
        with st.expander("Matched gene-symbol → entrez", expanded=False):
            st.dataframe(
                pd.DataFrame(
                    {
                        "symbol": list(mapping.matched_symbols),
                        "entrez": list(mapping.matched_entrez),
                    }
                ),
                hide_index=True,
                width="stretch",
            )

    term_name = custom_term.strip() or "custom"
    n_matched = mapping.n_matched
    if term_name in PRECOMPUTED_TERMS:
        st.error(
            f"`{term_name}` is a published precomputed term. Rename the custom term, or switch to the precomputed path."
        )
    elif n_matched == 0:
        st.warning("Match at least one gene symbol before you draw the figure.")
    elif n_matched < MIN_GENES_FOR_GSEA:
        st.warning(
            f"Matched genes: {n_matched} (need {MIN_GENES_FOR_GSEA} for GSEA). "
            "The published rule skips angle computation. "
            "The right panel will still show mean expression of the matched genes. "
            "No prerank run will start."
        )
        if st.button("Draw expression overlay (no GSEA)", type="primary"):
            png, branch, warning = _cached_custom(term_name, mapping.matched_symbols)
            _store_figure(png, branch, warning, term_name)
    else:
        st.warning(
            f"Matched genes: {n_matched}. A live GSEA run uses "
            f"{GSEA_PERMUTATIONS} permutations at each of {bundle.n_angles} angles. "
            "This is slow. Prefer a precomputed term unless you need a new gene set."
        )
        if st.button("Run GSEA and draw the figure", type="primary"):
            png, branch, warning = _cached_prerank(term_name, mapping.matched_symbols)
            _store_figure(png, branch, warning, term_name)

if st.session_state.get("figure_png"):
    st.divider()
    st.subheader("Polar densMAP")
    term_name = st.session_state.get("figure_term", "")
    branch = st.session_state.get("figure_branch", "")
    warning = st.session_state.get("figure_warning")
    if branch == "precomputed":
        st.success(f"Branch: precomputed term `{term_name}`. Leading-edge genes come from the pickle.")
    elif branch == "short":
        st.warning(warning or "Fewer than 15 matched genes. GSEA angles were skipped.")
    elif branch == "prerank":
        st.info("Branch: live directional GSEA (prerank at every angle).")
    st.image(st.session_state["figure_png"], caption=f"CRCPolarCMS — {term_name}", width="stretch")
    st.download_button(
        "Download PNG",
        data=st.session_state["figure_png"],
        file_name=f"crcpolarcms_{term_name}.png",
        mime="image/png",
        type="primary",
    )

st.divider()
st.markdown(
    "Data: figshare DOI [10.6084/m9.figshare.18238505.v2](https://doi.org/10.6084/m9.figshare.18238505.v2), "
    "CC BY 4.0. Code: [cmb-chula/CRCPolarCMS](https://github.com/cmb-chula/CRCPolarCMS). "
    "The Colab notebook path still works; see **Upgrade**."
)
