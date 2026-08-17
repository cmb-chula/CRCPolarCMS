"""About the published polar figure and the 13 precomputed terms."""

import streamlit as st

from crcpolarcms._params import (
    CMS_CMAP,
    FDR_TARGET,
    FIG_SIZE,
    GSEA_PERMUTATIONS,
    GSEA_SEED,
    MIN_GENES_FOR_GSEA,
    PRECOMPUTED_TERMS,
)
from utils.sidebar import render_sidebar

render_sidebar()

st.title("About CRCPolarCMS")
st.markdown(
    "CRCPolarCMS draws one two-panel polar densMAP figure for colorectal CMS subtypes. "
    "The left panel colours samples by subtype. The right panel colours samples by "
    "mean target-gene expression. Enrichment arcs mark angles with NES > 0 and "
    f"FDR ≤ {FDR_TARGET}."
)

st.subheader("What this app is")
st.markdown(
    """
- A visualization front-end for the published tool.
- The recommended way to pick genes and draw the cover figure.
- Version 0.2.0 of CRCPolarCMS. Version 1 is the 2022 Colab notebook.
"""
)
st.subheader("What this app is not")
st.markdown(
    """
- It does not derive subtypes.
- It does not compute the embedding.
- It does not select a gene panel.
- Those steps belong to separate work.
"""
)

st.subheader("Published precomputed terms")
st.markdown("These 13 names are stored in `gsea_custom_genes_103121.pkl`. `adative_immune` is the published spelling.")
st.code("\n".join(PRECOMPUTED_TERMS), language="text")

st.subheader("GSEA gate")
st.markdown(
    f"If fewer than **{MIN_GENES_FOR_GSEA}** genes match the expression table, "
    "the original code skips the angle computation. The app shows that rule. "
    f"A live run uses {GSEA_PERMUTATIONS} permutations and seed {GSEA_SEED}."
)

st.subheader("Figure-style exemption")
st.markdown(
    f"The polar plot keeps the published appearance (figsize {FIG_SIZE}, "
    "matplotlib `bwr`, CMS colours below). App chrome uses a deep violet "
    "sidebar and a pink control accent. The figure surround stays white. "
    "The figure itself is not restyled."
)
st.json(CMS_CMAP)

st.subheader("Citation")
st.markdown(
    "Bhukdee D, Nuwongsri P, Israsena N, Sriswasdi S. Improved delineation of "
    "colorectal cancer molecular subtypes and functional profiles with a 62-gene "
    "panel. *Mol Cancer Res*. 2023;21(3):240-252. "
    "doi:[10.1158/1541-7786.MCR-22-0476](https://doi.org/10.1158/1541-7786.MCR-22-0476)."
)
st.markdown(
    "Data: [figshare 10.6084/m9.figshare.18238505.v2](https://doi.org/10.6084/m9.figshare.18238505.v2) (CC BY 4.0)."
)
