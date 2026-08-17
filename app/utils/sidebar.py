"""Shared sidebar and global CSS. Call from every page."""

import streamlit as st

from utils.styling import ACCENT, ON_SIDEBAR, chrome_css


def render_sidebar() -> None:
    """Inject global CSS and the persistent sidebar."""
    st.markdown(chrome_css(), unsafe_allow_html=True)
    with st.sidebar:
        st.markdown("## CRCPolarCMS")
        st.markdown(
            "Pick genes or a published term. The app draws the polar densMAP "
            "figure from Bhukdee et al., *Mol Cancer Res* 2023 (March cover)."
        )
        st.caption("Visualization only. This app does not derive subtypes.")
        st.divider()
        st.markdown(
            f'<p style="font-size:12px; line-height:1.6; color:{ON_SIDEBAR};">'
            f'<a href="https://doi.org/10.1158/1541-7786.MCR-22-0476" '
            f'style="color:{ON_SIDEBAR}; text-decoration: underline; '
            f'text-decoration-color: {ACCENT}; text-underline-offset: 3px;">'
            f"Paper DOI</a><br>"
            f'<a href="https://github.com/cmb-chula/CRCPolarCMS" '
            f'style="color:{ON_SIDEBAR}; text-decoration: underline; '
            f'text-decoration-color: {ACCENT}; text-underline-offset: 3px;">'
            f"cmb-chula/CRCPolarCMS</a><br>"
            f'<a href="https://doi.org/10.6084/m9.figshare.18238505.v2" '
            f'style="color:{ON_SIDEBAR}; text-decoration: underline; '
            f'text-decoration-color: {ACCENT}; text-underline-offset: 3px;">'
            f"Figshare data (CC BY 4.0)</a>"
            f"</p>",
            unsafe_allow_html=True,
        )
