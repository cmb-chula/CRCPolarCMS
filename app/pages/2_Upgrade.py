"""What changed from the 2022 Colab notebook."""

from pathlib import Path

import streamlit as st

from utils.sidebar import render_sidebar

render_sidebar()

st.title("Upgrade from the Colab notebook")
st.caption("CRCPolarCMS v2 (0.2.0). Version 1 is the 2022 notebook behind the MCR 2023 paper.")

upgrade = Path(__file__).resolve().parents[1] / "UPGRADE.md"
if upgrade.is_file():
    st.markdown(upgrade.read_text(encoding="utf-8"))
else:
    st.error("UPGRADE.md is missing from the app root.")
