"""App chrome. The polar figure itself is exempt from this palette.

Token names are surfaces, not brands. Values:

- SIDEBAR ``#502B80`` — MUIC Color Identity, "MUIC : Violet", RGB 80, 43, 128.
  Source: https://muic.mahidol.ac.th/file/Corporate_Identity/Colde_Color_MUIC.pdf
- ACCENT ``#DB5F8E`` — Chulalongkorn Identity Guidelines Book, Pantone 7424U HTML hex.
  Source: https://www.chula.ac.th/wp-content/uploads/2020/06/Chula-Identity-Guidelines-Book.pdf

Do not apply these tokens to the polar plot, to a panel behind it, or to
chips next to it. CMS2_2 ``#9467bd`` and CMS4_1 ``#e377c2`` stay figure-only.
"""

# Neutral names. Chrome only.
INK = "#1C1917"
SURFACE = "#FFFFFF"
MUTED = "#57534E"
ACCENT = "#DB5F8E"
BORDER = "#D6D3D1"

# Layout fills from the same set. Not extra brand symbols.
SIDEBAR = "#502B80"
ON_ACCENT = INK
ON_SIDEBAR = SURFACE

GSEA_PERMUTATIONS = 1000
GSEA_GATE = 15


def _rgb(hex_color: str) -> tuple[int, int, int]:
    value = hex_color.lstrip("#")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


def chrome_css() -> str:
    """Return Streamlit chrome CSS generated from the tokens above."""
    accent_r, accent_g, accent_b = _rgb(ACCENT)
    return f"""
<style>
[data-testid="stAppViewContainer"] {{
    background-color: {SURFACE} !important;
}}
[data-testid="stMain"] {{
    background-color: {SURFACE} !important;
}}
[data-testid="stSidebar"] {{
    background-color: {SIDEBAR} !important;
}}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stMarkdown,
[data-testid="stSidebar"] [data-testid="stCaption"] {{
    color: {ON_SIDEBAR} !important;
}}
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stRadio label {{
    color: {ON_SIDEBAR} !important;
    font-weight: 600;
}}
[data-testid="stSidebar"] a,
[data-testid="stSidebar"] nav a,
[data-testid="stSidebar"] [data-testid="stPageLink"] p,
[data-testid="stSidebar"] li span {{
    color: {ON_SIDEBAR} !important;
}}
[data-testid="stSidebar"] [aria-selected="true"],
[data-testid="stSidebar"] [data-active="true"] {{
    background-color: rgba({accent_r}, {accent_g}, {accent_b}, 0.28) !important;
    border-left: 3px solid {ACCENT} !important;
}}
[data-testid="stSidebar"] [data-baseweb="select"],
[data-testid="stSidebar"] [data-baseweb="input"],
[data-testid="stSidebar"] input {{
    color: {INK} !important;
    background-color: {SURFACE} !important;
}}
[data-testid="stMain"] [data-baseweb="select"] > div {{
    background-color: {SURFACE} !important;
    border-color: {BORDER} !important;
}}
[data-testid="stMain"] [data-baseweb="select"] span,
[data-testid="stMain"] [data-baseweb="select"] input,
[data-testid="stMain"] [data-baseweb="select"] svg {{
    color: {INK} !important;
    fill: {INK} !important;
    -webkit-text-fill-color: {INK} !important;
}}
[data-testid="stMain"] [data-baseweb="tag"] {{
    background-color: {BORDER} !important;
}}
[data-testid="stMain"] [data-baseweb="tag"] span {{
    color: {INK} !important;
    -webkit-text-fill-color: {INK} !important;
}}
[data-testid="stMain"] a {{
    color: {ACCENT} !important;
    text-decoration: underline;
}}
[data-testid="stHeader"] {{
    background-color: {SIDEBAR};
}}
[data-testid="stHeader"] button,
[data-testid="stHeader"] svg {{
    color: {ON_SIDEBAR} !important;
    fill: {ON_SIDEBAR} !important;
}}
.stButton > button[kind="primary"],
button[kind="primary"],
[data-testid="stBaseButton-primary"] {{
    background-color: {ACCENT} !important;
    color: {ON_ACCENT} !important;
    border: none;
    font-weight: 600;
}}
.stButton > button[kind="primary"]:focus-visible,
button[kind="primary"]:focus-visible,
[data-testid="stBaseButton-primary"]:focus-visible,
a:focus-visible,
button:focus-visible {{
    outline: 2px solid {ACCENT} !important;
    outline-offset: 2px;
}}
h1, h2, h3 {{
    color: {SIDEBAR};
}}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {{
    color: {ON_SIDEBAR} !important;
}}
hr {{
    border-color: {BORDER} !important;
}}
</style>
"""
