"""Single source of truth for scientific and figure constants.

These values match cmb-chula/CRCPolarCMS commit 67c1ba4.
Do not restyle the figure. This work is exempt from cascade_moca.style.
"""

from __future__ import annotations

import math
import os

# ---------------------------------------------------------------------------
# Reproducibility (original gseapy seed)
# ---------------------------------------------------------------------------

GSEA_SEED: int = int(os.environ.get("CRCPOLAR_RANDOM_SEED", "4649"))
GSEA_PERMUTATIONS: int = 1000
GSEA_THREADS: int = 4
MIN_GENES_FOR_GSEA: int = 15
FDR_TARGET: float = 0.05

# ---------------------------------------------------------------------------
# Figure geometry — published cover appearance (do not restyle)
# ---------------------------------------------------------------------------

FIG_SIZE: tuple[float, float] = (15.0, 8.0)
FIG_DPI: int = 200
CMS_SCATTER_SIZE: float = 4.0
EXPRESSION_SCATTER_SIZE: float = 2.0
EXPRESSION_ALPHA: float = 0.8
EXPRESSION_VMIN: float = -4.0
EXPRESSION_VMAX: float = 4.0
EXPRESSION_CMAP: str = "bwr"
ENRICHED_ARC_RADIUS: float = 10.0
ENRICHED_ARC_LINEWIDTH: float = 4.0
SINGLE_ANGLE_HALFWIDTH: float = math.pi / 25.0

CMS_CMAP: dict[str, str] = {
    "CMS1": "tab:green",
    "CMS2_1": "tab:red",
    "CMS2_2": "tab:purple",
    "CMS3": "tab:brown",
    "CMS4_1": "tab:pink",
    "CMS4_2": "tab:olive",
    "CMS4_3": "tab:cyan",
}

PRECOMPUTED_TERMS: tuple[str, ...] = (
    "WNT1",
    "metabolism2",
    "VEGF1",
    "EMT2",
    "MAPK1",
    "MAPK2",
    "EMT1",
    "MYC2",
    "WNT2",
    "JAK-STAT",
    "VEGF2",
    "ribosome_biogenesis",
    "adative_immune",
)

# Figshare article 18238505 v2 (CC BY 4.0). Data is fetched at runtime.
FIGSHARE_FILES: tuple[dict[str, str | int], ...] = (
    {
        "id": 32991419,
        "name": "biomart.txt.gz",
        "md5": "c9aec59a89e63846c522ea9d6df642ea",
        "size": 856981,
    },
    {
        "id": 32991479,
        "name": "directional_pearson_correlation.csv",
        "md5": "a17b723f73acd66ff2f4915641a9fde1",
        "size": 5825348,
    },
    {
        "id": 32991491,
        "name": "gsea_custom_genes_103121.pkl",
        "md5": "711b3e1ae2960436a2c7c963f522f648",
        "size": 41238896,
    },
    {
        "id": 32993621,
        "name": "df.csv.gz",
        "md5": "a1c466e8d529903ffcc2252794dfa569",
        "size": 152029160,
    },
)

# figshare.com/ndownloader is WAF-challenged (HTTP 202). The article API lists
# ndownloader.figshare.com, which redirects to a short-lived S3 URL.
DOWNLOAD_URL = "https://ndownloader.figshare.com/files/{file_id}"
