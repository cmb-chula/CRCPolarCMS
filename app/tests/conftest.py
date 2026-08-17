"""Synthetic fixtures. No figshare download. No real rows."""

from __future__ import annotations

import math
import os
import sys

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from crcpolarcms._params import CMS_CMAP  # noqa: E402

CMS_LABELS = list(CMS_CMAP.keys())
ENTREZ = [str(1000 + i) for i in range(20)]
SYMBOLS = [f"GENE{i:02d}" for i in range(20)]


def pytest_collection_modifyitems(config, items):
    if os.environ.get("CRCPOLAR_RUN_REAL_DATA") == "1":
        return
    skip = pytest.mark.skip(reason="requires real figshare data; set CRCPOLAR_RUN_REAL_DATA=1")
    for item in items:
        if "requires_real_data" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def sample_df(rng):
    n = len(CMS_LABELS) * 3
    angles = np.linspace(0, 2 * math.pi, n, endpoint=False)
    radii = rng.uniform(0.5, 8.0, n)
    data = {
        "new_cms": np.repeat(CMS_LABELS, 3),
        "densMAP_62_angle": angles,
        "densMAP_62_radius": radii,
    }
    for gene in ENTREZ:
        data[gene] = rng.normal(size=n)
    return pd.DataFrame(data, index=[f"S{i:03d}" for i in range(n)])


@pytest.fixture
def sample_correlation():
    angles = [i * math.pi / 8 for i in range(8)]
    table = pd.DataFrame(
        np.linspace(-1, 1, len(ENTREZ) * 8).reshape(len(ENTREZ), 8),
        index=ENTREZ,
        columns=angles,
    )
    table.columns = [float(x) for x in table.columns]
    table.index = [str(x) for x in table.index]
    return table


@pytest.fixture
def sample_biomart():
    entrez_to_symbol = dict(zip(ENTREZ, SYMBOLS, strict=True))
    symbol_to_entrez = dict(zip(SYMBOLS, ENTREZ, strict=True))
    return entrez_to_symbol, symbol_to_entrez
