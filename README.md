# CRCPolarCMS

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://polarcms.streamlit.app/)
<a href="https://colab.research.google.com/github/cmb-chula/CRCPolarCMS/blob/main/directional_gsea.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

**Live app: <https://polarcms.streamlit.app/>** — pick genes or a published term and get the polar densMAP figure in the browser. No install.

Bhukdee D, Nuwongsri P, Israsena N, Sriswasdi S. Improved delineation of colorectal
cancer molecular subtypes and functional profiles with a 62-gene panel.
*Mol Cancer Res* 2023;21(3):240-252. DOI [10.1158/1541-7786.MCR-22-0476](https://doi.org/10.1158/1541-7786.MCR-22-0476) (March 2023 issue cover).

Processed data: figshare DOI [10.6084/m9.figshare.18238505.v2](https://doi.org/10.6084/m9.figshare.18238505.v2), CC BY 4.0.

## Two ways to run

**1. The notebook (unchanged).** The Colab badge above still works, and
`directional_gsea.py` / `directional_gsea.ipynb` are untouched.

**2. `app/` — an interactive Streamlit front end.** Same figure, same data, with
gene selection in the browser: search or paste a gene list, upload a file, or pick
one of the 13 precomputed terms. Visualization only; it does not derive subtypes.

```bash
cd app
pip install -r requirements.txt
./start_streamlit.sh
```

The plotting package is vendored at `app/crcpolarcms/` (see `app/crcpolarcms/VENDORED.md`)
so the app installs from this repository alone, with no private or unpublished dependency.

## Running the notebook locally with uv

[uv](https://docs.astral.sh/uv/) handles the environment and the Python version:

```bash
uv sync                        # create .venv from pyproject.toml
uv run python fetch_data.py    # download the 4 figshare files here, md5-verified (~191 MB)
uv run jupyter lab             # open directional_gsea.ipynb
```

`fetch_data.py` skips any file already present with a matching checksum, so it is safe to
re-run. Use `--dest DIR` to put the data somewhere else.

The app fetches the four figshare files on first run into `$CRCPOLAR_DATA_DIR`
(default `~/.cache/crcpolarcms`). No data is stored in this repository.

### Environment notes

The 2021/2022 code needs small fixes on current library versions. These are applied
in `app/`; the same changes are what the original scripts require:

| Symptom | Cause | Fix |
|---|---|---|
| `AttributeError: module 'matplotlib.cm' has no attribute 'get_cmap'` | removed in matplotlib 3.9 | `matplotlib.colormaps['bwr']` |
| `TypeError: prerank() got an unexpected keyword 'processes'` | renamed in gseapy 1.x | `threads=` |
| `KeyError: 'fdr'` / `'nes'` on a live GSEA run | gseapy 1.x renamed `res2d` columns | accept both `fdr`/`FDR q-val`, `nes`/`NES` |
| `ModuleNotFoundError: pandas.core.indexes.numeric` when loading the pickle | removed in pandas 2 | alias `Int64Index`/`Float64Index`/`NumericIndex` to `pd.Index` before unpickling |
| `pip install sklearn` errors | the `sklearn` shim package is retired | `scikit-learn` |

## AI assistance

Claude Code (Anthropic, Claude Opus 5) was used for assistance with code debugging,
library-compatibility fixes, and language editing. The authors reviewed and take full
responsibility for all content.

No participant-level or restricted data was involved: the processed data used here is
the public figshare release (CC BY 4.0) cited above.
