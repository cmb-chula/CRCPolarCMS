# CRCPolarCMS v2 — Streamlit gene-selection app

CRCPolarCMS draws the published two-panel polar densMAP figure for colorectal
CMS subtypes (Bhukdee et al., *Molecular Cancer Research* 2023, March cover).

This app is the next version of the tool. Version 1 is the 2022 Colab notebook.
The figure appearance is unchanged. Gene selection is now a search box, a paste
box, a file upload, and a dropdown of 13 precomputed terms.

## What you get

The home page draws the polar figure. Use **About** for methods and citation.
Use **Upgrade** if you know the Colab notebook.

## What you get (output preview)

| | |
|:---:|:---:|
| ![Short path](docs/preview/01_short_path.png) | ![Precomputed WNT1](docs/preview/02_wnt1.png) |
| **Short path** — pasted 6-gene list; no GSEA arcs | **WNT1** — published precomputed term |

→ Full map: **[`PLAN.md`](PLAN.md)**. What changed: **[`UPGRADE.md`](UPGRADE.md)**.

## Install

Python 3.10–3.12. Install the plotting package first, then this app.

```bash
# plotting package (directional_gsea + figshare fetch)
pip install -e /path/to/crcpolarcms_pipeline

cd crcpolarcms_app
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

In this workspace the plotting package is `../archive/crcpolarcms_pipeline`.

## Run

```bash
export CRCPOLAR_DATA_DIR="${CRCPOLAR_DATA_DIR:-$HOME/.cache/crcpolarcms}"
./start_streamlit.sh
# or: streamlit run app.py
```

On first use the app downloads four public figshare files (~200 MB, CC BY 4.0)
into `CRCPOLAR_DATA_DIR`. Data is never committed.

## Gene selection

1. Prefer a **precomputed term** (fast; no live GSEA).
2. Or search symbols, paste a list, or upload `target_genes.txt`.
3. The app reports matched and unmatched symbols. Unmatched symbols stay visible.
4. Fewer than 15 matched genes skips GSEA angle computation. The UI states this.
5. A live GSEA run uses 1000 permutations at every angle. The UI warns first.

## Verified environment

Recorded on 2026-08-17 (macOS, CPython 3.12.13):

| Package | Version |
|---|---|
| Python | 3.12.13 |
| crcpolarcms | 0.2.0 |
| streamlit | 1.61.1 |
| matplotlib | 3.11.1 |
| pandas | 3.0.5 |
| numpy | 2.5.2 |
| scikit-learn | 1.9.0 |
| gseapy | 1.3.1 |

## Tests

```bash
pytest tests/
ruff check . pages utils tests && ruff format --check . pages utils tests
```

Tests use synthetic tables only. They do not download the 200 MB figshare bundle.

## Citation

Bhukdee D, Nuwongsri P, Israsena N, Sriswasdi S. Improved delineation of
colorectal cancer molecular subtypes and functional profiles with a 62-gene
panel. *Mol Cancer Res*. 2023;21(3):240-252.
doi:[10.1158/1541-7786.MCR-22-0476](https://doi.org/10.1158/1541-7786.MCR-22-0476).

Data: [figshare 10.6084/m9.figshare.18238505.v2](https://doi.org/10.6084/m9.figshare.18238505.v2) (CC BY 4.0).

Upstream: [github.com/cmb-chula/CRCPolarCMS](https://github.com/cmb-chula/CRCPolarCMS).

## Figure-style exemption

Do **not** restyle the polar figure. It is the journal cover. See `CLAUDE.md`.

## License

MIT. Copyright (c) 2021 Computational Molecular Biology Group.
The copyright and permission notice from the upstream repo are kept in `LICENSE`.

## AI assistance

Cursor (Grok) built this Streamlit front-end on the crcpolarcms 0.2.0 package.
The analysis and figure appearance follow the published source. The authors of
the paper remain responsible for the science.
