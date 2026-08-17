# Upgrade from CRCPolarCMS v1 (Colab notebook)

CRCPolarCMS v2 is the Streamlit gene-selection app. It is the recommended way
to use the tool. The published polar figure is unchanged.

Version 1 is the 2022 Colab notebook behind Bhukdee et al., *Mol Cancer Res*
2023 (March cover). That notebook is still a valid, citable entry point.

## What the app adds

- Search with autocomplete over available gene symbols
- Paste a list (newline, comma, or semicolon)
- Upload a `target_genes.txt` file
- Dropdown of the 13 precomputed terms (fast path; no live GSEA)
- Explicit matched / unmatched symbol status
- A clear message when fewer than 15 genes skip GSEA
- A warning and spinner before a live GSEA run (1000 permutations × every angle)
- PNG download of the rendered figure
- Cached table load (~150 MB gzipped expression table loaded once)

## What did not change

- Two-panel polar densMAP (CMS colours + expression overlay)
- CMS colour map, `bwr` scale, figsize (15, 8), FDR 0.05, NES > 0
- GSEA seed 4649, 1000 permutations, 15-gene gate
- `directional_gsea(term, target_genes)` still works
- `directional_gsea.ipynb` is not removed

If you improve `directional_gsea`, keep both callers working: the notebook and
this app. The app uses `return_fig=True` on the same function.

## Environment-rot fixes (why v1 does not run on current packages)

The 2022 notebook targeted older libraries. On matplotlib 3.9+, gseapy 1.x,
and pandas 2+/3 it fails without patches. The `crcpolarcms` 0.2.0 package
applies those patches. Numeric science values stay the same.

| Break | Why it happened | Fix in 0.2.0 |
|---|---|---|
| matplotlib 3.9 | `plt.cm.get_cmap` / `matplotlib.cm.get_cmap` was removed | `matplotlib.colormaps['bwr']` |
| gseapy 1.x | `processes` became `threads`; `res2d` column names changed (`FDR q-val`, `Lead_genes`) | adapters in `crcpolarcms.gsea` |
| pandas 2 / 3 pickle | `pandas.core.indexes.numeric` (`Int64Index`) was removed | compat unpickler for `gsea_custom_genes_103121.pkl` |
| `sklearn` PyPI shim | the `sklearn` *PyPI name* is a dead stub; `import sklearn` needs **scikit-learn** | depend on `scikit-learn` |

Without those fixes the original notebook cannot be run today.

## How to run the old notebook path

1. Install `crcpolarcms>=0.2.0` (this supplies the patches).
2. Fetch data: `crcpolar fetch-data`.
3. Open the published notebook. Replace the inline script with:

```python
from crcpolarcms import directional_gsea, set_data_dir
# set_data_dir is optional; default is ~/.cache/crcpolarcms
directional_gsea("WNT1", [])
```

Or keep editing `term` and `target_genes` and call `directional_gsea(term, target_genes)`.

CLI equivalent:

```bash
crcpolar plot --term WNT1
crcpolar plot --term bundled_6gene --genes-file examples/target_genes.txt
```

## Data

Public figshare, CC BY 4.0, DOI 10.6084/m9.figshare.18238505.v2.
Cache directory: `CRCPOLAR_DATA_DIR` (default `~/.cache/crcpolarcms`).
Do not commit the files.
