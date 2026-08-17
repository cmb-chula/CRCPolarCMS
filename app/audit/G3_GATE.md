# G3 — headless Streamlit + figure render gate

**Gate:** The app serves. A precomputed term and a pasted gene list each produce a PNG.
**Status:** `passed`
**Date:** 2026-08-17 17:13
**Host:** mac (Delta-MacBook-Pro-1045), streamlit 1.61.1, crcpolarcms 0.2.0
**Data:** `CRCPOLAR_DATA_DIR=$HOME/.cache/crcpolarcms` (shapes only: expression (3232, 5983), correlation (5973, 50), 50 GSEA keys)

## Subject

| Path | Command | Result |
|---|---|---|
| smoke WNT1 | `.venv/bin/python scripts/smoke_render.py` | branch=`precomputed`, 746995 bytes PNG |
| smoke paste | same script, 6 symbols from `examples/target_genes.txt` | branch=`short`, 691230 bytes PNG |
| HTTP | `streamlit run app.py --server.headless true --server.port 8517` then `curl http://127.0.0.1:8517/` | HTTP 200, 10951 bytes; `/_stcore/health` 200 |
| AppTest precomputed | `AppTest.from_file("app.py")` | title CRCPolarCMS, selectbox WNT1, 1 image, 1 download button, no exception |
| AppTest paste | radio → Custom gene list, paste 6 genes, click draw | metrics 6/6/0, GSEA-gate warning, 1 image after click |

**Exit status:** 0 (`SMOKE_OK`, `APPTEST_OK`)
**PNG magic:** both files start with `\x89PNG`

## Control

The unmatched-symbol test in G1 is the negative control for silent drops.
The 6-gene path is the negative control for accidental prerank: branch must be `short`.
