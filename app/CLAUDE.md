# CRCPolarCMS v2 — project context

## Read first

Before touching any file, read these two, **in this order**:

1. **`PLAN.md`** — what we are doing and why.
2. **`HANDOFF.md`** — where the previous session stopped.

Also useful: `UPGRADE.md`, top of `CHANGE_LOG.md`.

## What this app is

CRCPolarCMS v2 is the Streamlit visualization front-end for the published
polar densMAP figure. It is the recommended public interface. It is **not**
a parallel fork.

It does **not** derive subtypes, embeddings, or gene panels. That science
belongs to a separate work.

## Figure-style exemption (mandatory)

`Research_Pipelines/registry.yaml` requires `cascade_moca.style` for **new** works.

This app is **EXEMPT**. Do **not** import `cascade_moca.style`.
Do **not** call `set_publication_style()`. Do **not** swap CMS colours
for `TIER_COLORS`. Do **not** change figsize, vmin/vmax, or colormaps
on the polar figure.

The Streamlit chrome uses deep MUIC violet `#502B80` for sidebar and
headings, and Chula pink `#DB5F8E` as ACCENT on controls only (PLAN D11).
Token names stay INK / SURFACE / MUTED / ACCENT / BORDER. The figure
surround stays white. Do not reuse AAN 2026 gold or teal. Do not paint
SIDEBAR or ACCENT onto a panel behind the plot, or onto chips next to it.
The polar figure must keep the published Molecular Cancer Research cover look.

## Plotting package

Import `crcpolarcms` (0.2.0+). Do not copy `plot.py`.
If the API is awkward, extend the package so both the notebook and the app
call the same function.

Published callable: `directional_gsea(term, target_genes)` — keep defaults.
App extra: `return_fig=True`.

Fetch data with `crcpolarcms.data.fetch_data`. Do not write a second downloader.

## Data

Public figshare CC BY 4.0 (DOI 10.6084/m9.figshare.18238505.v2).
Not DUA-governed. Still: no sample-row prints, no commits of data.

Env: `CRCPOLAR_DATA_DIR` (default `~/.cache/crcpolarcms`).
Never a path relative to `__file__`. Never a machine-specific absolute default.

## Upstream

Assume this may be contributed to `github.com/cmb-chula/CRCPolarCMS`.
Keep LICENSE and attribution. Do not rename the tool. Do not drop the citation.
Do not bake in `/Users/delta/...` or private hostnames.
Do **not** push to `cmb-chula/*` from an agent session.

## Tests

Synthetic fixtures only. `@pytest.mark.requires_real_data` is skipped by default.
