# Plan — CRCPolarCMS v2 Streamlit app

> **Read this file before `HANDOFF.md`.** Spec: `~/.claude/skills/plan-driven/SKILL.md`.

**Created:** 2026-08-17 — **Last reconciled:** 2026-08-17 17:43 — mac
**Reconciled against commit:** `ec29222` on `main`
**Plan owner:** dhupb   ·   **Project dir:** `crcpolarcms_app`

---

## 0. Objective and success criterion

**Objective.** Replace the Colab `term` / `target_genes` edit loop with a
Streamlit gene-selection app that draws the published polar densMAP figure.

**Done means.** The app serves headless; a precomputed term and a pasted gene
list each produce a PNG; `pytest` and `ruff` are clean; registry id
`crcpolar_app` exists; local commits exist; nothing is pushed.

**Explicitly out of scope.** Subtype derivation, embedding, panel selection,
house-style restyle of the polar figure, push to `cmb-chula/*`, live GSEA in
the default pytest suite.

---

## 1. State model (do not substitute your own)

```
planned  →  ready  →  in_progress  →  implemented_unverified  →  verified_done
```

There is no undifferentiated `done`.

---

## 2. Recorded decisions — DO NOT RE-ASK

| id | Decision | Rationale | Forecloses | Decided | By | Status |
|---|---|---|---|---|---|---|
| D1 | App is CRCPolarCMS v2, the next public face, not a side fork | Owner positioning | Renaming the tool; parallel brand | 2026-08-17 | owner | `active` |
| D2 | Visualization only; no subtype/embedding/panel code | Scope lock | Pulling upstream science into the app | 2026-08-17 | owner | `active` |
| D3 | Import `crcpolarcms`; extend it for `return_fig` | No plot fork | Copying `plot.py` into the app | 2026-08-17 | owner | `active` |
| D4 | Keep `directional_gsea(term, target_genes)` defaults | Citable interface | Orphaning the notebook | 2026-08-17 | owner | `active` |
| D5 | Figure-style exemption | Cover artifact | `cascade_moca.style` on the polar plot | 2026-08-17 | owner | `active` |
| D6 | Data via `CRCPOLAR_DATA_DIR`, default `~/.cache/crcpolarcms` | Portable; no machine path | Hard-coded `/Users/delta/...` | 2026-08-17 | owner | `active` |
| D7 | Reuse package fetch; never commit data | One downloader | A second figshare client | 2026-08-17 | owner | `active` |
| D8 | Own git repo at `crcpolarcms_app/` | Isolation | Building inside the pipeline package | 2026-08-17 | owner | `active` |
| D9 | Do not push to `cmb-chula/*` | Owner-reserved public action | Agent push to upstream | 2026-08-17 | owner | `active` |
| D10 | Version 0.2.0; v1 = 2022 Colab notebook | Honest versioning | Calling this 1.0 or 0.1 | 2026-08-17 | owner | `active` |
| D11 | Chrome: SIDEBAR `#502B80` (MUIC violet); ACCENT `#DB5F8E` (Chula pink, controls only); token names INK / SURFACE / MUTED / ACCENT / BORDER; figure surround white | Paper spans MUIC and Chula; two institutions, not the AAN gold/teal pair | AAN gold/teal; violet or pink panel/chip next to the plot | 2026-08-17 | owner | `active` |

**Owner-reserved actions:**

- git push of any repo, including `cmb-chula/CRCPolarCMS`
- science-parameter changes (FDR, seed, 15-gene gate, CMS colours)
- restyling the polar figure

**Frozen scope:**

- published figure appearance
- `directional_gsea(term, target_genes)` notebook contract

---

## 3. Gates

| id | Gate — what must hold | Blocks | Status | Record | Evidence / why not |
|---|---|---|---|---|---|
| G1 | Synthetic pytest green | T4 registry | `passed` | `audit/G1_GATE.md` | E1 |
| G2 | ruff check + format --check clean | T4 registry | `passed` | `audit/G2_GATE.md` | E2 |
| G3 | Headless Streamlit serves; WNT1 PNG and pasted-list PNG | T4 registry | `passed` | `audit/G3_GATE.md` | E3 |
| G4 | Independent chrome; WCAG AA; no companion gold/teal | T5 | `superseded` by G5 | `audit/G4_GATE.md` | E6 |
| G5 | Deep MUIC-violet chrome; WCAG AA; no companion gold/teal | T5 | `passed` | `audit/G5_GATE.md` | E8 |

---

## 4. Tasks, in order

| id | Task | Depends on | State | Evidence id | Note |
|---|---|---|---|---|---|
| T1 | Extend `crcpolarcms` 0.2.0 (`return_fig`, genes) | D3, D4 | `verified_done` | E4 | package tests this session |
| T2 | Scaffold Streamlit app (pages, utils, docs) | D1, D2, D8 | `verified_done` | E3 | AppTest + HTTP 200 |
| T3 | pytest + ruff + headless figure renders | T1, T2, G1–G3 | `verified_done` | E1, E2, E3 | |
| T4 | Registry `crcpolar_app` + local commits | T3 | `verified_done` | E5 | no push |
| T5 | MUIC-violet chrome; drop companion gold/teal | D11 | `verified_done` | E8 | superseded in part by T6 pink accent |
| T6 | Chula-pink ACCENT on violet SIDEBAR; white figure surround | D11 | `verified_done` | E9 | figure/matplotlib untouched |

---

## 5. Evidence records

```
E1  → T3 / G1
  scope             synthetic pytest in crcpolarcms_app/tests
  command           .venv/bin/python -m pytest tests/ -q
  environment       mac, Python 3.12.13, streamlit 1.61.1, crcpolarcms 0.2.0
  job id            n/a — ran locally
  terminal state    COMPLETED
  exit status       0
  completion marker 21 passed, 0 failed
  timestamp         2026-08-17 17:13

E2  → T3 / G2
  command           ruff check app.py pages utils tests scripts && ruff format --check ...
  terminal state    COMPLETED
  exit status       0
  timestamp         2026-08-17 17:13

E3  → T2 / T3 / G3
  smoke             scripts/smoke_render.py → SMOKE_OK
  WNT1 PNG          /tmp/crcpolar_app_smoke/precomputed_WNT1.png 746995 bytes, branch=precomputed
  pasted PNG        /tmp/crcpolar_app_smoke/pasted_6gene.png 691230 bytes, branch=short
  HTTP              streamlit :8517 → 200; /_stcore/health → 200
  AppTest           WNT1 image+download; paste 6 genes metrics 6/6/0 then image after click
  timestamp         2026-08-17 17:13

E4  → T1
  command           archive/crcpolarcms_pipeline .venv/bin/python -m pytest tests/ -q
  terminal state    COMPLETED
  exit status       0
  note              crcpolarcms 0.2.0 return_fig + genes; directional_gsea defaults unchanged
  timestamp         2026-08-17 17:13

E5  → T4
  app               crcpolarcms_app `607c481` on main
  package           archive/crcpolarcms_pipeline `f02fd2e` on main (0.2.0)
  registry          Research_Pipelines `0c69027` (crcpolar_app only)
  push              not done (D9)
  timestamp         2026-08-17 17:25

E6  → T5 / G4
  scope             chrome tokens only; figure code untouched
  command           .venv/bin/python -m pytest tests/ -q
  environment       mac, Python 3.12.13, streamlit 1.61.1
  terminal state    COMPLETED
  exit status       0
  completion marker 29 passed, 0 failed
  HTTP              streamlit :8502 → 200; /_stcore/health → 200; :8501 left running
  grep              retired gold/teal hexes and old brand prefix: no hits (exit 1)
  contrast          INK/SURFACE 17.49; INK/SIDEBAR 16.03; ACCENT/SURFACE 10.51
  timestamp         2026-08-17 17:43

E8  → T5 / G5
  scope             chrome tokens only; deep MUIC violet SIDEBAR=ACCENT=#502B80; figure code untouched
  command           PYTHONPATH=archive/crcpolarcms_pipeline/src .venv/bin/python -m pytest tests/ -q
  environment       mac, Python 3.12.13, streamlit 1.61.1
  terminal state    COMPLETED
  exit status       0
  completion marker 29 passed, 0 failed
  HTTP              streamlit :8502 → 200; /_stcore/health → 200; :8501 left running
  grep              retired gold/teal hexes and old brand prefix: no hits (exit 1)
  contrast          INK/SURFACE 17.49; ON_ACCENT/SIDEBAR 10.51; MUTED/SURFACE 7.63
  source            MUIC Color Identity PDF RGB 80,43,128; muic.mahidol.ac.th CSS
  timestamp         2026-08-17 17:50

E9  → T6 / G6
  scope             chrome tokens only; SIDEBAR=#502B80 ACCENT=#DB5F8E; figure code untouched
  command           PYTHONPATH=../archive/crcpolarcms_pipeline/src .venv/bin/python -m pytest tests/ -q
  environment       mac, Python 3.12.13, streamlit 1.61.1
  terminal state    COMPLETED
  exit status       0
  completion marker 32 passed, 0 failed
  HTTP              streamlit :8502 → 200; :8501 left running
  grep              D4AF37 / 1B5E4E / CHULA_GOLD / CHULA_TEAL: no hits
  contrast          INK/SURFACE 17.49; ON_SIDEBAR/SIDEBAR 10.51; ON_ACCENT/ACCENT 5.03
  source            MUIC Violet RGB 80,43,128; Chulalongkorn Identity Guidelines Book Pantone 7424U #DB5F8E
  screenshot        sidebar rgb(80,43,128); primary button rgb(219,95,142); figure on white
  timestamp         2026-08-17 17:56
```

---

## 6. Verification contract

| Layer | What it establishes | Command | Expected if pass | Expected if fail |
|---|---|---|---|---|
| subject | app draws both paths | `scripts/smoke_render.py` + `streamlit run` | two PNGs > 0 bytes; HTTP 200 | missing file or non-PNG |
| control | pytest can still fail | a test that expects unmatched symbols | RED if unmatched silently dropped | suite green after deleting the unmatched assert |
| comparison | not applicable | — | — | — |

---

## 7. Open questions — the ONLY things worth stopping for

None. Upstream contribution is owner-reserved (D9), not a question for this session.

---

## 8. Reconciliation log

| Date | Checked | Confirmed | Upgraded | Downgraded | Note |
|---|---|---|---|---|---|
| 2026-08-17 | 7 | 0 | 6 | 0 | T1–T3 and G1–G3 upgraded after pytest/ruff/AppTest |
| 2026-08-17 17:43 | 9 | 1 | 2 | 0 | T5 and G4 after independent chrome; pytest 29 passed |
| 2026-08-17 17:50 | 11 | 8 | 2 | 1 | G4 superseded by G5 (deep violet SIDEBAR); T5 → E8 |

---

## 9. Records — the evidence trail

| Type | Record | Path | Date | Status |
|---|---|---|---|---|
| R2 gate verdict | G1 pytest | `audit/G1_GATE.md` | 2026-08-17 | `passed` |
| R2 gate verdict | G2 ruff | `audit/G2_GATE.md` | 2026-08-17 | `passed` |
| R2 gate verdict | G3 headless render | `audit/G3_GATE.md` | 2026-08-17 | `passed` |
| R2 gate verdict | G4 chrome palette | `audit/G4_GATE.md` | 2026-08-17 | `superseded` by G5 |
| R2 gate verdict | G5 MUIC-violet chrome | `audit/G5_GATE.md` | 2026-08-17 | `passed` |
| R1 decision | D11 independent chrome | `PLAN.md` §2 | 2026-08-17 | `active` |
| R3 exemption | figure style | `CLAUDE.md` | 2026-08-17 | `active` |

---

## 10. Links

- `HANDOFF.md` — bookmark
- `CHANGE_LOG.md` — history
- `UPGRADE.md` — v1 → v2
- `../archive/crcpolarcms_pipeline` — plotting package
- Skills: `plan-driven`, `handoff`, `research-to-pipeline`, `cascade-moca-app`
