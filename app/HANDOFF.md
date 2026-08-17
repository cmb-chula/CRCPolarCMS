# Handoff — CRCPolarCMS v2 Streamlit app

> **Read this file first.** For static context see `CLAUDE.md`. For history see `CHANGE_LOG.md`.
> For the contract see `PLAN.md`.

**Last updated:** 2026-08-17 17:55 — mac
**Last session type:** chrome identity (MUIC violet + Chula pink)
**Describes commit:** see `git log -1 --oneline` on `main` after this session's commit

## 1. TL;DR — read this in 30 seconds

- **Where I left off:** Chrome is MUIC violet `#502B80` on the sidebar and Chula pink `#DB5F8E` on controls. Figure canvas stays white. pytest 32 passed. Do not push.
- **Headline blocker (if any):** None.
- **Start the next session with:** Owner reviews the chrome commits. Then the owner decides about `cmb-chula/CRCPolarCMS`.

## 2. What was done this session

- Dropped companion-app gold/teal tokens from chrome
- SIDEBAR `#502B80` from the MUIC Color Identity PDF (RGB 80, 43, 128)
- ACCENT `#DB5F8E` from the Chulalongkorn Identity Guidelines Book (Pantone 7424U HTML hex)
- Figure matplotlib colours were not touched. Chips stay BORDER grey
- G5 (violet as ACCENT) superseded by G6 (`audit/G6_GATE.md`)

## 3. What's pending / unfinished

| Item | Where | Status | Why it's pending |
|---|---|---|---|
| Push | app, pipeline, Research_Pipelines | waiting on owner | D9 — do not push to `cmb-chula/*` |
| Upstream PR | github.com/cmb-chula/CRCPolarCMS | owner-reserved | public action |

## 4. Next actions (in priority order)

1. Owner reviews the chrome commits on `crcpolarcms_app`.
2. Owner decides whether to contribute this as the public face of `cmb-chula/CRCPolarCMS`.
3. Optional: Streamlit Cloud deploy. A push is a public deploy. Confirm first.

## 5. What to verify before continuing

```bash
cd ~/Desktop/research_works/crcpolarcms_app
chflags nohidden .venv/lib/python3.12/site-packages/crcpolarcms.pth
export PYTHONPATH="$PWD/../archive/crcpolarcms_pipeline/src"
.venv/bin/python -m pytest tests/ -q          # expect: 32 passed
.venv/bin/ruff check app.py pages utils tests scripts
# retired gold/teal hexes and old brand symbols: expect no hits
./start_streamlit.sh --server.port 8517       # expect: serves locally
```

## 6. Open questions / decisions deferred

None for this session. Upstream contribution is owner-reserved (PLAN D9).

## 7. Context that won't survive in code/git

- `figshare.com/ndownloader` is WAF-blocked. The package uses `ndownloader.figshare.com`.
- `adative_immune` is the published spelling.
- uv editable `.pth` files can get the macOS UF_HIDDEN flag; `chflags nohidden` if `import crcpolarcms` fails in a venv.
- WNT1 PNG is 746995 bytes; 6-gene short PNG is 691230 bytes. Same sizes as the pipeline conversion.
- House style must not be applied to the polar figure.
- SIDEBAR `#502B80` is darker than CMS2_2 `#9467bd`. ACCENT `#DB5F8E` is a deeper rose than CMS4_1 `#e377c2`.
- Do not paint SIDEBAR or ACCENT onto chips or a panel next to the plot.
- The 2020 Identity Guidelines Book lists RGB 222, 92, 142 next to hex `#DB5F8E` (those two do not match). The live site uses `#DA5F8E`.
- **Dead ends:** do not copy `plot.py` into the app. Do not reuse companion-app gold/teal.

## 8. Cross-machine state

| Where | What's there | Last touched | Verify with |
|---|---|---|---|
| local (mac) | uncommitted G6 chrome on `main`; data in `~/.cache/crcpolarcms` | 2026-08-17 17:55 | `git status` |
| GitHub | do not push | — | — |

## 9. Links — and the records this session produced

| Record | Path | What it settled |
|---|---|---|
| R1 D11 | `PLAN.md` §2 | violet SIDEBAR + pink ACCENT; white figure surround |
| R2 G4 | `audit/G4_GATE.md` | light-stone sidebar attempt; superseded |
| R2 G5 | `audit/G5_GATE.md` | violet as ACCENT; superseded by G6 |
| R2 G6 | `audit/G6_GATE.md` | violet SIDEBAR + pink ACCENT; contrast; HTTP 200 on :8502 |
| R3 exemption | `CLAUDE.md` | do not restyle the cover figure |

- Related: `../archive/crcpolarcms_pipeline` (plotting package 0.2.0)
- Skills: `research-to-pipeline`, `plan-driven`, `handoff`
