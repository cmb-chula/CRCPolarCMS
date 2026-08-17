# G5 — MUIC-violet chrome (deep sidebar)

**Gate:** App chrome uses D11 tokens. ACCENT and SIDEBAR are MUIC violet `#502B80`.
Companion-app gold/teal is absent. Figure matplotlib colours are unchanged.
Body text and sidebar text meet WCAG AA. Figure surround stays white.
**Status:** `superseded` by G6 (`audit/G6_GATE.md`)
**Superseded-by:** G6. G5 recorded ACCENT as MUIC violet. The owner final spec
sets ACCENT to Chula pink `#DB5F8E` and keeps SIDEBAR as MUIC violet `#502B80`.
**Supersedes:** G4 (`audit/G4_GATE.md`) — G4 recorded a light-stone SIDEBAR, which
the owner override forbids.
**Date:** 2026-08-17 17:50
**Host:** mac (Delta-MacBook-Pro-1045), CPython 3.12.13
**Working directory:** `crcpolarcms_app`

**Source for ACCENT:** MUIC Color Identity sheet, "MUIC : Violet", RGB 80, 43, 128.
URL: https://muic.mahidol.ac.th/file/Corporate_Identity/Colde_Color_MUIC.pdf
The same hex appears in `https://muic.mahidol.ac.th/` CSS (6 occurrences).

**Palette (chrome only):**

| Token | Hex | Role |
|---|---|---|
| INK | `#1C1917` | body and heading text on white |
| SURFACE | `#FFFFFF` | main canvas; figure sits here |
| MUTED | `#57534E` | captions; gene-list chips (not violet) |
| ACCENT | `#502B80` | sidebar, header, primary button |
| BORDER | `#D6D3D1` | rules and widget edges |
| SIDEBAR | `#502B80` | same as ACCENT (deep violet chrome) |
| SURFACE_SUBTLE | `#F5F5F4` | Streamlit widget well; not behind the plot |
| ON_ACCENT | `#FFFFFF` | text on violet chrome |

**CMS2_2 handling:** figure subtype `#9467bd` is mid-tone. Chrome `#502B80` is darker
(relative luminance 0.0499 vs 0.1967). No violet chips or captions next to the plot.

**Contrast (WCAG 2.1 relative luminance, sRGB 0.04045):**

| Pair | Ratio | AA (4.5:1) |
|---|---|---|
| INK on SURFACE | 17.49 | pass |
| MUTED on SURFACE | 7.63 | pass |
| ON_ACCENT on SIDEBAR | 10.51 | pass |
| ON_ACCENT on ACCENT | 10.51 | pass |
| SURFACE on MUTED (chips) | 7.63 | pass |
| INK on SURFACE_SUBTLE | 16.03 | pass |

**Commands:** `PYTHONPATH=../archive/crcpolarcms_pipeline/src .venv/bin/python -m pytest tests/ -q`;
`.venv/bin/ruff check` + `ruff format --check`; Streamlit `--server.port 8502`;
`curl http://127.0.0.1:8502/` → 200. Port 8501 left running.

**Exit status:** pytest 0 (29 passed, 0 failed). ruff 0. grep 1 (no matches). HTTP 200 on :8502.
**Negative control:** `tests/test_styling.py::test_main_chips_are_not_accent` fails if chips use ACCENT.
`test_accent_is_official_muic_violet` fails if ACCENT is not `#502B80` or SIDEBAR is not ACCENT.
**Snapshot:** this session, pre-commit
