# G6 — MUIC violet sidebar and Chula pink accent

**Gate:** App chrome uses D11 tokens. SIDEBAR is MUIC violet `#502B80`.
ACCENT is Chula pink `#DB5F8E` on controls only. Companion-app gold/teal
is absent. Figure matplotlib colours are unchanged. Body text and sidebar
text meet WCAG AA. Figure surround stays white.
**Status:** `passed`
**Supersedes:** G5 (`audit/G5_GATE.md`) — G5 recorded ACCENT as MUIC violet.
The owner final spec sets ACCENT to Chula pink and keeps SIDEBAR violet.
**Date:** 2026-08-17 17:55
**Host:** mac (Delta-MacBook-Pro-1045), CPython 3.12.13
**Working directory:** `crcpolarcms_app`

**Source for SIDEBAR:** MUIC Color Identity sheet, "MUIC : Violet", RGB 80, 43, 128.
URL: https://muic.mahidol.ac.th/file/Corporate_Identity/Colde_Color_MUIC.pdf
The same hex appears in `https://muic.mahidol.ac.th/` CSS.

**Source for ACCENT:** Chulalongkorn Identity Guidelines Book, Pantone 7424U
HTML hex `#DB5F8E`.
URL: https://www.chula.ac.th/wp-content/uploads/2020/06/Chula-Identity-Guidelines-Book.pdf
The same document lists RGB 222, 92, 142 (which converts to `#DE5C8E`).
The live site `https://www.chula.ac.th/` CSS uses `#DA5F8E` (79 hits).
This gate adopts the 2020 book's published HTML hex.

**Palette (chrome only):**

| Token | Hex | Role |
|---|---|---|
| INK | `#1C1917` | body text on white |
| SURFACE | `#FFFFFF` | main canvas; figure sits here |
| MUTED | `#57534E` | captions on white |
| ACCENT | `#DB5F8E` | links, primary button, active nav, focus ring |
| BORDER | `#D6D3D1` | rules; gene-list chips (not pink, not violet) |
| SIDEBAR | `#502B80` | sidebar and header fill |
| ON_ACCENT | `#1C1917` | text on pink controls |
| ON_SIDEBAR | `#FFFFFF` | text on violet chrome |

**Hue collisions:**

- CMS2_2 `#9467bd` is mid-tone purple. SIDEBAR `#502B80` is darker (contrast 2.47:1).
- CMS4_1 `#e377c2` is pastel magenta. ACCENT `#DB5F8E` is a deeper rose. Pink is
  used only on controls, not on a panel beside the plot.

**Contrast (WCAG 2.1 relative luminance, sRGB 0.04045):**

| Pair | Ratio | AA (4.5:1) |
|---|---|---|
| INK on SURFACE | 17.49 | pass |
| ON_SIDEBAR on SIDEBAR | 10.51 | pass |
| MUTED on SURFACE | 7.63 | pass |
| ON_ACCENT on ACCENT | 5.03 | pass |
| ACCENT on SURFACE (main links) | 3.48 | fail for normal text; links are underlined |

**Commands:** `PYTHONPATH=../archive/crcpolarcms_pipeline/src .venv/bin/python -m pytest tests/ -q`;
`.venv/bin/ruff check` + `ruff format --check`; Streamlit `--server.port 8502`;
`curl http://127.0.0.1:8502/` → 200. Port 8501 left running.

**Exit status:** pytest 0 (32 passed, 0 failed). ruff 0. grep 1 (no matches). HTTP 200 on :8502.
**Negative control:** `tests/test_styling.py::test_main_chips_are_not_accent_or_sidebar`
fails if chips use ACCENT or SIDEBAR. `test_palette_matches_sourced_hexes` fails
if SIDEBAR is not `#502B80` or ACCENT is not `#DB5F8E`.
**Snapshot:** this session, pre-commit
