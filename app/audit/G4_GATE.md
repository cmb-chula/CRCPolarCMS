# G4 — independent chrome palette

**Gate:** App chrome uses the D11 tokens. Companion-app gold/teal is absent.
Figure matplotlib colours are unchanged. Body and sidebar text meet WCAG AA.
**Status:** `superseded` by G5 (`audit/G5_GATE.md`)
**Superseded-by:** G5. G4 recorded SIDEBAR as light stone `#F5F5F4`. The owner
override requires deep MUIC violet for sidebar, header, and primary button.
**Date:** 2026-08-17 17:43
**Host:** mac (Delta-MacBook-Pro-1045), CPython 3.12.13
**Working directory:** `crcpolarcms_app`

**Palette (chrome only):**

| Token | Hex | Role |
|---|---|---|
| INK | `#1C1917` | body and heading text |
| SURFACE | `#FFFFFF` | main canvas; figure sits here |
| MUTED | `#57534E` | captions; gene-list chips |
| ACCENT | `#502B80` | links, primary button, active nav |
| BORDER | `#D6D3D1` | rules and widget edges |
| SIDEBAR | `#F5F5F4` | sidebar fill (light stone, not violet) |

**Contrast (WCAG 2.1 relative luminance, sRGB 0.04045):**

| Pair | Ratio | AA (4.5:1) |
|---|---|---|
| INK on SURFACE | 17.49 | pass |
| INK on SIDEBAR | 16.03 | pass |
| MUTED on SURFACE | 7.63 | pass |
| MUTED on SIDEBAR | 6.99 | pass |
| ACCENT on SURFACE | 10.51 | pass |
| ACCENT on SIDEBAR | 9.63 | pass |
| ON_ACCENT on ACCENT | 10.51 | pass |

**Commands:** pytest `tests/ -q`; Streamlit `--server.port 8502`; curl `http://127.0.0.1:8502/`.
A case-sensitive search for the retired gold/teal hexes and the old brand prefix returns no hits
outside `.venv`.

**Exit status:** pytest 0 (29 passed, 0 failed). grep 1 (no matches). HTTP 200 on :8502.
**Negative control:** `tests/test_styling.py` fails if ACCENT is a figure hue or if chips use ACCENT.
**Snapshot:** this session, pre-commit
