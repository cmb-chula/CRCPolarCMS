# Change Log

All notable changes to this project are documented here. Newest entries first.

---

## 2026-08-17 17:55 — mac (Delta-MacBook-Pro-1045)

- SIDEBAR is MUIC violet `#502B80`. ACCENT is Chula pink `#DB5F8E` on controls only
- Figure canvas stays SURFACE white. Gene chips stay BORDER grey. No pink or violet panel beside the plot
- Sources: MUIC Color Identity PDF (RGB 80, 43, 128); Chulalongkorn Identity Guidelines Book, Pantone 7424U HTML hex
- G5 (violet as ACCENT) superseded by G6. pytest 32 passed; HTTP 200 on port 8502
- WCAG AA: body 17.49:1; sidebar text 10.51:1; button text 5.03:1. Main-link pink on white is 3.48:1 (underlined)

**Location:** mac
**Session type:** chrome identity

---

## 2026-08-17 17:50 — mac (Delta-MacBook-Pro-1045)

- SIDEBAR now equals ACCENT `#502B80` (deep MUIC violet) for sidebar, header, and primary button
- Figure canvas stays SURFACE white. Gene chips stay MUTED graphite. Main headings stay INK
- ACCENT sourced from the MUIC Color Identity sheet (RGB 80, 43, 128)
- G4 (light-stone sidebar) superseded by G5. pytest 29 passed; HTTP 200 on port 8502
- WCAG AA: body 17.49:1; sidebar text 10.51:1; chips 7.63:1

**Location:** mac
**Session type:** chrome identity

---

## 2026-08-17 17:43 — mac (Delta-MacBook-Pro-1045)

- Replaced companion-app gold/teal chrome with a light stone ramp plus one ACCENT
- Tokens: INK `#1C1917`, SURFACE `#FFFFFF`, MUTED `#57534E`, ACCENT `#502B80`, BORDER `#D6D3D1`
- Sidebar fill is light stone `#F5F5F4`. Figure canvas stays white. Gene chips stay MUTED
- Streamlit theme in `.streamlit/config.toml` matches the tokens
- Sidebar CSS is generated from `utils.styling.chrome_css`
- WCAG AA: body 17.49:1; sidebar text 16.03:1; accent on white 10.51:1
- pytest 29 passed; HTTP 200 on port 8502; port 8501 left running

**Location:** mac
**Session type:** chrome identity

---

## 2026-08-17 17:20 — mac (Delta-MacBook-Pro-1045)

- Initial CRCPolarCMS v2 Streamlit app at `crcpolarcms_app/`
- Gene selection: search, paste, upload, 13 precomputed terms
- Unmatched symbols reported; <15-gene GSEA gate shown in the UI
- PNG download; `@st.cache_resource` for the figshare tables
- Docs: README, UPGRADE.md, CLAUDE.md figure-style exemption
- Depends on `crcpolarcms` 0.2.0 (`return_fig`, `genes`)

**Location:** mac
**Session type:** initial setup
