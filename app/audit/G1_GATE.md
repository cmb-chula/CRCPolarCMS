# G1 — synthetic pytest gate

**Gate:** `pytest tests/` green. No figshare download. Synthetic fixtures only.
**Status:** `passed`
**Date:** 2026-08-17 17:13
**Host:** mac (Delta-MacBook-Pro-1045), CPython 3.12.13
**Command:** `.venv/bin/python -m pytest tests/ -q`
**Working directory:** `crcpolarcms_app`
**Exit status:** 0
**Result:** 21 passed, 0 failed, 0 skipped
**Negative control:** `tests/test_genes.py::TestMappingStatus::test_unmatched_reported` fails if unmatched tokens are dropped.
**Snapshot:** this session, pre-commit
