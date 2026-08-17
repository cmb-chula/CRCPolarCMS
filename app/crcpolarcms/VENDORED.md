# Vendored: `crcpolarcms`

This directory is a copy of the `crcpolarcms` plotting package, vendored so the app is
self-contained and installable on Streamlit Community Cloud.

- **Upstream source:** `crcpolarcms_pipeline` (packaging of the published CRCPolarCMS plotting code)
- **Version:** 0.2.0
- **Source commit:** `78e3b4b`
- **Vendored:** 2026-08-17

**Why vendored rather than a dependency:** the package is not published on PyPI, and its source
repository is private, so neither `crcpolarcms==0.2.0` nor a `git+https://` requirement can
resolve during a Cloud build. Vendoring keeps the deployment reproducible from this repository
alone.

Do not edit files here to change behaviour. Change them upstream and re-vendor, so the copy and
its source do not drift.
