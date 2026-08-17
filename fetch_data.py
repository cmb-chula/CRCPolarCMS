"""Download the four processed-data files from figshare, with md5 verification.

    uv run python fetch_data.py [--dest DIR]

Data: figshare DOI 10.6084/m9.figshare.18238505.v2 (CC BY 4.0), ~191 MB total.
Files land next to the notebook by default, which is where directional_gsea.py
expects them. Already-present files with a matching checksum are skipped.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

FILES = {
    "biomart.txt.gz": ("32991419", "c9aec59a89e63846c522ea9d6df642ea"),
    "directional_pearson_correlation.csv": ("32991479", "a17b723f73acd66ff2f4915641a9fde1"),
    "gsea_custom_genes_103121.pkl": ("32991491", "711b3e1ae2960436a2c7c963f522f648"),
    "df.csv.gz": ("32993621", "a1c466e8d529903ffcc2252794dfa569"),
}
URL = "https://api.figshare.com/v2/file/download/{}"


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dest", default=".", help="destination directory (default: cwd)")
    dest = Path(ap.parse_args().dest).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)

    failed = []
    for name, (file_id, want) in FILES.items():
        target = dest / name
        if target.exists() and md5(target) == want:
            print(f"ok (cached)  {name}")
            continue
        print(f"downloading  {name} ...", flush=True)
        tmp = target.with_suffix(target.suffix + ".part")
        urllib.request.urlretrieve(URL.format(file_id), tmp)
        got = md5(tmp)
        if got != want:
            tmp.unlink(missing_ok=True)
            print(f"  CHECKSUM MISMATCH: expected {want}, got {got}", file=sys.stderr)
            failed.append(name)
            continue
        tmp.rename(target)
        print(f"ok           {name}")

    if failed:
        print(f"\n{len(failed)} file(s) failed: {', '.join(failed)}", file=sys.stderr)
        return 1
    print(f"\nAll four files verified in {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
