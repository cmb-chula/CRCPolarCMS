"""Render the two required figure paths. Print shapes and PNG sizes only."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

# Real figshare cache. Do not print rows.
os.environ.setdefault("CRCPOLAR_DATA_DIR", str(Path.home() / ".cache" / "crcpolarcms"))


def main() -> int:
    repo = Path(__file__).resolve().parents[1]
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    from crcpolarcms.data import data_files_ok, load_biomart, load_correlation, load_expression, load_gsea_pickle
    from crcpolarcms.genes import parse_gene_text
    from utils.plotting import render_polar

    if not data_files_ok():
        print("FAIL: figshare cache missing or md5 mismatch", file=sys.stderr)
        return 2

    outdir = Path("/tmp/crcpolar_app_smoke")
    outdir.mkdir(parents=True, exist_ok=True)

    df = load_expression()
    corr = load_correlation()
    entrez_to_symbol, _symbol_to_entrez = load_biomart()
    gsea = load_gsea_pickle()
    print(f"expression_shape={df.shape}")
    print(f"correlation_shape={corr.shape}")
    print(f"gsea_keys={len(gsea)}")

    png_a, resolved_a = render_polar(
        "WNT1",
        [],
        df=df,
        correlation=corr,
        entrez_to_symbol=entrez_to_symbol,
        gsea_results=gsea,
        compute_gsea=False,
    )
    path_a = outdir / "precomputed_WNT1.png"
    path_a.write_bytes(png_a)
    print(f"precomputed_branch={resolved_a.branch} bytes={len(png_a)} path={path_a}")

    repo = Path(__file__).resolve().parents[1]
    pasted = (repo / "examples" / "target_genes.txt").read_text(encoding="utf-8")
    genes = parse_gene_text(pasted)
    print(f"pasted_n_tokens={len(genes)}")
    png_b, resolved_b = render_polar(
        "bundled_6gene",
        genes,
        df=df,
        correlation=corr,
        entrez_to_symbol=entrez_to_symbol,
        gsea_results=None,
        compute_gsea=False,
    )
    path_b = outdir / "pasted_6gene.png"
    path_b.write_bytes(png_b)
    print(f"pasted_branch={resolved_b.branch} bytes={len(png_b)} path={path_b}")

    if resolved_a.branch != "precomputed":
        print(f"FAIL: expected precomputed, got {resolved_a.branch}", file=sys.stderr)
        return 1
    if resolved_b.branch != "short":
        print(f"FAIL: expected short, got {resolved_b.branch}", file=sys.stderr)
        return 1
    if png_a[:8] != b"\x89PNG\r\n\x1a\n" or png_b[:8] != b"\x89PNG\r\n\x1a\n":
        print("FAIL: output is not PNG", file=sys.stderr)
        return 1
    print("SMOKE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
