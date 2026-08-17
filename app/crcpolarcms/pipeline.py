"""CLI entry point: crcpolar fetch-data | crcpolar plot."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

from crcpolarcms import config
from crcpolarcms._log import configure_file_sink, logger
from crcpolarcms.config import ensure_output_dir, set_data_dir, set_output_dir
from crcpolarcms.data import fetch_data, read_gene_list
from crcpolarcms.plot import directional_gsea

STEPS = [
    {"num": 0, "name": "fetch-data", "help": "Download figshare files and verify md5"},
    {"num": 1, "name": "plot", "help": "Draw the polar CMS figure"},
]


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _write_manifest(outdir: Path, extra: dict) -> None:
    payload = {
        "git_sha": _git_sha(),
        "started_at": extra.get("started_at"),
        "finished_at": extra.get("finished_at"),
        "data_dir": str(config.DATA_DIR),
        "output_dir": str(outdir),
        "params": extra.get("params", {}),
    }
    (outdir / "manifest.json").write_text(json.dumps(payload, indent=2) + "\n")


def cmd_fetch(args: argparse.Namespace) -> int:
    if args.data_dir:
        set_data_dir(args.data_dir)
    results = fetch_data(force=getattr(args, "force", False))
    logger.info(f"fetch-data complete: {results}")
    return 0


def cmd_plot(args: argparse.Namespace) -> int:
    if args.data_dir:
        set_data_dir(args.data_dir)
    if args.output_dir:
        set_output_dir(args.output_dir)

    outdir = ensure_output_dir()
    configure_file_sink(outdir)
    started = datetime.now(timezone.utc).isoformat()
    logger.info(f"Run output: {outdir}")

    genes: list[str] = []
    if args.genes_file:
        genes = read_gene_list(args.genes_file)
        logger.info(f"loaded {len(genes)} gene symbols from {args.genes_file}")

    save_path = outdir / args.out_name
    directional_gsea(
        args.term,
        genes,
        display=False,
        save_path=save_path,
    )
    finished = datetime.now(timezone.utc).isoformat()
    _write_manifest(
        outdir,
        {
            "started_at": started,
            "finished_at": finished,
            "params": {"term": args.term, "n_genes_input": len(genes), "out_name": args.out_name},
        },
    )
    if not save_path.is_file() or save_path.stat().st_size == 0:
        raise RuntimeError(f"figure was not written: {save_path}")
    logger.info(f"figure bytes={save_path.stat().st_size}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument("--data-dir", default=os.environ.get("CRCPOLAR_DATA_DIR"), help="Figshare cache directory")
    parent.add_argument("--output-dir", default=None, help="Override timestamped output directory")

    parser = argparse.ArgumentParser(
        prog="crcpolar",
        description="CRCPolarCMS — 62-gene colorectal CMS polar visualization (archived).",
        parents=[parent],
    )
    parser.add_argument("--step", default=None, help="0=fetch-data; plot needs the plot subcommand")
    sub = parser.add_subparsers(dest="cmd")

    fetch_p = sub.add_parser("fetch-data", help=STEPS[0]["help"], parents=[parent])
    fetch_p.add_argument("--force", action="store_true", help="Re-download even when md5 matches")
    fetch_p.set_defaults(func=cmd_fetch)

    plot_p = sub.add_parser("plot", help=STEPS[1]["help"], parents=[parent])
    plot_p.add_argument("--term", required=True, help="Gene-set name or figure title")
    plot_p.add_argument("--genes-file", default=None, help="One gene symbol per line (needed for custom terms)")
    plot_p.add_argument("--out-name", default="polar_cms.png", help="Figure filename inside the run directory")
    plot_p.set_defaults(func=cmd_plot)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.data_dir:
        set_data_dir(args.data_dir)

    if args.cmd:
        return int(args.func(args))

    if args.step:
        start, _, end = args.step.partition("-")
        first = int(start)
        last = int(end) if end else first
        code = 0
        if first <= 0 <= last:
            code = cmd_fetch(args)
            if code != 0:
                return code
        if first <= 1 <= last:
            parser.error("plot via --step needs the plot subcommand: crcpolar plot --term TERM")
        return code

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
