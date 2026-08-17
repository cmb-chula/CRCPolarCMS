"""The 13 published terms stay the default fast path."""

from pathlib import Path

from crcpolarcms._params import PRECOMPUTED_TERMS

EXPECTED = (
    "WNT1",
    "metabolism2",
    "VEGF1",
    "EMT2",
    "MAPK1",
    "MAPK2",
    "EMT1",
    "MYC2",
    "WNT2",
    "JAK-STAT",
    "VEGF2",
    "ribosome_biogenesis",
    "adative_immune",
)


def test_thirteen_precomputed_terms():
    assert PRECOMPUTED_TERMS == EXPECTED
    assert len(PRECOMPUTED_TERMS) == 13


def test_pages_exist():
    root = Path(__file__).resolve().parents[1]
    assert (root / "app.py").is_file()
    assert (root / "pages" / "1_About.py").is_file()
    assert (root / "pages" / "2_Upgrade.py").is_file()
    assert (root / "UPGRADE.md").is_file()
    assert (root / "start_streamlit.sh").is_file()


def test_example_gene_files_exist():
    root = Path(__file__).resolve().parents[1]
    short = (root / "examples" / "target_genes.txt").read_text().splitlines()
    long = (root / "examples" / "target_genes_ge15.txt").read_text().splitlines()
    assert len(short) == 6
    assert len(long) >= 15
