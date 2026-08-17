"""Meta-test: tests must not read real data files by absolute/home path."""

import pathlib
import re

_HERE = pathlib.Path(__file__).resolve().parent

_BAD = re.compile(
    r"(read_csv|read_excel|read_parquet|read_sas|read_stata|read_table|read_sav|"
    r"read_feather|read_hdf|np\.load|h5py\.File|open)\("
    r"\s*[frub]*[\"'](/|~)"
)


def test_no_real_data_reads_in_tests():
    offenders = []
    for path in _HERE.rglob("test_*.py"):
        if path.name == pathlib.Path(__file__).name:
            continue
        txt = path.read_text(encoding="utf-8", errors="replace")
        for match in _BAD.finditer(txt):
            frag = txt[match.start() : match.start() + 80]
            if re.search(r"[\"'](/tmp|/dev/null)", frag):
                continue
            offenders.append(f"{path.relative_to(_HERE)}: {frag.splitlines()[0][:70]}")
    assert not offenders, "Tests must read only synthetic / tmp_path data.\n  " + "\n  ".join(offenders)
