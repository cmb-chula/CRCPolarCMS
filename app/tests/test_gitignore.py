"""gitignore must fail-closed on data extensions."""

from pathlib import Path


def test_gitignore_blocks_data_extensions():
    text = (Path(__file__).resolve().parents[1] / ".gitignore").read_text()
    for ext in ("*.csv", "*.pkl", "*.parquet", "*.gz", "*.h5", "data/", "output/"):
        assert ext in text
