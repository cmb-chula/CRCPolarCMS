"""Lazy loaders and figshare fetch. No I/O at import time."""

from __future__ import annotations

import gzip
import hashlib
import pickle
import time
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

from crcpolarcms import config
from crcpolarcms._log import logger
from crcpolarcms._params import DOWNLOAD_URL, FIGSHARE_FILES

_cache: dict[str, Any] = {}
_cache_dir: Path | None = None

_USER_AGENT = "crcpolarcms/0.1 (+https://github.com/cmb-chula/CRCPolarCMS)"


def clear_cache() -> None:
    """Drop in-memory tables. Tests call this after set_data_dir()."""
    global _cache_dir
    _cache.clear()
    _cache_dir = None


def _sync_cache_dir() -> None:
    global _cache_dir
    if _cache_dir != config.DATA_DIR:
        _cache.clear()
        _cache_dir = config.DATA_DIR


def md5_file(path: Path) -> str:
    """Return the md5 hex digest of a file. Read in chunks. Do not load as text."""
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def file_status(path: Path, expected_md5: str) -> str:
    """Return present_ok, missing, or md5_mismatch. Never read tabular rows."""
    if not path.is_file():
        return "missing"
    if md5_file(path) != expected_md5:
        return "md5_mismatch"
    return "present_ok"


def data_files_ok(data_dir: Path | None = None) -> bool:
    """True when all four figshare files exist and match the published md5."""
    root = Path(data_dir) if data_dir is not None else config.DATA_DIR
    for spec in FIGSHARE_FILES:
        status = file_status(root / str(spec["name"]), str(spec["md5"]))
        if status != "present_ok":
            return False
    return True


def _download(url: str, dest: Path, attempts: int = 6) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(request, timeout=600) as resp:
                status = getattr(resp, "status", 200)
                if status == 202:
                    wait = min(2**attempt, 30)
                    logger.info(f"figshare returned HTTP 202 for {dest.name}; retry in {wait}s")
                    time.sleep(wait)
                    continue
                nbytes = 0
                with tmp.open("wb") as handle:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        handle.write(chunk)
                        nbytes += len(chunk)
            tmp.replace(dest)
            logger.info(f"downloaded {dest.name} ({nbytes} bytes)")
            return
        except Exception as exc:
            last_error = exc
            wait = min(2**attempt, 30)
            logger.warning(f"download attempt {attempt} failed for {dest.name}: {exc}; retry in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"failed to download {url} -> {dest}") from last_error


def fetch_data(
    data_dir: Path | None = None,
    force: bool = False,
    files: tuple[dict[str, str | int], ...] | list[dict[str, str | int]] | None = None,
) -> dict[str, str]:
    """Download the four figshare files and verify md5. Idempotent.

    Returns a map of filename -> skipped | downloaded | repaired.
    """
    root = Path(data_dir) if data_dir is not None else config.DATA_DIR
    root.mkdir(parents=True, exist_ok=True)
    results: dict[str, str] = {}
    specs = files if files is not None else FIGSHARE_FILES
    for spec in specs:
        name = str(spec["name"])
        expected = str(spec["md5"])
        path = root / name
        status = file_status(path, expected)
        if status == "present_ok" and not force:
            logger.info(f"skip {name}: md5 ok")
            results[name] = "skipped"
            continue
        if status == "md5_mismatch":
            logger.warning(f"md5 mismatch for {name}; re-downloading")
        url = DOWNLOAD_URL.format(file_id=spec["id"])
        _download(url, path)
        after = file_status(path, expected)
        if after != "present_ok":
            got = md5_file(path) if path.is_file() else "missing"
            raise RuntimeError(f"md5 check failed for {name}: expected {expected}, got {got}")
        results[name] = "repaired" if status == "md5_mismatch" else "downloaded"
        logger.info(f"verified {name} md5={expected}")
    return results


def load_expression() -> pd.DataFrame:
    """Load df.csv.gz. Cache in memory. Do not print rows."""
    _sync_cache_dir()
    if "expression" not in _cache:
        logger.info(f"load expression from {config.PATH_EXPRESSION}")
        df = pd.read_csv(config.PATH_EXPRESSION, header=0, index_col=0, compression="gzip")
        logger.debug(f"expression shape={df.shape}")
        _cache["expression"] = df
    return _cache["expression"]


def load_correlation() -> pd.DataFrame:
    """Load directional Pearson correlations. Columns become floats. Index becomes str."""
    _sync_cache_dir()
    if "correlation" not in _cache:
        logger.info(f"load correlation from {config.PATH_CORRELATION}")
        corr = pd.read_csv(config.PATH_CORRELATION, header=0, index_col=0)
        corr.columns = [float(x) for x in corr.columns]
        corr.index = [str(x) for x in corr.index]
        logger.debug(f"correlation shape={corr.shape}")
        _cache["correlation"] = corr
    return _cache["correlation"]


def load_biomart() -> tuple[dict[str, str], dict[str, str]]:
    """Parse biomart.txt.gz into entrez<->symbol maps. No row dump."""
    _sync_cache_dir()
    if "biomart" not in _cache:
        logger.info(f"load biomart from {config.PATH_BIOMART}")
        entrez_to_symbol: dict[str, str] = {}
        symbol_to_entrez: dict[str, str] = {}
        with gzip.open(config.PATH_BIOMART, "rt") as fin:
            fin.readline()
            mapped = 0
            for line in fin:
                content = line.strip().split("\t")
                if len(content) > 3 and len(content[2]) * len(content[3]) > 0:
                    entrez_to_symbol[content[3]] = content[2]
                    symbol_to_entrez[content[2]] = content[3]
                    mapped += 1
        logger.debug(f"biomart mapped pairs={mapped}")
        _cache["biomart"] = (entrez_to_symbol, symbol_to_entrez)
    return _cache["biomart"]


_LEGACY_NUMERIC_INDEX_NAMES = frozenset({"Int64Index", "Float64Index", "UInt64Index", "NumericIndex"})


def _remap_pickle_class(module: str, name: str) -> tuple[str, str]:
    """Map pandas 1.x numeric-index pickle names onto pandas 2+/3 Index."""
    if module == "pandas.core.indexes.numeric":
        if name in _LEGACY_NUMERIC_INDEX_NAMES:
            return "pandas.core.indexes.base", "Index"
        return "pandas.core.indexes.base", name
    return module, name


def _gsea_pickle_unpickler(handle):
    """Load the 2022 gseapy pickle on pandas 2+/3.

    pandas 2 removed ``pandas.core.indexes.numeric``. Map those names to Index.
    """

    class _CompatUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            module, name = _remap_pickle_class(module, name)
            return super().find_class(module, name)

    return _CompatUnpickler(handle).load()


def load_gsea_pickle() -> dict[Any, Any]:
    """Load the published precomputed GSEA pickle from DATA_DIR."""
    _sync_cache_dir()
    if "gsea_pickle" not in _cache:
        logger.info(f"load gsea pickle from {config.PATH_GSEA_PICKLE}")
        with config.PATH_GSEA_PICKLE.open("rb") as handle:
            _cache["gsea_pickle"] = _gsea_pickle_unpickler(handle)
        logger.debug(f"gsea pickle keys={len(_cache['gsea_pickle'])}")
    return _cache["gsea_pickle"]


def read_gene_list(path: str | Path) -> list[str]:
    """Read one gene symbol per line. Matches the original target_genes.txt loader."""
    table = pd.read_csv(path, header=None)
    return [str(x) for x in table.values.flatten().tolist()]
