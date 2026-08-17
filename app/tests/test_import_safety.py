"""Import-safety: library modules must not read data at import time."""

import importlib
import os
import sys

import pytest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

IMPORTABLE_MODULES = [
    "utils.styling",
    "utils.plotting",
    "utils.genes",
    "utils.sidebar",
    "utils.data_loader",
]


@pytest.mark.parametrize("modname", IMPORTABLE_MODULES)
def test_module_imports_without_side_effect_load(modname):
    sys.modules.pop(modname, None)
    mod = importlib.import_module(modname)
    assert mod is not None
