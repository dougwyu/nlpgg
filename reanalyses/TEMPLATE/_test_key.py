"""Rename to test_<key>.py. Checks that analysis.py reproduces results.json.

analysis.py is loaded by path under a unique module name: every reanalysis
folder has an analysis.py, and a plain `import analysis` would reuse whichever
one pytest loaded first.
"""
import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
KEY = HERE.name


def _load_analysis():
    spec = importlib.util.spec_from_file_location(f"reanalysis_{KEY}", HERE / "analysis.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_results_reproduce():
    stored = json.loads((HERE / "results.json").read_text())
    fresh = _load_analysis().run()
    assert fresh["delta_linear_minus_alt"] == pytest.approx(stored["delta_linear_minus_alt"], abs=0.1)
