"""The colony-observation refit of Kennedy et al. 2021 reproduces results.json."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("reanalysis_kennedy2021", HERE / "analysis.py")
k = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(k)
STORED = json.loads((HERE / "results.json").read_text())


def test_emergence_rate_matches_tutorial_chain_f():
    rows = k.check_against_tutorial(k.load())
    e = np.array([r["emergence_rate"] for r in rows])
    f = np.array([r["tutorial_chain_f"] for r in rows])
    assert np.corrcoef(e, f)[0, 1] > 0.9
    assert np.max(np.abs(e - f)) < 0.003


def test_main_fits_reproduce():
    fresh = k.run(k.MAX_EMPTY, variants=(k.MAIN,))["fits"]
    for kind in k.FAMILIES:
        key = f"{k.MAIN}/{kind}"
        assert fresh[key]["converged"]
        assert fresh[key]["loglik"] == pytest.approx(STORED["main"]["fits"][key]["loglik"], abs=0.01)
        assert fresh[key]["delta_linear_minus_alt"] == pytest.approx(
            STORED["main"]["fits"][key]["delta_linear_minus_alt"], abs=0.05)


def test_poisson_linear_matches_closed_form():
    D = k.load()
    m = k.Model(D, "linear", "poisson")
    A = m.y.sum() / (m.expo * m.psi).sum()
    assert STORED["main"]["fits"]["poisson/linear"]["loglik"] == pytest.approx(
        m.loglik(np.array([np.log(A)])), abs=1e-6)
