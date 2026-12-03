"""Tests for the volunteer's dilemma helpers (nlpgg.theory) and nlpgg.mielke2019."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nlpgg import dynamics as dyn
from nlpgg import mielke2019 as M
from nlpgg import theory as th
from nlpgg.benefits import make_benefit

DATA = Path(__file__).resolve().parents[1] / "data" / "mielke2019" / "detections.csv"


# ---------------------------------------------------------------- volunteer's dilemma
@pytest.mark.parametrize("n", [2, 3, 5, 12, 30])
@pytest.mark.parametrize("c", [0.05, 0.3, 0.8])
def test_vd_equilibrium_matches_threshold_k1_dynamics(n, c):
    st = dyn.stable_interior_equilibria(make_benefit("threshold", k=1), n, c)
    assert len(st) == 1
    assert th.volunteers_dilemma_equilibrium(n, c) == pytest.approx(st[0], abs=1e-9)


def test_vd_cost_inverts_equilibrium():
    n = np.array([2.0, 3.5, 10.0, 27.0])
    c = np.array([0.1, 0.45, 0.7, 0.9])
    x = th.volunteers_dilemma_equilibrium(n, c)
    assert np.allclose(th.volunteers_dilemma_cost(n, x), c)
    # the gradient of selection is zero there: (1 - x)^(n-1) = c
    for ni, ci, xi in zip([2, 10], [0.1, 0.7], x[[0, 2]]):
        assert dyn.gradient(xi, make_benefit("threshold", k=1), ni, ci)[0] == pytest.approx(0, abs=1e-12)


def test_vd_equilibrium_edge_cases():
    assert th.volunteers_dilemma_equilibrium(1, 0.5) == 1.0        # alone: always worth it
    assert th.volunteers_dilemma_equilibrium(0.5, 0.5) == 1.0
    assert th.volunteers_dilemma_equilibrium(5, 1.0) == 0.0
    assert th.volunteers_dilemma_equilibrium(5, 0.0) == 1.0
    # falls with group size, roughly as -log(c)/(n-1) for large n
    x = th.volunteers_dilemma_equilibrium(np.arange(2, 200), 0.4)
    assert np.all(np.diff(x) < 0)
    assert x[-1] == pytest.approx(-np.log(0.4) / 198, rel=0.01)


# ---------------------------------------------------------------- redundancy benefit
@pytest.mark.parametrize("q", [0.0, 0.2, 0.6, 0.9])
@pytest.mark.parametrize("n", [2, 4, 9, 20])
@pytest.mark.parametrize("c", [0.01, 0.15, 0.5])
def test_redundancy_closed_form_matches_dynamics(q, n, c):
    b = M.redundancy_benefit(q)
    eqs = dyn.equilibria(b, n, c)
    stable = [e.x for e in eqs if e.stable]
    assert len(stable) == 1
    assert M.redundancy_equilibrium(n, c, q) == pytest.approx(stable[0], abs=1e-8)


def test_redundancy_q0_is_vd():
    n = np.arange(1, 30)
    assert np.allclose(M.redundancy_equilibrium(n, 0.37, 0.0),
                       th.volunteers_dilemma_equilibrium(n, 0.37))


def test_linear_benefit_is_pure_and_calling_is_share_below_one_over_n():
    lin = make_benefit("linear")
    for n, c in [(4, 0.2), (4, 0.3)]:
        eqs = dyn.equilibria(lin, n, c)
        stable = [e.x for e in eqs if e.stable]
        assert stable == ([1.0] if c < 1 / n else [0.0])
    rng = np.random.default_rng(1)
    costs = np.exp(np.log(0.3) + 0.8 * rng.standard_normal(200_000))
    for n in (2, 5, 12):
        assert M.linear_calling(n, 0.3, 0.8) == pytest.approx(np.mean(costs < 1 / n), abs=0.005)


# ---------------------------------------------------------------- data
@pytest.fixture(scope="module")
def raw():
    return M.load(DATA)


def test_data_counts(raw):
    d = M.detections(raw)
    assert len(raw) == 314
    assert len(d) == 306 and d.called.sum() == 44
    assert d.individual.nunique() == 53 and d.trial.nunique() == 15
    assert raw.source.str.contains("10.17632/2c62k4xgsb.1").all()


def test_audience_reproduces_deposited_column(raw):
    assert np.array_equal(M.audience(raw, "arrival", 0.0), raw.audience.to_numpy())
    wider = M.audience(raw, "detection", 15.0)
    assert np.all(wider >= 0) and wider.mean() > raw.audience.mean()


def test_calling_table_wilson():
    t = M.calling_table([0, 0, 0, 1, 1], [1, 0, 0, 1, 1])
    assert list(t.detections) == [3, 2] and list(t.calls) == [1, 2]
    assert t.loc[0.0, "ci_low"] < 1 / 3 < t.loc[0.0, "ci_high"]


# ---------------------------------------------------------------- fitting
def _simulate(c, m, size=4000, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 20, size).astype(float)
    p = th.volunteers_dilemma_equilibrium(a + 1 + m, c)
    return a, (rng.random(size) < p).astype(float)


def test_fit_vd_recovers_parameters():
    a, y = _simulate(0.3, 2.0)
    f = M.fit_calling(a, y, "vd")
    assert f.params["c"] == pytest.approx(0.3, abs=0.06)
    assert f.params["m"] == pytest.approx(2.0, abs=0.8)
    assert f.n_params == 2 and th.aicc(f) > f.aic
    g = M.fit_calling(a, y, "redundancy")
    assert g.params["q"] < 0.15                       # nests the VD at q = 0
    fixed = M.fit_calling(a, y, "vd", m=2.0)
    assert fixed.n_params == 1 and fixed.params["m"] == 2.0


def test_compare_and_profile():
    a, y = _simulate(0.4, 1.0, size=1500, seed=3)
    t = M.compare(a, y, models=("constant", "vd"))
    assert t.loc["vd", "AIC"] < t.loc["constant", "AIC"]
    prof = M.profile_offset(a, y, ms=[0, 1, 3])
    assert prof.dloglik.max() == 0.0 and prof.loc[prof.m == 1.0, "dloglik"].item() > -2


def test_random_effects_and_bootstrap_run():
    a, y = _simulate(0.4, 1.0, size=600, seed=5)
    ind = np.repeat(np.arange(60), 10)
    f = M.fit_vd_random(a, y, ind)
    assert 0.2 < f.params["c"] < 0.6 and f.extra["individuals"] == 60
    bs = M.cluster_bootstrap(a, y, ind, B=5, seed=1)
    assert isinstance(bs, pd.DataFrame) and bs.shape == (5, 2)
