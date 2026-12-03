import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import nlpgg
from nlpgg import dynamics as dyn
from nlpgg import maclean2010 as M
from nlpgg.benefits import make_benefit

ROOT = Path(__file__).resolve().parents[1]
FILES = ["maclean2010_fig1_titre.csv", "maclean2010_fig2_relative_fitness.csv",
         "maclean2010_si_titre.csv"]


def test_datasets_load_with_expected_shape():
    d = M.load()
    assert len(d["fig1"]) == 6 and len(d["fig2"]) == 8 and len(d["si"]) == 18
    for df in d.values():
        assert df["source"].str.contains("MacLean et al. 2010").all()
        assert df.x.between(0, 1).all()
        assert (df.se > 0).all()
    assert set(d["fig2"].treatment) == {"mixed", "structured"}
    assert set(d["si"].sucrose_pct) == {0.01, 0.1, 2.0}
    # Fig. 1 peaks at an intermediate mixture, as the paper reports
    assert d["fig1"].x[d["fig1"].w_mean.idxmax()] == pytest.approx(0.4)


@pytest.mark.parametrize("name", FILES)
def test_r_package_copies_match(name):
    a = pd.read_csv(ROOT / "data" / name)
    b = pd.read_csv(ROOT / "r/inst/extdata" / name)
    pd.testing.assert_frame_equal(a, b)


def test_raster_values_reproduce_from_recorded_pixels():
    spec = importlib.util.spec_from_file_location("extract", ROOT / "dev/extract_maclean2010.py")
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    d = M.load()
    pd.testing.assert_frame_equal(ex.fig1(), d["fig1"])
    pd.testing.assert_frame_equal(ex.fig2(), d["fig2"])


def test_relative_fitness_is_ratio_of_type_fitness():
    b = make_benefit("logistic", h=0.3, s=8)
    x = np.linspace(0.05, 0.95, 7)
    n, c, k = 6, 0.2, 1.5
    r = nlpgg.relative_fitness(x, b, n, c, k)
    wc = k + dyn.fitness_cooperator(x, b, n, c)
    wd = k + dyn.fitness_defector(x, b, n)
    assert np.allclose(r, wc / wd)
    # r = 1 exactly at the interior rest points
    for e in dyn.equilibria(b, n, c):
        if 0 < e.x < 1:
            assert nlpgg.relative_fitness(e.x, b, n, c, k)[0] == pytest.approx(1, abs=1e-8)


def test_fit_relative_fitness_recovers_truth_and_equilibrium():
    b = make_benefit("logistic", h=0.3, s=8)
    n, c, k = 6, 0.2, 1.5
    x = np.linspace(0.1, 0.9, 9)
    r = nlpgg.relative_fitness(x, b, n, c, k)
    f = nlpgg.fit_relative_fitness(x, r, n, x0=dict(k=1.0, h=0.4, s=5, c=0.1))
    assert f.rss < 1e-12
    truth = dyn.stable_interior_equilibria(b, n, c)
    assert [e.x for e in f.equilibria() if e.stable and 0 < e.x < 1] == pytest.approx(truth, abs=1e-5)


def test_linear_null_cannot_cross_one():
    b = make_benefit("linear")
    x = np.linspace(0.01, 0.99, 50)
    for c in (0.05, 0.3):
        r = nlpgg.relative_fitness(x, b, 5, c, k=0.5)
        assert np.all(r > 1) or np.all(r < 1)


def test_floor_holds_for_non_decreasing_benefits():
    rng = np.random.default_rng(3)
    x = np.linspace(0.05, 0.95, 10)
    for _ in range(20):
        n = int(rng.integers(2, 8))
        bv = np.r_[0, np.cumsum(rng.random(n))]
        bv /= bv[-1]
        b = (lambda v: (lambda i, m: v[np.asarray(i, int)]))(bv)
        c, k = rng.uniform(0, 0.8), rng.uniform(0.1, 5)
        r = nlpgg.relative_fitness(x, b, n, c, k)
        assert np.all(r >= M.relative_fitness_floor(x, n, c, k, b) - 1e-12)
        assert np.all(M.relative_fitness_floor(x, n, c, k, b) >= M.relative_fitness_floor(x, n, c, k))


def test_independent_measurements():
    assert M.baseline_from_growth_rates(0.0) == pytest.approx(4.6)
    c = M.cost_from_chemostat()
    assert c == pytest.approx(0.1503, abs=1e-4)
    # cost / baseline equals the 4% chemostat deficit
    assert c / M.baseline_from_growth_rates(c) == pytest.approx(1 - 1 / 1.04)


def test_joint_fit_rejects_monotone_but_not_free_benefit():
    mono = M.fit_joint(3, "monotone", "mixed", starts=20)
    free = M.fit_joint(3, "free", "mixed", starts=20)
    assert mono.dof == free.dof == 4
    assert mono.p_value < 1e-6
    assert free.p_value > 0.05
    assert free.benefit_values.max() > 1  # mixed groups make more than all-producer groups
    for f in (mono, free):
        st = [e.x for e in f.equilibria() if e.stable and 0 < e.x < 1]
        assert len(st) == 1 and 0.3 < st[0] < 0.45
