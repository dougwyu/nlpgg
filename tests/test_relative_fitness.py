"""Tests for fitting relative fitness from competition assays (fit_log_relative_fitness,
type_fitness_from_competition, theory.equivalent_log_relative_fits)."""
import numpy as np
import pytest

import nlpgg
from nlpgg import dynamics as dyn
from nlpgg import fit as F
from nlpgg import theory as th
from nlpgg.benefits import make_benefit

X = np.repeat([0.001, 0.015, 0.15, 0.66, 0.997], 4)   # cooperator fractions


def _log_v(b, n, A, c, x=X):
    # log relative fitness of defectors = -A * gradient of selection
    return -A * dyn.gradient(x, b, n, c)


def test_power_fit_recovers_noise_free_data_and_equilibria():
    b = make_benefit("power", alpha=0.4)
    y = _log_v(b, 6, A=4.0, c=0.12)
    f = F.fit_log_relative_fitness(X, y, n=6, kind="power")
    assert f.data_kind == "log-relative-fitness"
    assert f.rss < 1e-12
    assert f.params["alpha"] == pytest.approx(0.4, rel=1e-4)
    assert f.params["A"] == pytest.approx(4.0, rel=1e-4)
    assert f.params["c"] == pytest.approx(0.12, rel=1e-4)
    true_eq = dyn.stable_interior_equilibria(b, 6, 0.12)
    fit_eq = [e.x for e in f.equilibria() if e.stable and 0 < e.x < 1]
    assert fit_eq == pytest.approx(true_eq, abs=1e-6)


def test_prediction_is_minus_scale_times_gradient():
    rng = np.random.default_rng(3)
    b = make_benefit("logistic", h=0.3, s=8)
    y = _log_v(b, 8, A=2.0, c=0.05) + rng.normal(0, 0.05, X.size)
    f = th.multistart(F.fit_log_relative_fitness, X, y, n=8, kind="logistic")
    xs = np.linspace(0, 1, 11)
    pred = F.log_relative_fitness_curve(f, xs)
    assert pred == pytest.approx(-f.params["A"] * dyn.gradient(xs, f.benefit, 8, f.params["c"]))
    # ln v = 0 exactly at the interior rest points
    for e in f.equilibria():
        if 0 < e.x < 1:
            assert F.log_relative_fitness_curve(f, [e.x])[0] == pytest.approx(0, abs=1e-8)


def test_linear_benefit_gives_frequency_independent_relative_fitness():
    rng = np.random.default_rng(0)
    y = 0.7 + rng.normal(0, 0.1, X.size)
    f = F.fit_log_relative_fitness(X, y, n=5, kind="linear")
    assert f.n_params == 1
    assert f.params["k"] == pytest.approx(y.mean())
    assert "c" not in f.params
    assert np.ptp(F.log_relative_fitness_curve(f, [0.0, 0.5, 1.0])) == 0
    with pytest.raises(ValueError):
        f.equilibria()


def test_nan_values_are_dropped():
    b = make_benefit("power", alpha=0.5)
    y = _log_v(b, 4, A=3.0, c=0.2)
    y[[0, 5]] = np.nan
    f = F.fit_log_relative_fitness(X, y, n=4, kind="power")
    assert f.n_obs == X.size - 2
    assert f.rss < 1e-12


def test_equivalent_relative_fits_are_exact_and_keep_equilibria():
    b = make_benefit("power", alpha=0.4)
    f = F.fit_log_relative_fitness(X, _log_v(b, 6, A=4.0, c=0.12), n=6, kind="power")
    fam = th.equivalent_log_relative_fits(f, lams=[-0.2, 0.0, 0.5, 2.0])
    assert len(fam) == 4
    st0 = [e.x for e in f.equilibria() if e.stable and 0 < e.x < 1]
    for item in fam:
        assert item["max_abs_difference"] < 1e-10
        assert item["stable"] == pytest.approx(st0, abs=1e-6)
    # but the cost differs across the family: relative fitness alone cannot fix c
    cs = [item["c"] for item in fam]
    assert max(cs) - min(cs) > 0.03


def test_type_fitness_from_competition_round_trip():
    # 1e6 cells, 30% cooperators; cooperators grow 2^8-fold, defectors 2^9-fold
    x0, n0 = 0.3, 1e6
    coop, dfc = x0 * n0 * 2 ** 8, (1 - x0) * n0 * 2 ** 9
    v = (dfc / coop) / ((1 - x0) / x0)
    wc, wd = F.type_fitness_from_competition(x0, v, coop + dfc, n0)
    assert wc == pytest.approx(8 * np.log(2))
    assert wd == pytest.approx(9 * np.log(2))
    assert wd - wc == pytest.approx(np.log(v))


def test_exported_at_package_level():
    assert nlpgg.fit_log_relative_fitness is F.fit_log_relative_fitness
