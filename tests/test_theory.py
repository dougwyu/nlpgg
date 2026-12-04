"""Tests for nlpgg.theory and for the two fixes in nlpgg.dynamics (review, Nov 2026)."""
import numpy as np
import pytest

import nlpgg
from nlpgg import dynamics as dyn
from nlpgg import theory as th
from nlpgg.benefits import make_benefit


# ---------------------------------------------------------------- fixes in dynamics
@pytest.mark.parametrize("m", [10, 1000, 1100, 3000])
def test_binom_pmf_rows_sum_to_one_for_large_groups(m):
    P = dyn.binom_pmf(m, [0.0, 0.3, 0.5, 1.0])
    assert np.all(np.isfinite(P))
    assert np.allclose(P.sum(axis=1), 1.0)


@pytest.mark.parametrize("n,c", [(3000, 0.5), (1000, 0.99), (40, 1e-40)])
def test_root_closer_to_boundary_than_one_grid_step_is_found(n, c):
    # Volunteer's dilemma: x* = 1 - c**(1/(n-1)), here within 1/2000 of 0 or of 1
    b = make_benefit("threshold", k=1)
    st = dyn.stable_interior_equilibria(b, n, c)
    assert len(st) == 1 and st[0] == pytest.approx(1 - c ** (1 / (n - 1)), rel=1e-6, abs=1e-12)


# ---------------------------------------------------------------- five cases
FIVE = {  # (h, s, n, c) -> case, logistic benefit
    1: (0.5, 10, 10, 0.30),
    2: (0.5, 10, 10, 0.15),
    3: (0.8, 10, 10, 0.15),
    4: (0.2, 10, 10, 0.15),
    5: (0.5, 10, 10, 0.001),
}


@pytest.mark.parametrize("case", sorted(FIVE))
def test_each_case_is_realised(case):
    h, s, n, c = FIVE[case]
    b = make_benefit("logistic", h=h, s=s)
    assert th.classify_outcome(b, n, c) == case
    assert th.classify_from_gains(b, n, c) == case


def test_rest_points_agree_with_gain_rule_on_random_logistic_games():
    rng = np.random.default_rng(11)
    for _ in range(300):
        n = int(rng.integers(2, 60))
        b = make_benefit("logistic", h=float(rng.uniform(-0.3, 1.3)), s=float(rng.uniform(0.3, 40)))
        c = float(rng.uniform(0, 1.3) * dyn.critical_cost(b, n))
        assert th.gains_single_peaked(b, n)
        a, g = th.classify_outcome(b, n, c), th.classify_from_gains(b, n, c)
        assert a == g or 0 in (a, g)


def test_double_logistic_can_fall_outside_the_five_cases():
    b = make_benefit("double_logistic", h1=0.2, s1=40, h2=0.8, s2=40, w=0.5)
    assert not th.gains_single_peaked(b, 20)
    codes = {th.classify_outcome(b, 20, c) for c in np.linspace(0.01, 0.2, 40)}
    assert 0 in codes


# ---------------------------------------------------------------- mean fitness
def test_growth_peaks_above_every_stable_mixture():
    rng = np.random.default_rng(5)
    for _ in range(150):
        n = int(rng.integers(3, 50))
        b = make_benefit("logistic", h=float(rng.uniform(0, 1)), s=float(rng.uniform(1, 30)))
        c = float(rng.uniform(0.05, 0.95) * dyn.critical_cost(b, n))
        r = th.growth_peak_check(b, n, c)
        assert r["peak_above_every_stable_mixture"]
        for slope in r["slope_at_rest_points"].values():
            assert slope == pytest.approx((n - 1) * c, rel=1e-4, abs=1e-6)


def _mixture_data(seed=1, n=10, c=0.1, sd=0.01):
    rng = np.random.default_rng(seed)
    b = make_benefit("logistic", h=0.4, s=10)
    x = np.repeat(np.linspace(0.05, 0.95, 10), 3)
    return x, 0.2 + dyn.mean_fitness(x, b, n, c) + rng.normal(0, sd, x.size)


def test_slope_rule_reproduces_fitted_equilibria():
    x, w = _mixture_data()
    f = nlpgg.fit_mean_fitness(x, w, n=10, c=0.1)
    a = [round(e.x, 5) for e in f.equilibria()]
    s = [round(e.x, 5) for e in th.slope_rule(f)]
    assert a == s


def test_equivalent_fits_reproduce_growth_but_change_conclusion():
    x, w = _mixture_data()
    f = nlpgg.fit_mean_fitness(x, w, n=10, c=0.1)
    fam = th.equivalent_fits(f, lams=[0.0, 0.05, 0.1, 0.2])
    assert all(r["max_abs_difference"] < 1e-12 for r in fam)
    outcomes = [r["outcome"] for r in fam]
    assert outcomes[0] == 2 and outcomes[-1] == 1   # coexistence ... Tragedy, same data


# ---------------------------------------------------------------- group size
@pytest.mark.parametrize("c", [0.005, 0.01])
def test_largest_group_logistic_rule(c):
    b = make_benefit("logistic", h=0.4, s=10)
    exact = th.critical_group_size(b, c)
    assert exact == pytest.approx(th.n_max_logistic(0.4, 10, c), rel=0.05)


def test_largest_group_threshold_rule_scales_as_inverse_square():
    kap = 0.4
    b = lambda i, n: (np.asarray(i) >= int(round(kap * n))).astype(float)
    n1 = th.critical_group_size(b, 0.08, n_hi=3000)
    n2 = th.critical_group_size(b, 0.04, n_hi=3000)
    assert n2 / n1 == pytest.approx(4.0, rel=0.25)


# ---------------------------------------------------------------- fitting helpers
def test_aicc_and_multistart():
    x, w = _mixture_data()
    f = nlpgg.fit_mean_fitness(x, w, n=10, c=0.1)
    assert th.aicc(f) > f.aic
    g = th.multistart(nlpgg.fit_mean_fitness, x, w, n=10, c=0.1)
    assert g.rss <= f.rss + 1e-12


def test_bootstrap_type_fitness_is_tight():
    rng = np.random.default_rng(2)
    b = make_benefit("logistic", h=0.4, s=10)
    x = np.repeat(np.linspace(0.05, 0.95, 10), 3)
    wc = 0.2 + dyn.fitness_cooperator(x, b, 10, 0.1) + rng.normal(0, 0.01, x.size)
    wd = 0.2 + dyn.fitness_defector(x, b, 10) + rng.normal(0, 0.01, x.size)
    r = th.bootstrap_equilibria(x, 10, w_coop=wc, w_def=wd, B=30, seed=1)
    assert r["share_coexistence"] == 1.0
    lo, hi = r["interval_90"]
    assert lo < 0.651 < hi and hi - lo < 0.05


def test_classify_outcome_neutral_linear_is_bifurcation_code_0():
    assert th.classify_outcome(make_benefit("linear"), 10, 0.1) == 0
    assert th.classify_outcome(make_benefit("linear"), 10, 0.05) == 5
    assert th.classify_outcome(make_benefit("linear"), 10, 0.2) == 1


def test_cost_bounds_hold_for_non_decreasing_benefits():
    from nlpgg import theory as T
    rng = np.random.default_rng(11)
    xs = np.linspace(0, 1, 6)
    for _ in range(40):
        n = int(rng.integers(2, 12))
        bv = np.r_[0, np.cumsum(rng.random(n) ** 3)]
        bv /= bv[-1]
        b = (lambda v: (lambda i, m: v[np.asarray(i, int)]))(bv)
        c = float(rng.uniform(0, 0.95))
        w = 3.0 + 2.0 * dyn.mean_fitness(xs, b, n, c)
        assert T.min_cost_from_yield(xs, w) <= c + 1e-9
        for e in dyn.equilibria(b, n, c):
            if 0 < e.x < 1:
                assert c <= T.max_cost_at_rest_point(e.x, n) + 1e-9
                assert T.max_cost_at_rest_point(e.x, n) <= T.max_cost_at_rest_point(e.x) + 1e-12


def test_min_cost_from_yield_edge_cases():
    from nlpgg import theory as T
    x = np.array([0, 0.5, 1])
    assert T.min_cost_from_yield(x, [0, 1, 2]) == 0.0
    assert T.min_cost_from_yield(x, [0, 2, 0]) == 1.0
    # drop of 1 over 0.5 with a total gain of 1: c >= 1 / (1 + 0.5) = 2/3
    assert T.min_cost_from_yield(x, [0, 2, 1]) == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        T.min_cost_from_yield([0.2, 0.5], [1, 2])
