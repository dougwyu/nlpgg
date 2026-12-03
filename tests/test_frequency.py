import numpy as np
import pytest

from nlpgg import dynamics as dyn
from nlpgg.benefits import make_benefit
from nlpgg.frequency import (assorted_gradient, fit_frequency_change, logit,
                             rest_points_from_frequencies, selection_from_frequencies)


def _simulate(x0, b, n, A, kappa, steps=200, rho=0.0):
    """Exact (RK4) integration of d logit x / dt = A G(x) - kappa over t in [0, 1]."""
    l = logit(x0)
    h = 1.0 / steps

    def f(z):
        return A * assorted_gradient(1 / (1 + np.exp(-z)), b, n, rho) - kappa
    for _ in range(steps):
        k1 = f(l); k2 = f(l + h / 2 * k1); k3 = f(l + h / 2 * k2); k4 = f(l + h * k3)
        l = l + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return 1 / (1 + np.exp(-l))


def test_selection_is_change_in_log_odds():
    beta, xm = selection_from_frequencies([0.2, 0.5], [0.5, 0.5])
    assert beta[0] == pytest.approx(logit(0.5) - logit(0.2))
    assert beta[1] == pytest.approx(0.0)
    assert xm[1] == pytest.approx(0.5)


def test_rest_points_model_free():
    x0 = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    # producers rise below 0.4 and fall above it
    x1 = np.array([0.15, 0.35, 0.45, 0.6, 0.8])
    rp = rest_points_from_frequencies(x0, x1)
    assert len(rp) == 1 and rp[0][1] is True
    assert 0.3 < rp[0][0] < 0.5


def test_recovers_equilibria_from_simulated_competition():
    n, A = 10, 3.0
    b = make_benefit("logistic", h=0.3, s=10)
    costs = {"low": 0.05, "mid": 0.15, "high": 0.35}
    x0 = np.linspace(0.08, 0.92, 9)
    X0, X1, C = [], [], []
    rng = np.random.default_rng(3)
    for lab, c in costs.items():
        x1 = _simulate(x0, b, n, A, A * c)
        for _ in range(3):   # three noisy replicates
            noisy = 1 / (1 + np.exp(-(logit(x1) + rng.normal(0, 0.02, x1.size))))
            X0 += list(x0); X1 += list(noisy); C += [lab] * x0.size
    fit = fit_frequency_change(X0, X1, C, n=n, kind="logistic")
    lin = fit_frequency_change(X0, X1, C, n=n, kind="linear")
    assert fit.aicc < lin.aicc - 50
    for lab, c in costs.items():
        true = [e.x for e in dyn.equilibria(b, n, c) if e.stable and 0 < e.x < 1]
        est = [e.x for e in fit.equilibria(lab) if e.stable and 0 < e.x < 1]
        assert len(est) == len(true)
        for t, e in zip(true, est):
            assert e == pytest.approx(t, abs=0.06)


def test_frequencies_at_0_or_1_need_clip():
    with pytest.raises(ValueError, match="clip"):
        selection_from_frequencies([0.5, 0.9], [0.6, 1.002])
    beta, _ = selection_from_frequencies([0.5, 0.9], [0.6, 1.002], clip=0.001)
    assert np.all(np.isfinite(beta))
    assert beta[1] == pytest.approx(logit(0.999) - logit(0.9))
    # producers rise from 10%, fall from 50%, and reach 100% from 90%
    rp = rest_points_from_frequencies([0.1, 0.5, 0.9], [[0.2, 0.4, 1.0]], clip=0.001)
    assert [st for _, st in rp] == [True, False]
    assert 0.1 < rp[0][0] < 0.5 < rp[1][0] < 0.9


def test_assorted_gradient_limits():
    b = make_benefit("logistic", h=0.5, s=4)
    x = np.linspace(0.02, 0.98, 9)
    # rho = 0 (and rho -> 0) is the random-group gradient
    assert np.allclose(assorted_gradient(x, b, 30, 0.0), dyn.benefit_gradient(x, b, 30))
    assert np.allclose(assorted_gradient(x, b, 30, 1e-7), dyn.benefit_gradient(x, b, 30), atol=1e-5)
    # linear benefit: Hamilton's rule, (1 + rho (n - 1)) / n at every frequency
    lin = make_benefit("linear")
    for rho in (0.2, 0.6):
        assert np.allclose(assorted_gradient(x, lin, 30, rho), (1 + rho * 29) / 30)
    # finite at the boundaries
    assert np.all(np.isfinite(assorted_gradient(np.array([0.0, 1.0]), b, 30, 0.5)))
    with pytest.raises(ValueError):
        assorted_gradient(x, b, 30, 1.0)


def test_assorted_gradient_matches_simulation():
    rng = np.random.default_rng(0)
    n, rho, x = 30, 0.3, 0.4
    b = make_benefit("logistic", h=0.5, s=4)
    bv = b(np.arange(n + 1), n)
    t = (1 - rho) / rho
    p = rng.beta(x * t, (1 - x) * t, 400_000)           # each group's producer fraction
    focal = rng.random(p.size) < p                         # focal's type
    others = rng.binomial(n - 1, p)                        # producers among the other n - 1
    mc = bv[others[focal] + 1].mean() - bv[others[~focal]].mean()
    assert assorted_gradient(x, b, n, rho)[0] == pytest.approx(mc, abs=0.004)


def test_recovers_equilibria_with_assortment():
    n, A, rho = 20, 4.0, 0.4
    b = make_benefit("logistic", h=0.5, s=8)
    costs = {"low": 0.46, "high": 0.49}   # G runs from 0.41 at the ends to 0.51 in the middle
    x0 = np.linspace(0.08, 0.92, 9)
    X0, X1, C = [], [], []
    for lab, c in costs.items():
        X0 += list(x0); X1 += list(_simulate(x0, b, n, A, A * c, rho=rho)); C += [lab] * x0.size
    fit = fit_frequency_change(X0, X1, C, n=n, kind="logistic", rho=rho, starts=[[0.5, 8.0]])
    assert fit.rho == rho and not fit.rho_estimated
    for lab, c in costs.items():
        true = dyn.equilibria_of(lambda z: assorted_gradient(z, b, n, rho) - c)
        est = fit.equilibria(lab)
        assert len(est) == len(true) >= 3
        for t_, e in zip(true, est):
            assert e.x == pytest.approx(t_.x, abs=0.03) and e.stable == t_.stable
    # estimating rho (few starts to keep the test quick) fits at least as well
    free = fit_frequency_change(X0, X1, C, n=n, kind="logistic", rho=None,
                                starts=[[0.5, 8.0]], rho_starts=(0.2, 0.6))
    assert free.rho_estimated and 0.0 <= free.rho <= 0.95
    assert free.rss <= fit.rss * 1.01 + 1e-9
    assert "rho" in free.summary()


def test_cost_and_scale_limits_are_respected():
    n = 10
    b = make_benefit("logistic", h=0.3, s=10)
    x0 = np.linspace(0.08, 0.92, 9)
    X1 = _simulate(x0, b, n, 3.0, 3.0 * 0.15)
    fit = fit_frequency_change(x0, X1, ["a"] * x0.size, n=n, kind="logistic", kappa_max=0.2, A_max=2.0)
    assert fit.A <= 2.0 + 1e-9 and fit.kappa["a"] <= 0.2 + 1e-9
