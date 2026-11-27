import numpy as np
import pytest

from nlpgg import dynamics as dyn
from nlpgg.benefits import make_benefit
from nlpgg.frequency import (fit_frequency_change, logit, rest_points_from_frequencies,
                             selection_from_frequencies)


def _simulate(x0, b, n, A, kappa, steps=200):
    """Exact (RK4) integration of d logit x / dt = A G(x) - kappa over t in [0, 1]."""
    l = logit(x0)
    h = 1.0 / steps

    def f(z):
        return A * dyn.benefit_gradient(1 / (1 + np.exp(-z)), b, n) - kappa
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
