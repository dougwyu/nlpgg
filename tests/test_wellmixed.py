import numpy as np
import pytest

from nlpgg import dynamics as dyn
from nlpgg import wellmixed as wm
from nlpgg.benefits import make_benefit


def test_variable_n_with_l0_equals_fixed_n():
    b = make_benefit("threshold", k=3)
    ns, w = wm.group_size_weights(10, 0)
    x = np.linspace(0, 1, 11)
    assert np.allclose(wm.gradient_variable_n(x, b, 0.1, ns, w), dyn.gradient(x, b, 10, 0.1))


def test_threshold_gradient_matches_ks_eq16():
    # K&S Eq. 16: Delta pi = C(N-1, k-1) x^(k-1) (1-x)^(N-k) - c
    from math import comb
    N, k, c = 8, 3, 0.1
    b = make_benefit("threshold", k=k)
    x = np.linspace(0.05, 0.95, 10)
    ks = comb(N - 1, k - 1) * x ** (k - 1) * (1 - x) ** (N - k) - c
    assert np.allclose(dyn.gradient(x, b, N, c), ks)


def test_density_dependent_k1_scales_with_occupancy():
    N, c = 8, 0.2
    b = make_benefit("threshold", k=1)
    xs = 1 - c ** (1 / (N - 1))
    for d in (0.0, 0.3, 0.6):
        assert wm.density_dependent_outcome(b, N, c, d) == pytest.approx(xs / (1 - d), abs=1e-8)
    assert wm.density_dependent_outcome(b, N, c, 0.9) == 1.0


def test_density_dependent_collapse_for_k_gt_1():
    N, c = 8, 0.2
    b = make_benefit("threshold", k=4)
    crit = wm.critical_death_rates(b, N, c)
    assert 0 < crit["d_fix"] < crit["d_collapse"] < 1
    d_mid = 0.5 * (crit["d_fix"] + crit["d_collapse"])
    assert wm.density_dependent_outcome(b, N, c, d_mid, q0=0.95) == 1.0
    assert wm.density_dependent_outcome(b, N, c, crit["d_collapse"] + 0.02, q0=1.0) == 0.0


def test_pairwise_abm_matches_replicator():
    b = make_benefit("threshold", k=3)
    st = dyn.stable_interior_equilibria(b, 8, 0.1)[0]
    r = wm.simulate_pairwise(b, 8, 0.1, x0=0.7, K=1000, generations=150, seed=3)
    assert r.mean_last(50) == pytest.approx(st, abs=0.04)


def test_density_abm_reaches_logistic_equilibrium():
    b = make_benefit("threshold", k=1)
    r = wm.simulate_density_dependent(b, 8, 0.2, d=0.4, K=1000, generations=150, seed=1)
    assert r.n[-50:].mean() == pytest.approx(600, rel=0.05)
