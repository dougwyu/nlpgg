from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.stats import beta as beta_dist

from nlpgg import dynamics as dyn
from nlpgg import smith2010 as S
from nlpgg.benefits import make_benefit

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="module")
def fig2a():
    d = pd.read_csv(DATA / "smith2010_fig2a_sporulation.csv")
    d["coop"] = d.genotype == "cooperator"
    return d


def test_fig2a_has_published_design(fig2a):
    # 48 replicates: 4 per genotype at each of the frequencies where it is present
    assert len(fig2a) == 48
    counts = fig2a.groupby(["genotype", "x"]).size()
    assert (counts == 4).all() and len(counts) == 12


def test_ancova_reproduces_published_statistics(fig2a):
    m = S.fit_ancova(fig2a.x, fig2a.coop, fig2a.log10_sporulation)
    assert m.c == pytest.approx(S.C_PUBLISHED, rel=0.03)
    F = S.sequential_f(fig2a.x, fig2a.coop, fig2a.log10_sporulation)
    for term, f_pub in S.F_PUBLISHED.items():
        assert F[term] == pytest.approx(f_pub, rel=0.03)


def test_inclusive_fitness_of_fig2c_population(fig2a):
    m = S.fit_ancova(fig2a.x, fig2a.coop, fig2a.log10_sporulation)
    g = pd.read_csv(DATA / "smith2010_fig2c_groups.csv")
    mom = S.group_moments(g.x, g.n_groups)
    assert mom["r"][0] == pytest.approx(S.R1_PUBLISHED, abs=0.02)
    ife = S.ife_groups(m.w_coop, m.w_def, g.x, g.n_groups)
    assert ife == pytest.approx(S.IFE_PUBLISHED, abs=0.001)


def test_exp_taylor_matches_function():
    q = np.array([0.3, -1.2, 2.0])
    f = S._exp_taylor(q, 60)
    x = 0.4
    assert np.polyval(f[::-1], x) == pytest.approx(np.exp(q[0] + q[1] * x + q[2] * x ** 2))


def test_generalised_rule_equals_mean_fitness_difference(fig2a):
    # Smith et al. Eq. 1 is an identity: r.b - c + m.d = E_C[w_C] - E_D[w_D]
    m = S.fit_ancova(fig2a.x, fig2a.coop, fig2a.log10_sporulation)
    G = np.array([0.05, 0.3, 0.6, 0.8, 0.95])
    k = np.array([2, 1, 3, 1, 2])
    rule = S.generalised_rule(S.taylor(m, 80), S.group_moments(G, k, 80))
    assert rule == pytest.approx(S.ife_groups(m.w_coop, m.w_def, G, k), rel=1e-6)


def test_ife_island_matches_quadrature():
    wc = lambda G: 0.1 + np.exp(3 * np.asarray(G)) / 20
    wd = lambda G: np.exp(4 * np.asarray(G)) / 30
    p, r1 = 0.3, 0.2
    th = 1 / r1 - 1
    a, b = th * p, th * (1 - p)
    ec = quad(lambda G: G * beta_dist.pdf(G, a, b) * wc(G), 0, 1, limit=200)[0] / p
    ed = quad(lambda G: (1 - G) * beta_dist.pdf(G, a, b) * wd(G), 0, 1, limit=200)[0] / (1 - p)
    assert S.ife_island(wc, wd, p, r1)[0] == pytest.approx(ec - ed, rel=1e-6)
    # limits: well mixed and fully segregated
    assert S.ife_island(wc, wd, p, 0.0)[0] == pytest.approx(wc(p) - wd(p))
    assert S.ife_island(wc, wd, p, 1.0)[0] == pytest.approx(wc(1.0) - wd(0.0))


def test_random_groups_reduce_to_nlpgg():
    n, c = 8, 0.05
    b = make_benefit("logistic", h=0.5, s=10)
    wc = lambda G: b(np.rint(np.asarray(G) * n), n) - c
    wd = lambda G: b(np.rint(np.asarray(G) * n), n)
    x = np.linspace(0.05, 0.95, 7)
    assert np.allclose(S.gradient_random_groups(wc, wd, x, n), dyn.gradient(x, b, n, c))


@pytest.mark.parametrize("genotype", ["shared", "amplitude"])
def test_fit_type_fitness_log_recovers_parameters(genotype):
    G = np.repeat([0.0, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 1.0], 3)
    b = make_benefit("logistic", h=0.75, s=18)(G, 1)
    AD = 0.2 if genotype == "amplitude" else 0.03
    wc = np.where(G > 0, 3e-6 + 0.03 * b, np.nan)
    wd = np.where(G < 1, 2e-7 + AD * b, np.nan)
    f = S.fit_type_fitness_log(G, wc, wd, kind="logistic", genotype=genotype)
    assert f.rss < 1e-8
    assert f.params["h"] == pytest.approx(0.75, rel=1e-3)
    assert f.params["A_D"] == pytest.approx(AD, rel=1e-3)
    assert f.c == pytest.approx(2e-7 - 3e-6, rel=1e-3)


def test_island_model_thresholds(fig2a):
    # Smith et al. Fig. 3A: cheaters invade a cooperator population only if r1 < ~0.6,
    # and where they can invade, cooperators stay at >= ~40%
    m = S.fit_ancova(fig2a.x, fig2a.coop, fig2a.log10_sporulation)
    assert S.ife_island(m.w_coop, m.w_def, 0.999, 0.55)[0] < 0
    assert S.ife_island(m.w_coop, m.w_def, 0.999, 0.67)[0] > 0
    for r1 in (0.0, 0.2, 0.5):
        stable = [e.x for e in S.equilibria_island(m.w_coop, m.w_def, r1) if e.stable]
        assert min(stable) > 0.38
