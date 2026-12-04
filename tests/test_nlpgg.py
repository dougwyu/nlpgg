import numpy as np
import pytest

import nlpgg
from nlpgg import dynamics as dyn
from nlpgg import gore2009
from nlpgg.benefits import make_benefit


def test_logistic_normalised_and_linear_limit():
    b = make_benefit("logistic", h=0.4, s=10)
    v = b(np.arange(11), 10)
    assert v[0] == pytest.approx(0) and v[-1] == pytest.approx(1)
    assert np.all(np.diff(v) > 0)
    lin = make_benefit("logistic", h=0.4, s=1e-9)(np.arange(11), 10)
    assert np.allclose(lin, np.arange(11) / 10)


def test_mean_fitness_identity():
    b = make_benefit("logistic", h=0.3, s=8)
    n, c = 12, 0.07
    x = np.linspace(0, 1, 21)
    wbar = x * dyn.fitness_cooperator(x, b, n, c) + (1 - x) * dyn.fitness_defector(x, b, n)
    assert np.allclose(wbar, dyn.mean_fitness(x, b, n, c))


@pytest.mark.parametrize("n,c", [(5, 0.1), (10, 0.05), (20, 0.3)])
def test_volunteers_dilemma_closed_form(n, c):
    b = make_benefit("threshold", k=1)
    stable = dyn.stable_interior_equilibria(b, n, c)
    assert len(stable) == 1
    assert stable[0] == pytest.approx(1 - c ** (1 / (n - 1)), abs=1e-8)


def test_linear_public_good_is_a_tragedy():
    b = make_benefit("linear")
    n = 10
    eqs = dyn.equilibria(b, n, c=0.15)  # c > 1/n
    assert eqs[0].stable and not eqs[-1].stable
    assert [e for e in eqs if 0 < e.x < 1] == []
    assert np.allclose(dyn.gradient(np.linspace(0, 1, 5), b, n, 0.15), 1 / n - 0.15)


def test_sigmoid_has_stable_and_unstable_interior_points():
    b = make_benefit("logistic", h=0.5, s=10)
    eqs = dyn.equilibria(b, 10, 0.15)
    interior = [e for e in eqs if 0 < e.x < 1]
    assert [e.stable for e in interior] == [False, True]


def test_critical_cost_separates_regimes():
    b = make_benefit("logistic", h=0.5, s=10)
    cc = dyn.critical_cost(b, 10)
    assert dyn.stable_interior_equilibria(b, 10, cc * 0.95)
    assert not dyn.stable_interior_equilibria(b, 10, cc * 1.05)


def test_gore_is_nlpgg_at_mean_group_composition():
    eps = 0.01
    b, n = gore2009.nlpgg_equivalent(alpha=0.15, eps=eps)
    assert n == 100
    x = np.linspace(0.05, 0.95, 7)
    pc, pd = gore2009.payoffs(x, alpha=0.15, eps=eps, c=0.0)
    mean_i_coop = 1 + (n - 1) * x      # focal cooperator + expected others
    mean_i_def = (n - 1) * x
    assert np.allclose(pc, b(mean_i_coop, n))
    assert np.allclose(pd, b(mean_i_def, n))


def test_gore_cost_round_trip():
    c = gore2009.cost_from_equilibrium(0.3)
    assert gore2009.equilibrium(c=c) == pytest.approx(0.3, abs=1e-8)


def _synthetic(n=10, h=0.4, s=10.0, c=0.1, sd=0.005, seed=1):
    rng = np.random.default_rng(seed)
    b = make_benefit("logistic", h=h, s=s)
    x = np.repeat(np.linspace(0.05, 0.95, 10), 3)
    wc = 0.2 + dyn.fitness_cooperator(x, b, n, c) + rng.normal(0, sd, x.size)
    wd = 0.2 + dyn.fitness_defector(x, b, n) + rng.normal(0, sd, x.size)
    wbar = 0.2 + dyn.mean_fitness(x, b, n, c) + rng.normal(0, sd, x.size)
    return x, wc, wd, wbar


def test_type_fitness_recovers_parameters():
    x, wc, wd, _ = _synthetic()
    fit = nlpgg.fit_type_fitness(x, wc, wd, n=10)
    assert fit.params["h"] == pytest.approx(0.4, abs=0.05)
    assert fit.params["s"] == pytest.approx(10, rel=0.3)
    assert fit.params["c"] == pytest.approx(0.1, abs=0.02)


def test_mean_fitness_prefers_nonlinear_over_linear():
    x, _, _, wbar = _synthetic()
    ranked = nlpgg.compare_models(nlpgg.fit_mean_fitness, x, wbar, n=10, c=0.1)
    assert ranked[0][0] != "linear"
    linear_delta = dict((k, d) for k, _, d in ranked)["linear"]
    assert linear_delta > 10


def test_conclusion_map_shape_and_values():
    b = make_benefit("logistic", h=0.5, s=10)
    m = nlpgg.conclusion_map(b, ns=(5, 10), costs=[0.01, 0.15, 0.9])
    assert m["outcome"].shape == (2, 3)
    assert m["outcome"][1, 2] == 0   # very high cost: Tragedy
    assert m["outcome"][1, 1] == 1   # Fig. 2 parameters: coexistence


def test_founders_no_effect_when_growth_flat():
    from nlpgg import founders
    # equal growth everywhere: global change = mean within-group change
    v = founders.global_change_poisson(lambda q: np.ones_like(q), lambda q: -0.1 * q * (1 - q), 3.0)
    assert v < 0


def test_founders_simpson_paradox():
    from nlpgg import founders
    # producers lose within groups but high-p groups grow much more
    small = founders.global_change_poisson(lambda q: 0.1 + q, lambda q: -0.03 * q * (1 - q), 2.0)
    large = founders.global_change_poisson(lambda q: 0.1 + q, lambda q: -0.03 * q * (1 - q), 200.0)
    assert small > 0 > large


def test_gore_glucose_reduces_cooperation():
    x0 = gore2009.equilibrium(c=0.01, g=0.0)
    x1 = gore2009.equilibrium(c=0.01, g=1e-3)
    assert x1 < x0
    assert gore2009.equilibrium(c=0.01, model="full") > 0


def test_logistic_matches_direct_formula_and_survives_saturation():
    i = np.arange(11)
    for h, s in [(0.4, 10), (0.2, 3), (0.9, 40), (1.3, 0.5)]:
        lg = lambda j: 1 / (1 + np.exp(s * (h - j / 10)))
        direct = (lg(i) - lg(0)) / (lg(10) - lg(0))
        assert np.allclose(make_benefit("logistic", h=h, s=s)(i, 10), direct, rtol=1e-10, atol=0)
    # saturated at both ends: the direct formula gives 0/0 here
    v = make_benefit("logistic", h=-0.4, s=150)(i, 10)
    assert np.all(np.isfinite(v)) and v[0] == 0 and v[-1] == 1 and np.all(np.diff(v) >= -1e-12)


def test_gore_fit_finds_global_optimum_with_alpha_fixed():
    import pandas as pd
    from pathlib import Path
    d = Path(__file__).resolve().parent.parent / "data" / "gore2009"
    eq = pd.read_csv(d / "equilibria_supfig12.csv")
    chis = gore2009.histidine_costs(pd.read_csv(d / "growth_vs_histidine_supfig6.csv"))
    _, L = gore2009.fit_equilibria(eq, chis, fixed=dict(alpha=1.0), x0=[-1.5, 1, 0.01, -1])
    assert L == pytest.approx(199.0368, abs=1e-3)   # local Nelder-Mead stopped at 233


# ---- linear benefit at c = 1/n: the gradient is identically zero (neutral) ----
@pytest.mark.parametrize("n", [4, 5, 10, 20])
def test_linear_at_c_equal_1_over_n_is_neutral(n):
    # beta(x) = 1/n - c = 0 for every x; floating-point noise used to give hundreds of
    # spurious rest points (n = 4, 5, 20) or a brentq ValueError (n = 10)
    with pytest.raises(dyn.NeutralDynamicsError, match="neutral"):
        dyn.equilibria(make_benefit("linear"), n, 1 / n)
    assert issubclass(dyn.NeutralDynamicsError, ValueError)


@pytest.mark.parametrize("n", [4, 5, 10, 20])
def test_linear_next_to_c_equal_1_over_n_is_clean(n):
    b = make_benefit("linear")
    below = dyn.equilibria(b, n, 1 / n - 1e-6)      # cooperation pays: x = 1 stable
    above = dyn.equilibria(b, n, 1 / n + 1e-6)      # Tragedy: x = 0 stable
    assert [(e.x, e.stable) for e in below] == [(0.0, False), (1.0, True)]
    assert [(e.x, e.stable) for e in above] == [(0.0, True), (1.0, False)]


def test_conclusion_map_and_phase_table_mark_neutral_cells():
    b = make_benefit("linear")
    m = nlpgg.conclusion_map(b, ns=(5, 10), costs=[0.1, 0.2, 0.3])
    assert m["outcome"].tolist() == [[2, -1, 0], [-1, 0, 0]]
    rows = dyn.phase_table(b, 10, [0.05, 0.1, 0.2])
    assert [r["neutral"] for r in rows] == [False, True, False]
    assert rows[1]["stable_interior"] == [] and rows[1]["unstable_interior"] == []
    assert rows[0]["x1_stable"] and rows[2]["x0_stable"]


def test_gore_template_has_the_columns_the_fit_reads():
    from pathlib import Path
    import pandas as pd
    root = Path(__file__).resolve().parents[1] / "data"
    tmpl = pd.read_csv(root / "templates/gore2009_equilibria_template.csv")
    data = pd.read_csv(root / "gore2009/equilibria_supfig12.csv")
    assert list(tmpl.columns) == list(data.columns)
    assert gore2009.predict_equilibria(tmpl, {}, -2.3, 0.15, 0.13, -2.0).size == 0


def test_summary_of_a_neutral_linear_fit_says_neutral():
    x = np.linspace(0, 1, 11)
    w = 0.2 + 0.5 * x + 0.01 * np.sin(7 * x)          # any data: c = 1/n is fixed below
    fit = nlpgg.fit_mean_fitness(x, w, n=10, c=0.1, kind="linear")
    assert "equilibria: neutral" in fit.summary()
