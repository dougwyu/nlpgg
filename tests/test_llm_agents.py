"""Tests for nlpgg.llm_agents: payoffs, theory, and reproduction of the paper's numbers."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nlpgg import llm_agents as L

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/llm_agents/pgg_trials_all.json"
APP = ROOT / "applications/llm_agents"


def _paper_sigmoid(j, N=30, b=10, k=15, s=30):
    a = lambda i: 1 / (1 + np.exp(s * (k - i)))
    return b * (a(j) - a(0)) / (a(N) - a(0))


@pytest.mark.parametrize("j", [0, 1, 14, 15, 16, 29, 30])
def test_sigmoid_payoffs_match_paper_formula(j):
    coop, defect = L.payoffs(j, "sigmoid", c=4)
    assert defect == pytest.approx(_paper_sigmoid(j), abs=1e-9)
    assert coop == pytest.approx(defect - 4)


def test_linear_payoffs():
    assert L.payoffs(12, "npd", b=10, c=9) == pytest.approx((10 * 12 / 30 - 9, 4.0))


def test_predictions_match_paper():
    # Methods: x* ~ 0.71, 0.64, 0.58 at c = 0.1, 0.5, 1 (b = 10), all bistable;
    # critical cost about 1.44; universal defection for c >= 3 (b = 10) and all b = 20 costs
    for c, x in [(0.1, 0.708), (0.5, 0.635), (1, 0.581)]:
        p = L.predict("sigmoid", b=10, c=c)
        assert p["x_star"] == pytest.approx(x, abs=1e-3) and p["bistable"]
    assert L.critical_cost("sigmoid", b=10) == pytest.approx(1.4446, abs=1e-3)
    for b, c in [(10, 3), (10, 9), (20, 12), (20, 16)]:
        assert np.isnan(L.predict("sigmoid", b=b, c=c)["x_star"])
    assert L.predict("npd", c=4)["prediction"].startswith("defect")


def test_expected_gain_peaks_at_critical_cost():
    x = np.linspace(0, 1, 2001)
    assert L.expected_gain(x, "sigmoid").max() == pytest.approx(L.critical_cost("sigmoid"))


def test_wilson():
    lo, hi = L.wilson(0, 300)
    assert lo == 0 and hi == pytest.approx(0.0126, abs=1e-4)


# ---------------------------------------------------------------- reproduction
needs_data = pytest.mark.skipif(not DATA.exists(), reason="trial data not present")


@pytest.fixture(scope="module")
def outputs(tmp_path_factory):
    spec = importlib.util.spec_from_file_location("reproduce", APP / "reproduce_paper.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path_factory.mktemp("llm")
    mod.main(DATA, out)
    return out


@needs_data
def test_trial_counts():
    T = L.load_trials(DATA)
    assert len(T) == 259 and len(L.analysed(T)) == 256


@needs_data
def test_conditions_match_reference(outputs):
    new = pd.read_csv(outputs / "conditions_summary.csv")
    ref = pd.read_csv(APP / "reference_results/pgg_conditions_summary.csv")
    key = ["game", "framing", "b", "c"]
    ref = ref.rename(columns={"theory_primer": "theoryPrimer",
                              "explicit_randomize": "explicitRandomize"})
    m = new.merge(ref, on=key + ["theoryPrimer", "explicitRandomize"])
    assert len(m) == len(ref) == len(new) == 19
    assert (m["cooperators_x"] == m["cooperators_y"]).all()
    assert (m["valid"] == m["n_valid"]).all()
    assert np.allclose(m["ci_high_x"], m["ci_high_y"], atol=1e-3)
    # same equilibrium as the original solver wherever it found a mixture
    both = m["theoretical_mixed_x"].notna()
    assert (m["x_star"].notna() == both).all()
    assert np.allclose(m.loc[both, "x_star"], m.loc[both, "theoretical_mixed_x"], atol=2e-3)


@needs_data
@pytest.mark.parametrize("name", ["paper_tests.csv", "reasoning_keyword_summary.csv"])
def test_paper_numbers_match_reference(outputs, name):
    new = pd.read_csv(outputs / name)
    ref = pd.read_csv(APP / "reference_results" / name)
    assert list(new.columns) == list(ref.columns)
    pd.testing.assert_frame_equal(new, ref, check_dtype=False, rtol=1e-2)


def test_predict_linear_game_follows_c_over_b_against_1_over_N():
    # own contribution returns b/N to oneself, so cooperation is dominant when c/b < 1/N
    assert L.predict("npd", N=30, b=10, c=1)["prediction"] == "defect (dominant strategy)"
    low = L.predict("npd", N=30, b=10, c=0.2)
    assert low["prediction"] == "cooperate (dominant strategy)"
    assert low["stable"] == [1.0]
    neutral = L.predict("npd", N=30, b=30, c=1)
    assert neutral["prediction"].startswith("neutral")
    assert neutral["stable"] == [] and np.isnan(neutral["x_star"])
