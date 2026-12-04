"""One-shot public goods games played by LLM agents (Yu et al., in preparation).

Groups of N = 30 independent Claude agents each chose once to cooperate (pay c)
or defect. Every player received B(j), where j is the number of cooperators:

* linear game (``game="npd"``):  B(j) = b j / N
* nonlinear game (``game="sigmoid"``, Archetti & Scheuring 2011):
  a(i) = 1 / (1 + exp[s (k - i)]),  B(j) = b [a(j) - a(0)] / [a(N) - a(0)]

This is ``nlpgg.benefits.logistic_benefit`` with h = k/N and steepness s*N,
scaled by b, so every theoretical prediction here comes from the same solver as
the rest of the package (``nlpgg.dynamics``), with cost c/b.

The trial records are the JSON exported by the experiment runner
(``applications/llm_agents/pgg_runner.html``); the full data set is
``data/llm_agents/pgg_trials_all.json``.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import dynamics as dyn
from .benefits import BenefitFn, linear_benefit, logistic_benefit

#: Trials with fewer valid decisions than this are excluded (90% of 30).
MIN_VALID = 27

#: Fields that define an experimental condition.
CONDITION = ["game", "framing", "theoryPrimer", "explicitRandomize", "N", "b", "c", "k", "s"]

#: Keyword stems used for the agents' reasoning statements in the paper.
KEYWORDS = {
    "pivotal": r"pivot",
    "threshold": r"threshold|critical mass|inflection|tipping",
    "dominance": r"dominant|free[- ]?rid",
}


# ---------------------------------------------------------------- payoffs and theory
def benefit_function(game: str, N: int, k: float = 15, s: float = 30) -> BenefitFn:
    """The game's benefit as an nlpgg benefit function (maximum 1; multiply by b).

    ``game="npd"`` gives the linear benefit; ``game="sigmoid"`` gives the paper's
    logistic with midpoint k (in players) and steepness s (per player).
    """
    if game == "npd":
        return lambda i, n: linear_benefit(i, n)
    if game == "sigmoid":
        return lambda i, n: logistic_benefit(i, n, h=k / N, s=s * N)
    raise ValueError(f"unknown game {game!r}; use 'npd' or 'sigmoid'")


def payoffs(j: int, game: str, N: int = 30, b: float = 10, c: float = 1,
            k: float = 15, s: float = 30) -> tuple[float, float]:
    """(cooperator payoff, defector payoff) when j of N players cooperate."""
    B = b * float(benefit_function(game, N, k, s)(np.array([j]), N)[0])
    return B - c, B


def expected_gain(x, game: str, N: int = 30, b: float = 10, k: float = 15,
                  s: float = 30) -> np.ndarray:
    """Expected gain from one's own cooperation when each other player cooperates
    with probability x: sum_m P(m of N-1) [B(m+1) - B(m)].

    Cooperating pays (in expectation) where this exceeds c. Its maximum over x is
    the critical cost above which universal defection is the only stable outcome.
    """
    return b * dyn.benefit_gradient(x, benefit_function(game, N, k, s), N)


def critical_cost(game: str, N: int = 30, b: float = 10, k: float = 15,
                  s: float = 30) -> float:
    """Largest cost at which some cooperation can be an equilibrium (in units of b's currency)."""
    return b * dyn.critical_cost(benefit_function(game, N, k, s), N)


def predict(game: str, N: int = 30, b: float = 10, c: float = 1, k: float = 15,
            s: float = 30) -> dict:
    """Equilibrium prediction for one condition, from ``nlpgg.dynamics.equilibria``.

    Returns a dict with ``x_star`` (largest stable interior cooperation
    probability, NaN if none), ``stable`` and ``unstable`` (all rest points),
    ``bistable`` (universal defection also stable) and a text ``prediction``.

    In the linear game (``npd``) one's own contribution returns b/N to oneself, so
    defection is dominant when c/b > 1/N, cooperation when c/b < 1/N, and at
    c/b = 1/N the choice makes no difference to one's payoff (neutral).
    """
    try:
        eqs = dyn.equilibria(benefit_function(game, N, k, s), N, c / b)
    except dyn.NeutralDynamicsError:
        return {"x_star": float("nan"), "stable": [], "unstable": [], "bistable": False,
                "prediction": "neutral: cooperating neither gains nor loses (c/b = 1/N)"}
    stable = [e.x for e in eqs if e.stable]
    unstable = [e.x for e in eqs if not e.stable]
    interior = [x for x in stable if 0 < x < 1]
    x0 = eqs[0].stable
    if game == "npd":
        text = "cooperate (dominant strategy)" if eqs[-1].stable else "defect (dominant strategy)"
    elif interior:
        text = f"mixed: cooperate with probability {max(interior):.3f}"
        if x0:
            text += " (bistable with universal defection)"
    elif eqs[-1].stable:
        text = "universal cooperation"
    else:
        text = "universal defection (only stable outcome)"
    return {"x_star": max(interior) if interior else float("nan"), "stable": stable,
            "unstable": unstable, "bistable": bool(interior and x0), "prediction": text}


# ---------------------------------------------------------------- data
def load_trials(path) -> list[dict]:
    """Read one or more trial-level JSON exports (a path or a list of paths)."""
    paths = [path] if isinstance(path, (str, Path)) else list(path)
    out: list[dict] = []
    for p in paths:
        out += json.loads(Path(p).read_text())
    return out


def analysed(trials: list[dict], min_valid: int = MIN_VALID) -> list[dict]:
    """Trials kept for analysis: at least ``min_valid`` valid decisions."""
    return [t for t in trials if t["validCount"] >= min_valid]


def trial_table(trials: list[dict], min_valid: int = MIN_VALID) -> pd.DataFrame:
    """One row per trial (no agent texts), with an ``analysed`` flag."""
    cols = ["timestamp"] + CONDITION + ["modelTier", "j", "validCount", "errorCount",
                                        "cooperatorPayoff", "defectorPayoff"]
    df = pd.DataFrame([{c: t.get(c) for c in cols} for t in trials])
    df["analysed"] = df["validCount"] >= min_valid
    return df.sort_values("timestamp").reset_index(drop=True)


def wilson(x: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion x/n."""
    if n == 0:
        return float("nan"), float("nan")
    p = x / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def summarise(trials: list[dict], min_valid: int = MIN_VALID,
              theory: bool = True) -> pd.DataFrame:
    """Cooperation per condition, pooled over analysed trials, with Wilson 95% CIs
    and (if ``theory``) the equilibrium prediction for each condition."""
    df = trial_table(trials, min_valid)
    df = df[df["analysed"]]
    g = (df.groupby(CONDITION, dropna=False)
           .agg(trials=("j", "size"), cooperators=("j", "sum"),
                valid=("validCount", "sum"), errors=("errorCount", "sum"))
           .reset_index())
    g["rate"] = g["cooperators"] / g["valid"]
    ci = [wilson(int(a), int(n)) for a, n in zip(g["cooperators"], g["valid"])]
    g["ci_low"] = [lo for lo, _ in ci]
    g["ci_high"] = [hi for _, hi in ci]
    if theory:
        preds = [predict(r.game, int(r.N), r.b, r.c, r.k, r.s) for r in g.itertuples()]
        g["x_star"] = [p["x_star"] for p in preds]
        g["prediction"] = [p["prediction"] for p in preds]
    return g.sort_values(["game", "framing", "theoryPrimer", "explicitRandomize", "b", "c"]
                         ).reset_index(drop=True)


def _select(trials, **cond):
    return [t for t in trials if all(t.get(k) == v for k, v in cond.items())]


def pooled(trials: list[dict], min_valid: int = MIN_VALID, **cond) -> tuple[int, int]:
    """(cooperators, valid decisions) over analysed trials matching ``cond``
    (e.g. ``game="sigmoid", c=1, framing="neutral"``)."""
    sel = _select(analysed(trials, min_valid), **cond)
    return sum(t["j"] for t in sel), sum(t["validCount"] for t in sel)


def compare(trials: list[dict], a: dict, b: dict, min_valid: int = MIN_VALID) -> dict:
    """Fisher's exact test (two-sided) between two conditions, each a dict of
    trial fields. Unit = agent decision, pooled over analysed trials."""
    from scipy.stats import fisher_exact

    xa, na = pooled(trials, min_valid, **a)
    xb, nb = pooled(trials, min_valid, **b)
    if na == 0 or nb == 0:
        raise ValueError("no analysed trials match one of the conditions")
    odds, p = fisher_exact([[xa, na - xa], [xb, nb - xb]])
    return {"a": f"{xa}/{na}", "rate_a": xa / na, "b": f"{xb}/{nb}", "rate_b": xb / nb,
            "odds_ratio": odds, "p": p}


def statements(trials: list[dict], min_valid: int = MIN_VALID, **cond) -> list[str]:
    """Reasoning statements of valid decisions in analysed trials matching ``cond``."""
    return [a.get("reasoning") or "" for t in _select(analysed(trials, min_valid), **cond)
            for a in t["agents"] if a.get("decision")]


def keyword_rates(trials: list[dict], keywords: dict | None = None,
                  min_valid: int = MIN_VALID, **cond) -> dict:
    """Fraction of reasoning statements matching each keyword regex (case-insensitive)."""
    kw = KEYWORDS if keywords is None else keywords
    st = statements(trials, min_valid, **cond)
    out = {"statements": len(st)}
    for name, rx in kw.items():
        r = re.compile(rx, re.I)
        out[name] = sum(bool(r.search(s)) for s in st) / len(st) if st else float("nan")
    return out
