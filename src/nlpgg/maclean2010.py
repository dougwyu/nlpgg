"""MacLean et al. (2010, PLoS Biol 8:e1000486): yeast invertase producers (SUC2)
and non-producers (suc2) on sucrose, the same system as Gore et al. (2009).

The paper reports that the yield of a mixed population (final titre after the
sucrose is used up) is highest at an intermediate producer frequency (Fig. 1),
and that the relative fitness of producers falls with their frequency (Fig. 2),
giving a stable mixture.  The datasets are in ``data/maclean2010_*.csv`` (see
``data/README.md`` and ``dev/extract_maclean2010.py``).

This module loads them and fits the nonlinear public goods game to both kinds of
measurement at once:

* yield (log titre) of a mixture is taken to be affine in the mean fitness,
  ``a + B (k + Wbar(x))``, where fitness is read as doublings (log titre is the
  log of the inoculum plus doublings; this treats the log of the mean as the mean
  of the logs, which is close because the two types differ by < 15%);
* relative fitness of producers is ``(k + W_C(x)) / (k + W_D(x))``
  (``nlpgg.fit.relative_fitness``), with the same benefit, cost and baseline k.

Residuals are weighted by the published standard errors, so the minimised sum is
a chi-square that can be compared with its degrees of freedom.

Besides the families of ``nlpgg.fit`` ("linear", "power", "logistic"), the joint
fit accepts ``kind="monotone"`` (any non-decreasing benefit with b(0) = 0 and
b(n) = 1) and ``kind="free"``: every b(i), 0 < i < n, is a free parameter, with
b(0) = 0 and b(n) = 1 but no requirement that b increase.  A free benefit above 1
means that groups with some non-producers make more of the good than groups of
producers only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import chi2 as _chi2

from . import dynamics as dyn
from .benefits import BenefitFn
from .fit import _FAMILIES, _benefit

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

# Independent measurements reported in the paper (Results, first section)
GROWTH_RATE_PRODUCER = 0.56      # doublings per hour, pure SUC2 on sucrose agar
GROWTH_RATE_NONPRODUCER = 0.46   # doublings per hour, pure suc2 on sucrose agar
CHEMOSTAT_FITNESS_NONPRODUCER = 1.04  # suc2 relative to SUC2 in glucose (cost only)


def load(data_dir=None) -> dict:
    """The three datasets as DataFrames: ``fig1`` (yield), ``fig2`` (relative
    fitness, two treatments) and ``si`` (yield at 0.01% and 0.1% sucrose on agar
    and at 2% in shaken liquid)."""
    d = Path(data_dir) if data_dir is not None else DATA_DIR
    return {"fig1": pd.read_csv(d / "maclean2010_fig1_titre.csv"),
            "fig2": pd.read_csv(d / "maclean2010_fig2_relative_fitness.csv"),
            "si": pd.read_csv(d / "maclean2010_si_titre.csv")}


def baseline_from_growth_rates(c: float) -> float:
    """k implied by the pure-culture growth rates.

    A pure non-producer population has fitness w0 and a pure producer population
    w0 + A (1 - c), so their ratio 0.56 / 0.46 gives k = w0 / A =
    (1 - c) / (0.56 / 0.46 - 1), about 4.6 (1 - c).
    """
    return (1 - c) / (GROWTH_RATE_PRODUCER / GROWTH_RATE_NONPRODUCER - 1)


def cost_from_chemostat() -> float:
    """Cost c implied by the chemostat competition (suc2 4% fitter when only the
    cost acts), if the cost is the same fraction of baseline fitness on sucrose
    agar: c / k = 1 - 1/1.04, solved together with ``baseline_from_growth_rates``."""
    f = 1 - 1 / CHEMOSTAT_FITNESS_NONPRODUCER
    k0 = baseline_from_growth_rates(0.0)
    return f * k0 / (1 + f * k0)


def relative_fitness_floor(x, n: int, c: float, k: float, b: BenefitFn | None = None):
    """Lowest relative fitness of producers that any non-decreasing benefit allows:
    1 - c / (k + W_D(x)).  Without ``b`` it uses W_D = 0, the floor over all
    benefits."""
    wd = 0.0 if b is None else dyn.fitness_defector(x, b, n)
    return 1 - c / (k + wd)


def _free_benefit(bv) -> BenefitFn:
    bv = np.asarray(bv, float)
    return lambda i, m: bv[np.asarray(i, int)]


@dataclass
class JointFit:
    kind: str
    n: int
    treatment: str
    params: dict
    benefit_values: np.ndarray
    chi2_fig1: float
    chi2_fig2: float
    n_obs: int
    n_params: int
    benefit: BenefitFn = field(repr=False)

    @property
    def chi2(self) -> float:
        return self.chi2_fig1 + self.chi2_fig2

    @property
    def dof(self) -> int:
        return self.n_obs - self.n_params

    @property
    def p_value(self) -> float:
        return float(_chi2.sf(self.chi2, self.dof)) if self.dof > 0 else float("nan")

    @property
    def c(self) -> float:
        return self.params["c"]

    @property
    def k(self) -> float:
        return self.params["k"]

    def equilibria(self):
        return dyn.equilibria(self.benefit, self.n, self.c)


def fit_joint(n: int, kind: str = "logistic", treatment: str = "mixed", data=None,
              use_fig1: bool = True, use_fig2: bool = True,
              k_from_growth_rates: bool = False, starts: int = 30,
              seed: int = 0) -> JointFit:
    """Weighted least-squares fit of the game to Fig. 1 and/or Fig. 2.

    Parameters
    ----------
    n : int
        Group size.
    kind : {"linear", "power", "logistic", "monotone", "free"}
        Benefit family.  "monotone" is any non-decreasing benefit (b(i) built
        from n non-negative increments, so it has n - 1 free values); "free"
        lets b(1), ..., b(n-1) take any value in [-5, 10].
    treatment : {"mixed", "structured"}
        Which Fig. 2 treatment to use.  Fig. 1 is pooled over set-ups.
    use_fig1, use_fig2 : bool
        Which datasets enter the fit.
    k_from_growth_rates : bool
        Tie the baseline to the pure-culture growth rates,
        k = ``baseline_from_growth_rates(c)``, instead of fitting it.
    starts : int
        Number of random starting points (the best fit is kept).
    """
    if not (use_fig1 or use_fig2):
        raise ValueError("use at least one dataset")
    data = data or load()
    f1 = data["fig1"]
    f2 = data["fig2"][data["fig2"].treatment == treatment]
    x1, y1, s1 = f1.x.to_numpy(), f1.w_mean.to_numpy(), f1.se.to_numpy()
    x2, y2, s2 = f2.x.to_numpy(), f2.rel_fitness.to_numpy(), f2.se.to_numpy()
    P = dyn.binom_pmf(n, x1)
    Pm = dyn.binom_pmf(n - 1, x2)

    if kind == "free":
        tnames = [f"b{i}" for i in range(1, n)]
        tlo, thi = [-5.0] * (n - 1), [10.0] * (n - 1)
    elif kind == "monotone":
        tnames = [f"d{i}" for i in range(1, n + 1)]
        tlo, thi = [0.0] * n, [1.0] * n
    else:
        tnames, _, tlo, thi = _FAMILIES[kind]
    nt = len(tnames)
    head = (["a", "B"] if use_fig1 else []) + ([] if k_from_growth_rates else ["k"])
    names = head + list(tnames) + ["c"]
    lb = ([-np.inf, 1e-9] if use_fig1 else []) + ([] if k_from_growth_rates else [0.0]) \
        + list(tlo) + [0.0]
    ub = ([np.inf, np.inf] if use_fig1 else []) + ([] if k_from_growth_rates else [np.inf]) \
        + list(thi) + ([0.999] if k_from_growth_rates else [5.0 if kind == "free" else 1.0])

    def unpack(p):
        q = dict(zip(names, p))
        if k_from_growth_rates:
            q["k"] = baseline_from_growth_rates(q["c"])
        th = [q[t] for t in tnames]
        if kind == "free":
            bv = np.r_[0.0, th, 1.0]
        elif kind == "monotone":
            cs = np.cumsum(th)
            bv = np.r_[0.0, cs / max(cs[-1], 1e-12)]
        else:
            bv = _benefit(kind, th)(np.arange(n + 1), n)
        return q, np.asarray(bv, float)

    def parts(p):
        q, bv = unpack(p)
        r1 = r2 = np.zeros(0)
        if use_fig1:
            wbar = P @ bv - q["c"] * x1
            r1 = (q["a"] + q["B"] * (q["k"] + wbar) - y1) / s1
        if use_fig2:
            wd = q["k"] + Pm @ bv[:-1]
            r2 = ((q["k"] + Pm @ bv[1:] - q["c"]) / np.maximum(wd, 1e-12) - y2) / s2
        return r1, r2

    def resid(p):
        return np.concatenate(parts(p))

    rng = np.random.default_rng(seed)
    best = None
    for _ in range(max(starts, 1)):
        p0 = []
        for nm, lo, hi in zip(names, lb, ub):
            if nm == "a":
                p0.append(float(np.min(y1)) - 0.05)
            elif nm == "B":
                p0.append(float(np.ptp(y1)) + 1e-3)
            elif nm == "k":
                p0.append(float(10 ** rng.uniform(-2, 1)))
            elif nm == "s":
                p0.append(float(10 ** rng.uniform(0, 2)))
            elif nm.startswith("b"):
                p0.append(float(rng.uniform(0, 3)))
            elif nm.startswith("d"):
                p0.append(float(rng.uniform(0.01, 1)))
            else:
                p0.append(float(rng.uniform(lo if np.isfinite(lo) else 0, min(hi, 2.0))))
        p0 = np.clip(p0, np.array(lb) + 1e-9, np.array(ub) - 1e-9)
        res = least_squares(resid, p0, bounds=(lb, ub))
        if best is None or res.cost < best.cost:
            best = res
    q, bv = unpack(best.x)
    r1, r2 = parts(best.x)
    return JointFit(kind=kind, n=n, treatment=treatment, params={k: float(v) for k, v in q.items()},
                    benefit_values=bv, chi2_fig1=float(r1 @ r1), chi2_fig2=float(r2 @ r2),
                    n_obs=r1.size + r2.size,
                    n_params=best.x.size - (kind == "monotone"),  # increments have one spare scale
                    benefit=_free_benefit(bv))
