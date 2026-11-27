"""Estimate benefit-function parameters from data and draw conclusions about the dynamics.

Three kinds of data are supported:

1. ``fit_mean_fitness`` - growth (or yield) of mixed populations measured at
   several cooperator fractions x (e.g. Archetti et al. 2015 PNAS, IGF-II;
   MacLean et al. 2010; Chuang et al. 2009).  Model:

       w(x) = w0 + A * [ sum_j p_{j,n}(x) b(j) - c x ]

2. ``fit_type_fitness`` - fitness of cooperators and of defectors measured
   separately in the same mixtures (e.g. from frequency change plus total
   growth).  Model: w_C = w0 + A W_C(x), w_D = w0 + A W_D(x).  The difference
   between the two curves identifies c, which mean fitness alone cannot do
   (see the identifiability warning below).

3. ``fit_benefit_curve`` - benefit observed directly as a function of the
   number of cooperators in a group (e.g. hunting success vs number of hunters,
   MacNulty et al. 2011).  Model: y(i) = y0 + A b(i).

All fits are least squares (scipy.optimize.least_squares) and return a
``FitResult`` with estimates, approximate standard errors, AIC and the fitted
benefit function, which can be passed straight to ``nlpgg.dynamics``.

Identifiability warning.  From mean fitness alone, group size n and steepness s
trade off (a steep curve in small groups looks like a shallow one in large
groups once averaged).  The cost is not identified at all: moving a straight
line from the cost into the benefit leaves the growth curve exactly unchanged,
but moves the equilibria (``nlpgg.theory.equivalent_fits`` lists the family).
With the logistic family, a free cost is pinned only by the logistic shape,
not by the data.  Rest points are where the growth curve has slope (n - 1)
times the cost in units of growth (``nlpgg.theory.rest_points_from_growth_curve``),
so the conclusion needs that cost, or fitness measured separately for the two
types (``fit_type_fitness``).  Treat n as known, or use ``profile_group_size``
and ``conclusion_map`` to report how the conclusion depends on n and c.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from . import dynamics as dyn
from .benefits import BenefitFn, make_benefit

# ----------------------------------------------------------------------------
# benefit families and their parameters
# ----------------------------------------------------------------------------
_FAMILIES = {
    # name: (param names, initial values, lower bounds, upper bounds)
    "linear": ([], [], [], []),
    "logistic": (["h", "s"], [0.5, 5.0], [-0.5, 1e-3], [1.5, 200.0]),
    "power": (["alpha"], [0.5], [1e-3], [10.0]),
}


def _benefit(kind: str, theta) -> BenefitFn:
    names = _FAMILIES[kind][0]
    return make_benefit(kind, **dict(zip(names, theta)))


@dataclass
class FitResult:
    kind: str
    n: int
    params: dict
    stderr: dict
    rss: float
    n_obs: int
    n_params: int
    aic: float
    benefit: BenefitFn = field(repr=False)
    data_kind: str = ""

    @property
    def c(self) -> float | None:
        return self.params.get("c")

    def equilibria(self, c: float | None = None, n: int | None = None):
        """Equilibria implied by the fitted benefit curve (cost and n overridable)."""
        c = self.c if c is None else c
        if c is None:
            raise ValueError("cost c was not estimated; pass c explicitly")
        return dyn.equilibria(self.benefit, n or self.n, c)

    def summary(self) -> str:
        lines = [f"{self.data_kind} fit, benefit = {self.kind}, n = {self.n}",
                 f"  observations = {self.n_obs}, parameters = {self.n_params}, "
                 f"RSS = {self.rss:.4g}, AIC = {self.aic:.2f}"]
        for k, v in self.params.items():
            se = self.stderr.get(k, np.nan)
            lines.append(f"  {k:>6} = {v:.4g}  (SE {se:.2g})")
        if self.c is not None:
            eq = self.equilibria()
            lines.append("  equilibria: " + ", ".join(
                f"{e.x:.3f} ({'stable' if e.stable else 'unstable'})" for e in eq))
        return "\n".join(lines)


def _aic(rss: float, m: int, k: int) -> float:
    rss = max(rss, 1e-300)
    return m * np.log(rss / m) + 2 * k


def _stderr(res, m: int) -> np.ndarray:
    k = res.x.size
    dof = max(m - k, 1)
    s2 = 2 * res.cost / dof
    try:
        cov = np.linalg.pinv(res.jac.T @ res.jac) * s2
        return np.sqrt(np.clip(np.diag(cov), 0, np.inf))
    except np.linalg.LinAlgError:  # pragma: no cover
        return np.full(k, np.nan)


def _pack(kind, theta_names, fit_c, c_fixed, res, m, n, data_kind, extra_names):
    names = list(extra_names) + list(theta_names) + (["c"] if fit_c else [])
    se = _stderr(res, m)
    params = dict(zip(names, map(float, res.x)))
    if not fit_c and c_fixed is not None:
        params["c"] = float(c_fixed)
    rss = float(2 * res.cost)
    k = res.x.size
    theta = [params[p] for p in theta_names]
    return FitResult(kind=kind, n=n, params=params, stderr=dict(zip(names, map(float, se))),
                     rss=rss, n_obs=m, n_params=k, aic=float(_aic(rss, m, k)),
                     benefit=_benefit(kind, theta), data_kind=data_kind)


# ----------------------------------------------------------------------------
# 1. mean fitness of mixed populations
# ----------------------------------------------------------------------------
def fit_mean_fitness(x, w, n: int, kind: str = "logistic", c: float | None = None,
                     x0: dict | None = None) -> FitResult:
    """Fit whole-population fitness of mixtures to w0 + A [B_n[b](x) - c x].

    Parameters
    ----------
    x : array-like
        Cooperator (producer) fraction of each mixture, 0..1.
    w : array-like
        Measured fitness / growth rate / yield of each mixture (replicates may be
        given as separate rows with repeated x).
    n : int
        Group size (interaction neighbourhood).  Not identifiable from these data
        on its own - see ``profile_group_size``.
    kind : {"logistic", "power", "linear"}
        Benefit family.  "linear" is the N-person Prisoner's Dilemma null model.
    c : float, optional
        Fix the cost (cost/benefit ratio) if measured independently.  If None it
        is estimated, but expect a large standard error.
    x0 : dict, optional
        Starting values, e.g. {"h": 0.3, "s": 10}.
    """
    x = np.asarray(x, float)
    w = np.asarray(w, float)
    names, init, lo, hi = _FAMILIES[kind]
    init = [(x0 or {}).get(k, v) for k, v in zip(names, init)]
    fit_c = c is None
    w_rng = max(np.ptp(w), 1e-6)
    p0 = [float(w.min()), w_rng] + init + ([0.1] if fit_c else [])
    lb = [-np.inf, 1e-9] + lo + ([0.0] if fit_c else [])
    ub = [np.inf, np.inf] + hi + ([1.0] if fit_c else [])
    P = dyn.binom_pmf(n, x)
    ntheta = len(names)

    def resid(p):
        w0, A = p[0], p[1]
        theta = p[2:2 + ntheta]
        cc = p[-1] if fit_c else c
        bv = _benefit(kind, theta)(np.arange(n + 1), n)
        return w0 + A * (P @ bv - cc * x) - w

    res = least_squares(resid, p0, bounds=(lb, ub))
    return _pack(kind, names, fit_c, c, res, len(w), n, "mean-fitness", ["w0", "A"])


# ----------------------------------------------------------------------------
# 2. cooperator and defector fitness measured separately
# ----------------------------------------------------------------------------
def fit_type_fitness(x, w_coop, w_def, n: int, kind: str = "logistic",
                     x0: dict | None = None) -> FitResult:
    """Jointly fit cooperator and defector fitness in the same mixtures.

    Model: w_coop = w0 + A W_C(x),  w_def = w0 + A W_D(x).  The gap between the
    curves pins down the cost c.  Mixtures with x = 0 have no cooperators and
    x = 1 no defectors: pass NaN for the missing type; NaNs are dropped.
    """
    x = np.asarray(x, float)
    wc = np.asarray(w_coop, float)
    wd = np.asarray(w_def, float)
    mc, md = ~np.isnan(wc), ~np.isnan(wd)
    names, init, lo, hi = _FAMILIES[kind]
    init = [(x0 or {}).get(k, v) for k, v in zip(names, init)]
    allw = np.concatenate([wc[mc], wd[md]])
    p0 = [float(allw.min()), max(np.ptp(allw), 1e-6)] + init + [0.1]
    lb = [-np.inf, 1e-9] + lo + [0.0]
    ub = [np.inf, np.inf] + hi + [1.0]
    Pm = dyn.binom_pmf(n - 1, x)
    ntheta = len(names)

    def resid(p):
        w0, A = p[0], p[1]
        theta = p[2:2 + ntheta]
        cc = p[-1]
        bv = _benefit(kind, theta)(np.arange(n + 1), n)
        WC = Pm @ bv[1:] - cc
        WD = Pm @ bv[:-1]
        return np.concatenate([(w0 + A * WC - wc)[mc], (w0 + A * WD - wd)[md]])

    res = least_squares(resid, p0, bounds=(lb, ub))
    return _pack(kind, names, True, None, res, int(mc.sum() + md.sum()), n,
                 "type-specific-fitness", ["w0", "A"])


# ----------------------------------------------------------------------------
# 3. benefit observed directly vs number of cooperators
# ----------------------------------------------------------------------------
def fit_benefit_curve(i, y, n: int, kind: str = "logistic",
                      x0: dict | None = None) -> FitResult:
    """Fit y(i) = y0 + A b(i) to a benefit measured at i cooperators (0..n).

    The cost is not estimated (these data rarely contain it); use
    ``FitResult.equilibria(c=...)`` or ``conclusion_map`` to scan costs.
    """
    i = np.asarray(i, float)
    y = np.asarray(y, float)
    names, init, lo, hi = _FAMILIES[kind]
    init = [(x0 or {}).get(k, v) for k, v in zip(names, init)]
    p0 = [float(y.min()), max(np.ptp(y), 1e-6)] + init
    lb = [-np.inf, 1e-9] + lo
    ub = [np.inf, np.inf] + hi
    ntheta = len(names)

    def resid(p):
        return p[0] + p[1] * _benefit(kind, p[2:2 + ntheta])(i, n) - y

    res = least_squares(resid, p0, bounds=(lb, ub))
    return _pack(kind, names, False, None, res, len(y), n, "benefit-curve", ["y0", "A"])


# ----------------------------------------------------------------------------
# model comparison and robustness of conclusions
# ----------------------------------------------------------------------------
def compare_models(fit_fn, *args, kinds=("linear", "power", "logistic"), **kwargs):
    """Fit several benefit families with the same data and rank them by AIC.

    ``fit_fn`` is one of the fit functions above; remaining arguments are passed
    through.  Returns a list of (kind, FitResult, delta_AIC) sorted best first.
    A linear model that is not clearly worse than the nonlinear ones means the
    data cannot distinguish a nonlinear public good from Hardin's commons.
    """
    fits = [(k, fit_fn(*args, kind=k, **kwargs)) for k in kinds]
    best = min(f.aic for _, f in fits)
    return sorted(((k, f, f.aic - best) for k, f in fits), key=lambda t: t[2])


def profile_group_size(fit_fn, ns, *args, **kwargs):
    """Refit for each group size n in ``ns``; returns a list of FitResults.

    Look at how flat AIC is across n (identifiability) and whether the
    predicted equilibria change (robustness of the conclusion).
    """
    return [fit_fn(*args, n=int(n), **kwargs) for n in ns]


def conclusion_map(benefit: BenefitFn | None = None, ns=(5, 10, 20, 50),
                   costs=np.linspace(0.01, 0.5, 50), fit_fn=None, fit_args=(),
                   fit_kwargs=None):
    """Classify the dynamics over a grid of group size n and cost c.

    Either pass a fixed ``benefit`` (applied at every n), or pass ``fit_fn`` with
    ``fit_args``/``fit_kwargs`` to refit the benefit at each n.

    Returns a dict with arrays ``ns``, ``costs`` and an integer matrix ``outcome``
    (rows = n, columns = c):
        0  defection fixes from every start (Tragedy)
        1  stable coexistence of cooperators and defectors
        2  cooperation fixes from some start, no stable interior point
    """
    ns = np.asarray(ns, int)
    costs = np.asarray(costs, float)
    out = np.zeros((ns.size, costs.size), dtype=int)
    for a, n in enumerate(ns):
        b = benefit
        if fit_fn is not None:
            b = fit_fn(*fit_args, n=int(n), **(fit_kwargs or {})).benefit
        for k, c in enumerate(costs):
            eqs = dyn.equilibria(b, int(n), float(c), grid=801)
            if any(e.stable and 0 < e.x < 1 for e in eqs):
                out[a, k] = 1
            elif eqs[-1].stable:
                out[a, k] = 2
    return {"ns": ns, "costs": costs, "outcome": out}
