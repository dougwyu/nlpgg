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
   ``fit_relative_fitness`` takes only their ratio (relative fitness of
   cooperators, e.g. MacLean et al. 2010 Fig. 2):
   r = (k + W_C(x)) / (k + W_D(x)) with k = w0 / A.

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
            try:
                eq = self.equilibria()
                lines.append("  equilibria: " + ", ".join(
                    f"{e.x:.3f} ({'stable' if e.stable else 'unstable'})" for e in eq))
            except dyn.NeutralDynamicsError:
                lines.append("  equilibria: neutral (the gradient of selection is zero "
                             "for every x)")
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
# 2b. relative fitness of cooperators (ratio of the two types' fitness)
# ----------------------------------------------------------------------------
def relative_fitness(x, b: BenefitFn, n: int, c: float, k: float) -> np.ndarray:
    """Cooperator fitness relative to defector fitness, (k + W_C(x)) / (k + W_D(x)).

    Each type's fitness (e.g. doublings during a competition) is w0 + A W(x);
    their ratio depends only on k = w0 / A, the fitness of a pure defector
    population in units of the full benefit.
    """
    return (k + dyn.fitness_cooperator(x, b, n, c)) / (k + dyn.fitness_defector(x, b, n))


def fit_relative_fitness(x, r, n: int, kind: str = "logistic", c: float | None = None,
                         x0: dict | None = None) -> FitResult:
    """Fit relative fitness of cooperators to (k + W_C(x)) / (k + W_D(x)).

    Relative fitness (cooperator fitness divided by defector fitness, e.g. the
    ratio of doublings in a competition, or Malthusian fitness ratios) is the
    commonest measurement in microbial social evolution.  Its crossing of 1 is
    the interior rest point, wherever k is.

    Parameters
    ----------
    x : array-like
        Cooperator fraction at the start of each competition, 0 < x < 1.
    r : array-like
        Relative fitness of cooperators (1 = equal).
    n : int
        Group size.  Not identifiable from these data on their own.
    kind : {"logistic", "power", "linear"}
        Benefit family.  With "linear" the gradient is constant, so r - 1 never
        changes sign: the linear null cannot produce a stable mixture.
    c : float, optional
        Fix the cost if measured independently; otherwise it is estimated.
    x0 : dict, optional
        Starting values, e.g. {"k": 1, "h": 0.3, "s": 10, "c": 0.1}.

    Notes
    -----
    k (>= 0) is the baseline: fitness of a pure defector population divided by
    the scale of the benefit.  Since W_C - W_D >= -c for any non-decreasing
    benefit, r >= 1 - c / (k + W_D(x)): cooperators can trail defectors by no
    more than the cost.  Data that need a larger deficit drive k towards 0.
    """
    x = np.asarray(x, float)
    r = np.asarray(r, float)
    names, init, lo, hi = _FAMILIES[kind]
    init = [(x0 or {}).get(k, v) for k, v in zip(names, init)]
    fit_c = c is None
    p0 = [(x0 or {}).get("k", 1.0)] + init + ([(x0 or {}).get("c", 0.1)] if fit_c else [])
    lb = [0.0] + lo + ([0.0] if fit_c else [])
    ub = [np.inf] + hi + ([1.0] if fit_c else [])
    Pm = dyn.binom_pmf(n - 1, x)
    ntheta = len(names)

    def resid(p):
        k = p[0]
        theta = p[1:1 + ntheta]
        cc = p[-1] if fit_c else c
        bv = _benefit(kind, theta)(np.arange(n + 1), n)
        wd = k + Pm @ bv[:-1]
        return (k + Pm @ bv[1:] - cc) / np.maximum(wd, 1e-12) - r

    res = least_squares(resid, p0, bounds=(lb, ub))
    return _pack(kind, names, fit_c, c, res, len(r), n, "relative-fitness", ["k"])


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
# 4. log relative fitness (change in odds) from competition assays
# ----------------------------------------------------------------------------
def fit_log_relative_fitness(x, log_v, n: int, kind: str = "logistic",
                         x0: dict | None = None) -> FitResult:
    """Fit the log relative fitness of defectors measured in competition assays.

    Use this when relative fitness is the change in odds over the assay (a
    difference of Malthusian fitnesses); ``fit_relative_fitness`` fits a ratio of
    the two types' fitnesses, (k + W_C) / (k + W_D), instead.

    ``v`` is the change in the odds of defectors over the assay,
    v = [y2 / (1 - y2)] / [y1 / (1 - y1)] with y1, y2 the defector fraction before
    and after (Ross-Gillespie et al. 2007; Wright's relative fitness), so that
    ln v = (Malthusian fitness of defectors - that of cooperators) x duration.
    The model is

        ln v(x) = -A beta(x) = A [c - sum_i p_{i,n-1}(x) (b(i+1) - b(i))],

    with x the *cooperator* fraction at the start and A the duration in units of
    the benefit.  v = 1 exactly at the rest points of the replicator dynamics, and
    v falls with defector frequency when the benefit saturates.

    What these data identify.  The adjustment b -> (b + lam i/n)/(1 + lam),
    c -> (c + lam/n)/(1 + lam), A -> A (1 + lam) leaves ln v unchanged for every x
    and scales beta by 1/(1 + lam) (``theory.equivalent_log_relative_fits``).  So the
    equilibria and their stability are identified, but the cost c is not separated
    from a linear part of the benefit, and within a parametric family it is pinned
    only by the family's shape.  n trades off with steepness, as for mean fitness.

    With ``kind="linear"`` ln v is a constant, A (c - 1/n): the only parameter is
    ``k`` = mean ln v, and c and the equilibria are not estimated.  NaNs in
    ``log_v`` are dropped.
    """
    x = np.asarray(x, float)
    y = np.asarray(log_v, float)
    ok = ~np.isnan(y)
    x, y = x[ok], y[ok]
    m = y.size
    if kind == "linear":
        k = float(y.mean())
        rss = float(((y - k) ** 2).sum())
        se = float(y.std(ddof=1) / np.sqrt(m)) if m > 1 else np.nan
        return FitResult(kind="linear", n=n, params={"k": k}, stderr={"k": se}, rss=rss,
                         n_obs=m, n_params=1, aic=float(_aic(rss, m, 1)),
                         benefit=_benefit("linear", []), data_kind="log-relative-fitness")
    names, init, lo, hi = _FAMILIES[kind]
    init = [(x0 or {}).get(k, v) for k, v in zip(names, init)]
    p0 = [max(np.ptp(y), 1e-3) * n] + init + [0.1]
    lb = [1e-9] + lo + [0.0]
    ub = [np.inf] + hi + [1.0]
    Pm = dyn.binom_pmf(n - 1, x)
    ntheta = len(names)

    def resid(p):
        A, theta, cc = p[0], p[1:1 + ntheta], p[-1]
        db = np.diff(_benefit(kind, theta)(np.arange(n + 1), n))
        return A * (cc - Pm @ db) - y

    res = least_squares(resid, p0, bounds=(lb, ub))
    return _pack(kind, names, True, None, res, m, n, "log-relative-fitness", ["A"])


def log_relative_fitness_curve(fit: FitResult, x) -> np.ndarray:
    """Predicted ln v at cooperator fractions ``x`` for a ``fit_log_relative_fitness`` result."""
    x = np.atleast_1d(np.asarray(x, float))
    if fit.kind == "linear" and "k" in fit.params:
        return np.full(x.shape, fit.params["k"])
    return -fit.params["A"] * dyn.gradient(x, fit.benefit, fit.n, fit.params["c"])


def type_fitness_from_competition(x0, v, total_final, total_initial=1.0):
    """Type-specific Malthusian fitness (log fold growth) from a competition assay.

    ``x0``: initial cooperator fraction; ``v``: relative fitness of defectors (change
    in their odds, see ``fit_log_relative_fitness``); ``total_final``, ``total_initial``:
    total density at the end and start.  Returns (w_coop, w_def) = ln of each type's
    fold growth; w_def - w_coop = ln v.  An error in ``total_initial`` shifts both by
    the same constant, which ``fit_type_fitness`` absorbs into w0.
    """
    x0 = np.asarray(x0, float)
    v = np.asarray(v, float)
    odds = v * (1 - x0) / x0               # final defector : cooperator ratio
    y2 = odds / (1 + odds)                 # final defector fraction
    lg = np.log(np.asarray(total_final, float)) - np.log(total_initial)
    w_coop = lg + np.log1p(-y2) - np.log(x0)
    w_def = lg + np.log(y2) - np.log1p(-x0)
    return w_coop, w_def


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
       -1  neutral: the gradient of selection is zero for every x (a bifurcation
           point, e.g. a linear benefit with c = 1/n; see dynamics.NeutralDynamicsError)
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
            try:
                eqs = dyn.equilibria(b, int(n), float(c), grid=801)
            except dyn.NeutralDynamicsError:
                out[a, k] = -1
                continue
            if any(e.stable and 0 < e.x < 1 for e in eqs):
                out[a, k] = 1
            elif eqs[-1].stable:
                out[a, k] = 2
    return {"ns": ns, "costs": costs, "outcome": out}
