"""Exact results that turn the theory into checks on data.

These functions implement results proved in Archetti (in preparation, "Persistence,
position and cost of cooperation in nonlinear public goods games: exact results from
Bernstein polynomials") for the model of ``nlpgg.dynamics``: a large well-mixed
population, random groups of fixed size n, a constant cost c and the replicator
dynamics.

* ``classify_outcome`` / ``outcome_map``: the five possible outcomes for an S-shaped
  benefit (formal paper, Theorem 2), instead of three.  The five-way split separates
  stable coexistence that every population reaches (no "origin problem") from stable
  coexistence that needs a threshold to be crossed first.
* ``classify_from_gains``: the same five cases read off three numbers (first gain,
  last gain, largest value of the gradient), without finding any roots.
* ``growth_peak_check``: with a constant cost, the slope of mean fitness at every
  interior rest point is (n - 1) c > 0, so the population is still climbing the
  mean-fitness curve when it stops (formal paper, Theorem 1 and Corollary 3).  The
  frequency of producers at which mixtures grow fastest therefore lies above the
  stable mixture: a falsifiable prediction.
* ``slope_rule`` / ``rest_points_from_growth_curve``: rest points are where the growth
  curve of mixtures has slope (n - 1) x (cost in the units of growth).  This needs no
  parametric benefit at all.
* ``min_cost_from_yield`` and ``max_cost_at_rest_point``: two bounds on the cost that
  hold for every non-decreasing benefit and every group size.  Mean fitness can fall
  by at most c per unit of producer frequency, so a large drop in the yield of
  mixtures needs a large cost; a stable mixture at x* needs c <= max(x*, 1 - x*).
  Data that need both a steep drop and a stable mixture near 1/2 rule out every
  non-decreasing benefit with a constant cost.
* ``equivalent_fits``: mixture growth alone cannot separate the cost from a linear
  part of the benefit.  For a mean-fitness fit this returns the exact one-parameter
  family of (benefit, scale, cost) that reproduces the fitted growth curve to machine
  precision, with the equilibria each one predicts.
* ``critical_group_size`` and the large-group rules ``n_max_logistic`` and
  ``n_max_threshold``: the largest group in which producers can persist, which grows
  as 1/c for a smooth benefit and as 1/c^2 for a step-like one.
* ``volunteers_dilemma_equilibrium`` / ``volunteers_dilemma_cost``: the closed form
  x* = 1 - c^(1/(n-1)) for the threshold benefit with k = 1, and its inverse.
* ``aicc``, ``multistart`` and ``bootstrap_equilibria``: small-sample AIC, a
  multi-start wrapper for the Python fits (the R version already uses several starts)
  and a residual bootstrap for the predicted stable mixture.
"""
from __future__ import annotations


import numpy as np
from scipy.optimize import minimize_scalar

from . import dynamics as dyn
from .benefits import BenefitFn

CASES = {
    1: "producers lost (Tragedy)",
    2: "bistable: x = 0 or a stable mixture (origin problem)",
    3: "x = 0 or x = 1: a tipping point, no stable mixture",
    4: "stable mixture reached from any start (no origin problem)",
    5: "non-producers lost",
    0: "other (more than two interior rest points, or a degenerate case)",
}


# ----------------------------------------------------------------------------
# gains and the five cases
# ----------------------------------------------------------------------------
def gains(b: BenefitFn, n: int, c: float) -> np.ndarray:
    """Gains from producing, d_i = b(i+1) - b(i) - c, i = 0..n-1.

    They are the Bernstein coefficients of the gradient of selection:
    beta(x) = sum_i p_{i,n-1}(x) d_i.  beta(0) = d_0 and beta(1) = d_{n-1}.
    """
    bv = np.asarray(b(np.arange(n + 1), n), float)
    return np.diff(bv) - c


def gains_single_peaked(b: BenefitFn, n: int, tol: float = 1e-12) -> bool:
    """True if the increments b(i+1) - b(i) rise and then fall (or are monotone).

    This is the condition under which the gradient of selection has at most one
    maximum and ``classify_from_gains`` is exact (formal paper, Lemma 2 and P4).
    Every logistic, Hill or cumulative-normal benefit satisfies it.
    """
    d2 = np.diff(np.diff(np.asarray(b(np.arange(n + 1), n), float)))
    s = np.sign(np.where(np.abs(d2) <= tol, 0.0, d2))
    s = s[s != 0]
    # allowed sign patterns: +...+ -...-  (at most one change, from + to -)
    return not np.any((s[:-1] < 0) & (s[1:] > 0))


def classify_outcome(b: BenefitFn, n: int, c: float, grid: int = 2001) -> int:
    """Outcome of the replicator dynamics as one of the five cases in ``CASES``.

    Uses the rest points and their stability, so it is valid for any benefit;
    code 0 flags patterns outside the five cases (possible only when the gains are
    not single-peaked, e.g. a double logistic, or exactly at a bifurcation, including
    neutral dynamics such as a linear benefit with c = 1/n).
    """
    try:
        eqs = dyn.equilibria(b, n, c, grid=grid)
    except dyn.NeutralDynamicsError:
        return 0
    x0, x1 = eqs[0].stable, eqs[-1].stable
    inner = [e.stable for e in eqs if 0.0 < e.x < 1.0]
    if inner == [] and x0 and not x1:
        return 1
    if inner == [False, True] and x0 and not x1:
        return 2
    if inner == [False] and x0 and x1:
        return 3
    if inner == [True] and not x0 and not x1:
        return 4
    if inner == [] and x1 and not x0:
        return 5
    return 0


def classify_from_gains(b: BenefitFn, n: int, c: float, grid: int = 2001) -> int:
    """The same five cases from three numbers, without finding roots.

    d_0 = b(1) - b(0) - c, d_{n-1} = b(n) - b(n-1) - c and max_x beta(x):

        max beta < 0                 -> 1  producers lost
        d_0 < 0, d_{n-1} < 0         -> 2  bistable (origin problem)
        d_0 < 0 < d_{n-1}            -> 3  x = 0 or x = 1
        d_0 > 0 > d_{n-1}            -> 4  stable mixture only
        d_0 > 0, d_{n-1} > 0         -> 5  non-producers lost

    Exact when the gains are single-peaked (``gains_single_peaked``); returns 0
    otherwise, or when a gain is exactly zero (a bifurcation point).
    """
    if not gains_single_peaked(b, n):
        return 0
    d = gains(b, n, c)
    d0, dl = d[0], d[-1]
    if d0 == 0 or dl == 0:
        return 0
    xs = np.linspace(0.0, 1.0, grid)
    if np.max(dyn.gradient(xs, b, n, c)) < 0:
        return 1
    if d0 < 0 and dl < 0:
        return 2
    if d0 < 0 < dl:
        return 3
    if d0 > 0 > dl:
        return 4
    return 5


def outcome_map(benefit: BenefitFn | None = None, ns=(5, 10, 20, 50),
                costs=np.linspace(0.01, 0.5, 50), fit_fn=None, fit_args=(),
                fit_kwargs=None, grid: int = 801):
    """Like ``nlpgg.conclusion_map`` but with the five cases of ``CASES``.

    Returns a dict with ``ns``, ``costs`` and an integer matrix ``outcome``
    (rows = n, columns = c) with codes 0-5.
    """
    ns = np.asarray(ns, int)
    costs = np.asarray(costs, float)
    out = np.zeros((ns.size, costs.size), dtype=int)
    for a, n in enumerate(ns):
        b = benefit
        if fit_fn is not None:
            b = fit_fn(*fit_args, n=int(n), **(fit_kwargs or {})).benefit
        for k, c in enumerate(costs):
            out[a, k] = classify_outcome(b, int(n), float(c), grid=grid)
    return {"ns": ns, "costs": costs, "outcome": out, "labels": CASES}


# ----------------------------------------------------------------------------
# mean fitness: where growth peaks, and the slope rule
# ----------------------------------------------------------------------------
def mean_fitness_peak(b: BenefitFn, n: int, c: float, grid: int = 2001) -> float:
    """Producer frequency at which mean fitness (growth of mixtures) is highest."""
    xs = np.linspace(0.0, 1.0, grid)
    w = dyn.mean_fitness(xs, b, n, c)
    k = int(np.argmax(w))
    lo, hi = xs[max(k - 1, 0)], xs[min(k + 1, grid - 1)]
    if hi - lo <= 0:
        return float(xs[k])
    r = minimize_scalar(lambda z: -float(dyn.mean_fitness(z, b, n, c)[0]), bounds=(lo, hi),
                        method="bounded", options=dict(xatol=1e-12))
    return float(r.x) if -r.fun >= w[k] else float(xs[k])


def growth_peak_check(b: BenefitFn, n: int, c: float) -> dict:
    """Compare the growth peak of mixtures with the stable mixture(s).

    Theory (constant cost, random groups): the slope of mean fitness at every
    interior rest point equals (n - 1) c > 0, so mean fitness is still rising at
    the stable mixture, and with single-peaked gains the peak lies above it.
    An observed stable frequency *above* the observed growth peak contradicts
    the model (e.g. the cost is not constant, or groups are not random).
    """
    xp = mean_fitness_peak(b, n, c)
    st = dyn.stable_interior_equilibria(b, n, c)
    slopes = {}
    for e in dyn.equilibria(b, n, c):
        if 0 < e.x < 1:
            h = 1e-6
            slopes[round(e.x, 6)] = float((dyn.mean_fitness(e.x + h, b, n, c)[0]
                                           - dyn.mean_fitness(e.x - h, b, n, c)[0]) / (2 * h))
    return {"x_peak": xp, "stable_mixtures": st,
            "slope_at_rest_points": slopes, "predicted_slope": (n - 1) * c,
            "peak_above_every_stable_mixture": all(xp >= x - 1e-9 for x in st)}


def rest_points_from_growth_curve(wfun, n: int, kappa: float, grid: int = 2001,
                                  h: float = 1e-5):
    """Rest points from any smooth growth curve of mixtures, with no benefit model.

    ``wfun(x)`` is the growth (or yield) of a mixture with producer fraction x,
    e.g. a fitted curve or a smoothing spline through the data.  ``kappa`` is the
    cost of producing in the same units as ``wfun`` (A * c in ``nlpgg.fit``
    notation).  Since w'(x) = A [n beta(x) + (n - 1) c], the rest points are where

        w'(x) = (n - 1) * kappa,

    stable where w' - (n - 1) kappa changes from + to -.  Returns a list of
    ``Equilibrium`` (boundaries included), like ``nlpgg.equilibria``.
    """
    def g(z):
        z = np.atleast_1d(np.asarray(z, float))
        lo, hi = np.clip(z - h, 0, 1), np.clip(z + h, 0, 1)
        d = (np.asarray(wfun(hi), float) - np.asarray(wfun(lo), float)) / (hi - lo)
        return d - (n - 1) * kappa

    return dyn.equilibria_of(g, grid)


def fitted_growth_curve(fit):
    """Callable x -> fitted growth of mixtures for a ``fit_mean_fitness`` result."""
    p = fit.params

    def w(x):
        return p["w0"] + p["A"] * dyn.mean_fitness(x, fit.benefit, fit.n, p["c"])
    return w


def slope_rule(fit, kappa: float | None = None, grid: int = 2001):
    """Rest points of a mean-fitness fit from the slope rule (see
    ``rest_points_from_growth_curve``).  With ``kappa`` = A c (the default) this
    reproduces ``fit.equilibria()``; other values show how the conclusion moves
    with the cost measured in units of growth."""
    if kappa is None:
        kappa = fit.params["A"] * fit.params["c"]
    return rest_points_from_growth_curve(fitted_growth_curve(fit), fit.n, kappa, grid)


def equivalent_fits(fit, lams=np.linspace(-0.5, 2.0, 26)):
    """Parameter sets that reproduce a mean-fitness fit *exactly*.

    For any lam with b'(j) = (b(j) + lam j/n)/(1 + lam) still non-decreasing and
    c' = (c + lam)/(1 + lam) in [0, 1), the triple (b', A (1 + lam), c') gives
    the same w(x) = w0 + A [B_n b(x) - c x] for every x, but the gradient becomes
    beta' = (beta - lam (n - 1)/n) / (1 + lam), so the equilibria change.  The
    returned list shows what mixture growth alone cannot decide.

    Each item: dict(lam, A, c, max_abs_difference, outcome, stable, unstable).
    """
    n = fit.n
    bv = np.asarray(fit.benefit(np.arange(n + 1), n), float)
    j = np.arange(n + 1)
    p = fit.params
    xs = np.linspace(0.0, 1.0, 201)
    w_ref = p["w0"] + p["A"] * dyn.mean_fitness(xs, fit.benefit, n, p["c"])
    out = []
    for lam in np.atleast_1d(lams):
        lam = float(lam)
        if lam <= -1:
            continue
        bp = (bv + lam * j / n) / (1 + lam)
        cp = (p["c"] + lam) / (1 + lam)
        if np.any(np.diff(bp) < -1e-12) or not (0 <= cp < 1):
            continue
        bf = (lambda bp_: (lambda i, m: bp_[np.asarray(i, int)]))(bp)
        Ap = p["A"] * (1 + lam)
        w = p["w0"] + Ap * dyn.mean_fitness(xs, bf, n, cp)
        eqs = dyn.equilibria(bf, n, cp)
        out.append(dict(lam=lam, A=Ap, c=cp, max_abs_difference=float(np.abs(w - w_ref).max()),
                        outcome=classify_outcome(bf, n, cp),
                        stable=[e.x for e in eqs if e.stable and 0 < e.x < 1],
                        unstable=[e.x for e in eqs if not e.stable and 0 < e.x < 1]))
    return out


def min_cost_from_yield(x, w) -> float:
    """Smallest cost c compatible with the yields ``w`` of mixtures at producer
    fractions ``x``, for any non-decreasing benefit and any group size.

    Yield is taken to be affine in mean fitness, w = a + A Wbar(x) with A > 0.
    Since Wbar(x) = B_n[b](x) - c x and the Bernstein polynomial of a
    non-decreasing b is non-decreasing, Wbar falls by at most c per unit of x,
    while Wbar(1) - Wbar(0) = 1 - c.  So for x_a < x_b, with D = w(x_a) - w(x_b)
    > 0 and Delta = w(1) - w(0) > 0,

        D <= c (x_b - x_a) Delta / (1 - c),  i.e.  c >= D / (D + (x_b - x_a) Delta).

    ``x`` must include 0 and 1.  Returns the largest bound over all pairs: 0 if
    w never falls, 1 if it falls and w(1) <= w(0) (then c >= 1).
    """
    x = np.asarray(x, float)
    w = np.asarray(w, float)
    if not (np.isclose(x, 0).any() and np.isclose(x, 1).any()):
        raise ValueError("x must include the pure populations, 0 and 1")
    delta = w[np.isclose(x, 1)].mean() - w[np.isclose(x, 0)].mean()
    best = 0.0
    for i in range(x.size):
        for j in range(x.size):
            if x[i] < x[j] and w[i] > w[j]:
                d = w[i] - w[j]
                if delta <= 0:
                    return 1.0
                best = max(best, d / (d + (x[j] - x[i]) * delta))
    return float(best)


def max_cost_at_rest_point(x, n: int | None = None) -> float:
    """Largest cost at which ``x`` can be an interior rest point, for any
    non-decreasing benefit.

    beta(x) = 0 needs c = sum_i p_{i,n-1}(x) (b(i+1) - b(i)), a weighted mean of
    binomial probabilities with weights that are non-negative and sum to 1, so
    c <= max_i p_{i,n-1}(x).  That maximum never increases with n (each binomial
    probability is a mixture of two at n - 1), so over all group sizes the bound
    is the n = 2 value, max(x, 1 - x).  Pass ``n`` for the bound at one group size.
    """
    x = float(x)
    if n is None:
        return max(x, 1 - x)
    return float(dyn.binom_pmf(n - 1, np.array([x]))[0].max())


def equivalent_log_relative_fits(fit, lams=np.linspace(-0.5, 2.0, 26)):
    """Parameter sets that reproduce a ``fit_log_relative_fitness`` result *exactly*.

    For lam > -1 with b'(j) = (b(j) + lam j/n)/(1 + lam) still non-decreasing,
    c' = (c + lam/n)/(1 + lam) in [0, 1) and A' = A (1 + lam), the predicted
    ln v = -A beta(x) is unchanged for every x, because beta' = beta / (1 + lam).
    Unlike ``equivalent_fits`` (mixture growth), the equilibria are the same for
    every member: relative fitness identifies where selection changes sign, not
    the cost.

    Each item: dict(lam, A, c, max_abs_difference, outcome, stable, unstable).
    """
    n = fit.n
    bv = np.asarray(fit.benefit(np.arange(n + 1), n), float)
    j = np.arange(n + 1)
    p = fit.params
    xs = np.linspace(0.0, 1.0, 201)
    ref = -p["A"] * dyn.gradient(xs, fit.benefit, n, p["c"])
    out = []
    for lam in np.atleast_1d(lams):
        lam = float(lam)
        if lam <= -1:
            continue
        bp = (bv + lam * j / n) / (1 + lam)
        cp = (p["c"] + lam / n) / (1 + lam)
        if np.any(np.diff(bp) < -1e-12) or not (0 <= cp < 1):
            continue
        bf = (lambda bp_: (lambda i, m: bp_[np.asarray(i, int)]))(bp)
        Ap = p["A"] * (1 + lam)
        pred = -Ap * dyn.gradient(xs, bf, n, cp)
        eqs = dyn.equilibria(bf, n, cp)
        out.append(dict(lam=lam, A=Ap, c=cp, max_abs_difference=float(np.abs(pred - ref).max()),
                        outcome=classify_outcome(bf, n, cp),
                        stable=[e.x for e in eqs if e.stable and 0 < e.x < 1],
                        unstable=[e.x for e in eqs if not e.stable and 0 < e.x < 1]))
    return out


# ----------------------------------------------------------------------------
# group size
# ----------------------------------------------------------------------------
def critical_group_size(b: BenefitFn, c: float, n_hi: int = 5000, grid: int = 801) -> int | None:
    """Largest group size n in [2, n_hi] at which producers can persist
    (critical cost > c), found by bisection.

    Assumes the critical cost falls with n, which holds for the benefits in
    ``nlpgg.benefits`` over the ranges we checked but is not proved in general.
    Returns None if producers persist even at n_hi, and 1 if not even at n = 2.
    """
    def ok(n):
        return dyn.critical_cost(b, int(n), grid=grid) > c
    if not ok(2):
        return 1
    if ok(n_hi):
        return None
    lo, hi = 2, n_hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo


def n_max_logistic(h: float, s: float, c: float) -> float:
    """First-order rule for the largest group with producers, normalised logistic
    benefit with 0 <= h <= 1:  n_max ~ s / (4 c D),  D = l(1) - l(0) on the
    continuous scale (formal paper, Corollary 5).  Grows as 1/c."""
    if not 0 <= h <= 1:
        raise ValueError("the rule needs the inflection point inside the group, 0 <= h <= 1")
    D = 1 / (1 + np.exp(s * (h - 1))) - 1 / (1 + np.exp(s * h))
    return float(s / (4 * c * D))


def n_max_threshold(kappa: float, c: float) -> float:
    """Leading-order rule for a threshold benefit with k = kappa n:
    n_max ~ 1 / (2 pi c^2 kappa (1 - kappa))  (formal paper, Corollary 6).
    Grows as 1/c^2."""
    return float(1.0 / (2 * np.pi * c ** 2 * kappa * (1 - kappa)))


# ----------------------------------------------------------------------------
# volunteer's dilemma (threshold benefit with k = 1)
# ----------------------------------------------------------------------------
def volunteers_dilemma_equilibrium(n, c):
    """Cooperator frequency at the stable rest point of the n-player volunteer's dilemma.

    With the threshold benefit k = 1 (``make_benefit("threshold", k=1)``) only the
    first cooperator matters, so the gradient of selection is
    beta(x) = (1 - x)^(n-1) - c and the stable rest point is

        x* = 1 - c^(1/(n-1)),   0 < c < 1,

    which is also the probability of cooperating in the symmetric mixed Nash
    equilibrium (Diekmann 1985; Archetti 2009).  Equivalently c = (1 - x*)^(n-1): the
    cost equals the chance that none of the other n - 1 cooperates.

    Vectorised over ``n`` and ``c``.  ``n`` may be non-integer (an effective group
    size); ``n <= 1`` (alone) gives 1 for c < 1.  c <= 0 gives 1 and c >= 1 gives 0.
    """
    n = np.asarray(n, float)
    c = np.asarray(c, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = 1.0 - np.clip(c, 0.0, 1.0) ** (1.0 / np.maximum(n - 1.0, 1e-300))
    x = np.where(n <= 1.0, 1.0, x)
    x = np.where(c <= 0.0, 1.0, np.where(c >= 1.0, 0.0, x))
    return x[()]


def volunteers_dilemma_cost(n, x):
    """Cost/benefit ratio c that makes ``x`` the volunteer's dilemma equilibrium in groups
    of ``n``: c = (1 - x)^(n-1), the inverse of ``volunteers_dilemma_equilibrium``."""
    n = np.asarray(n, float)
    x = np.asarray(x, float)
    return ((1.0 - x) ** (n - 1.0))[()]


# ----------------------------------------------------------------------------
# fitting helpers
# ----------------------------------------------------------------------------
def aicc(fit) -> float:
    """Small-sample corrected AIC: AIC + 2k(k+1)/(m-k-1)."""
    m, k = fit.n_obs, fit.n_params
    return float(fit.aic + (2 * k * (k + 1) / (m - k - 1) if m - k - 1 > 0 else np.inf))


def multistart(fit_fn, *args, kind: str = "logistic", starts=None, **kwargs):
    """Refit from several starting values and keep the lowest residual sum of squares.

    ``fit_fn`` is one of ``nlpgg.fit_*``.  For the logistic, the default starts
    are a 4 x 3 grid of (h, s).
    """
    if starts is None:
        if kind == "logistic":
            starts = [dict(h=h, s=s) for h in (0.1, 0.35, 0.6, 0.9) for s in (1.0, 5.0, 25.0)]
        elif kind == "power":
            starts = [dict(alpha=a) for a in (0.2, 0.5, 1.0, 2.0)]
        else:
            starts = [None]
    best = None
    for st in starts:
        f = fit_fn(*args, kind=kind, x0=st, **kwargs)
        if best is None or f.rss < best.rss:
            best = f
    return best


def bootstrap_equilibria(x, n: int, w_mean=None, w_coop=None, w_def=None, kind: str = "logistic",
                         c: float | None = None, B: int = 200, seed: int = 0) -> dict:
    """Residual bootstrap of the predicted stable mixture.

    Pass ``w_mean`` (mean-fitness data; ``c`` fixed or None) or ``w_coop`` and
    ``w_def`` (type-specific data).  Returns the original fit, the bootstrap
    stable mixtures (NaN where a replicate predicts none), the share of
    replicates with stable coexistence, the share of each of the five outcomes,
    and a 90% percentile interval for the stable mixture.
    """
    from . import fit as F
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    if w_mean is not None:
        f0 = F.fit_mean_fitness(x, w_mean, n, kind=kind, c=c)
        pred = fitted_growth_curve(f0)(x)
        res = np.asarray(w_mean, float) - pred

        def refit(e):
            return F.fit_mean_fitness(x, pred + e, n, kind=kind, c=c,
                                      x0={k: f0.params[k] for k in ("h", "s", "alpha") if k in f0.params})
        resid = res
    else:
        f0 = F.fit_type_fitness(x, w_coop, w_def, n, kind=kind)
        p = f0.params
        pc = p["w0"] + p["A"] * dyn.fitness_cooperator(x, f0.benefit, n, p["c"])
        pdf = p["w0"] + p["A"] * dyn.fitness_defector(x, f0.benefit, n)
        wc, wd = np.asarray(w_coop, float), np.asarray(w_def, float)
        rc, rd = wc - pc, wd - pdf
        okc, okd = ~np.isnan(rc), ~np.isnan(rd)
        resid = np.concatenate([rc[okc], rd[okd]])

        def refit(e):
            ec, ed = e[:okc.sum()], e[okc.sum():]
            yc, yd = np.full_like(wc, np.nan), np.full_like(wd, np.nan)
            yc[okc] = pc[okc] + ec
            yd[okd] = pdf[okd] + ed
            return F.fit_type_fitness(x, yc, yd, n, kind=kind,
                                      x0={k: p[k] for k in ("h", "s", "alpha") if k in p})
    xs, cases = [], []
    for _ in range(B):
        e = rng.choice(resid, resid.size, replace=True)
        f = refit(e)
        st = [q.x for q in f.equilibria() if q.stable and 0 < q.x < 1]
        xs.append(st[0] if st else np.nan)
        cases.append(classify_outcome(f.benefit, n, f.params["c"]))
    xs = np.array(xs)
    ok = ~np.isnan(xs)
    return {"fit": f0, "stable": xs, "share_coexistence": float(ok.mean()),
            "share_by_case": {k: float(np.mean(np.array(cases) == k)) for k in sorted(set(cases))},
            "interval_90": (tuple(np.percentile(xs[ok], [5, 95])) if ok.any() else (np.nan, np.nan))}
