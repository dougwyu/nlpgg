"""Fitting changes in producer frequency (competition experiments).

A competition experiment starts mixtures at producer frequency x0 and measures
the frequency x1 some time later, often under several conditions (serum, cost,
nutrient level ...).  Under the replicator dynamics dx/dt = x (1 - x) beta(x),
the log-odds of producers changes at rate beta(x):

    d logit(x) / dt = beta(x) = A * G(x) - kappa_j,

where G(x) = sum_i p_{i,n-1}(x) [b(i+1) - b(i)] is the benefit part of the
gradient (``dynamics.benefit_gradient``), A the scale of the benefit in units of
growth per experiment, and kappa_j the cost of producing under condition j, in
the same units.  The cost relative to the maximum benefit is c_j = kappa_j / A,
and the equilibria under condition j are those of (b, n, c_j).

Unlike the growth of mixtures (``fit.fit_mean_fitness``), frequency changes
measure the *difference* in fitness between the types directly, so the cost is
identified (up to the scale of the benefit) and so are the equilibria.

The fit uses the midpoint approximation: the observed change in log-odds over
the experiment is set equal to beta evaluated at the midpoint of the path on the
log-odds scale.  This is accurate when beta changes little over the range of
frequencies a mixture passes through, which tests show is good enough to recover
equilibria to within a few per cent.

Positive assortment (``rho``).  With rho > 0 groups are not formed at random:
each group draws its own producer fraction p ~ Beta(x t, (1 - x) t) with
t = (1 - rho) / rho, and its members are producers with probability p.  rho is
the relatedness: the chance that a group-mate shares the focal's type exceeds
the population frequency by rho times the remainder.  Given a focal producer
its n - 1 group-mates are BetaBinomial(n - 1, x t + 1, (1 - x) t); given a focal
non-producer, BetaBinomial(n - 1, x t, (1 - x) t + 1).  The benefit part of the
gradient becomes G(x) = E[b(k + 1) | producer] - E[b(k) | non-producer]
(``assorted_gradient``), which is the binomial G at rho = 0 and, for a linear
benefit, the constant (1 + rho (n - 1)) / n (Hamilton's rule).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.special import betaln, gammaln

from . import dynamics as dyn
from .benefits import BenefitFn, make_benefit

__all__ = ["logit", "selection_from_frequencies", "rest_points_from_frequencies",
           "assorted_gradient", "FrequencyFit", "fit_frequency_change", "FAMILIES"]

# name: (parameter names, lower bounds, upper bounds, starting values)
FAMILIES = {
    "linear": ([], [], [], [[]]),
    "power": (["alpha"], [1e-3], [10.0], [[0.3], [0.7], [1.5], [3.0]]),
    "logistic": (["h", "s"], [-0.5, 1e-3], [1.5, 200.0],
                 [[h, s] for h in (0.0, 0.2, 0.5, 0.8, 1.2) for s in (2.0, 10.0, 40.0)]),
    "double_logistic": (["h1", "s1", "h2", "s2", "w"],
                        [-0.5, 1e-3, 0.3, 1e-3, 0.01], [0.7, 200.0, 1.5, 200.0, 0.99],
                        [[h1, s, h2, s, w] for h1 in (0.0, 0.2, 0.4) for h2 in (0.7, 0.9, 1.1)
                         for s in (5.0, 20.0) for w in (0.3, 0.6)]),
}


def logit(p):
    p = np.asarray(p, float)
    return np.log(p / (1.0 - p))


def _expit(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, float)))


def _open_interval(p, name: str, clip):
    """Check that frequencies lie strictly in (0, 1), or clip them there.

    Measured frequencies can read 0 or 100% (or slightly beyond, e.g. 100.2% from
    a flow cytometer), where the log-odds are infinite.  With ``clip=None`` such
    values raise an error that says how many there are; with ``clip=eps`` they
    are moved to [eps, 1 - eps].
    """
    p = np.asarray(p, float)
    if clip is not None:
        return np.clip(p, clip, 1.0 - clip)
    bad = ~((p > 0) & (p < 1))
    if bad.any():
        raise ValueError(f"{int(bad.sum())} value(s) of {name} are not strictly between 0 and 1 "
                         f"(e.g. {p[bad].ravel()[:3].tolist()}); pass clip=eps to move them "
                         f"to [eps, 1 - eps]")
    return p


def selection_from_frequencies(x0, x1, T: float = 1.0, clip=None):
    """Observed selection on producers from initial and final frequencies.

    Returns (beta_hat, x_mid): the change in log-odds per unit time and the
    midpoint of the path on the log-odds scale.  Frequencies must lie strictly
    between 0 and 1, unless ``clip`` is given (see ``_open_interval``).
    """
    x0 = _open_interval(x0, "x0", clip)
    x1 = _open_interval(x1, "x1", clip)
    l0, l1 = logit(x0), logit(x1)
    return (l1 - l0) / T, _expit((l0 + l1) / 2)


def rest_points_from_frequencies(x0, x1, clip=None):
    """Rest points read directly off frequency-change data, with no benefit model.

    ``x0`` are the starting frequencies (sorted, one per mixture) and ``x1`` the
    final frequencies, either one value per mixture or a 2-D array with
    replicates in rows.  The mean change in log-odds is interpolated linearly
    between neighbouring starting frequencies; a rest point is where it changes
    sign, stable where it goes from + to - with increasing x.

    Frequencies of exactly 0 or 1 (or beyond) need ``clip``, as in
    ``selection_from_frequencies``.

    Returns a list of (x, stable) tuples, interior points only.
    """
    x0 = _open_interval(x0, "x0", clip)
    x1 = np.atleast_2d(_open_interval(x1, "x1", clip))
    d = (logit(x1) - logit(x0)[None, :]).mean(axis=0)
    out = []
    for k in range(len(x0) - 1):
        a, b = d[k], d[k + 1]
        if a == 0:
            continue
        if a * b < 0 or b == 0:
            xr = x0[k] + (x0[k + 1] - x0[k]) * a / (a - b)
            out.append((float(xr), bool(a > 0)))
    return out


def _betabinom_pmf(N: int, a, b) -> np.ndarray:
    """Beta-binomial probabilities of k = 0..N, shape (len(a), N + 1), in log space."""
    k = np.arange(N + 1)[None, :]
    a, b = np.asarray(a, float)[:, None], np.asarray(b, float)[:, None]
    lp = (gammaln(N + 1) - gammaln(k + 1) - gammaln(N - k + 1)
          + betaln(k + a, N - k + b) - betaln(a, b))
    return np.exp(lp)


def assorted_gradient(x, b: BenefitFn, n: int, rho: float) -> np.ndarray:
    """Benefit part of the gradient with positive assortment (relatedness ``rho``).

    G(x) = E[b(k + 1) | focal producer] - E[b(k) | focal non-producer], where k
    is the number of producers among the other n - 1 members and group
    compositions are beta-binomial (see the module docstring).  ``rho = 0`` gives
    ``dynamics.benefit_gradient`` (random groups).
    """
    if not 0.0 <= rho < 1.0:
        raise ValueError("rho must be in [0, 1)")
    if rho == 0.0:
        return dyn.benefit_gradient(x, b, n)
    x = np.clip(np.atleast_1d(np.asarray(x, float)), 1e-12, 1 - 1e-12)
    bv = np.asarray(b(np.arange(n + 1), n), float)
    t = (1.0 - rho) / rho
    pc = _betabinom_pmf(n - 1, x * t + 1, (1 - x) * t)
    pd = _betabinom_pmf(n - 1, x * t, (1 - x) * t + 1)
    return pc @ bv[1:] - pd @ bv[:-1]


@dataclass
class FrequencyFit:
    kind: str
    n: int
    params: dict
    A: float
    kappa: dict           # condition -> cost in units of growth per experiment
    rss: float
    n_obs: int
    n_params: int
    benefit: BenefitFn = field(repr=False)
    rho: float = 0.0      # relatedness (positive assortment); 0 = random groups
    rho_estimated: bool = False

    @property
    def aic(self) -> float:
        return self.n_obs * np.log(max(self.rss, 1e-300) / self.n_obs) + 2 * self.n_params

    @property
    def aicc(self) -> float:
        m, k = self.n_obs, self.n_params
        return float(self.aic + (2 * k * (k + 1) / (m - k - 1) if m - k - 1 > 0 else np.inf))

    def c(self, condition) -> float:
        """Cost relative to the maximum benefit, c = kappa / A."""
        if self.kind == "linear":
            raise ValueError("a linear benefit does not separate A from the cost")
        return self.kappa[condition] / self.A

    def beta(self, x, condition):
        """Fitted selection on producers (change in log-odds per experiment)."""
        x = np.asarray(x, float)
        if self.kind == "linear":
            return np.full_like(x, -self.kappa[condition])
        return self.A * assorted_gradient(x, self.benefit, self.n, self.rho) - self.kappa[condition]

    def equilibria(self, condition):
        if self.kind == "linear":
            k = self.kappa[condition]
            return [dyn.Equilibrium(0.0, k > 0), dyn.Equilibrium(1.0, k < 0)]
        c = self.c(condition)
        if self.rho == 0.0:
            return dyn.equilibria(self.benefit, self.n, c)
        return dyn.equilibria_of(lambda z: assorted_gradient(z, self.benefit, self.n, self.rho) - c)

    def summary(self) -> str:
        lines = [f"frequency-change fit, benefit = {self.kind}, n = {self.n}",
                 f"  observations = {self.n_obs}, parameters = {self.n_params}, "
                 f"RSS = {self.rss:.4g}, AICc = {self.aicc:.2f}"]
        for k, v in self.params.items():
            lines.append(f"  {k:>6} = {v:.4g}")
        if self.rho_estimated or self.rho:
            lines.append(f"     rho = {self.rho:.4g}" + ("" if self.rho_estimated else " (fixed)"))
        if self.kind != "linear":
            lines.append(f"  A = {self.A:.4g}")
        for cond in self.kappa:
            eq = ", ".join(f"{e.x:.2f}{'s' if e.stable else 'u'}" for e in self.equilibria(cond))
            cc = "" if self.kind == "linear" else f"c = {self.c(cond):.3f}  "
            lines.append(f"  [{cond}] kappa = {self.kappa[cond]:.3f}  {cc}equilibria: {eq}")
        return "\n".join(lines)


def fit_frequency_change(x0, x1, condition, n: int, kind: str = "logistic",
                         T: float = 1.0, starts=None, cost_nonnegative: bool = True,
                         clip=None, rho=0.0, rho_starts=(0.05, 0.4, 0.7),
                         kappa_max: float = 50.0, A_max: float = 1e4) -> FrequencyFit:
    """Fit a benefit function and one cost per condition to frequency changes.

    Parameters
    ----------
    x0, x1 : array-like
        Initial and final producer frequencies of each mixture (strictly in (0, 1)).
    condition : array-like
        Label of the condition (e.g. serum level) of each mixture.  The benefit
        function and its scale A are shared; the cost kappa is estimated per
        condition.
    n : int
        Group size.  With frequency data the equilibria depend little on n
        once n is moderately large, because A absorbs the scale.
    kind : {"linear", "power", "logistic", "double_logistic"}
        Benefit family.  ``linear`` gives selection that does not depend on
        frequency (one constant per condition): the Hardin null model.
    T : float
        Duration of the experiment (sets the units of A and kappa).
    starts : list of lists, optional
        Starting values for the benefit parameters (defaults in ``FAMILIES``).
    cost_nonnegative : bool
        Constrain every kappa to be >= 0 (default).
    clip : float, optional
        Move frequencies of 0 or 1 (or beyond) to [clip, 1 - clip].  Without
        it such values raise an error.  The log-odds of clipped values depend on
        the choice of ``clip``, so check that the conclusions do not.
    rho : float or None
        Relatedness (positive assortment) within groups, in [0, 1).  The default
        0 forms groups at random.  ``None`` estimates it (bounded to [0, 0.95]),
        starting from each of ``rho_starts`` in turn.  Ignored for ``linear``,
        whose selection does not depend on frequency with or without assortment.
    """
    beta, xm = selection_from_frequencies(x0, x1, T, clip=clip)
    cond = np.asarray(condition)
    levels = list(dict.fromkeys(cond.tolist()))
    idx = np.array([levels.index(c) for c in cond.tolist()])
    m, J = beta.size, len(levels)

    if kind == "linear":
        k = np.array([-beta[idx == j].mean() for j in range(J)])
        rss = float(((beta + k[idx]) ** 2).sum())
        return FrequencyFit(kind="linear", n=n, params={}, A=np.nan,
                            kappa=dict(zip(levels, map(float, k))), rss=rss, n_obs=m,
                            n_params=J, benefit=make_benefit("linear"))

    names, lo, hi, default_starts = FAMILIES[kind]
    p = len(names)
    free_rho = rho is None
    q = p + int(free_rho)          # index of A in the parameter vector

    def resid(v):
        b = make_benefit(kind, **dict(zip(names, v[:p])))
        r = v[p] if free_rho else rho
        return beta - (v[q] * assorted_gradient(xm, b, n, r) - v[q + 1:][idx])

    klo = 0.0 if cost_nonnegative else -50.0
    lower = np.r_[lo, [0.0] * free_rho, 0.0, np.full(J, klo)]
    upper = np.r_[hi, [0.95] * free_rho, A_max, np.full(J, kappa_max)]
    best = None
    for th0 in (starts or default_starts):
        for r0 in (rho_starts if free_rho else [None]):
            v0 = np.r_[th0, [r0] * free_rho, 1.0, np.full(J, 0.3)]
            v0 = np.clip(v0, lower + 1e-9, upper - 1e-9)
            r = least_squares(resid, v0, bounds=(lower, upper))
            if best is None or r.cost < best.cost:
                best = r
    v = best.x
    theta = dict(zip(names, map(float, v[:p])))
    return FrequencyFit(kind=kind, n=n, params=theta, A=float(v[q]),
                        kappa=dict(zip(levels, map(float, v[q + 1:]))), rss=float(2 * best.cost),
                        n_obs=m, n_params=v.size, benefit=make_benefit(kind, **theta),
                        rho=float(v[p]) if free_rho else float(rho), rho_estimated=free_rho)
