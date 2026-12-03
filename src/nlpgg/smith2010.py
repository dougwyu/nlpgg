"""Smith, Van Dyken & Zee (2010, Science 328:1700): a generalised Hamilton's rule for
*Myxococcus xanthus*, and its relation to the nonlinear public goods game.

Smith et al. mixed a cooperator (GJV10) and a cheater (GJV206.3) at frequencies G and
measured each strain's sporulation efficiency w (spores per cell plated).  They fitted

    log10 w = b0 + bG G + bg g + bgG g G + bG2 G^2        (g = 1 cooperator, 0 cheater)

and wrote w(g, G) = sum_j b_j G^j + g sum_k d_k G^k, with c = -d_0.  Cooperation is
favoured when

    r . b - c + m . d > 0                                   (their Eq. 1)

where m_k and r_k = m_k - m_k^non are moments of the distribution of G seen by
cooperators and by cheaters.  The left-hand side is exactly E_C[w_C(G)] - E_D[w_D(G)],
the mean fitness of cooperators minus that of cheaters.

The nonlinear public goods game is the special case in which (i) groups of size n form at
random, so a cooperator sees G = (1 + K)/n and a cheater G = K/n with K ~ Bin(n-1, p)
(first-order relatedness r1 = 1/n), and (ii) both types get the same benefit b(G) and
cooperators pay a constant cost (d_k = 0 for k >= 1).  This module drops (ii) where
needed: ``fit_type_fitness_log`` with ``genotype="amplitude"`` lets cheaters and
cooperators turn the same public good into spores at different rates, and the structure functions take
any pair of fitness functions w_C(G), w_D(G).

Data: ``data/smith2010_fig2a_sporulation.csv`` (Fig. 2A), ``smith2010_fig2c_groups.csv``
(Fig. 2C) and ``smith2010_fig3a_inclusive_fitness.csv`` (Fig. 3A).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.optimize import least_squares
from scipy.special import roots_jacobi

from . import dynamics as dyn
from . import fit as _fit

FitnessFn = Callable[[np.ndarray], np.ndarray]

# published values (main text and SOM)
C_PUBLISHED = -1.73e-6          # c = w_D(0) - w_C(0), +/- 0.02e-6 (SEM)
IFE_PUBLISHED = 0.014           # r.b - c + m.d for the Fig. 2C population (95% CI 0.004-0.021)
IFE_OBSERVED = 0.0135           # observed mean cooperator minus mean cheater fitness
R1_PUBLISHED = 0.8              # first-order relatedness of the Fig. 2C population
F_PUBLISHED = {"g": 51.54, "G": 1872.92, "G2": 15.69, "gG": 81.87}   # F(1, 43)

_TERMS = ("1", "G", "g", "gG", "G2")


# ----------------------------------------------------------------------------
# their statistical model
# ----------------------------------------------------------------------------
@dataclass
class Ancova:
    """Least-squares fit of log10 w = b0 + bG G + bg g + bgG g G + bG2 G^2."""
    coef: dict
    stderr: dict
    rss: float
    n_obs: int

    @property
    def aic(self) -> float:
        """AIC on the log10 scale (comparable with ``fit_type_fitness_log``)."""
        return float(self.n_obs * np.log(self.rss / self.n_obs) + 2 * len(self.coef))

    def log10_w(self, G, coop: bool) -> np.ndarray:
        k = self.coef
        G = np.asarray(G, dtype=float)
        return (k["1"] + k["G"] * G + k["G2"] * G ** 2
                + (k["g"] + k["gG"] * G) * float(coop))

    def w_coop(self, G) -> np.ndarray:
        return 10.0 ** self.log10_w(G, True)

    def w_def(self, G) -> np.ndarray:
        return 10.0 ** self.log10_w(G, False)

    @property
    def c(self) -> float:
        """Smith et al.'s cost: w_D(0) - w_C(0) (negative = direct benefit)."""
        return float(self.w_def(0.0) - self.w_coop(0.0))


def _design(G, coop, terms=_TERMS):
    G = np.asarray(G, dtype=float)
    g = np.asarray(coop, dtype=float)
    cols = {"1": np.ones_like(G), "G": G, "g": g, "gG": g * G, "G2": G ** 2}
    return np.column_stack([cols[t] for t in terms])


def fit_ancova(G, coop, log10_w) -> Ancova:
    """Refit Smith et al.'s five-parameter model (SOM, "Statistics and calculations").

    ``G`` is the cooperator frequency of the mixture, ``coop`` is True for cooperator
    observations, ``log10_w`` the log10 sporulation efficiency.
    """
    y = np.asarray(log10_w, dtype=float)
    X = _design(G, coop)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    rss = float(np.sum((X @ beta - y) ** 2))
    s2 = rss / (len(y) - X.shape[1])
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * s2)
    return Ancova(dict(zip(_TERMS, map(float, beta))), dict(zip(_TERMS, map(float, se))),
                  rss, len(y))


def sequential_f(G, coop, log10_w, order=("g", "G", "G2", "gG")) -> dict:
    """F(1, df) for each term added in ``order`` (R's ``anova(lm(...))``, type I).

    The default order reproduces the F statistics in Smith et al.'s main text.
    """
    y = np.asarray(log10_w, dtype=float)

    def rss(terms):
        X = _design(G, coop, ("1",) + tuple(terms))
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        return float(np.sum((X @ b - y) ** 2))

    full = rss(order)
    s2 = full / (len(y) - len(order) - 1)
    out, prev = {}, rss(())
    for i, t in enumerate(order):
        cur = rss(order[:i + 1])
        out[t] = (prev - cur) / s2
        prev = cur
    return out


def _exp_taylor(q, order):
    """Taylor coefficients f_k of exp(q(G)) for a polynomial q (coefficients q_j)."""
    q = np.asarray(q, dtype=float)
    f = np.zeros(order + 1)
    f[0] = np.exp(q[0])
    dq = [(j + 1) * q[j + 1] for j in range(len(q) - 1)]
    for k in range(order):
        f[k + 1] = sum(dq[j] * f[k - j] for j in range(min(len(dq), k + 1))) / (k + 1)
    return f


def taylor(model: Ancova, order: int = 30) -> dict:
    """Smith et al.'s fitness terms: a = b_0, b = (b_1..b_order), c = -d_0, d = (d_1..).

    b_j are the Taylor coefficients of the cheater fitness w_D(G); d_k those of
    w_C(G) - w_D(G).  They are not independent parameters: all come from the five
    coefficients of the statistical model.
    """
    ln10 = np.log(10.0)
    k = model.coef
    qd = ln10 * np.array([k["1"], k["G"], k["G2"]])
    qc = ln10 * np.array([k["1"] + k["g"], k["G"] + k["gG"], k["G2"]])
    bd, bc = _exp_taylor(qd, order), _exp_taylor(qc, order)
    d = bc - bd
    return {"a": float(bd[0]), "b": bd[1:], "c": float(-d[0]), "d": d[1:]}


# ----------------------------------------------------------------------------
# population structure
# ----------------------------------------------------------------------------
def group_moments(G, n_groups=None, order: int = 30) -> dict:
    """Moments m_k of G seen by cooperators and by cheaters, for a set of groups.

    ``G`` are the groups' cooperator frequencies (equal group sizes), ``n_groups`` how
    many groups have each frequency.  Returns m (cooperators), m_non and r = m - m_non,
    each for k = 1..order.
    """
    G = np.asarray(G, dtype=float)
    wts = np.ones_like(G) if n_groups is None else np.asarray(n_groups, dtype=float)
    k = np.arange(1, order + 1)[:, None]
    m = (G ** k * G * wts).sum(1) / (G * wts).sum()
    m_non = (G ** k * (1 - G) * wts).sum(1) / ((1 - G) * wts).sum()
    return {"m": m, "m_non": m_non, "r": m - m_non}


def generalised_rule(terms: dict, moments: dict) -> float:
    """r . b - c + m . d (Smith et al. Eq. 1) from ``taylor`` and ``group_moments``."""
    k = min(len(terms["b"]), len(moments["r"]))
    return float(moments["r"][:k] @ terms["b"][:k] - terms["c"]
                 + moments["m"][:k] @ terms["d"][:k])


def ife_groups(w_coop: FitnessFn, w_def: FitnessFn, G, n_groups=None) -> float:
    """Exact inclusive fitness effect E_C[w_C(G)] - E_D[w_D(G)] for a set of groups."""
    G = np.asarray(G, dtype=float)
    wts = np.ones_like(G) if n_groups is None else np.asarray(n_groups, dtype=float)
    ec = (G * wts * w_coop(G)).sum() / (G * wts).sum()
    ed = ((1 - G) * wts * w_def(G)).sum() / ((1 - G) * wts).sum()
    return float(ec - ed)


def _beta_mean(f, a, b, nodes):
    """E[f(G)] for G ~ Beta(a, b), by Gauss-Jacobi quadrature (exact weight).

    a = 0 or b = 0 are the limits of a point mass at G = 0 or G = 1.
    """
    if a <= 0:
        return float(f(np.array([0.0]))[0])
    if b <= 0:
        return float(f(np.array([1.0]))[0])
    t, w = roots_jacobi(nodes, b - 1.0, a - 1.0)
    return float(np.sum(w * f((1.0 + t) / 2.0)) / np.sum(w))


def ife_island(w_coop: FitnessFn, w_def: FitnessFn, p, r1: float, nodes: int = 80):
    """Inclusive fitness effect in Smith et al.'s island model (SOM; their Fig. 3A).

    Group compositions follow Beta(theta p, theta (1-p)) with theta = 2Nm; first-order
    relatedness is r1 = 1 / (1 + theta).  Cooperators see Beta(theta p + 1, theta (1-p))
    and cheaters Beta(theta p, theta (1-p) + 1).  r1 = 0 is the well-mixed limit (every
    group has G = p), r1 = 1 complete segregation.  Vectorised over ``p``.
    """
    p = np.atleast_1d(np.asarray(p, dtype=float))
    if r1 <= 0:
        return w_coop(p) - w_def(p)
    th = 1.0 / r1 - 1.0
    return np.array([_beta_mean(w_coop, th * q + 1, th * (1 - q), nodes)
                     - _beta_mean(w_def, th * q, th * (1 - q) + 1, nodes) for q in p])


def ife_island_mean_fitness(w_coop: FitnessFn, w_def: FitnessFn, p: float, r1: float,
                            nodes: int = 80) -> float:
    """Population mean fitness p E_C[w_C] + (1-p) E_D[w_D] in the island model."""
    if r1 <= 0:
        return float(p * w_coop(np.array([p]))[0] + (1 - p) * w_def(np.array([p]))[0])
    th = 1.0 / r1 - 1.0
    return float(p * _beta_mean(w_coop, th * p + 1, th * (1 - p), nodes)
                 + (1 - p) * _beta_mean(w_def, th * p, th * (1 - p) + 1, nodes))


def gradient_random_groups(w_coop: FitnessFn, w_def: FitnessFn, p, n: int) -> np.ndarray:
    """Gradient of selection when groups of size n form at random (the NLPGG structure).

    beta(p) = sum_K Bin(K; n-1, p) [w_C((K+1)/n) - w_D(K/n)].  With w_C = A b - c and
    w_D = A b this is ``dynamics.gradient``; here the two fitness functions are
    arbitrary.  First-order relatedness is r1 = 1/n.
    """
    k = np.arange(n)
    P = dyn.binom_pmf(n - 1, p)
    return P @ (w_coop((k + 1) / n) - w_def(k / n))


def equilibria_island(w_coop, w_def, r1: float, grid: int = 401):
    """Rest points of the global cooperator frequency in the island model."""
    return dyn.equilibria_of(lambda z: ife_island(w_coop, w_def, z, r1), grid)


def equilibria_random_groups(w_coop, w_def, n: int, grid: int = 2001):
    """Rest points of the replicator dynamics with random groups of size n."""
    return dyn.equilibria_of(lambda z: gradient_random_groups(w_coop, w_def, z, n), grid)


# ----------------------------------------------------------------------------
# public goods fits to type-specific fitness, on the log scale
# ----------------------------------------------------------------------------
_GENO = ("shared", "amplitude", "separate")


@dataclass
class TypeFit:
    """Public goods fit to cooperator and cheater fitness against group composition G.

    w_D(G) = wD0 + A_D b_D(G),  w_C(G) = wC0 + A_C b_C(G),  c = wD0 - wC0.

    ``genotype`` says how much the two types may differ in what they get from the
    public good:

    * "shared": A_C = A_D and b_C = b_D.  The NLPGG of Box 1 (same benefit for both
      types, constant cost).
    * "amplitude": same curve b, but each type converts it to fitness at its own rate
      (A_C != A_D).  The simplest form of Smith et al.'s genotype-dependent benefit d.
    * "separate": each type has its own curve (its own h, s, ...).
    """
    kind: str
    genotype: str
    params: dict
    stderr: dict
    rss: float
    n_obs: int
    n_params: int
    aic: float
    benefit_coop: Callable = field(repr=False)
    benefit_def: Callable = field(repr=False)

    def w_coop(self, G) -> np.ndarray:
        p = self.params
        return p["wC0"] + p["A_C"] * self.benefit_coop(np.asarray(G, dtype=float), 1)

    def w_def(self, G) -> np.ndarray:
        p = self.params
        return p["wD0"] + p["A_D"] * self.benefit_def(np.asarray(G, dtype=float), 1)

    @property
    def c(self) -> float:
        return self.params["wD0"] - self.params["wC0"]

    def summary(self) -> str:
        lines = [f"log10 type-fitness fit, benefit = {self.kind}, genotype = {self.genotype}",
                 f"  observations = {self.n_obs}, parameters = {self.n_params}, "
                 f"RSS = {self.rss:.4g}, AIC = {self.aic:.2f}"]
        for k, v in self.params.items():
            lines.append(f"  {k:>6} = {v:.4g}  (SE {self.stderr.get(k, np.nan):.2g})")
        lines.append(f"  c = wD0 - wC0 = {self.c:.3g}")
        return "\n".join(lines)


def fit_type_fitness_log(G, w_coop, w_def, kind: str = "logistic",
                         genotype: str = "shared", starts=None) -> TypeFit:
    """Fit cooperator and cheater fitness on the log10 scale (multiplicative error).

    Use this rather than ``fit.fit_type_fitness`` when fitness spans orders of
    magnitude, as sporulation efficiency does (1e-7 to 1): least squares on the raw
    scale then fits only the largest values and predicts negative fitness elsewhere.

    Each mixture is treated as one large group, so the benefit is a function of the
    group's cooperator fraction G (the n -> infinity limit of the binomial sum).  NaN
    marks a type absent from a mixture.  ``genotype`` is "shared", "amplitude" or
    "separate" (see ``TypeFit``).  Baselines and amplitudes are fitted as log10
    values, so fitness stays positive.  ``starts`` is a list of starting benefit
    parameters; a few defaults are tried for "logistic" and the best fit is kept.
    """
    if genotype not in _GENO:
        raise ValueError(f"genotype must be one of {_GENO}")
    G = np.asarray(G, dtype=float)
    wc = np.asarray(w_coop, dtype=float)
    wd = np.asarray(w_def, dtype=float)
    mc, md = ~np.isnan(wc), ~np.isnan(wd)
    y = np.log10(np.concatenate([wc[mc], wd[md]]))
    names, init, lo, hi = _fit._FAMILIES[kind]
    nt = len(names)
    if starts is None:
        starts = ([init, [0.8, 15.0], [0.5, 30.0], [0.9, 60.0], [0.2, 5.0]]
                  if kind == "logistic" else [init])
    namp = 1 if genotype == "shared" else 2
    nth = 2 if genotype == "separate" else 1

    def unpack(p):
        wD0, wC0, AC = 10 ** p[0], 10 ** p[1], 10 ** p[2]
        AD = AC if namp == 1 else 10 ** p[3]
        thC = p[2 + namp:2 + namp + nt]
        thD = thC if nth == 1 else p[2 + namp + nt:2 + namp + 2 * nt]
        return wD0, wC0, AC, AD, thC, thD

    def resid(p):
        wD0, wC0, AC, AD, thC, thD = unpack(p)
        pc = wC0 + AC * _fit._benefit(kind, thC)(G[mc], 1)
        pd = wD0 + AD * _fit._benefit(kind, thD)(G[md], 1)
        return np.log10(np.maximum(np.concatenate([pc, pd]), 1e-300)) - y

    y0c, y0d = np.nanmin(np.log10(wc)), np.nanmin(np.log10(wd))
    ymax = float(np.max(y))
    lb = [-15.0, -15.0] + [-15.0] * namp + list(lo) * nth
    ub = [2.0, 2.0] + [3.0] * namp + list(hi) * nth
    best = None
    for th0 in starts:
        p0 = [y0d, y0c] + [ymax] * namp + list(th0) * nth
        res = least_squares(resid, p0, bounds=(lb, ub))
        if best is None or res.cost < best.cost:
            best = res
    m, k = len(y), best.x.size
    rss = float(2 * best.cost)
    se_log = _fit._stderr(best, m)
    wD0, wC0, AC, AD, thC, thD = unpack(best.x)
    ln10 = np.log(10.0)
    params = {"wD0": wD0, "wC0": wC0, "A_C": AC, "A_D": AD}
    se = {"wD0": wD0 * ln10 * se_log[0], "wC0": wC0 * ln10 * se_log[1],
          "A_C": AC * ln10 * se_log[2], "A_D": AD * ln10 * se_log[2 + namp - 1]}
    if nth == 1:
        params.update(zip(names, map(float, thC)))
        se.update(zip(names, map(float, se_log[2 + namp:])))
    else:
        for j, nm in enumerate(names):
            params[nm + "_C"], params[nm + "_D"] = float(thC[j]), float(thD[j])
            se[nm + "_C"] = float(se_log[2 + namp + j])
            se[nm + "_D"] = float(se_log[2 + namp + nt + j])
    return TypeFit(kind=kind, genotype=genotype, params=params, stderr=se, rss=rss,
                   n_obs=m, n_params=k, aic=float(m * np.log(rss / m) + 2 * k),
                   benefit_coop=_fit._benefit(kind, thC), benefit_def=_fit._benefit(kind, thD))
