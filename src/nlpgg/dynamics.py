"""Replicator dynamics of public goods games in randomly formed groups.

Notation follows the manuscript (Box 1):

* x      frequency of cooperators in a large, well-mixed population
* n      group size (groups formed at random, no assortment)
* b(i)   benefit to every member of a group with i cooperators, max 1
* c      cost of cooperating (cost/benefit ratio)

    W_C(x)  = sum_{i=0}^{n-1} p_{i,n-1}(x) b(i+1) - c          (Eq. 2)
    W_D(x)  = sum_{i=0}^{n-1} p_{i,n-1}(x) b(i)                 (Eq. 3)
    beta(x) = W_C - W_D = sum p_{i,n-1}(x) [b(i+1) - b(i)] - c  (Eqs. 6-7)
    dx/dt   = x (1 - x) beta(x)                                 (Eq. 5)

A useful identity: the mean fitness of the mixed population is the Bernstein
polynomial of b of degree n, minus a linear cost term,

    Wbar(x) = x W_C + (1-x) W_D = sum_{j=0}^{n} p_{j,n}(x) b(j) - c x,

which is what a measurement of whole-population growth at different
cooperator fractions estimates (see ``nlpgg.fit``).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.stats import binom as _binom

from .benefits import BenefitFn


def binom_pmf(m: int, x) -> np.ndarray:
    """Matrix of binomial probabilities p_{i,m}(x), shape (len(x), m+1).

    Computed with scipy.stats.binom, which works in log space: the direct product
    comb(m, i) x**i (1-x)**(m-i) overflows for m above about 1030 (rows of inf or
    of zeros, silently).
    """
    x = np.atleast_1d(np.asarray(x, dtype=float))[:, None]
    i = np.arange(m + 1)[None, :]
    return _binom.pmf(i, m, x)


def _bvals(b: BenefitFn, n: int) -> np.ndarray:
    return np.asarray(b(np.arange(n + 1), n), dtype=float)


def fitness_cooperator(x, b: BenefitFn, n: int, c: float) -> np.ndarray:
    """Expected fitness of a cooperator, W_C(x) (Eq. 2)."""
    bv = _bvals(b, n)
    return binom_pmf(n - 1, x) @ bv[1:] - c


def fitness_defector(x, b: BenefitFn, n: int, c: float = 0.0) -> np.ndarray:
    """Expected fitness of a defector, W_D(x) (Eq. 3). ``c`` is ignored."""
    bv = _bvals(b, n)
    return binom_pmf(n - 1, x) @ bv[:-1]


def mean_fitness(x, b: BenefitFn, n: int, c: float) -> np.ndarray:
    """Mean population fitness Wbar(x) = x W_C + (1-x) W_D (Eq. 4)."""
    bv = _bvals(b, n)
    return binom_pmf(n, x) @ bv - c * np.atleast_1d(np.asarray(x, dtype=float))


def benefit_gradient(x, b: BenefitFn, n: int) -> np.ndarray:
    """Benefit part of the gradient of selection, sum_i p_{i,n-1}(x) [b(i+1)-b(i)].

    beta(x) = benefit_gradient(x) - c.  Equilibria are where this curve crosses
    the horizontal line at height c (manuscript Fig. 2B).
    """
    bv = _bvals(b, n)
    return binom_pmf(n - 1, x) @ np.diff(bv)


def gradient(x, b: BenefitFn, n: int, c: float) -> np.ndarray:
    """Gradient of selection beta(x) = W_C(x) - W_D(x) (Eq. 6)."""
    return benefit_gradient(x, b, n) - c


def replicator_rhs(x, b: BenefitFn, n: int, c: float) -> np.ndarray:
    """dx/dt = x (1-x) beta(x) (Eq. 5)."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    return x * (1 - x) * gradient(x, b, n, c)


NEUTRAL_TOL = 1e-12


class NeutralDynamicsError(ValueError):
    """The gradient of selection is zero for every x, so every frequency is a rest point.

    This is a bifurcation point, not a numerical failure: for example a linear benefit
    b(i) = i/n with c = 1/n, where a cooperator's own contribution exactly repays its
    cost.  Every x is then neutrally stable and there are no stable or unstable
    equilibria to report.
    """


@dataclass
class Equilibrium:
    x: float
    stable: bool

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Equilibrium(x={self.x:.4f}, {'stable' if self.stable else 'unstable'})"


def equilibria_of(grad_fn, grid: int = 2001) -> list[Equilibrium]:
    """Rest points of dx/dt = x (1-x) g(x) for an arbitrary vectorised gradient ``g``.

    Interior roots of g on (0, 1) are located on a grid and refined with Brent's
    method; an interior root is stable when g changes sign from + to -.  x=0 is
    stable if g(0) < 0 and x=1 is stable if g(1) > 0.

    Raises ``NeutralDynamicsError`` when |g| <= ``NEUTRAL_TOL`` at every grid point:
    the gradient is then zero up to rounding (e.g. a linear benefit with c = 1/n), and
    the signs of the rounding errors would otherwise be read as hundreds of spurious
    rest points.
    """
    def f(z):
        return float(np.atleast_1d(grad_fn(np.array([z])))[0])

    xs = np.linspace(0.0, 1.0, grid)
    g = np.asarray(grad_fn(xs), dtype=float)
    if np.all(np.abs(g) <= NEUTRAL_TOL):
        raise NeutralDynamicsError(
            "neutral dynamics: the gradient of selection is zero for every x "
            f"(|beta| <= {NEUTRAL_TOL:g}), so every frequency is a rest point and none is "
            "stable or unstable; this happens for a linear benefit with c = 1/n")
    out = [Equilibrium(0.0, bool(g[0] < 0))]
    # scan every grid cell, including the first and the last: a root closer to
    # 0 or 1 than one grid step must not be missed
    for k in range(grid - 1):
        lo, hi = g[k], g[k + 1]
        if k > 0 and lo == 0.0:
            out.append(Equilibrium(float(xs[k]), bool(g[k - 1] > 0 > g[k + 1])))
        elif lo * hi < 0:
            r = brentq(f, xs[k], xs[k + 1], xtol=1e-12)
            if 0.0 < r < 1.0:
                out.append(Equilibrium(float(r), bool(lo > 0 > hi)))
    out.append(Equilibrium(1.0, bool(g[-1] > 0)))
    return out


def equilibria(b: BenefitFn, n: int, c: float, grid: int = 2001) -> list[Equilibrium]:
    """All rest points of the replicator dynamics, with their stability.

    Interior equilibria are the roots of beta(x) on (0, 1), located on a grid and
    refined with Brent's method; an interior root is stable when beta changes
    sign from + to -.  The boundaries x=0 and x=1 are always rest points; x=0 is
    stable if beta(0) < 0 and x=1 is stable if beta(1) > 0.

    Returns
    -------
    list of Equilibrium, sorted by x.
    """
    return equilibria_of(lambda z: gradient(z, b, n, c), grid)


def stable_interior_equilibria(b: BenefitFn, n: int, c: float) -> list[float]:
    """Frequencies of stable cooperator-defector coexistence (empty if none)."""
    return [e.x for e in equilibria(b, n, c) if e.stable and 0.0 < e.x < 1.0]


def critical_cost(b: BenefitFn, n: int, grid: int = 2001) -> float:
    """Largest cost at which cooperation can be favoured somewhere: max_x of the
    benefit gradient on [0, 1].

    For c below this value beta(x) > 0 for some x, so some interior equilibrium
    or full cooperation exists; above it, defection goes to fixation from every
    starting point (Hardin's Tragedy).
    """
    xs = np.linspace(0.0, 1.0, grid)
    return float(np.max(benefit_gradient(xs, b, n)))


def phase_table(b: BenefitFn, n: int, costs) -> list[dict]:
    """Equilibria for each cost in ``costs`` (useful for scanning the cost axis).

    A cost at which the dynamics are neutral (``NeutralDynamicsError``) gives a row
    with ``neutral=True``, empty interior lists and neither boundary stable.
    """
    rows = []
    for c in np.atleast_1d(costs):
        try:
            eqs = equilibria(b, n, float(c))
        except NeutralDynamicsError:
            rows.append({"c": float(c), "stable_interior": [], "unstable_interior": [],
                         "x0_stable": False, "x1_stable": False, "neutral": True})
            continue
        rows.append({
            "c": float(c),
            "stable_interior": [e.x for e in eqs if e.stable and 0 < e.x < 1],
            "unstable_interior": [e.x for e in eqs if not e.stable and 0 < e.x < 1],
            "x0_stable": eqs[0].stable,
            "x1_stable": eqs[-1].stable,
            "neutral": False,
        })
    return rows


def simulate(x0: float, b: BenefitFn, n: int, c: float, t_max: float = 200.0,
             steps: int = 2001):
    """Integrate the replicator equation from x0. Returns (t, x)."""
    from scipy.integrate import solve_ivp

    sol = solve_ivp(lambda t, y: replicator_rhs(y, b, n, c), (0.0, t_max), [x0],
                    t_eval=np.linspace(0.0, t_max, steps), rtol=1e-8, atol=1e-10)
    return sol.t, sol.y[0]
