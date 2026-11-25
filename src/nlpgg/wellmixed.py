"""Public goods games in a genuinely well-mixed population (Károlyi & Scheuring).

Károlyi A, Scheuring I (2023) Threshold public goods game in well mixed
populations: cooperation in density independent and density dependent cases.
bioRxiv 10.1101/2023.09.26.559593.  Published as: Cooperation in public goods
game does not require assortment and depends on population density.
J Evol Biol 37:451-463 (2024), doi:10.1093/jeb/voae029.

There are no demes.  Two focal individuals are drawn from a large population;
each collects a payoff from N-1 *different* random neighbours; then one copies
the other with the pairwise-comparison (imitation) rule

    p_ij = 1/2 + (s/2) (pi_j - pi_i) / Delta_pi              (K&S Eq. 1)

where i adopts j's strategy with probability p_ij (otherwise j adopts i's),
s in (0, 1] is the strength of selection and Delta_pi the largest possible
payoff difference.  In the deterministic limit this gives exactly the replicator
dynamics of the structured-deme model (``nlpgg.dynamics``), so stable
coexistence of cooperators and defectors needs no group structure
(manuscript Box 3).

This module provides

* ``simulate_pairwise``       the agent-based model (density independent),
  optionally with interaction-group size drawn uniformly from [N-l, N+l];
* ``gradient_variable_n`` / ``equilibria_variable_n``
                              the deterministic prediction with variable group size;
* ``density_dependent_equilibria`` / ``density_dependent_outcome``
                              the deterministic density-dependent model, where a
                              fraction d of sites is empty at equilibrium and
                              empty sites act like defectors;
* ``simulate_density_dependent``  the agent-based density-dependent model.

The agent-based models track only counts of each type: because the population
is well mixed and neighbours are drawn at random, positions carry no
information.  Neighbourhoods are drawn without replacement from the other
individuals (or sites), as in a finite population.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import dynamics as dyn
from .benefits import BenefitFn


def _payoff_range(b: BenefitFn, n_max: int, c: float) -> float:
    """Largest possible payoff difference Delta_pi for group sizes up to n_max."""
    vals = np.concatenate([np.asarray(b(np.arange(m + 1), m), float)
                           for m in range(1, n_max + 1)])
    return float(vals.max() - vals.min() + c)


# ----------------------------------------------------------------------------
# deterministic predictions
# ----------------------------------------------------------------------------
def group_size_weights(N: int, l: int = 0):
    """Group sizes N-l..N+l with equal weights (K&S section 4.1)."""
    if N - l < 2:
        raise ValueError("need N - l >= 2")
    ns = np.arange(N - l, N + l + 1)
    return ns, np.full(ns.size, 1.0 / ns.size)


def gradient_variable_n(x, b: BenefitFn, c: float, ns, weights=None):
    """Gradient of selection when each focal's group size is drawn from ``ns``.

    Each focal draws its own group size independently, so the expected payoff
    difference is the weighted mean of the fixed-n gradients:
    beta(x) = sum_N w_N [sum_i p_{i,N-1}(x)(b_N(i+1) - b_N(i))] - c.
    ``b`` is called as b(i, N), so a threshold benefit keeps an absolute k while
    a logistic benefit keeps its inflection as a fraction of N.
    """
    ns = np.asarray(ns, int)
    w = np.full(ns.size, 1.0 / ns.size) if weights is None else np.asarray(weights, float)
    return sum(wk * dyn.benefit_gradient(x, b, int(nk)) for nk, wk in zip(ns, w)) - c


def equilibria_variable_n(b: BenefitFn, c: float, ns, weights=None, grid: int = 2001):
    """Equilibria of the replicator dynamics with variable group size."""
    return dyn.equilibria_of(lambda z: gradient_variable_n(z, b, c, ns, weights), grid)


def density_dependent_gradient(q, b: BenefitFn, n: int, c: float, d: float):
    """Gradient in the density-dependent model, as a function of the cooperator
    frequency ``q`` *among individuals*.

    At population-dynamic equilibrium a fraction 1-d of the K sites is occupied
    (K&S Eq. 17), and an empty site contributes nothing, like a defector.  A
    neighbouring site therefore holds a cooperator with probability q (1-d),
    and the gradient is beta(q (1-d)) of the fixed-n model.
    """
    q = np.atleast_1d(np.asarray(q, float))
    return dyn.gradient(q * (1.0 - d), b, n, c)


def density_dependent_equilibria(b: BenefitFn, n: int, c: float, d: float,
                                 grid: int = 2001):
    """Equilibria (in q, the cooperator frequency among individuals) at death rate d."""
    return dyn.equilibria_of(lambda z: density_dependent_gradient(z, b, n, c, d), grid)


def density_dependent_outcome(b: BenefitFn, n: int, c: float, d: float, q0: float = 0.5):
    """Equilibrium cooperator frequency reached from q0 at death rate d.

    Follows the sign of the gradient from q0 to the nearest stable rest point.
    """
    eqs = density_dependent_equilibria(b, n, c, d)
    g0 = float(density_dependent_gradient(q0, b, n, c, d)[0])
    if g0 > 0:
        cands = [e.x for e in eqs if e.stable and e.x >= q0]
        return min(cands) if cands else 1.0
    if g0 < 0:
        cands = [e.x for e in eqs if e.stable and e.x <= q0]
        return max(cands) if cands else 0.0
    return q0


def critical_death_rates(b: BenefitFn, n: int, c: float):
    """Death rates at which the density-dependent outcome changes (K&S section 3).

    With x_u < x_s the unstable and stable interior equilibria of the fixed-n
    game:
      d < 1 - x_s        : coexistence at q* = x_s / (1-d)
      1 - x_s <= d < 1 - x_u : cooperators fix (q* = 1) if they start above x_u/(1-d)
      d >= 1 - x_u       : cooperators collapse (q* = 0)
    For k = 1 (no unstable interior point) the collapse never happens.
    Returns dict with keys d_fix (= 1 - x_s) and d_collapse (= 1 - x_u or None).
    """
    eqs = [e for e in dyn.equilibria(b, n, c) if 0 < e.x < 1]
    xs = [e.x for e in eqs if e.stable]
    xu = [e.x for e in eqs if not e.stable]
    return {"d_fix": 1 - xs[-1] if xs else None,
            "d_collapse": 1 - xu[0] if xu else None}


# ----------------------------------------------------------------------------
# agent-based models
# ----------------------------------------------------------------------------
@dataclass
class SimResult:
    x: np.ndarray          # cooperator frequency (among individuals) per generation
    n: np.ndarray | None = None   # population size per generation (density-dependent)

    def mean_last(self, generations: int = 100) -> float:
        return float(np.mean(self.x[-generations:]))


def _imitate(pi_i, pi_j, s, dpi, u):
    """True if i adopts j's strategy (K&S Eq. 1)."""
    return u < 0.5 + 0.5 * s * (pi_j - pi_i) / dpi


def simulate_pairwise(b: BenefitFn, N: int, c: float, x0: float = 0.5, K: int = 2000,
                      s: float = 0.6, generations: int = 200, l: int = 0,
                      seed: int | None = None) -> SimResult:
    """Agent-based well-mixed pairwise-comparison model (density independent).

    One generation (Monte Carlo cycle) is K/2 pairwise comparisons.  For each,
    two focal individuals are drawn; each gets its own N-1 neighbours drawn
    without replacement from the other K-1 individuals (with ``l`` > 0, each
    focal's group size is drawn uniformly from N-l..N+l); one adopts the other's
    strategy according to K&S Eq. 1.

    Parameters follow K&S: K = 2000, s = 0.6, 200 generations.

    Returns a SimResult with the cooperator frequency after each generation.
    """
    rng = np.random.default_rng(seed)
    nC = int(round(x0 * K))
    sizes = np.arange(N - l, N + l + 1)
    if sizes.min() < 2:
        raise ValueError("need N - l >= 2")
    dpi = _payoff_range(b, int(sizes.max()), c)
    btab = {int(m): np.asarray(b(np.arange(m + 1), int(m)), float) for m in sizes}
    traj = np.empty(generations + 1)
    traj[0] = nC / K
    steps = K // 2
    for g in range(generations):
        if 0 < nC < K:
            u = rng.random((steps, 5))
            for t in range(steps):
                if nC == 0 or nC == K:
                    break
                # draw two focals (distinct individuals)
                ci = u[t, 0] < nC / K
                cj = u[t, 1] < (nC - ci) / (K - 1)
                if ci == cj:
                    continue  # same strategy: nothing changes
                pis = []
                for coop, ui in ((ci, u[t, 2]), (cj, u[t, 3])):
                    m = int(sizes[int(ui * sizes.size)]) if l else N
                    others_c = nC - coop
                    k_nb = rng.hypergeometric(others_c, K - 1 - others_c, m - 1)
                    bt = btab[m]
                    pis.append(bt[k_nb + 1] - c if coop else bt[k_nb])
                if _imitate(pis[0], pis[1], s, dpi, u[t, 4]):
                    nC += 1 if cj else -1   # i becomes j
                else:
                    nC += 1 if ci else -1   # j becomes i
        traj[g + 1] = nC / K
    return SimResult(traj)


def simulate_density_dependent(b: BenefitFn, N: int, c: float, d: float, K: int = 5000,
                               s: float = 0.6, generations: int = 1000,
                               q0: float = 0.5, fill: float = 0.5,
                               seed: int | None = None) -> SimResult:
    """Agent-based density-dependent model (K&S section 4.2).

    K sites, initially ``fill`` of them occupied with cooperator fraction q0.
    Each generation, with n the population at the start of the generation:

    * n pairwise comparisons: two individuals each collect a payoff from N-1
      random *sites* (empty sites contribute nothing, like defectors); the
      winner (K&S Eq. 1) produces one offspring that settles if its randomly
      chosen site was empty, i.e. with probability (K - n)/K;
    * every individual alive at the start of the generation dies with
      probability d; offspring join the population at the end of the generation.

    The expected change in population size is n(1 - n/K) - d n, the logistic
    equation of K&S Eq. 17, with equilibrium n* = K(1 - d).  (If newborns were
    also exposed to death in their birth generation, the discrete-time
    equilibrium would instead be K(1 - 2d)/(1 - d) and the population would go
    extinct for d >= 0.5, which is not the model K&S analyse.)

    Returns a SimResult with the cooperator frequency among individuals and the
    population size per generation.
    """
    rng = np.random.default_rng(seed)
    n0 = int(round(fill * K))
    nC = int(round(q0 * n0))
    nD = n0 - nC
    dpi = _payoff_range(b, N, c)
    bt = np.asarray(b(np.arange(N + 1), N), float)
    xs, ns = [nC / max(nC + nD, 1)], [nC + nD]
    for g in range(generations):
        n = nC + nD
        bC = bD = 0
        if n >= 2:
            settle = (K - n) / K
            u = rng.random((n, 4))
            for t in range(n):
                ci = u[t, 0] < nC / n
                cj = u[t, 1] < (nC - ci) / (n - 1)
                pis = []
                for coop in (ci, cj):
                    others_c = nC - coop
                    k_nb = rng.hypergeometric(others_c, K - 1 - others_c, N - 1)
                    pis.append(bt[k_nb + 1] - c if coop else bt[k_nb])
                winner_c = cj if _imitate(pis[0], pis[1], s, dpi, u[t, 2]) else ci
                if u[t, 3] < settle:
                    if winner_c:
                        bC += 1
                    else:
                        bD += 1
            free = K - n                 # cannot settle more offspring than empty sites
            if bC + bD > free:
                keepC = rng.hypergeometric(bC, bD, free)
                bC, bD = keepC, free - keepC
        nC = nC - rng.binomial(nC, d) + bC
        nD = nD - rng.binomial(nD, d) + bD
        xs.append(nC / max(nC + nD, 1))
        ns.append(nC + nD)
    return SimResult(np.asarray(xs), np.asarray(ns))
