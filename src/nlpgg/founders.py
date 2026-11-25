"""Groups founded by a few random individuals: Simpson's paradox.

When a population is repeatedly split into groups founded by a Poisson number
of individuals (mean lam), each group grows by a factor w(p) that depends on
its producer fraction p, and producers change within the group by dp(p).
The global change in producer frequency over one round is

    p' - p = sum_groups w(p_g) (p_g + dp(p_g)) / sum_groups w(p_g) - mean(p_g).

Producers can increase globally even though dp(p) < 0 inside every group,
because high-p groups grow more (Simpson's paradox; manuscript intuition
points 1-4; Chuang, Rivoire & Leibler 2009).  This is the random-group
(structured-deme) model with a random group size.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import binom, poisson


def global_change_poisson(w, dp, lam: float, p0: float = 0.5, n_max: int | None = None) -> float:
    """Expected global change in producer frequency for Poisson(lam) founders.

    Parameters
    ----------
    w : callable
        Growth factor of a group as a function of its producer fraction p.
    dp : callable
        Within-group change in producer fraction during growth, as a function of p.
    lam : float
        Mean number of founders per group (empty groups are ignored).
    p0 : float
        Producer frequency in the pool that founders are drawn from.
    """
    n_max = n_max or int(lam + 10 * np.sqrt(lam) + 20)
    Ns = np.arange(1, n_max + 1)
    wN = poisson.pmf(Ns, lam)
    wN = wN / wN.sum()
    num = den = pin = 0.0
    for N, a in zip(Ns, wN):
        k = np.arange(N + 1)
        pk = binom.pmf(k, N, p0)
        q = k / N
        wq = np.asarray(w(q), float)
        pin += a * np.sum(pk * q)
        num += a * np.sum(pk * wq * (q + np.asarray(dp(q), float)))
        den += a * np.sum(pk * wq)
    return float(num / den - pin)
