"""The yeast invertase model of Gore, Youk & van Oudenaarden (2009, Nature 459:253),
and its exact correspondence to a nonlinear public goods game.

Gore et al. model growth on sucrose with a capture efficiency ``eps`` (the
fraction of glucose made by a cell that the same cell takes up, ~0.01), a
concave growth response to glucose with exponent ``alpha`` (~0.15), and a cost
``c`` paid only by cooperators (manipulated experimentally through histidine
limitation of the auxotrophic cooperator strain):

    P_C(x) = [eps + x (1 - eps)]**alpha - c
    P_D(x) = [x (1 - eps)]**alpha

They call this a snowdrift game.  It is a nonlinear public goods game in
disguise.  In a group of n players formed at random, a focal cooperator
expects (1 + (n-1)x)/n = 1/n + x(1 - 1/n) cooperators per head, and a defector
expects x(1 - 1/n).  With eps = 1/n these are exactly the arguments of P_C and
P_D.  So the Gore model is the NLPGG with power benefit b(i) = (i/n)**alpha and
effective group size n = 1/eps, evaluated at the *mean* group composition
(i.e. ignoring the binomial variance of groups).  ``nlpgg_equivalent`` returns
that game so the two can be compared directly.

The "private benefit" eps is therefore not a separate mechanism: it is the
1/n share that any cooperator in a group of n gets from its own contribution.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from .benefits import make_benefit

ALPHA_GORE = 0.15   # exponent reported by Gore et al. (2009)
EPS_GORE = 0.01     # capture efficiency reported by Gore et al. (2009), ~1%


def payoffs(x, alpha: float = ALPHA_GORE, eps: float = EPS_GORE, c: float = 0.0):
    """Gore et al. (2009) payoffs (P_C, P_D) at cooperator frequency x."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    pc = (eps + x * (1 - eps)) ** alpha - c
    pd = (x * (1 - eps)) ** alpha
    return pc, pd


def gradient(x, alpha: float = ALPHA_GORE, eps: float = EPS_GORE, c: float = 0.0):
    """P_C - P_D in the Gore model."""
    pc, pd = payoffs(x, alpha, eps, c)
    return pc - pd


def equilibrium(alpha: float = ALPHA_GORE, eps: float = EPS_GORE, c: float = 0.0):
    """Interior (stable) equilibrium cooperator fraction in the Gore model.

    Returns 0.0 if cheaters win everywhere (P_C < P_D for all x>0) and 1.0 if
    cooperators win everywhere.
    """
    def f(z):
        return float(gradient(z, alpha, eps, c)[0])

    lo, hi = 1e-12, 1.0
    flo, fhi = f(lo), f(hi)
    if flo <= 0:
        return 0.0
    if fhi >= 0:
        return 1.0
    return float(brentq(f, lo, hi, xtol=1e-12))


def nlpgg_equivalent(alpha: float = ALPHA_GORE, eps: float = EPS_GORE):
    """(b, n) of the nonlinear public goods game that the Gore model approximates.

    b(i) = (i/n)**alpha with n = round(1/eps).
    """
    n = int(round(1.0 / eps))
    return make_benefit("power", alpha=alpha), n


def cost_from_equilibrium(x_eq: float, alpha: float = ALPHA_GORE,
                          eps: float = EPS_GORE) -> float:
    """Invert the model: the cost c that puts the Gore equilibrium at ``x_eq``.

    Useful with measured equilibrium cooperator fractions (Gore et al. Fig. 3)
    to infer the cost of cooperation at each histidine concentration.
    """
    pc, pd = payoffs(x_eq, alpha, eps, 0.0)
    return float(pc[0] - pd[0])
