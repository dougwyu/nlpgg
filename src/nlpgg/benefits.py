"""Benefit functions b(i) for public goods games in groups of size n.

All functions return the benefit to *every* member of a group that contains
``i`` cooperators (0 <= i <= n), with the maximum benefit normalised to 1, so
that the cost ``c`` of cooperating is a cost/benefit ratio (Archetti & Scheuring
2011; Archetti 2018, Games 9:17).

Each ``*_benefit`` function is vectorised over ``i``.  ``make_benefit`` returns a
callable ``b(i, n)`` that the dynamics and fitting modules accept.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

BenefitFn = Callable[[np.ndarray, int], np.ndarray]

_S_LINEAR = 1e-6  # below this steepness the logistic is replaced by its linear limit


def _logistic(i, n, h, s):
    return 1.0 / (1.0 + np.exp(s * (h - np.asarray(i, dtype=float) / n)))


def logistic_benefit(i, n: int, h: float, s: float) -> np.ndarray:
    """Normalised logistic benefit (manuscript Box 1, Eqs. 8-9).

    b(i) = [l(i) - l(0)] / [l(n) - l(0)],  l(i) = 1 / (1 + exp(s (h - i/n)))

    Parameters
    ----------
    i : array-like of int
        Number of cooperators in the group (0..n).
    n : int
        Group size.
    h : float
        Position of the inflection point, as a fraction of the group
        (h -> 0 concave / diminishing returns; h -> 1 convex / increasing returns).
    s : float
        Steepness (s -> 0 gives the linear N-person Prisoner's Dilemma;
        s -> infinity gives a threshold game with threshold k = h n).
    """
    i = np.asarray(i, dtype=float)
    if s < _S_LINEAR:
        return i / n
    # [l(i) - l(0)] / [l(n) - l(0)] simplifies exactly to
    #   sinh(s i/2n) cosh(s (1-h)/2) / [sinh(s/2) cosh(s (i/n - h)/2)],
    # evaluated here in log space.  The direct form divides 0 by 0 when the curve is
    # saturated at both ends (e.g. h = -0.4, s = 150, inside the fitting bounds) and
    # loses accuracy before that; this one is accurate to ~1e-13 relative throughout.
    a = abs(s)
    with np.errstate(divide="ignore"):
        b = np.exp(_log_sinh(a * i / (2 * n)) - _log_sinh(a / 2)
                   + _log_cosh(a * (1 - h) / 2) - _log_cosh(a * (i / n - h) / 2))
    # exact values lie in [0, 1]; the clip only removes rounding just above 1
    return np.where(i <= 0, 0.0, np.where(i >= n, 1.0, np.minimum(b, 1.0)))[()]


def _log_sinh(x):
    """log(sinh(x)) for x >= 0 (-inf at 0), without overflow."""
    x = np.asarray(x, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return x + np.log1p(-np.exp(-2 * x)) - np.log(2.0)


def _log_cosh(x):
    """log(cosh(x)) without overflow."""
    x = np.abs(np.asarray(x, dtype=float))
    return x + np.log1p(np.exp(-2 * x)) - np.log(2.0)


def linear_benefit(i, n: int) -> np.ndarray:
    """Linear benefit b(i) = i/n: the N-person Prisoner's Dilemma (Hardin's commons)."""
    return np.asarray(i, dtype=float) / n


def threshold_benefit(i, n: int, k: int) -> np.ndarray:
    """Step benefit: 1 if at least ``k`` of the ``n`` group members cooperate, else 0.

    k = 1 is the Volunteer's Dilemma.
    """
    return (np.asarray(i) >= k).astype(float)


def power_benefit(i, n: int, alpha: float) -> np.ndarray:
    """Power-law benefit b(i) = (i/n)**alpha.

    alpha < 1 gives diminishing returns (concave); this is the form Gore et al.
    (2009) fitted to yeast growth on glucose (alpha ~ 0.15).
    """
    return (np.asarray(i, dtype=float) / n) ** alpha


def double_logistic_benefit(i, n: int, h1: float, s1: float, h2: float, s2: float,
                            w: float) -> np.ndarray:
    """Weighted sum of two normalised logistics (two inflection points).

    b(i) = w * logistic(h1, s1) + (1 - w) * logistic(h2, s2).  Used for benefit
    curves with two steps, e.g. hunting success in wolves (Archetti 2018).
    """
    return (w * logistic_benefit(i, n, h1, s1)
            + (1.0 - w) * logistic_benefit(i, n, h2, s2))


def make_benefit(kind: str, **params) -> BenefitFn:
    """Return a callable ``b(i, n)`` for a named benefit family.

    Parameters
    ----------
    kind : {"logistic", "linear", "threshold", "power", "double_logistic"}
    **params
        Parameters of that family (e.g. ``h=0.5, s=10`` for "logistic";
        ``k=3`` for "threshold"; ``alpha=0.15`` for "power").

    Examples
    --------
    >>> b = make_benefit("logistic", h=0.5, s=10)
    >>> float(b(np.array([10]), 10)[0])
    1.0
    """
    funcs = {
        "logistic": logistic_benefit,
        "linear": linear_benefit,
        "threshold": threshold_benefit,
        "power": power_benefit,
        "double_logistic": double_logistic_benefit,
    }
    if kind not in funcs:
        raise ValueError(f"unknown benefit kind {kind!r}; choose from {sorted(funcs)}")
    f = funcs[kind]
    return lambda i, n: f(i, n, **params)
