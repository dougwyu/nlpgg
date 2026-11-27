"""One-dimensional Bernstein tools for two-strategy multiplayer games (Paper A, variable costs).

The gain function of a game with m co-players is g(x) = sum_k C(m,k) x^k (1-x)^(m-k) d_k, a Bernstein
polynomial with coefficients d_k (the gains from switching). Rest points of the replicator dynamics
dx/dt = x(1-x) g(x) in (0,1) are the roots of g.
"""
import numpy as np
from math import comb
from scipy.optimize import brentq

def bern_eval(d, x):
    """de Casteljau evaluation of the Bernstein polynomial with coefficients d at x (scalar or array)."""
    d = np.asarray(d, float); x = np.asarray(x, float)
    b = np.repeat(d[None, :], x.size, 0) if x.ndim else d.copy()[None, :]
    xx = x.reshape(-1, 1)
    for r in range(len(d) - 1, 0, -1):
        b = (1 - xx) * b[:, :r] + xx * b[:, 1:r + 1]
    out = b[:, 0]
    return out if x.ndim else float(out[0])

def bern_deriv(d):
    """Coefficients of g'(x): m (d_{k+1} - d_k), degree m-1."""
    d = np.asarray(d, float); m = len(d) - 1
    return m * np.diff(d)

def split(d, t=0.5):
    """Coefficients of the same polynomial on [0,t] and [t,1] (de Casteljau subdivision)."""
    d = np.asarray(d, float); n = len(d) - 1
    left, right = np.empty(n + 1), np.empty(n + 1)
    b = d.copy()
    left[0], right[n] = b[0], b[n]
    for r in range(1, n + 1):
        b = (1 - t) * b[:-1] + t * b[1:]
        left[r] = b[0]; right[n - r] = b[-1]
    return left, right

def sign_changes(d, tol=0.0):
    s = np.sign(np.where(np.abs(d) <= tol, 0.0, d)); s = s[s != 0]
    return int(np.sum(s[1:] != s[:-1]))

def roots(d, tol=1e-13, min_width=1e-10):
    """All roots of g in (0,1), isolated by subdivision and refined by Brent's method.
    Returns (list of roots, certified flag). An interval is resolved when its coefficients have no sign
    change (no root) or exactly one sign change (exactly one root). certified=False if some interval
    shrank below min_width without being resolved (a double or near-double root)."""
    d = np.asarray(d, float)
    out, certified = [], True
    stack = [(0.0, 1.0, d)]
    while stack:
        a, b, c = stack.pop()
        v = sign_changes(c)
        if v == 0:
            continue
        if v == 1 and np.sign(c[0]) != np.sign(c[-1]) and c[0] != 0 and c[-1] != 0:
            # solve on the local polynomial (coefficients c on [a, b]); its end values are exactly c[0], c[-1]
            f = lambda u, c=c: bern_eval(c, u)
            u = brentq(f, 0.0, 1.0, xtol=tol / max(b - a, 1e-300), rtol=1e-15)
            out.append(a + (b - a) * u); continue
        if b - a < min_width:
            out.append(0.5 * (a + b)); certified = False; continue
        l, r = split(c)
        mid = 0.5 * (a + b)
        stack += [(a, mid, l), (mid, b, r)]
    out = sorted(x for x in out if 1e-12 < x < 1 - 1e-12)
    # merge duplicates produced at split points
    merged = []
    for x in out:
        if not merged or abs(x - merged[-1]) > 1e-9:
            merged.append(x)
    return merged, certified

def classify(d, x):
    """Stability of an interior rest point: stable if g'(x) < 0."""
    gp = bern_eval(bern_deriv(d), x)
    return "stable" if gp < 0 else ("unstable" if gp > 0 else "degenerate")

def rest_points(d):
    """Interior rest points with stability, plus stability of x=0 and x=1 (endpoint property)."""
    rs, cert = roots(d)
    pts = [(x, classify(d, x)) for x in rs]
    ends = {"x0": "stable" if d[0] < 0 else "unstable", "x1": "stable" if d[-1] > 0 else "unstable"}
    return pts, ends, cert

def gain_approx(f, m, x, second_order=False, h=1e-4):
    """Large-group approximation of g(x) from a smooth interpolant f(u) of the gains (d_k = f(k/m)):
    first order g ~ f(x); second order (Voronovskaya) g ~ f(x) + x(1-x) f''(x) / (2m)."""
    if not second_order:
        return f(x)
    f2 = (f(x + h) - 2 * f(x) + f(x - h)) / h**2
    return f(x) + x * (1 - x) * f2 / (2 * m)
