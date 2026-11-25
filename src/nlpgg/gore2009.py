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


def payoffs(x, alpha: float = ALPHA_GORE, eps: float = EPS_GORE, c: float = 0.0,
            g: float = 0.0):
    """Gore et al. (2009) payoffs (P_C, P_D) at cooperator frequency x.

    ``g`` is glucose already in the medium, in units where full hydrolysis by
    the population gives 1 (Gore et al. Supplementary Fig. 11):
    P_D = [g + (1-g) x (1-eps)]**alpha,  P_C = [g + (1-g)(eps + x(1-eps))]**alpha - c.
    """
    x = np.atleast_1d(np.asarray(x, dtype=float))
    pc = (g + (1 - g) * (eps + x * (1 - eps))) ** alpha - c
    pd = (g + (1 - g) * x * (1 - eps)) ** alpha
    return pc, pd


def gradient(x, alpha: float = ALPHA_GORE, eps: float = EPS_GORE, c: float = 0.0,
             g: float = 0.0):
    """P_C - P_D in the Gore model."""
    pc, pd = payoffs(x, alpha, eps, c, g)
    return pc - pd


def full_game_gradient(x, alpha: float = ALPHA_GORE, n: int = 100, c: float = 0.0,
                       g: float = 0.0):
    """Gradient of the full random-group game with benefit
    b(i) = [g + (1-g) i/n]**alpha, i.e. Gore's model without the mean-field shortcut."""
    from .dynamics import gradient as _grad

    def b(i, m):
        return (g + (1 - g) * np.asarray(i, float) / m) ** alpha

    return _grad(x, b, n, c)


def equilibrium(alpha: float = ALPHA_GORE, eps: float = EPS_GORE, c: float = 0.0,
                g: float = 0.0, model: str = "mean-field"):
    """Interior (stable) equilibrium cooperator fraction in the Gore model.

    Returns 0.0 if cheaters win everywhere (P_C < P_D for all x>0) and 1.0 if
    cooperators win everywhere.  ``model="full"`` uses the random-group game
    with n = 1/eps instead of Gore's mean-field payoffs.
    """
    if model == "mean-field":
        def f(z):
            return float(gradient(z, alpha, eps, c, g)[0])
    elif model == "full":
        n = max(2, int(round(1.0 / eps)))

        def f(z):
            return float(full_game_gradient(z, alpha, n, c, g)[0])
    else:
        raise ValueError("model must be 'mean-field' or 'full'")

    lo, hi = 1e-9, 1.0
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


# ----------------------------------------------------------------------------
# confronting the model with Gore et al.'s data (data/gore2009/)
# ----------------------------------------------------------------------------
INVERTASE_COST = 0.025   # growth deficit from invertase expression (Gore SI Fig. 5)
GLUCOSE_BACKGROUND = 0.0001  # % monosaccharides in 5% sucrose media (Gore SI Fig. 12)


def histidine_costs(growth: "pd.DataFrame") -> dict:
    """Imposed cost of histidine limitation, 1 - r_C / r_D, from SI Fig. 6.

    ``growth`` has columns histidine_X, strain, growth_rate_per_hr.  The
    cheater (HIS3+) is insensitive to histidine, so r_D is the mean of its
    measurements.  Costs are not clipped at zero (at 1X the cooperator grew
    slightly faster).
    """
    rD = growth.loc[growth.strain == "cheater", "growth_rate_per_hr"].mean()
    coop = growth[growth.strain == "cooperator"].set_index("histidine_X")["growth_rate_per_hr"]
    return {float(h): float(1 - r / rD) for h, r in coop.items()}


def predict_equilibria(eq: "pd.DataFrame", chis: dict, log10_eps: float, alpha: float,
                       kappa: float, log10_G0: float, model: str = "mean-field"):
    """Predicted equilibrium cooperator fraction for every row of ``eq``.

    Cost: c = INVERTASE_COST + kappa * c_his.  Glucose: g = (glucose% +
    background) / G0, where G0 is the glucose concentration (%) equivalent to
    complete hydrolysis (unknown, so fitted).
    """
    eps, G0 = 10 ** log10_eps, 10 ** log10_G0
    out = []
    for h, gl in zip(eq.histidine_X, eq.glucose_pct):
        c = INVERTASE_COST + kappa * chis[float(h)]
        g = min((gl + GLUCOSE_BACKGROUND) / G0, 1.0)
        out.append(equilibrium(alpha, eps, c, g, model=model))
    return np.array(out)


def log_misfit(eq, chis, theta, model="mean-field", floor=3e-5):
    """Sum of squared log10 errors; rows marked extinct (f < floor) are penalised
    only if the prediction is above the detection floor."""
    pr = np.maximum(predict_equilibria(eq, chis, *theta, model=model), 1e-7)
    L = 0.0
    for p, f, ext in zip(pr, eq.f_eq, eq.extinct):
        if ext:
            L += max(0.0, np.log10(p) - np.log10(floor)) ** 2
        else:
            L += (np.log10(p) - np.log10(f)) ** 2
    return float(L)


def fit_equilibria(eq, chis, fixed: dict | None = None, model="mean-field", x0=None):
    """Fit (log10_eps, alpha, kappa, log10_G0) to the equilibrium data by
    minimising ``log_misfit`` (Nelder-Mead).  Parameters named in ``fixed`` are
    held at the given values.  Returns (params dict, misfit)."""
    from scipy.optimize import minimize

    names = ["log10_eps", "alpha", "kappa", "log10_G0"]
    start = dict(zip(names, x0 or [-2.0, 0.15, 0.3, 0.0]))
    fixed = fixed or {}
    free = [k for k in names if k not in fixed]

    def theta(v):
        d = dict(fixed)
        d.update(zip(free, v))
        return [d[k] for k in names]

    res = minimize(lambda v: log_misfit(eq, chis, theta(v), model), [start[k] for k in free],
                   method="Nelder-Mead", options=dict(maxiter=800, xatol=1e-3, fatol=1e-3))
    return dict(zip(names, theta(res.x))), float(res.fun)
