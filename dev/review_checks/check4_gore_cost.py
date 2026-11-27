"""Exploratory: does a multiplicative cost (growth rate scaled by 1 - c) fit Gore et al.'s
equilibria better than the additive cost (P_C - c) used in Gore's model and nlpgg?"""
import numpy as np, pandas as pd
from scipy.optimize import brentq, minimize
from nlpgg import gore2009 as gore
D = "data/gore2009/"
eq = pd.read_csv(D + "equilibria_supfig12.csv"); growth = pd.read_csv(D + "growth_vs_histidine_supfig6.csv")
chis = gore.histidine_costs(growth)
def x_eq(alpha, eps, c, g, mult):
    def f(z):
        pc = (g + (1 - g) * (eps + z * (1 - eps))) ** alpha
        pd_ = (g + (1 - g) * z * (1 - eps)) ** alpha
        return ((1 - c) * pc if mult else pc - c) - pd_
    lo, hi = 1e-9, 1.0
    if f(lo) <= 0: return 0.0
    if f(hi) >= 0: return 1.0
    return brentq(f, lo, hi, xtol=1e-13)
def misfit(th, mult, floor=3e-5, kfix=None):
    le, a, k, lg = th
    if kfix is not None: k = kfix
    if not (0.01 < a < 3 and -4 < le < -0.3 and k >= 0): return 1e9
    eps, G0 = 10 ** le, 10 ** lg; L = 0.0
    for h, gl, f, ext in zip(eq.histidine_X, eq.glucose_pct, eq.f_eq, eq.extinct):
        c = min(gore.INVERTASE_COST + k * chis[float(h)], 0.999)
        g = min((gl + gore.GLUCOSE_BACKGROUND) / G0, 1.0)
        p = max(x_eq(a, eps, c, g, mult), 1e-7)
        L += max(0, np.log10(p) - np.log10(floor)) ** 2 if ext else (np.log10(p) - np.log10(f)) ** 2
    return L
for mult in (False, True):
    for kfix in (None, 1.0):
        best = None
        for start in ([-2, 0.15, 0.2, 0.4], [-2, 0.15, 1.0, 0.4], [-1.5, 0.3, 0.5, 0.0], [-2.5, 0.1, 0.1, 1.0]):
            r = minimize(misfit, start, args=(mult, 3e-5, kfix), method="Nelder-Mead", options=dict(maxiter=3000, xatol=1e-4, fatol=1e-4))
            if best is None or r.fun < best.fun: best = r
        le, a, k, lg = best.x
        print(f"{'multiplicative' if mult else 'additive':14s} kappa {'fixed 1' if kfix else 'free   '}: misfit {best.fun:6.1f}  eps {10**le:.4f}  alpha {a:.3f}  kappa {(kfix or k):.3f}  G0 {10**lg:.2f}%")

print("--- alpha fixed at the measured 0.15 ---")
def misfit_a(th, mult, kfix):
    le, k, lg = th
    return misfit([le, 0.15, k, lg], mult, 3e-5, kfix)
for mult in (False, True):
    for kfix in (None, 1.0):
        best = None
        for start in ([-2, 0.2, 0.4], [-2, 1.0, 0.4], [-1.5, 0.5, 0.0], [-2.5, 0.1, 1.0]):
            r = minimize(misfit_a, start, args=(mult, kfix), method="Nelder-Mead", options=dict(maxiter=3000, xatol=1e-4, fatol=1e-4))
            if best is None or r.fun < best.fun: best = r
        le, k, lg = best.x
        print(f"{'multiplicative' if mult else 'additive':14s} kappa {'fixed 1' if kfix else 'free   '}: misfit {best.fun:6.1f}  eps {10**le:.4f}  kappa {(kfix or k):.3f}  G0 {10**lg:.2f}%")
