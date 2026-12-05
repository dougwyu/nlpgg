"""Kennedy et al. 2021: the benefit curve refitted at the level of colony-observations.

Tutorial 11 pools the brood transitions of colony-observations in 10 bins of the
worker-to-brood ratio psi, computes per-brood productivity f (new adults per
brood cell per day) for each bin from a Markov chain, and fits f(psi) = A b(psi)
to the 10 points. Two choices there are arbitrary: the binning, and treating
repeated observations of one colony as independent (a colony bootstrap is used
to show the spread).

Here the same quantity is measured on each colony-observation directly: the
number of brood cells that became adults in the 5-day interval, per prepupal
brood cell, per day. Pooled within tutorial 11's bins it matches the chain-based
f bin for bin (`check_against_tutorial`). Each colony-observation k is fitted as

    adults_k ~ NegBin(mean mu_k, dispersion phi),
    mu_k = 5 * brood_k * A * b(psi_k) * exp(u_c),   u_c ~ N(0, sigma^2),

with b the benefit family normalised so b(0) = 0 and b(1) = 1, the intercept
anchored at zero as in tutorial 11 (no workers, no brood reared), and u_c a
colony random effect integrated out by Gauss-Hermite quadrature. Poisson and
no-random-effect versions are fitted too, to show what ignoring overdispersion
and colony identity does to the comparison.

Run from the repository root:
    python reanalyses/kennedy2021/analysis.py
Writes results.json and figures/benefit_curve.png in this folder.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp
from scipy.stats import chi2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data" / "kennedy2021_brood_transitions.csv"
CURVE = ROOT / "data" / "kennedy2021_benefit_curve.csv"
DAYS = 5.0
N_GH = 30
MAX_EMPTY = 0.2       # tutorial 11's cut-off for declining colonies

FAMILIES = {          # shape parameter names, start, lower, upper
    "linear": ([], [], [], []),
    "power": (["alpha"], [0.8], [0.02], [5.0]),
    "kennedy": (["T"], [3.0], [1.0], [200.0]),
    "logistic": (["h", "s"], [0.15, 10.0], [-0.5, 0.01], [1.5, 200.0]),
}
NESTED_AT = {"power": ("alpha", 1.0), "kennedy": ("T", 1.0)}   # where the family is linear
VARIANTS = {          # name: (negative binomial?, colony random effect?)
    "poisson": (False, False),
    "poisson+colony": (False, True),
    "negbin": (True, False),
    "negbin+colony": (True, True),
}
MAIN = "negbin+colony"


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
def load(max_empty: float | None = MAX_EMPTY) -> pd.DataFrame:
    D = pd.read_csv(DATA)
    if max_empty is not None:
        D = D[D.prop_empty < max_empty].reset_index(drop=True)
    D["adults"] = D[[c for c in D if c.startswith("n_") and c.endswith("_8")]].sum(axis=1)
    D["colony_index"] = pd.factorize(D.colony)[0]
    return D


def emergence_rate(D: pd.DataFrame) -> float:
    """New adults per prepupal brood cell per day, pooled over the rows given."""
    return D.adults.sum() / D.brood.sum() / DAYS


def check_against_tutorial(D: pd.DataFrame) -> list[dict]:
    """Pool the emergence rate within tutorial 11's 10 bins of psi, beside its chain-based f."""
    curve = pd.read_csv(CURVE)
    edges = np.quantile(D.psi, np.linspace(0, 1, 11))
    b = np.digitize(D.psi, edges[1:-1])
    return [{"psi": float(D.psi[b == q].mean()), "emergence_rate": float(emergence_rate(D[b == q])),
             "tutorial_chain_f": float(curve.y[q])} for q in range(10)]


# ----------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------
def benefit(kind: str, theta, psi):
    psi = np.minimum(np.asarray(psi, float), 1.0)
    if kind == "linear":
        return psi
    if kind == "power":
        return psi ** theta[0]
    if kind == "kennedy":
        return 1 - (1 - psi) ** theta[0]
    h, s = theta
    lg = lambda z: 1 / (1 + np.exp(s * (h - z)))
    return (lg(psi) - lg(0.0)) / (lg(1.0) - lg(0.0))


class Model:
    def __init__(self, D: pd.DataFrame, kind: str, variant: str):
        self.y = D.adults.to_numpy(float)
        self.expo = DAYS * D.brood.to_numpy(float)
        self.psi = D.psi.to_numpy(float)
        self.colony = D.colony_index.to_numpy()
        self.ncol = self.colony.max() + 1
        self.kind = kind
        self.nb, self.re = VARIANTS[variant]
        self.names = (["log_A"] + FAMILIES[kind][0] + (["log_phi"] if self.nb else [])
                      + (["log_sigma"] if self.re else []))
        x, w = np.polynomial.hermite.hermgauss(N_GH)
        self.z, self.logw = np.sqrt(2) * x, np.log(w / np.sqrt(np.pi))

    def split(self, p):
        k = len(FAMILIES[self.kind][0])
        rest = list(p[1 + k:])
        phi = np.exp(rest.pop(0)) if self.nb else None
        sigma = np.exp(rest.pop(0)) if self.re else 0.0
        return p[0], p[1:1 + k], phi, sigma

    def _logpmf(self, mu):
        y = self.y.reshape(self.y.shape + (1,) * (mu.ndim - 1))
        if not self.nb:
            return y * np.log(mu) - mu - gammaln(y + 1)
        phi = self._phi
        return (gammaln(y + phi) - gammaln(phi) - gammaln(y + 1)
                + phi * np.log(phi / (phi + mu)) + y * np.log(mu / (phi + mu)))

    def loglik(self, p) -> float:
        logA, theta, phi, sigma = self.split(p)
        self._phi = phi
        with np.errstate(invalid="ignore", divide="ignore"):
            b = benefit(self.kind, theta, self.psi)
        if not np.all(np.isfinite(b)) or np.any(b <= 0):
            return -1e300
        mu0 = self.expo * np.exp(logA) * b
        if not self.re:
            return float(self._logpmf(mu0[:, None])[:, 0].sum())
        ll = self._logpmf(mu0[:, None] * np.exp(sigma * self.z)[None, :])   # (K, nodes)
        per_col = np.zeros((self.ncol, self.z.size))
        np.add.at(per_col, self.colony, ll)
        return float(logsumexp(per_col + self.logw, axis=1).sum())

    def start(self):
        b = benefit(self.kind, FAMILIES[self.kind][1], self.psi)
        p = [np.log(self.y.sum() / (self.expo * b).sum())] + FAMILIES[self.kind][1]
        return np.array(p + [np.log(2.0)] * self.nb + [np.log(0.3)] * self.re, float)

    def bounds(self):
        _, _, lo, hi = FAMILIES[self.kind]
        return ([(-15, 5)] + list(zip(lo, hi)) + [(np.log(0.01), np.log(1e4))] * self.nb
                + [(np.log(1e-4), np.log(5))] * self.re)

    def fit(self):
        best = None
        starts = [self.start()]
        if self.kind == "logistic":   # the logistic surface has local optima
            for h in (-0.3, 0.05, 0.3):
                for s in (2.0, 20.0):
                    x0 = self.start(); x0[1:3] = h, s; starts.append(x0)
        for x0 in starts:
            res = minimize(lambda p: -self.loglik(p), x0, method="L-BFGS-B", bounds=self.bounds())
            if best is None or res.fun < best.fun:
                best = res
        return best


def aicc(loglik: float, k: int, m: int) -> float:
    return -2 * loglik + 2 * k + 2 * k * (k + 1) / (m - k - 1)


# ----------------------------------------------------------------------------
def run(max_empty: float | None = MAX_EMPTY, variants=tuple(VARIANTS)) -> dict:
    D = load(max_empty)
    out = {"data": {"max_empty": max_empty, "colony_observations": len(D),
                    "colonies": int(D.colony.nunique()), "adults": int(D.adults.sum())},
           "fits": {}}
    for v in variants:
        for kind in FAMILIES:
            mod = Model(D, kind, v)
            res = mod.fit()
            logA, theta, phi, sigma = mod.split(res.x)
            k = res.x.size
            out["fits"][f"{v}/{kind}"] = {
                "variant": v, "family": kind, "k": k, "m": len(D), "loglik": float(-res.fun),
                "aicc": float(aicc(-res.fun, k, len(D))), "converged": bool(res.success or np.max(np.abs(res.jac)) < 1e-2),   # L-BFGS-B can stop "abnormally" at the optimum
                "A": float(np.exp(logA)), "shape": dict(zip(FAMILIES[kind][0], map(float, theta))),
                "phi": None if phi is None else float(phi), "sigma_colony": float(sigma),
                "params": list(map(float, res.x)),
            }
        lin = out["fits"][f"{v}/linear"]
        for kind in FAMILIES:
            f = out["fits"][f"{v}/{kind}"]
            f["delta_linear_minus_alt"] = float(lin["aicc"] - f["aicc"])
            if kind in NESTED_AT:   # likelihood-ratio test against the linear special case
                lr = max(2 * (f["loglik"] - lin["loglik"]), 0.0)
                f["lrt_vs_linear"] = {"stat": lr, "p": float(chi2.sf(lr, 1))}
    return out


def figure(D: pd.DataFrame, fits: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    check = check_against_tutorial(D)
    grid = np.linspace(0.0, 0.6, 200)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.scatter(D.psi, D.adults / D.brood / DAYS, s=8, color="0.75", label="colony-observations")
    ax.plot([c["psi"] for c in check], [c["emergence_rate"] for c in check], "ks",
            mfc="none", label="pooled in tutorial 11's bins")
    ax.plot([c["psi"] for c in check], [c["tutorial_chain_f"] for c in check], "ko",
            ms=4, label="tutorial 11 chain-based f")
    for kind in FAMILIES:
        f = fits[f"{MAIN}/{kind}"]
        ax.plot(grid, f["A"] * benefit(kind, list(f["shape"].values()), grid),
                label=f"{kind} (delta AICc {f['delta_linear_minus_alt']:+.1f})")
    ax.set_xlabel("worker-to-brood ratio psi")
    ax.set_ylabel("new adults per brood cell per day")
    ax.set_title("negative binomial, colony random effect; curves for a median colony", fontsize=9)
    ax.set_xlim(0, 0.6); ax.set_ylim(0, 0.05); ax.legend(frameon=False, fontsize=7)
    (HERE / "figures").mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(HERE / "figures" / "benefit_curve.png", dpi=150)


def main() -> None:
    D = load()
    results = {"check_against_tutorial": check_against_tutorial(D),
               "main": run(MAX_EMPTY),
               "all_colonies": run(None, variants=(MAIN,)),
               "under_5pct_empty": run(0.05, variants=(MAIN,))}
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    figure(D, results["main"]["fits"])
    for label in ("main", "under_5pct_empty", "all_colonies"):
        r = results[label]
        print(f"== {label}: {r['data']}")
        for key, f in r["fits"].items():
            lrt = f.get("lrt_vs_linear")
            print(f"{key:24s} k={f['k']} logL={f['loglik']:9.2f} AICc={f['aicc']:9.2f} "
                  f"delta={f['delta_linear_minus_alt']:+6.2f} shape={ {k: round(v, 3) for k, v in f['shape'].items()} } "
                  f"phi={f['phi'] and round(f['phi'], 2)} sigma={f['sigma_colony']:.3f} ok={f['converged']}"
                  + (f" LRT p={lrt['p']:.3g}" if lrt else ""))


if __name__ == "__main__":
    main()
