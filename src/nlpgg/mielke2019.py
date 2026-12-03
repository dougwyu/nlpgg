"""Snake alarm calls in sooty mangabeys as a volunteer's dilemma (Mielke et al. 2019).

Mielke, Crockford & Wittig (2019) Snake alarm calls as a public good in sooty
mangabeys. Animal Behaviour 158:201-209, doi:10.1016/j.anbehav.2019.10.001.
Raw data: Mendeley Data, doi:10.17632/2c62k4xgsb.1 (CC BY 4.0), tidied in
``data/mielke2019/detections.csv`` (one row per individual per snake-model trial).

The public good is information about where the snake is; one call is enough to provide
it, so calling is a volunteer's dilemma, the threshold benefit with k = 1.  An
individual that detects the snake while ``a`` others are present plays a game in a
group of n = a + 1 + m, where ``m`` >= 0 stands for group members the cameras did not
record (audience size is measured noisily, and mostly undercounted).  At the stable
rest point the probability of calling is

    p(n) = 1 - (c/b)^(1/(n-1))        (``theory.volunteers_dilemma_equilibrium``)

so calling data against audience size estimate the cost/benefit ratio c/b.

Models of the probability of calling, fitted by maximum likelihood to the calls
(Bernoulli, one observation per detection):

* ``"constant"``: no effect of audience size (e.g. each call adds a fixed benefit).
* ``"logistic"``: descriptive logistic regression on audience size (a benchmark).
* ``"vd"``: the volunteer's dilemma above; parameters c (= c/b) and m.
* ``"linear"``: the linear benefit b(i) = i/n (Hardin's commons).  Its only stable
  rest points are pure (everyone calls if c < 1/n, nobody otherwise), so calling is
  probabilistic only if costs vary; with log-normal costs (median ``c``, log-sd
  ``sigma``) p(n) = Phi((-log n - log c) / sigma).  Parameters c, sigma and m.
* ``"redundancy"``: b(i) = 1 - q^i, each call informs independently with
  probability 1 - q.  q = 0 is the volunteer's dilemma; as q -> 1 calls add up
  linearly.  Parameters q, c and m.  The gradient of selection is
  (1 - q)(1 - (1 - q) x)^(n-1) - c, so the rest point has a closed form.

``fit_vd_random`` adds individual differences (logit c/b normal across individuals,
integrated out by Gauss-Hermite quadrature), ``cluster_bootstrap`` resamples
individuals or trials, and ``simex`` corrects for classical measurement error in
audience size.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp
from scipy.stats import norm

from .theory import volunteers_dilemma_equilibrium

PAPER = ("Mielke, Crockford & Wittig 2019, Animal Behaviour 158:201-209, "
         "doi:10.1016/j.anbehav.2019.10.001")
DATA_DOI = "doi:10.17632/2c62k4xgsb.1"

_EPS = 1e-12
M_MAX = 40.0  # upper bound for the unrecorded audience m


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
def load(path) -> pd.DataFrame:
    """Read ``data/mielke2019/detections.csv``."""
    return pd.read_csv(path)


def detections(df: pd.DataFrame) -> pd.DataFrame:
    """Rows in which the individual saw the snake model or called.

    Nine rows of the deposited file have ``saw_snake = 0``; one of them (trial 7,
    individual 48) nevertheless called and monitored the snake.  The paper says only
    individuals that had seen the snake called, so that row is a coding slip and is
    kept: 306 detections with 44 calling decisions (the paper reports 316 and 45).
    """
    return df[(df["saw_snake"] == 1) | (df["called"] == 1)].reset_index(drop=True)


def audience(df: pd.DataFrame, at: str = "arrival", window: float = 0.0) -> np.ndarray:
    """Number of *other* individuals present, recomputed from arrival and leaving times.

    ``at="arrival"`` counts at the focal individual's arrival, ``at="detection"`` at
    the moment it first looked at the snake (``monitoring_start_s``, arrival if
    missing).  Others count if they arrived no later and left no earlier than
    ``window`` seconds before that moment.  ``at="arrival", window=0`` reproduces the
    deposited ``audience`` column exactly; the paper describes the variable as counted
    at detection with a 15 s window, which gives about one more individual on average.

    ``df`` must hold every individual recorded in each trial (all rows of
    ``detections.csv``), not only the detections, so that individuals that never saw
    the snake still count as present.
    """
    if at not in ("arrival", "detection"):
        raise ValueError("at must be 'arrival' or 'detection'")
    t = df["arrival_s"].to_numpy(float)
    if at == "detection":
        t = np.where(df["monitoring_start_s"].notna(), df["monitoring_start_s"], t)
    out = np.zeros(len(df), dtype=int)
    trial = df["trial"].to_numpy()
    ind = df["individual"].to_numpy()
    arr = df["arrival_s"].to_numpy(float)
    lev = df["leaving_s"].to_numpy(float)
    for k in range(len(df)):
        same = (trial == trial[k]) & (ind != ind[k])
        out[k] = int(np.sum(same & (arr <= t[k]) & (lev >= t[k] - window)))
    return out


def calling_table(a, y, bins=None) -> pd.DataFrame:
    """Calls and detections per audience size (or per bin of ``bins`` edges, left
    closed), with the observed rate and a 95% Wilson interval."""
    a = np.asarray(a, float)
    y = np.asarray(y, float)
    key = a if bins is None else pd.cut(a, bins, right=False)
    g = pd.DataFrame({"a": a, "key": key, "y": y}).groupby("key", observed=True)
    t = g.agg(audience_mean=("a", "mean"), detections=("y", "size"), calls=("y", "sum"))
    t["rate"] = t.calls / t.detections
    z = 1.959963984540054
    nn = t.detections
    centre = (t.rate + z * z / (2 * nn)) / (1 + z * z / nn)
    half = z * np.sqrt(t.rate * (1 - t.rate) / nn + z * z / (4 * nn * nn)) / (1 + z * z / nn)
    t["ci_low"], t["ci_high"] = centre - half, centre + half
    return t


# ----------------------------------------------------------------------------
# predicted probability of calling
# ----------------------------------------------------------------------------
def redundancy_benefit(q: float):
    """Benefit b(i) = 1 - q^i as a callable ``b(i, n)`` for ``nlpgg.dynamics``.

    Each call informs independently with probability 1 - q.  q = 0 is the threshold
    benefit with k = 1 (volunteer's dilemma).  Unlike the built-in families it is not
    normalised to b(n) = 1: c is relative to the benefit of certain information.
    """
    return lambda i, n: 1.0 - q ** np.asarray(i, float)


def redundancy_equilibrium(n, c: float, q: float):
    """Stable rest point for ``redundancy_benefit(q)``, in closed form.

    beta(x) = (1 - q)(1 - (1 - q) x)^(n-1) - c is decreasing in x, so there is one
    stable rest point: x* = [1 - (c/(1-q))^(1/(n-1))] / (1 - q), clipped to [0, 1].
    """
    n = np.asarray(n, float)
    if q <= 0:
        return volunteers_dilemma_equilibrium(n, c)
    k = c / (1.0 - q)
    if k >= 1:
        return np.zeros_like(n)[()]
    with np.errstate(divide="ignore", invalid="ignore"):
        x = (1.0 - k ** (1.0 / np.maximum(n - 1.0, 1e-300))) / (1.0 - q)
    return np.clip(np.where(n <= 1.0, 1.0, x), 0.0, 1.0)[()]


def linear_calling(n, c: float, sigma: float):
    """Share of individuals calling under the linear benefit b(i) = i/n when costs
    are log-normal (median ``c``, log-sd ``sigma``): those with cost below 1/n call."""
    n = np.asarray(n, float)
    return norm.cdf((-np.log(n) - np.log(c)) / sigma)


# name: (parameter names, starting grids, bounds); m is appended when it is free
MODELS = {
    "constant": (["p"], [[0.05, 0.15, 0.4]], [(1e-6, 1 - 1e-6)]),
    "logistic": (["b0", "b1"], [[-2.0, 0.0, 1.0], [-0.5, 0.0]], [(-20, 20), (-10, 10)]),
    "vd": (["c"], [[0.05, 0.3, 0.7, 0.95]], [(1e-9, 1 - 1e-9)]),
    "linear": (["c", "sigma"], [[0.05, 0.3, 1.0], [0.5, 2.0]], [(1e-6, 1e3), (1e-2, 50.0)]),
    "redundancy": (["q", "c"], [[0.0, 0.3, 0.7], [0.1, 0.4]], [(0.0, 0.999), (1e-9, 1 - 1e-9)]),
}
_USES_M = {"vd", "linear", "redundancy"}


def predict(model: str, params: dict, a):
    """Probability of calling for audience ``a`` (others present) under ``model``."""
    a = np.asarray(a, float)
    m = params.get("m", 0.0)
    n = a + 1.0 + m
    if model == "constant":
        return np.full_like(a, params["p"])
    if model == "logistic":
        return expit(params["b0"] + params["b1"] * a)
    if model == "vd":
        return volunteers_dilemma_equilibrium(n, params["c"])
    if model == "linear":
        return linear_calling(n, params["c"], params["sigma"])
    if model == "redundancy":
        return redundancy_equilibrium(n, params["c"], params["q"])
    raise ValueError(f"unknown model {model!r}; choose from {sorted(MODELS)}")


def _nll(p, y):
    p = np.clip(p, _EPS, 1 - _EPS)
    return -float(np.sum(y * np.log(p) + (1 - y) * np.log1p(-p)))


@dataclass
class CallingFit:
    model: str
    params: dict
    nll: float
    n_obs: int
    n_params: int
    m_fixed: float | None = None
    extra: dict = field(default_factory=dict, repr=False)

    @property
    def aic(self) -> float:
        return 2 * self.nll + 2 * self.n_params

    @property
    def loglik(self) -> float:
        return -self.nll

    def predict(self, a):
        return predict(self.model, self.params, a)


def fit_calling(a, y, model: str = "vd", m: float | None = None, x0: dict | None = None
                ) -> CallingFit:
    """Maximum-likelihood fit of a calling model to calls ``y`` (0/1) against audience
    ``a`` (others present; may be non-integer).

    ``m`` is the unrecorded audience: None estimates it (0 <= m <= ``M_MAX``), a number
    fixes it.  It is ignored for "constant" and "logistic".  The fit is started from a
    small grid of values (and from ``x0`` if given) and the best optimum is kept.
    """
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; choose from {sorted(MODELS)}")
    a = np.asarray(a, float)
    y = np.asarray(y, float)
    names, grids, bounds = (list(v) for v in MODELS[model])
    free_m = model in _USES_M and m is None
    if free_m:
        names, grids, bounds = names + ["m"], grids + [[0.5, 3.0, 10.0]], bounds + [(0.0, M_MAX)]
    fixed = {} if (model not in _USES_M or free_m) else {"m": float(m)}

    def f(theta):
        return _nll(predict(model, {**dict(zip(names, theta)), **fixed}, a), y)

    starts = [list(s) for s in np.array(np.meshgrid(*grids)).reshape(len(names), -1).T]
    if x0 is not None:
        starts.insert(0, [x0.get(k, s) for k, s in zip(names, starts[0])])
    best = None
    for s in starts:
        s = [min(max(v, lo), hi) for v, (lo, hi) in zip(s, bounds)]
        r = minimize(f, s, method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    params = {**dict(zip(names, map(float, best.x))), **fixed}
    return CallingFit(model, params, float(best.fun), int(y.size), len(names),
                      m_fixed=None if free_m else fixed.get("m"))


def compare(a, y, models=("constant", "logistic", "linear", "vd", "redundancy"),
            m: float | None = None) -> pd.DataFrame:
    """Fit several models and tabulate log-likelihood, AIC, AICc and Delta AIC."""
    from .theory import aicc
    rows = []
    for mod in models:
        f = fit_calling(a, y, mod, m=m)
        rows.append({"model": mod, "k": f.n_params, "loglik": f.loglik, "AIC": f.aic,
                     "AICc": aicc(f), **{k: v for k, v in f.params.items()}})
    t = pd.DataFrame(rows).set_index("model")
    t.insert(4, "dAIC", t.AIC - t.AIC.min())
    return t


def profile_offset(a, y, ms=range(0, 9), model: str = "vd") -> pd.DataFrame:
    """Fit with the unrecorded audience fixed at each value in ``ms``."""
    rows = []
    for m in ms:
        f = fit_calling(a, y, model, m=float(m))
        rows.append({"m": float(m), "loglik": f.loglik, **{k: v for k, v in f.params.items()
                                                           if k != "m"}})
    t = pd.DataFrame(rows)
    t["dloglik"] = t.loglik - t.loglik.max()
    return t


# ----------------------------------------------------------------------------
# repeated measures and measurement error
# ----------------------------------------------------------------------------
def fit_vd_random(a, y, individual, m: float | None = None, nodes: int = 40) -> CallingFit:
    """Volunteer's dilemma with c/b varying between individuals.

    logit(c_i/b) = mu + sigma z_i, z_i standard normal, integrated out with
    ``nodes``-point Gauss-Hermite quadrature (a GLMM-style random intercept on the
    cost).  Each individual is treated as playing the equilibrium for its own c/b,
    an approximation: with private costs the exact equilibrium is a cost cutoff.
    Returns params ``c`` (median c/b = expit(mu)), ``mu``, ``sigma`` and ``m``.
    """
    a = np.asarray(a, float)
    y = np.asarray(y, float)
    ids, idx = np.unique(np.asarray(individual), return_inverse=True)
    z, w = np.polynomial.hermite_e.hermegauss(nodes)
    logw = np.log(w / w.sum())

    def nll(theta):
        mu, sigma = theta[0], theta[1]
        mm = theta[2] if m is None else m
        c = expit(mu + sigma * z)[None, :]                       # (1, K)
        p = volunteers_dilemma_equilibrium((a + 1.0 + mm)[:, None], c)
        p = np.clip(p, _EPS, 1 - _EPS)
        ll = y[:, None] * np.log(p) + (1 - y[:, None]) * np.log1p(-p)   # (N, K)
        per = np.zeros((ids.size, z.size))
        np.add.at(per, idx, ll)
        return -float(np.sum(logsumexp(per + logw[None, :], axis=1)))

    bounds = [(-15.0, 15.0), (1e-3, 10.0)] + ([(0.0, M_MAX)] if m is None else [])
    best = None
    for mu0 in (-1.0, 0.0, 1.0):
        for s0 in (0.5, 2.0):
            st = [mu0, s0] + ([1.0] if m is None else [])
            r = minimize(nll, st, method="L-BFGS-B", bounds=bounds)
            if best is None or r.fun < best.fun:
                best = r
    mu, sigma = map(float, best.x[:2])
    mm = float(best.x[2]) if m is None else float(m)
    return CallingFit("vd_random", {"c": float(expit(mu)), "mu": mu, "sigma": sigma, "m": mm},
                      float(best.fun), int(y.size), len(best.x), m_fixed=m,
                      extra={"individuals": int(ids.size)})


def cluster_bootstrap(a, y, cluster, model: str = "vd", m: float | None = None,
                      B: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Refit after resampling whole clusters (individuals or trials) with replacement.

    Resampling clusters keeps the repeated measures of an individual (or a trial)
    together, so the spread of the estimates includes the between-cluster variation
    that a fit treating every detection as independent ignores.  Returns one row of
    parameter estimates per replicate.
    """
    a = np.asarray(a, float)
    y = np.asarray(y, float)
    cl = np.asarray(cluster)
    groups = [np.flatnonzero(cl == g) for g in np.unique(cl)]
    f0 = fit_calling(a, y, model, m=m)
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(B):
        pick = rng.integers(0, len(groups), len(groups))
        ix = np.concatenate([groups[k] for k in pick])
        rows.append(fit_calling(a[ix], y[ix], model, m=m, x0=f0.params).params)
    return pd.DataFrame(rows)


def simex(a, y, sd: float, model: str = "vd", m: float | None = None,
          lambdas=(0.5, 1.0, 1.5, 2.0), B: int = 40, seed: int = 0) -> dict:
    """SIMEX correction for classical error of s.d. ``sd`` in audience size.

    Extra normal error with variance lambda sd^2 is added to ``a`` (clipped at 0) and
    the model refitted, ``B`` times per lambda; each parameter's mean is extrapolated
    back to lambda = -1 (no error) with a quadratic in lambda (Cook & Stefanski 1994).
    Returns the estimates by lambda and the extrapolated values.
    """
    a = np.asarray(a, float)
    y = np.asarray(y, float)
    rng = np.random.default_rng(seed)
    f0 = fit_calling(a, y, model, m=m)
    names = [k for k in f0.params if not (k == "m" and m is not None)]
    table = {0.0: {k: f0.params[k] for k in names}}
    for lam in lambdas:
        est = []
        for _ in range(B):
            an = np.clip(a + rng.normal(0.0, np.sqrt(lam) * sd, a.size), 0.0, None)
            est.append(fit_calling(an, y, model, m=m, x0=f0.params).params)
        table[float(lam)] = {k: float(np.mean([e[k] for e in est])) for k in names}
    lam = np.array(sorted(table))
    corrected = {}
    for k in names:
        v = np.array([table[x][k] for x in lam])
        corrected[k] = float(np.polyval(np.polyfit(lam, v, 2), -1.0))
    return {"sd": sd, "by_lambda": pd.DataFrame(table).T.sort_index(), "corrected": corrected}
