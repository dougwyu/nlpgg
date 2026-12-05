"""Reanalysis of Author et al. YEAR with nlpgg.

Run from the repository root:
    python reanalyses/KEY/analysis.py

Writes results.json (every number quoted in README.md and summary.yaml) and
figures/*.png. Deterministic: any random step uses SEED.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import nlpgg

HERE = Path(__file__).resolve().parent
SEED = 1


def aicc(fit) -> float:
    """Small-sample AIC from an nlpgg FitResult (its .aic is plain AIC)."""
    m, k = fit.n_obs, fit.n_params
    return float(fit.aic + 2 * k * (k + 1) / (m - k - 1))


def run() -> dict:
    df = pd.read_csv(HERE / "data" / "DATAFILE.csv")
    n = 10  # group size; report how the conclusion depends on it
    fits = {kind: nlpgg.fit_mean_fitness(df["x"], df["w_mean"], n=n, kind=kind)
            for kind in ("linear", "logistic")}
    models = [{"name": k, "k": f.n_params, "m": f.n_obs, "aicc": aicc(f)} for k, f in fits.items()]
    delta = aicc(fits["linear"]) - aicc(fits["logistic"])  # positive favours the logistic
    return {"models": models, "delta_linear_minus_alt": delta}


def main() -> None:
    np.random.seed(SEED)
    results = run()
    (HERE / "figures").mkdir(exist_ok=True)
    # ... save figures to HERE / "figures" ...
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
