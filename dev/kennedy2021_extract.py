"""Build the Kennedy et al. 2021 datasets in data/ from the paper's Supplementary Data.

Kennedy, Sumner, Botha, Welton, Higginson & Radford (2021) Diminishing returns drive
altruists to help extended family. Nature Ecology & Evolution 5:468-479,
doi:10.1038/s41559-020-01382-z.

Inputs are two of the journal's supplementary files (tab-separated, WinBUGS layout with a
final "END" line):

  MOESM4 ("CovariatesData.txt" in the authors' R code): one row per colony-observation,
      with interpolated female group size, prepupal brood number (states 1-6) and
      brood-cell emptiness.
  MOESM5 ("e array.txt"): the matching 9 x 9 counts of brood-cell transitions over each
      5-day interval, column e[,i,j] = cells going from state i to state j
      (1 egg, 2-6 larval stages, 7 pupa, 8 adult, 9 death).

Usage:
    python dev/kennedy2021_extract.py MOESM4_ESM.txt MOESM5_ESM.txt [outdir]

Writes kennedy2021_brood_transitions.csv and kennedy2021_benefit_curve.csv to outdir
(default data/).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REF = ("Kennedy, Sumner, Botha, Welton, Higginson & Radford 2021 Nat Ecol Evol 5:468, "
       "doi:10.1038/s41559-020-01382-z")
BINS, EMPTY_MAX, N_BOOT, SEED = 10, 0.2, 1000, 1


def per_brood_rate(counts):
    """New adults per prepupal brood cell per day, from pooled 9x9 transition counts.

    Death is sent back to the egg state, as in the paper (Fig. 2c), so the rate measures
    how fast workers turn a cell into an adult, not how fast the queen re-lays.  The
    expected number of 5-day steps from egg to adult is the first row sum of the
    fundamental matrix N = (I - Q)^-1 over the transient states 1-7.
    """
    c = np.array(counts, float)
    c[:, 0] += c[:, 8]
    c[:, 8] = 0
    p = c[:7] / c[:7].sum(1, keepdims=True)
    steps = np.linalg.inv(np.eye(7) - p[:, :7])[0].sum()
    return 1.0 / (5.0 * steps)


def main(cov_path, e_path, outdir="data"):
    out = Path(outdir)
    cov = pd.read_csv(cov_path, sep="\t")
    cov = cov[cov["ObsNum"].astype(str) != "END"].reset_index(drop=True)
    e = pd.read_csv(e_path, sep="\t")
    e = e[e.iloc[:, 0].astype(str) != "END"].astype(int)
    assert len(cov) == len(e) == 471, (len(cov), len(e))
    E = e.to_numpy().reshape(-1, 9, 9)  # header runs e[,1,1], e[,1,2], ... -> (k, i, j)
    assert np.allclose(cov.females / cov.ELnumber, cov.femaleELratio)

    # ---- one row per colony-observation, with every transition seen at least once ----
    seen = [(i, j) for i in range(9) for j in range(9) if E[:, i, j].sum() > 0]
    d = pd.DataFrame({
        "colony": cov.colony.astype(int),
        "colony_id": cov.ColonyID,
        "obs_num": cov.ObsNum.astype(int),
        "obs_date": (pd.Timestamp("1899-12-30")
                     + pd.to_timedelta(cov["Obs Date"].astype(int), unit="D")).dt.date,
        "females": cov.females.round(3),
        "males": cov.males,
        "brood": cov.ELnumber.astype(int),
        "psi": (cov.females / cov.ELnumber).round(6),
        "prop_empty": cov.PropEmpty.round(6),
    })
    for i, j in seen:
        d[f"n_{i + 1}_{j + 1}"] = E[:, i, j]
    d["source"] = (f"{REF}, supplementary files 41559_2020_1382_MOESM4_ESM.txt (colony "
                   "covariates) and MOESM5_ESM.txt (transition counts e[,i,j]); "
                   "reformatted, values unchanged. "
                   "n_i_j = brood cells going from state i to j in the 5-day interval "
                   "(1 egg, 2-6 larvae, 7 pupa, 8 adult, 9 death); females = interpolated "
                   "female group size; brood = prepupal brood (states 1-6); "
                   "psi = females/brood")
    d.to_csv(out / "kennedy2021_brood_transitions.csv", index=False)

    # ---- binned benefit curve for colonies not in decline ----------------------------
    keep = d[d.prop_empty < EMPTY_MAX].reset_index(drop=True)
    Ek = E[(d.prop_empty < EMPTY_MAX).to_numpy()]
    edges = np.quantile(keep.psi, np.linspace(0, 1, BINS + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    bin_of = np.digitize(keep.psi, edges[1:-1])
    y = np.array([per_brood_rate(Ek[bin_of == b].sum(0)) for b in range(BINS)])
    rng = np.random.default_rng(SEED)
    cols = keep.colony.unique()
    boot = np.empty((N_BOOT, BINS))
    for r in range(N_BOOT):
        pick = np.concatenate([np.flatnonzero(keep.colony == c)
                               for c in rng.choice(cols, cols.size)])
        boot[r] = [per_brood_rate(Ek[pick][bin_of[pick] == b].sum(0)) for b in range(BINS)]
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    psi = np.array([keep.psi[bin_of == b].mean() for b in range(BINS)])
    n = 100
    curve = pd.DataFrame({
        "i": (psi * n).round(4), "n": n, "y": y.round(6),
        "psi": psi.round(6), "y_lo": lo.round(6), "y_hi": hi.round(6),
        "n_obs": [(bin_of == b).sum() for b in range(BINS)],
        "n_colonies": [keep.colony[bin_of == b].nunique() for b in range(BINS)],
        "source": (f"{REF}, computed from kennedy2021_brood_transitions.csv by "
                   "dev/kennedy2021_extract.py: colony-observations with < 20% empty cells, "
                   f"{BINS} equal-count bins of worker-to-brood ratio psi; y = new adults "
                   "per brood cell per day from the pooled Markov chain (death -> egg); "
                   "y_lo/y_hi = 95% cluster bootstrap over colonies; i/n = psi"),
    })
    curve.to_csv(out / "kennedy2021_benefit_curve.csv", index=False)
    print(f"{len(d)} colony-observations, {d.colony.nunique()} colonies, "
          f"{int(E.sum())} transitions; curve from {len(keep)} observations")


if __name__ == "__main__":
    main(*sys.argv[1:])
