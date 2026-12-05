# Kennedy et al. 2021: Polistes paper wasps

Kennedy P, Sumner S, Botha P, Welton NJ, Higginson AD, Radford AN (2021) Diminishing returns drive altruists to help extended family. *Nat Ecol Evol* 5:468-479. doi:10.1038/s41559-020-01382-z

**Status:** fitted. The full analysis is [tutorial 11](../../tutorials/11_kennedy2021_reanalysis.ipynb), from the paper's supplementary brood-transition tables.

**Result.** Per-brood productivity is concave in the worker-to-brood ratio once the intercept is anchored at zero (no workers, no brood reared): power alpha of about 0.8, the authors' T of about 3, matching the T of 3 to 4 they assumed. The curvature is only loosely identified: with 10 binned points, delta AIC over linear is 4.7 for the logistic and 0.5 for the power, and in a colony bootstrap a saturating family beats linear by more than 2 AIC units in only 18% to 37% of resamples. Neither n nor c is identifiable from a benefit curve.

**Discrepancy with the manuscript draft.** The 4 Dec 2026 draft reports delta AICc = 96.8 (saturating over linear) from a curve digitised from the posterior mean in the paper's Fig. 3d. A posterior mean is a model output, not data, and that analysis is not in this repository. This entry uses the raw transitions.
