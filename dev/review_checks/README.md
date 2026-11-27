# Review checks (November 2026)

Scripts used for the review in `REVIEW.md`. Run them from the repository root after
`pip install -e .`, as `python dev/review_checks/check1_equilibria.py` and so on; each prints the numbers quoted in the review. They are not part of the
package and need not be kept.

| script | what it checks | runtime |
|---|---|---|
| `check1_equilibria.py` | Rest points of `nlpgg.equilibria` against certified root isolation of the Bernstein form (de Casteljau subdivision, `bern1.py`) in 600 random logistic, threshold and power games; Volunteer's dilemma roots near 0 | ~10 s |
| `check2_identifiability.py` | The exact family of (benefit, scale, cost) that gives the same growth of mixtures but different equilibria; the slope rule; growth peak vs stable mixture | 1 s |
| `check3_recovery.py` | 100 simulated experiments (as in tutorial 2): parameter recovery, confidence-interval coverage, multi-start, how often the conclusion survives | ~20 s |
| `check4_gore_cost.py` | Gore et al. (2009) equilibria: additive cost (as in the package) vs multiplicative cost, with κ free or fixed at 1, α free or fixed at 0.15 | ~5 min |
| `check5_chuang_cost.py` | Chuang et al. (2009) mixtures: effect of the cost term on the inferred benefit; robustness of the nonlinearity to the trial structure (block bootstrap over trials) | ~30 s |

`bern1.py` is the certified Bernstein root finder from the code of the formal paper
(Archetti, in preparation).
