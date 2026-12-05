# Kennedy et al. 2021: Polistes paper wasps

Kennedy P, Sumner S, Botha P, Welton NJ, Higginson AD, Radford AN (2021) Diminishing returns drive altruists to help extended family. *Nat Ecol Evol* 5:468-479. doi:10.1038/s41559-020-01382-z

**Status:** fitted. The teaching version, including what the fitted shape predicts about drifting between colonies, is [tutorial 11](../../tutorials/11_kennedy2021_reanalysis.ipynb). This folder refits the benefit curve on each colony-observation, with colony as a random effect ([`analysis.py`](analysis.py)).

## The system and the authors' frame

Workers of *Polistes canadensis* often help rear brood on colonies other than their own. Kennedy et al. argue that diminishing returns to helping make this adaptive: on a colony with many workers per brood cell, one more worker adds little. Their Bayesian hierarchical Markov model of brood development assumes a diminishing-returns form with parameter T (they used T = 3 to 4), and they plot predicted productivity against group size, but they never test the curve against a linear one.

## Data

The paper's supplementary tables: 471 colony-observations on 85 colonies in Panama, each with the number of brood cells that moved between developmental states over a 5-day interval, the female group size and the number of prepupal brood (`data/kennedy2021_brood_transitions.csv`, values unchanged). As in tutorial 11, colony-observations with 20% or more empty cells are left out: those colonies are in decline, with a high worker-to-brood ratio and poor brood survival for reasons unrelated to helping. That leaves 367 colony-observations on 76 colonies and 4,708 new adults. Data type: benefit against the worker-to-brood ratio psi (workers per brood cell).

## Reanalysis

Tutorial 11 pooled the transitions in 10 bins of psi, computed per-brood productivity f (new adults per brood cell per day) from a Markov chain for each bin, and fitted the 10 points, with a colony bootstrap for the spread. Both the binning and the bootstrap are workarounds for the same problem: one colony-observation has too few cells in some states to estimate a chain.

Here f is measured on each colony-observation directly, as the number of cells that became adults in the interval, divided by 5 days times the prepupal brood. Pooled within tutorial 11's bins it matches the chain-based f bin for bin (figure; `check_against_tutorial` in the script). Each colony-observation is then fitted as a negative binomial count with mean 5 x brood x A b(psi) x exp(u), where b is the benefit family (normalised to b(0) = 0 and b(1) = 1, so the intercept is anchored at zero, as in tutorial 11) and u is a colony random effect (integrated out by Gauss-Hermite quadrature). m = 367 colony-observations.

| model (negative binomial, colony random effect) | k | AICc | delta_linear_minus_alt | shape |
|---|---|---|---|---|
| linear (null) | 3 | 2328.95 | 0 | |
| power | 4 | 2326.24 | +2.7 | alpha = 0.75; LRT vs linear p = 0.029 |
| authors' family, 1 - (1 - psi)^T | 4 | 2324.98 | +4.0 | T = 3.8; LRT vs linear p = 0.014 |
| logistic | 5 | 2326.40 | +2.6 | h = 0.07, s = 10.5 |

The dispersion is large (negative binomial phi of about 4) and colonies differ (random-effect SD of about 0.24 on the log scale). Both matter for the comparison, which for the authors' family is:

- Poisson, colonies independent: delta +76.8
- Poisson with colony random effect: delta +77.8
- negative binomial, colonies independent: delta +4.3
- negative binomial with colony random effect (the fit above): delta +4.0

Sensitivity to the emptiness cut-off (negative binomial with colony random effect, authors' family): with < 5% empty cells (270 colony-observations) delta +3.4, T = 4.7, p = 0.019; with every colony kept (471) delta +0.2, T = 1.6, p = 0.14.

![benefit curve](figures/benefit_curve.png)

## Result

Diminishing returns are supported, but modestly. Fitted to the colony-observations themselves, with overdispersion and colony identity both modelled, the authors' family beats a linear benefit by 4.0 AICc units, with T of about 3.8: the strength of diminishing returns the paper assumed, now estimated from its own data. The binned analysis in tutorial 11 found the same shape and a similar margin (delta AIC 4.7, T of about 3), so the binning was not hiding a stronger result.

Where the benefit comes from: across the range of psi, development of surviving brood speeds up by only about a quarter, whereas the proportion of larvae dying in a 5-day interval falls from about 0.2 to about 0.08. Workers raise productivity mainly by keeping brood alive. (A model in which workers speed up the whole chain uniformly fits very badly for this reason, and was dropped.)

## Caveats

- The curvature depends on excluding declining colonies. With every colony kept, the linear null is not rejected. The cut-off follows tutorial 11 and the paper's own treatment of emptiness as a confounder, but it is a choice.
- New adults in a 5-day window depend on the age structure of the brood as well as on worker help; pupae per brood cell correlates with psi (r = 0.44). The chain-based f in tutorial 11 does not have this problem, and the two agree when pooled.
- The colony random effect does not model correlation between successive observations of one colony beyond a shared level.
- Neither n nor the cost of helping is identifiable from a benefit curve (tutorial 11).
- **Discrepancy with the manuscript draft.** The 4 Dec 2026 draft reports delta AICc = 96.8 (saturating over linear) from 50 points digitised from the posterior-mean curve in the paper's Fig. 3d. That curve is the output of a model that already assumes diminishing returns, and the number of digitised points is arbitrary, so the comparison cannot fail. The table above shows the same kind of inflation from ignoring overdispersion alone: a Poisson fit gives a delta of about 80.

## Main-text candidate?

Suggested no as a headline system: the support is modest and depends on the emptiness cut-off. It could be used in the main text as a methods example of how much ignoring overdispersion and non-independence inflates a model comparison.

## Reproduce

```bash
python reanalyses/kennedy2021/analysis.py   # a few seconds
pytest reanalyses/kennedy2021
```
