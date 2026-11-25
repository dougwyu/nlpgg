# nlpgg — nonlinear public goods games

Companion code to Archetti, Scheuring & Yu, *A Primer on Nonlinear Public Goods* (in preparation).

Public goods in biology are almost never linear in the number of contributors. With a
nonlinear (e.g. sigmoid) benefit, cooperators and defectors can coexist stably in a
well-mixed population, with no assortment and no enforcement. This package turns that
argument into tools that you can apply to your own system:

* compute the replicator dynamics of public goods games in randomly formed groups of size
  *n* for any benefit function (linear, sigmoid, threshold, power, double sigmoid), with
  equilibria, their stability and critical costs;
* **fit the benefit function to data**: growth of mixed populations, cooperator and
  defector fitness measured separately, or benefit measured against the number of
  cooperators;
* test every fit against the **linear (Hardin / N-person Prisoner's Dilemma) null model**,
  so the tool can also tell you when your data do *not* support a nonlinear public good;
* report how the conclusion (Tragedy, stable coexistence, or fixation of cooperation)
  depends on group size and cost, which most datasets do not pin down;
* simulate a genuinely well-mixed population with no demes (Károlyi & Scheuring 2024),
  with variable group size and population density;
* predict the global outcome when groups are founded by a few random individuals
  (Simpson's paradox);
* re-analyse published experiments: Gore et al. (2009) and Chuang et al. (2009, 2010)
  are included, with their data.

> **Status:** work in progress, private until the primer is submitted.

## Install

```bash
git clone https://github.com/dougwyu/nlpgg && cd nlpgg
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q            # 22 tests
```

Requires Python ≥ 3.10, numpy, scipy, matplotlib and pandas.

## Quick start

```python
import nlpgg
from nlpgg.benefits import make_benefit

# Dynamics (manuscript Box 1, Eqs. 8-9)
b = make_benefit("logistic", h=0.5, s=10)
print(nlpgg.equilibria(b, n=10, c=0.15))
# x=0 stable, 0.36 unstable, 0.64 stable (coexistence), x=1 unstable
print(nlpgg.critical_cost(b, n=10))         # highest cost at which cooperation can persist

# Fit growth of mixed populations (x = producer fraction) and compare with the linear null
fit = nlpgg.fit_mean_fitness(x, growth, n=10, c=0.12)
print(fit.summary())
nlpgg.compare_models(nlpgg.fit_mean_fitness, x, growth, n=10, c=0.12)

# Better: cooperator and defector fitness measured separately (identifies the cost)
fit = nlpgg.fit_type_fitness(x, w_coop, w_def, n=10)

# How robust is the conclusion to the unknown group size and cost?
m = nlpgg.conclusion_map(ns=(3, 5, 10, 20, 40), fit_fn=nlpgg.fit_mean_fitness,
                         fit_args=(x, growth), fit_kwargs=dict(c=0.12))

# Well-mixed agent-based model with no demes (Károlyi & Scheuring)
from nlpgg import wellmixed
b = make_benefit("threshold", k=3)
sim = wellmixed.simulate_pairwise(b, N=8, c=0.1, x0=0.7, K=2000, s=0.6)
print(sim.mean_last(100))                   # ≈ 0.57, the replicator equilibrium
```

## Package layout

| module | content |
|---|---|
| `nlpgg.benefits` | benefit functions b(i): linear, logistic (normalised, as in the manuscript), threshold, power, double logistic |
| `nlpgg.dynamics` | W_C, W_D, mean fitness, gradient of selection, equilibria and stability, critical cost, cost scans, integration |
| `nlpgg.fit` | fitting to three kinds of data, AIC comparison with the linear null model, group-size profiles, (n, c) conclusion maps |
| `nlpgg.wellmixed` | Károlyi & Scheuring: pairwise-comparison agent-based model, variable group size, density dependence |
| `nlpgg.founders` | groups founded by a Poisson number of individuals (Simpson's paradox) |
| `nlpgg.gore2009` | Gore et al. (2009) model, its exact mapping to a nonlinear public goods game, and fitting to their data |
| `nlpgg.plotting` | figures in the style of manuscript Figs. 2 and 3 |

## Tutorials

| notebook | content |
|---|---|
| `tutorials/01_nonlinear_pgg_basics.ipynb` | Linear vs sigmoid dynamics; effect of inflection and steepness; critical cost; (n, c) map (manuscript Fig. 2) |
| `tutorials/02_fitting_mixed_population_data.ipynb` | Fitting mixture data; recovering parameters; linear null model; why mean fitness alone does not identify group size or cost (synthetic data) |
| `tutorials/03_gore2009_reanalysis.ipynb` | Gore et al. (2009): their yeast model is a nonlinear public goods game with n = 1/ε ≈ 100; mean-field vs full game; test against their equilibrium data |
| `tutorials/04_wellmixed_karolyi_scheuring.ipynb` | Károlyi & Scheuring: no demes needed; variable group size; density dependence and abrupt collapse of cooperation |
| `tutorials/05_chuang_simpson_and_saturation.ipynb` | Chuang et al. (2009, 2010): producers lose within every group; Simpson's paradox predicted from group-level data; a saturating benefit reverses selection |

## What the re-analyses show

* **Mean fitness alone is not enough** (notebook 2, simulated data). Growth of mixtures
  rarely identifies group size or cost, and a wrong group size can flip the conclusion
  from coexistence to Tragedy. Measuring cooperator and defector fitness separately
  recovers all parameters.
* **Gore et al. 2009** (notebook 3). Their snowdrift model is exactly a nonlinear public
  goods game with b(i) = (i/n)^α and n = 1/ε, evaluated at the mean group composition; the
  "private benefit" ε is a cooperator's 1/n share of its own contribution. Against their
  42 equilibrium measurements, a linear benefit fails. With the cost scale free, the fit
  recovers their published ε ≈ 0.01 and α ≈ 0.15, but only if the histidine cost acting
  in competition is about 1/6 of the cost they measured. Even then the model misses the
  magnitudes at high histidine by about 10×.
* **Károlyi & Scheuring** (notebook 4). A population with no groups at all reproduces the
  replicator equilibria. The effect of variable group size, previously found by
  simulation only, follows directly from the replicator equation.
* **Chuang et al. 2009–2010** (notebook 5). Producers lose inside every mixture, and
  growth is only weakly sigmoid; their global increase is Simpson's paradox in small
  founding groups, and it is predicted in shape from the group-level data. Making
  nonproducers more sensitive to the signal saturates the benefit 50–100× earlier, which
  explains why selection reversed.

## Data

Published datasets are in `data/`. They were extracted from the vector graphics of the
PDFs (exact plotted coordinates, calibrated against axis ticks), not digitised by hand;
each CSV has a `source` column. `data/README.md` lists the files, the CSV templates for
your own data, and candidate datasets still to add. The extractor is `dev/vecfig.py`.

## Contributing

* Tutorials are generated by `dev/make_notebooks.py`. Edit that script, regenerate, and
  re-execute **all** notebooks, because regenerating overwrites the executed copies:

  ```bash
  python dev/make_notebooks.py tutorials
  for f in tutorials/*.ipynb; do jupyter nbconvert --to notebook --execute --inplace "$f"; done
  ```
* Add new datasets as CSV files in `data/` with a `source` column, and a tutorial that
  analyses them.
* Run `pytest -q` before pushing.

## Paper2Agent

The repository is laid out for [Paper2Agent](https://github.com/jmiao24/Paper2Agent),
which turns each tutorial notebook into a set of agent tools. Paper2Agent needs a public
repository; once this one is public, run it with this repository's URL and a project
directory (see the Paper2Agent README for the current command).

## Citation

Archetti M, Scheuring I, Yu DW. A primer on nonlinear public goods. (in preparation)

## License

MIT; see `LICENSE`.
