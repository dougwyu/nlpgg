# nlpgg — nonlinear public goods games

Companion code to Archetti, Scheuring & Yu, *A Primer on Nonlinear Public Goods*.

Public goods in biology are almost never linear in the number of contributors. With a
nonlinear (e.g. sigmoid) benefit, cooperators and defectors can coexist stably in a
well-mixed population, with no assortment and no enforcement. This package lets you

* compute the replicator dynamics of public goods games in randomly formed groups of size
  *n* for any benefit function (linear, sigmoid, threshold, power, double sigmoid), with
  equilibria, their stability, and critical costs;
* **fit the benefit function to data**: growth of mixed populations, cooperator and
  defector fitness measured separately, or benefit measured against the number of
  cooperators;
* test the fit against the **linear (Hardin / N-person Prisoner's Dilemma) null model**;
* report how the conclusion (Tragedy, stable coexistence, or fixation of cooperation)
  depends on group size and cost, which most datasets do not pin down;
* simulate a genuinely well-mixed population with no demes (Károlyi & Scheuring 2024) and the effects
  of variable group size and population density;
* re-analyse published models, starting with Gore et al. (2009), within the same framework.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

## Quick start

```python
import numpy as np, nlpgg
from nlpgg.benefits import make_benefit

b = make_benefit("logistic", h=0.5, s=10)          # manuscript Box 1, Eqs. 8-9
print(nlpgg.equilibria(b, n=10, c=0.15))           # x=0 stable, 0.36 unstable, 0.64 stable, x=1 unstable

# fit growth of mixed populations (x = producer fraction)
fit = nlpgg.fit_mean_fitness(x, growth, n=10, c=0.12)
print(fit.summary())
nlpgg.compare_models(nlpgg.fit_mean_fitness, x, growth, n=10, c=0.12)   # vs linear null
```

## Tutorials

| notebook | content |
|---|---|
| `tutorials/01_nonlinear_pgg_basics.ipynb` | Linear vs sigmoid dynamics; effect of inflection and steepness; critical cost; (n, c) map (manuscript Fig. 2) |
| `tutorials/02_fitting_mixed_population_data.ipynb` | Fitting mixture data; recovering parameters; linear null model; why mean fitness alone does not identify group size or cost (synthetic data) |
| `tutorials/03_gore2009_reanalysis.ipynb` | Gore et al. (2009) yeast model is a nonlinear public goods game with n = 1/ε ≈ 100; mean-field vs full game; test against their equilibrium data (6 histidine × 7 glucose levels) |
| `tutorials/04_wellmixed_karolyi_scheuring.ipynb` | Károlyi & Scheuring: agent-based well-mixed model without demes reproduces the replicator dynamics; variable group size; density dependence and abrupt collapse of cooperation |
| `tutorials/05_chuang_simpson_and_saturation.ipynb` | Chuang et al. (2009, 2010): producers lose within every group; Simpson's paradox predicted from group-level data; a saturating benefit reverses selection |

## Model

A large population with cooperator frequency *x* is split at random into groups of *n*.
Members of a group with *i* cooperators each get *b(i)* (maximum 1); cooperators pay *c*.

* W_C(x) = Σ p<sub>i,n−1</sub>(x) b(i+1) − c, W_D(x) = Σ p<sub>i,n−1</sub>(x) b(i)
* gradient of selection β(x) = W_C − W_D; dx/dt = x(1−x)β(x)
* mean fitness of a mixture W̄(x) = Σ p<sub>j,n</sub>(x) b(j) − c x (a Bernstein polynomial of b), which is what
  mixture-growth experiments estimate.

## Data

See `data/README.md` for CSV templates and a list of candidate published datasets.

## Paper2Agent

The repository is laid out for [Paper2Agent](https://github.com/jmiao24/Paper2Agent): each
notebook in `tutorials/` becomes a set of agent tools. Once the repo is public:

```bash
bash Paper2Agent.sh --project_dir nlpgg_agent --github_url https://github.com/<owner>/nlpgg
```

## Citation

Archetti M, Scheuring I, Yu DW. A primer on nonlinear public goods. (in preparation)
