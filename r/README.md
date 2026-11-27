# nlpgg for R

A pure-R version of the Python package `nlpgg`: no Python needed, and no dependencies beyond
base R (`stats`, `graphics`, `utils`).

## Install

```r
# install.packages("remotes")
remotes::install_github("dougwyu/nlpgg", subdir = "r")
```

While the repository is private, install from a local clone instead:
`install.packages("path/to/nlpgg/r", repos = NULL, type = "source")`.

## Quick start

```r
library(nlpgg)

# Dynamics (manuscript Box 1)
b <- make_benefit("logistic", h = 0.5, s = 10)
equilibria(b, n = 10, c = 0.15)     # x = 0 stable, 0.36 unstable, 0.64 stable, 1 unstable
critical_cost(b, n = 10)
plot_gradient(b, n = 10, c = 0.15)

# Fit growth of mixed populations, and compare with the linear (Hardin) null model
fit <- fit_mean_fitness(x, growth, n = 10, c = 0.12)
fit
compare_models(function(k) fit_mean_fitness(x, growth, n = 10, kind = k, c = 0.12))$table

# Better: cooperator and defector fitness measured separately (identifies the cost)
fit_type_fitness(x, w_coop, w_def, n = 10)

# Well-mixed agent-based model with no demes (Karolyi & Scheuring)
sim <- simulate_pairwise(make_benefit("threshold", k = 3), N = 8, c = 0.1, x0 = 0.7, seed = 1)
mean_last(sim, 100)                  # about 0.57, the replicator equilibrium

# Bundled data
eq <- read.csv(nlpgg_data("gore2009/equilibria_supfig12.csv"))
```

`help(package = "nlpgg")` lists every function; each has a help page.

## Tutorials

R Markdown versions of the five Python notebooks, in `tutorials/`. Each `.Rmd` has a rendered
`.md` beside it (with figures) that GitHub displays directly.

| tutorial | content |
|---|---|
| [01](tutorials/01_nonlinear_pgg_basics.md) | linear vs sigmoid dynamics; inflection and steepness; critical cost; (n, c) map |
| [02](tutorials/02_fitting_mixed_population_data.md) | fitting mixture data; linear null model; why mean fitness alone does not identify group size or cost |
| [03](tutorials/03_gore2009_reanalysis.md) | Gore et al. (2009) as a nonlinear public goods game; test against their data |
| [04](tutorials/04_wellmixed_karolyi_scheuring.md) | no demes needed; variable group size; density dependence |
| [05](tutorials/05_chuang_simpson_and_saturation.md) | Chuang et al. (2009, 2010): Simpson's paradox and a saturating benefit |

To re-render, from this folder:

```r
for (f in list.files("tutorials", "\\.Rmd$", full.names = TRUE))
  rmarkdown::render(f, output_format = rmarkdown::github_document(html_preview = FALSE))
```

## Agreement with Python

The tests (`tests/testthat/`) check the R functions against values computed by the Python
package: gradients, equilibria and critical costs; the variable-group-size and
density-dependent predictions; the Gore et al. model, costs and misfit; the Simpson's-paradox
calculation; and fitted parameters, standard errors and AIC. `R CMD check` passes with no
errors, warnings or notes.

Differences, by design:

* Fits solve the intercept and scale exactly at each step and optimise the nonlinear
  parameters with L-BFGS-B from several starting points. On the test data they reproduce the
  Python estimates. The Gore fit uses a seeded global search (differential evolution) in both
  languages and gives the same misfits.
* Random numbers differ, so simulated datasets and single simulation runs differ in detail.

## Keeping in step with the other versions

* The bundled datasets in `inst/extdata/` are copies of the CSV files in the repository's
  `data/` folder. When those change, copy them again:
  `cp ../data/gore2009/*.csv inst/extdata/gore2009/ && cp ../data/chuang20*.csv inst/extdata/`.
* Help pages and `NAMESPACE` are generated from the comments in `R/` with
  `roxygen2::roxygenise()`.
