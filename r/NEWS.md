# nlpgg (R) development

* Fixed: a linear benefit at c = 1/n (zero gradient of selection for every x) gave
  spurious rest points from rounding noise, and `conclusion_map()` called those cells
  "stable coexistence". `equilibria_of()` now signals an error of class `nlpgg_neutral`
  when the gradient is zero to within 1e-12 everywhere; `conclusion_map()` gives code -1,
  `phase_table()` has a `neutral` column, and `print()` of a fit says "equilibria: neutral".
  Same behaviour as Python.
* Fixed: `gore_fit_equilibria()` used one local Nelder–Mead search and stopped short of the
  best fit (misfits 207 and 212 instead of 199 and 143 for the linear and kappa = 1 fits,
  18.3 instead of 16.5 for the full game). It now uses a seeded global search
  (differential evolution in base R, then L-BFGS-B) within `gore_fit_bounds`, and gives the
  same misfits as Python. `x0` is optional; `maxit` now counts generations.
* Fixed: `logistic_benefit()` divided 0 by 0 when the curve is saturated at both ends (for
  example h = -0.4, s = 150). It now uses an exact closed form evaluated in log space.
* Fixed: `equilibria()` and `equilibria_of()` missed rest points closer to 0 or 1 than one
  grid step (found in Marco Archetti's code review, November 2026).

# nlpgg (R) 0.1.0

* First R version of nlpgg: a pure base-R port of the Python package.
  * Benefit functions (`make_benefit()`), dynamics (`equilibria()`, `critical_cost()`,
    `simulate_replicator()`).
  * Fitting (`fit_mean_fitness()`, `fit_type_fitness()`, `fit_benefit_curve()`), with
    `compare_models()`, `profile_group_size()` and `conclusion_map_fits()`.
  * The well-mixed model of Károlyi & Scheuring (`simulate_pairwise()`,
    `simulate_density_dependent()`, `equilibria_variable_n()`,
    `critical_death_rates()`).
  * Simpson's paradox (`global_change_poisson()`).
  * Gore et al. (2009) (`gore_equilibrium()`, `gore_fit_equilibria()`).
* Published datasets bundled; see `nlpgg_data()`.
* Five R Markdown tutorials in `tutorials/` (not installed with the package).
* Tests compare results with the Python package. `R CMD check` passes cleanly.
