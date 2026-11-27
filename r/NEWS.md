# nlpgg (R) development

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
