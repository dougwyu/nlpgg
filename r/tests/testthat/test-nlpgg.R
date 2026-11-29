# Reference values come from the Python package (nlpgg), so the two implementations are
# checked against each other.

test_that("logistic benefit is normalised and has a linear limit", {
  v <- logistic_benefit(0:10, 10, 0.4, 10)
  expect_equal(v[1], 0); expect_equal(v[11], 1)
  expect_true(all(diff(v) > 0))
  expect_equal(logistic_benefit(0:10, 10, 0.4, 1e-9), (0:10) / 10)
})

test_that("gradient, critical cost and equilibria match Python", {
  b <- make_benefit("logistic", h = 0.5, s = 10)
  expect_equal(selection_gradient(c(0.2, 0.5, 0.8), b, 10, 0.15),
               c(-0.0709682442515352, 0.02639095635596836, -0.07096824425153522), tolerance = 1e-12)
  expect_equal(critical_cost(b, 10), 0.17639095635596835, tolerance = 1e-12)
  e <- equilibria(b, 10, 0.15)
  expect_equal(e$x, c(0, 0.3598652936, 0.6401347064, 1), tolerance = 1e-9)
  expect_equal(e$stable, c(TRUE, FALSE, TRUE, FALSE))
  expect_equal(mean_fitness(c(0.3, 0.7), b, 12, 0.07), c(0.15255576439534008, 0.7774442356046597),
               tolerance = 1e-12)
})

test_that("mean fitness is x W_C + (1 - x) W_D", {
  b <- make_benefit("logistic", h = 0.3, s = 8)
  x <- seq(0, 1, 0.05)
  expect_equal(x * fitness_cooperator(x, b, 12, 0.07) + (1 - x) * fitness_defector(x, b, 12),
               mean_fitness(x, b, 12, 0.07))
})

test_that("Volunteer's Dilemma matches its closed form", {
  for (p in list(c(5, 0.1), c(10, 0.05), c(20, 0.3))) {
    st <- stable_interior_equilibria(make_benefit("threshold", k = 1), p[1], p[2])
    expect_equal(st, 1 - p[2]^(1 / (p[1] - 1)), tolerance = 1e-8)
  }
})

test_that("a linear public good is a Tragedy", {
  e <- equilibria(make_benefit("linear"), 10, 0.15)
  expect_true(e$stable[1]); expect_false(e$stable[nrow(e)])
  expect_equal(nrow(e), 2)
})

test_that("variable group size and density dependence match Python", {
  th <- make_benefit("threshold", k = 4)
  w <- group_size_weights(12, 10)
  expect_equal(equilibria_variable_n(th, 0.1, w$sizes, w$weights)$x,
               c(0, 0.1147613163, 0.4757521366, 1), tolerance = 1e-9)
  cr <- critical_death_rates(th, 8, 0.2)
  expect_equal(cr$d_fix, 0.4067203428397247, tolerance = 1e-9)
  expect_equal(cr$d_collapse, 0.7260153318417706, tolerance = 1e-9)
  expect_equal(density_dependent_outcome(th, 8, 0.2, 0.3, q0 = 0.9), 0.8475423673718235, tolerance = 1e-9)
})

test_that("Gore model matches Python", {
  expect_equal(gore_equilibrium(0.02), 0.043076514849589964, tolerance = 1e-9)
  expect_equal(gore_equilibrium(0.02, model = "full"), 0.056638620355133104, tolerance = 1e-9)
  expect_equal(gore_equilibrium(0.01, g = 1e-3), 0.10239956696547721, tolerance = 1e-9)
  eqv <- gore_nlpgg_equivalent()
  x <- seq(0.05, 0.95, length.out = 7)
  p <- gore_payoffs(x)
  expect_equal(p$pc, eqv$b(1 + (eqv$n - 1) * x, eqv$n))
  expect_equal(p$pd, eqv$b((eqv$n - 1) * x, eqv$n))
})

test_that("Gore data: costs and misfit match Python", {
  gr <- read.csv(nlpgg_data("gore2009/growth_vs_histidine_supfig6.csv"))
  eq <- read.csv(nlpgg_data("gore2009/equilibria_supfig12.csv"))
  ch <- gore_histidine_costs(gr)
  expect_equal(unname(ch[c("1", "0.2", "0.005")]),
               c(-0.02060474610870111, 0.054223016075529706, 0.5984945139066089), tolerance = 1e-9)
  expect_equal(gore_log_misfit(eq, ch, c(-2, 0.15, 1, 0)), 346.21228565716086, tolerance = 1e-8)
})

test_that("Simpson's paradox calculation matches Python", {
  w <- function(q) 0.1 + q
  dp <- function(q) -0.03 * q * (1 - q)
  expect_equal(global_change_poisson(w, dp, 2), 0.23707063373034998, tolerance = 1e-10)
  expect_equal(global_change_poisson(w, dp, 200), -0.005368454835076419, tolerance = 1e-10)
})

test_that("type-specific fit matches Python", {
  d <- read.csv(test_path("synthetic_type_fitness.csv"))
  f <- fit_type_fitness(d$x, d$wc, d$wd, n = 10)
  expect_equal(unname(f$params[c("w0", "A", "h", "s", "c")]),
               c(0.204714, 0.992277, 0.401459, 10.242684, 0.100167), tolerance = 1e-4)
  expect_equal(unname(f$stderr[c("h", "s", "c")]), c(0.001127, 0.144322, 0.00112), tolerance = 1e-2)
  expect_equal(f$aic, -649.0127, tolerance = 1e-4)
})

test_that("model comparison matches Python", {
  d <- read.csv(test_path("synthetic_mean_fitness.csv"))
  cm <- compare_models(function(k) fit_mean_fitness(d$x, d$w, n = 10, kind = k, c = 0.1))
  expect_equal(cm$table$kind, c("logistic", "power", "linear"))
  expect_equal(cm$table$delta_aic, c(0, 159.259, 168.926), tolerance = 1e-3)
  expect_equal(unname(cm$fits$logistic$params[c("h", "s")]), c(0.39896, 9.8261), tolerance = 1e-3)
})

test_that("agent-based models behave", {
  b <- make_benefit("threshold", k = 3)
  st <- stable_interior_equilibria(b, 8, 0.1)
  r <- simulate_pairwise(b, 8, 0.1, x0 = 0.7, K = 1000, generations = 150, seed = 3)
  expect_equal(mean_last(r, 50), st, tolerance = 0.04)
  dd <- simulate_density_dependent(make_benefit("threshold", k = 1), 8, 0.2, d = 0.4, K = 1000,
                                   generations = 150, seed = 1)
  expect_equal(mean(utils::tail(dd$n, 50)), 600, tolerance = 0.05)
})

test_that("rest points closer to 0 or 1 than one grid step are found", {
  # Volunteer's dilemma, n = 3000, c = 0.5: x* = 1 - c^(1/(n-1)) = 0.000231,
  # inside the first grid cell (0, 1/2000)
  e <- equilibria(make_benefit("threshold", k = 1), 3000, 0.5)
  expect_equal(nrow(e), 3)
  expect_equal(e$x[2], 1 - 0.5^(1 / 2999), tolerance = 1e-4)
  expect_true(e$stable[2])
})

test_that("logistic benefit matches the direct formula and survives saturation", {
  i <- 0:10
  for (hs in list(c(0.4, 10), c(0.2, 3), c(0.9, 40), c(1.3, 0.5))) {
    lg <- function(j) 1 / (1 + exp(hs[2] * (hs[1] - j / 10)))
    expect_equal(logistic_benefit(i, 10, hs[1], hs[2]), (lg(i) - lg(0)) / (lg(10) - lg(0)),
                 tolerance = 1e-10)
  }
  v <- logistic_benefit(i, 10, -0.4, 150)  # the direct formula gives 0/0 here
  expect_true(all(is.finite(v))); expect_equal(v[1], 0); expect_equal(v[11], 1)
  expect_true(all(diff(v) >= -1e-12))
})

test_that("Gore fit finds the global optimum with alpha fixed (as in Python)", {
  gr <- read.csv(nlpgg_data("gore2009/growth_vs_histidine_supfig6.csv"))
  eq <- read.csv(nlpgg_data("gore2009/equilibria_supfig12.csv"))
  f <- gore_fit_equilibria(eq, gore_histidine_costs(gr), fixed = list(alpha = 1),
                           x0 = c(-1.5, 1, 0.01, -1))
  expect_equal(f$misfit, 199.0368, tolerance = 1e-6)
})

test_that("a linear benefit at c = 1/n is neutral, as in Python", {
  b <- make_benefit("linear")
  for (n in c(4, 5, 10, 20)) {
    expect_error(equilibria(b, n, 1 / n), "neutral", class = "nlpgg_neutral")
    e <- equilibria(b, n, 1 / n - 1e-6)
    expect_equal(e$x, c(0, 1)); expect_equal(e$stable, c(FALSE, TRUE))
    e <- equilibria(b, n, 1 / n + 1e-6)
    expect_equal(e$x, c(0, 1)); expect_equal(e$stable, c(TRUE, FALSE))
  }
  m <- conclusion_map(b, ns = c(5, 10), costs = c(0.1, 0.2, 0.3))
  expect_equal(m$outcome, matrix(c(2L, -1L, -1L, 0L, 0L, 0L), nrow = 2))
  p <- phase_table(b, 10, c(0.05, 0.1, 0.2))
  expect_equal(p$neutral, c(FALSE, TRUE, FALSE))
  expect_equal(p$x1_stable, c(TRUE, FALSE, FALSE))
})
