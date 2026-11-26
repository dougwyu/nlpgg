#' The yeast invertase model of Gore, Youk & van Oudenaarden (2009)
#'
#' Gore et al. (2009, Nature 459:253) model growth on sucrose with capture efficiency
#' eps (~0.01), a concave response to glucose with exponent alpha (~0.15) and a cost c:
#' P_C = [g + (1-g)(eps + x(1-eps))]^alpha - c,  P_D = [g + (1-g) x (1-eps)]^alpha,
#' with g glucose already present (in units where full hydrolysis gives 1). This is the
#' nonlinear public goods game with b(i) = (i/n)^alpha and n = 1/eps, evaluated at the
#' mean group composition: the "private benefit" eps is a cooperator's 1/n share of its
#' own contribution.
#' @param x cooperator frequency
#' @param alpha exponent
#' @param eps capture efficiency
#' @param c cost of cooperation
#' @param g glucose in the medium, in units of full hydrolysis
#' @name gore2009
NULL

#' @rdname gore2009
#' @export
GORE_ALPHA <- 0.15
#' @rdname gore2009
#' @export
GORE_EPS <- 0.01
#' @rdname gore2009
#' @export
GORE_INVERTASE_COST <- 0.025
#' @rdname gore2009
#' @export
GORE_GLUCOSE_BACKGROUND <- 0.0001

#' @rdname gore2009
#' @return \code{gore_payoffs}: list with \code{pc} and \code{pd}
#' @export
gore_payoffs <- function(x, alpha = GORE_ALPHA, eps = GORE_EPS, c = 0, g = 0) {
  list(pc = (g + (1 - g) * (eps + x * (1 - eps)))^alpha - c,
       pd = (g + (1 - g) * x * (1 - eps))^alpha)
}

#' @rdname gore2009
#' @export
gore_gradient <- function(x, alpha = GORE_ALPHA, eps = GORE_EPS, c = 0, g = 0) {
  p <- gore_payoffs(x, alpha, eps, c, g)
  p$pc - p$pd
}

#' @rdname gore2009
#' @param n group size of the full random-group game
#' @export
gore_full_game_gradient <- function(x, alpha = GORE_ALPHA, n = 100, c = 0, g = 0) {
  selection_gradient(x, function(i, m) (g + (1 - g) * i / m)^alpha, n, c)
}

#' @rdname gore2009
#' @param model "mean-field" (Gore et al.) or "full" (random-group game with n = 1/eps)
#' @return \code{gore_equilibrium}: stable cooperator fraction (0 if cheaters win everywhere,
#'   1 if cooperators win everywhere)
#' @export
gore_equilibrium <- function(c = 0, alpha = GORE_ALPHA, eps = GORE_EPS, g = 0,
                             model = c("mean-field", "full")) {
  model <- match.arg(model)
  f <- if (model == "mean-field") {
    function(z) gore_gradient(z, alpha, eps, c, g)
  } else {
    n <- max(2, round(1 / eps))
    db <- diff((g + (1 - g) * (0:n) / n)^alpha)
    function(z) sum(stats::dbinom(0:(n - 1), n - 1, z) * db) - c
  }
  lo <- 1e-9
  if (f(lo) <= 0) return(0)
  if (f(1) >= 0) return(1)
  stats::uniroot(f, c(lo, 1), tol = 1e-13)$root
}

#' @rdname gore2009
#' @return \code{gore_nlpgg_equivalent}: list with benefit \code{b} and group size \code{n}
#' @export
gore_nlpgg_equivalent <- function(alpha = GORE_ALPHA, eps = GORE_EPS) {
  list(b = make_benefit("power", alpha = alpha), n = round(1 / eps))
}

#' @rdname gore2009
#' @param x_eq equilibrium cooperator fraction
#' @export
gore_cost_from_equilibrium <- function(x_eq, alpha = GORE_ALPHA, eps = GORE_EPS) {
  gore_gradient(x_eq, alpha, eps, 0, 0)
}

#' Imposed cost of histidine limitation, 1 - r_C / r_D (Gore et al. SI Fig. 6)
#'
#' The cheater is insensitive to histidine, so r_D is the mean of its measurements.
#' Costs are not clipped at zero.
#' @param growth data frame with columns histidine_X, strain, growth_rate_per_hr
#' @return named vector of costs, names = histidine level
#' @export
gore_histidine_costs <- function(growth) {
  rD <- mean(growth$growth_rate_per_hr[growth$strain == "cheater"])
  co <- growth[growth$strain == "cooperator", ]
  stats::setNames(1 - co$growth_rate_per_hr / rD, as.character(co$histidine_X))
}

.his_cost <- function(chis, h) unname(chis[as.character(h)])

#' Predict equilibrium cooperator fractions for Gore et al.'s conditions
#'
#' Cost c = invertase cost + kappa * c_his; glucose g = (glucose % + background) / G0.
#' @param eq data frame with columns histidine_X, glucose_pct (and f_eq, extinct for fitting)
#' @param chis histidine costs from \code{gore_histidine_costs()}
#' @param theta c(log10_eps, alpha, kappa, log10_G0)
#' @param model "mean-field" or "full"
#' @export
gore_predict_equilibria <- function(eq, chis, theta, model = "mean-field") {
  eps <- 10^theta[1]; alpha <- theta[2]; kappa <- theta[3]; G0 <- 10^theta[4]
  vapply(seq_len(nrow(eq)), function(r) {
    c <- GORE_INVERTASE_COST + kappa * .his_cost(chis, eq$histidine_X[r])
    g <- min((eq$glucose_pct[r] + GORE_GLUCOSE_BACKGROUND) / G0, 1)
    gore_equilibrium(c, alpha, eps, g, model)
  }, 0)
}

#' @describeIn gore_predict_equilibria sum of squared log10 errors; extinct conditions are
#'   penalised only if the prediction is above the detection floor
#' @param floor detection limit for extinction
#' @export
gore_log_misfit <- function(eq, chis, theta, model = "mean-field", floor = 3e-5) {
  pr <- pmax(gore_predict_equilibria(eq, chis, theta, model), 1e-7)
  ext <- eq$extinct == 1
  sum(pmax(0, log10(pr[ext]) - log10(floor))^2) + sum((log10(pr[!ext]) - log10(eq$f_eq[!ext]))^2)
}

#' @describeIn gore_predict_equilibria fit (log10_eps, alpha, kappa, log10_G0) by Nelder-Mead;
#'   parameters named in \code{fixed} are held at the given values
#' @param fixed named list of fixed parameters
#' @param x0 starting values, in the order log10_eps, alpha, kappa, log10_G0
#' @param maxit maximum iterations
#' @return list with \code{params} (named vector) and \code{misfit}
#' @export
gore_fit_equilibria <- function(eq, chis, fixed = list(), model = "mean-field",
                                x0 = c(-2, 0.15, 0.3, 0), maxit = 800) {
  nm <- c("log10_eps", "alpha", "kappa", "log10_G0")
  start <- stats::setNames(x0, nm)
  free <- setdiff(nm, names(fixed))
  theta <- function(v) {
    p <- start; p[free] <- v
    for (k in names(fixed)) p[k] <- fixed[[k]]
    p
  }
  o <- stats::optim(start[free], function(v) gore_log_misfit(eq, chis, theta(v), model),
                    method = "Nelder-Mead", control = list(maxit = maxit, reltol = 1e-8))
  list(params = theta(o$par), misfit = o$value)
}
