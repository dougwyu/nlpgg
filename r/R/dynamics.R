#' Replicator dynamics of public goods games in randomly formed groups
#'
#' Notation follows the manuscript (Box 1): \code{x} frequency of cooperators,
#' \code{n} group size, \code{b} benefit function \code{b(i, n)} with maximum 1,
#' \code{c} cost of cooperating.
#' \deqn{W_C(x) = \sum_{i=0}^{n-1} p_{i,n-1}(x) b(i+1) - c,\quad W_D(x) = \sum_{i=0}^{n-1} p_{i,n-1}(x) b(i)}
#' \deqn{\beta(x) = W_C - W_D,\quad dx/dt = x(1-x)\beta(x)}
#' The mean fitness of a mixture is the Bernstein polynomial of \code{b} minus \code{c x}.
#'
#' @param x cooperator frequency (vector)
#' @param b benefit function \code{b(i, n)}
#' @param n group size
#' @param c cost of cooperating
#' @name dynamics
NULL

#' Binomial probabilities p_{i,m}(x) as a matrix with one row per x and columns i = 0..m
#' @param m number of other group members
#' @param x cooperator frequency (vector)
#' @export
binom_pmf <- function(m, x) {
  x <- as.numeric(x)
  matrix(stats::dbinom(rep(0:m, each = length(x)), m, rep(x, times = m + 1)),
         nrow = length(x), ncol = m + 1)
}

.bvals <- function(b, n) as.numeric(b(0:n, n))

#' @rdname dynamics
#' @export
fitness_cooperator <- function(x, b, n, c) {
  as.vector(binom_pmf(n - 1, x) %*% .bvals(b, n)[-1]) - c
}

#' @rdname dynamics
#' @export
fitness_defector <- function(x, b, n, c = 0) {
  as.vector(binom_pmf(n - 1, x) %*% .bvals(b, n)[-(n + 1)])
}

#' @rdname dynamics
#' @export
mean_fitness <- function(x, b, n, c) {
  as.vector(binom_pmf(n, x) %*% .bvals(b, n)) - c * x
}

#' @rdname dynamics
#' @export
benefit_gradient <- function(x, b, n) {
  as.vector(binom_pmf(n - 1, x) %*% diff(.bvals(b, n)))
}

#' @rdname dynamics
#' @export
selection_gradient <- function(x, b, n, c) benefit_gradient(x, b, n) - c

#' @rdname dynamics
#' @export
replicator_rhs <- function(x, b, n, c) x * (1 - x) * selection_gradient(x, b, n, c)

# rest points from gradient values gs on grid xs; g is the gradient function for refinement
.equilibria_from_grid <- function(xs, gs, g) {
  L <- length(xs)
  xe <- 0
  st <- gs[1] < 0
  # scan every grid cell, including the first and the last: a root closer to
  # 0 or 1 than one grid step must not be missed
  for (k in 1:(L - 1)) {
    if (k > 1 && gs[k] == 0) {
      xe <- c(xe, xs[k]); st <- c(st, gs[k - 1] > 0 && gs[k + 1] < 0)
    } else if (gs[k] * gs[k + 1] < 0) {
      r <- stats::uniroot(g, c(xs[k], xs[k + 1]), tol = 1e-13)$root
      if (r > 0 && r < 1) {
        xe <- c(xe, r); st <- c(st, gs[k] > 0)
      }
    }
  }
  data.frame(x = c(xe, 1), stable = c(st, gs[L] > 0))
}

#' Rest points of dx/dt = x(1-x) g(x) for an arbitrary vectorised gradient g
#'
#' Interior roots of g are located on a grid and refined with \code{uniroot};
#' an interior root is stable when g changes sign from + to -. x = 0 is stable
#' if g(0) < 0 and x = 1 if g(1) > 0.
#'
#' If |g| <= 1e-12 at every grid point the gradient is zero up to rounding (for
#' example a linear benefit with c = 1/n): every x is a neutral rest point, and an
#' error of class \code{nlpgg_neutral} is signalled instead of reading the signs of
#' rounding errors as spurious rest points.
#' @param g vectorised function of x
#' @param grid number of grid points
#' @return data frame with columns \code{x} and \code{stable}
#' @export
equilibria_of <- function(g, grid = 2001) {
  xs <- seq(0, 1, length.out = grid)
  gs <- g(xs)
  if (all(abs(gs) <= .neutral_tol)) {
    stop(structure(class = c("nlpgg_neutral", "error", "condition"), list(
      message = paste("neutral dynamics: the gradient of selection is zero for every x",
                      "(|beta| <= 1e-12), so every frequency is a rest point and none is",
                      "stable or unstable; this happens for a linear benefit with c = 1/n"),
      call = NULL)))
  }
  .equilibria_from_grid(xs, gs, g)
}

.neutral_tol <- 1e-12

#' All rest points of the replicator dynamics, with their stability
#' @inheritParams dynamics
#' @param grid number of grid points used to locate roots
#' @return data frame with columns \code{x} and \code{stable}
#' @examples
#' equilibria(make_benefit("logistic", h = 0.5, s = 10), n = 10, c = 0.15)
#' @export
equilibria <- function(b, n, c, grid = 2001) {
  db <- diff(.bvals(b, n))
  g <- function(z) as.vector(binom_pmf(n - 1, z) %*% db) - c
  equilibria_of(g, grid)
}

#' Frequencies of stable cooperator-defector coexistence (empty if none)
#' @inheritParams dynamics
#' @export
stable_interior_equilibria <- function(b, n, c) {
  e <- equilibria(b, n, c)
  e$x[e$stable & e$x > 0 & e$x < 1]
}

#' Largest cost at which cooperation is favoured anywhere (max of the benefit gradient)
#' @inheritParams dynamics
#' @param grid number of grid points
#' @export
critical_cost <- function(b, n, grid = 2001) {
  max(benefit_gradient(seq(0, 1, length.out = grid), b, n))
}

#' Equilibria for each cost in a vector of costs
#'
#' A cost at which the dynamics are neutral (see \code{equilibria_of}) gives a row with
#' \code{neutral = TRUE}, empty interior columns and neither boundary stable.
#' @inheritParams dynamics
#' @param costs vector of costs
#' @return data frame with one row per cost
#' @export
phase_table <- function(b, n, costs) {
  do.call(rbind, lapply(costs, function(c) {
    e <- tryCatch(equilibria(b, n, c), nlpgg_neutral = function(cond) NULL)
    if (is.null(e)) {
      return(data.frame(c = c, stable_interior = "", unstable_interior = "",
                        x0_stable = FALSE, x1_stable = FALSE, neutral = TRUE))
    }
    inner <- e$x > 0 & e$x < 1
    data.frame(c = c,
               stable_interior = paste(signif(e$x[inner & e$stable], 4), collapse = ", "),
               unstable_interior = paste(signif(e$x[inner & !e$stable], 4), collapse = ", "),
               x0_stable = e$stable[1], x1_stable = e$stable[nrow(e)], neutral = FALSE)
  }))
}

#' Integrate the replicator equation from x0 (fourth-order Runge-Kutta)
#' @inheritParams dynamics
#' @param x0 initial cooperator frequency
#' @param t_max end time
#' @param steps number of time steps
#' @return data frame with columns \code{t} and \code{x}
#' @export
simulate_replicator <- function(x0, b, n, c, t_max = 200, steps = 2000) {
  db <- diff(.bvals(b, n))
  f <- function(z) z * (1 - z) * (sum(stats::dbinom(0:(n - 1), n - 1, z) * db) - c)
  h <- t_max / steps
  x <- numeric(steps + 1); x[1] <- x0
  for (k in seq_len(steps)) {
    z <- x[k]
    k1 <- f(z); k2 <- f(z + h * k1 / 2); k3 <- f(z + h * k2 / 2); k4 <- f(z + h * k3)
    x[k + 1] <- min(max(z + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6, 0), 1)
  }
  data.frame(t = seq(0, t_max, length.out = steps + 1), x = x)
}
