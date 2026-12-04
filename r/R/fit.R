#' Estimate benefit-function parameters from data
#'
#' Three kinds of data are supported:
#' \itemize{
#'   \item \code{fit_mean_fitness()}: growth of mixed populations at several cooperator
#'     fractions x. Model: w(x) = w0 + A [sum_j p_{j,n}(x) b(j) - c x].
#'   \item \code{fit_type_fitness()}: cooperator and defector fitness measured separately.
#'     Model: w_C = w0 + A W_C(x), w_D = w0 + A W_D(x). The gap identifies c.
#'   \item \code{fit_benefit_curve()}: benefit measured against the number of cooperators.
#'     Model: y(i) = y0 + A b(i).
#' }
#' The intercept and scale are solved exactly by least squares for each value of the
#' nonlinear parameters, which are optimised with box-constrained L-BFGS-B from several
#' starting points. Standard errors come from a numerical Jacobian; AIC is
#' m log(RSS/m) + 2k, as in the Python package.
#'
#' Identifiability: from mean fitness alone, group size n and steepness s trade off. The
#' cost is not identified at all: moving a straight line from the cost into the benefit
#' leaves the growth curve exactly unchanged, but moves the equilibria. The conclusion
#' therefore needs the cost in units of growth, or fitness measured separately for the two
#' types (\code{fit_type_fitness()}). Treat n as known, or use
#' \code{profile_group_size()} and \code{conclusion_map_fits()}.
#'
#' @param n group size
#' @param kind benefit family: "logistic", "power" or "linear" (the Hardin null model)
#' @name fitting
NULL

.families <- list(
  linear = list(names = character(0), lo = numeric(0), hi = numeric(0),
                starts = list(numeric(0))),
  logistic = list(names = c("h", "s"), lo = c(-0.5, 1e-3), hi = c(1.5, 200),
                  starts = lapply(seq_len(12), function(k)
                    c(c(0.2, 0.4, 0.6, 0.8)[(k - 1) %% 4 + 1], c(2, 5, 20)[(k - 1) %/% 4 + 1]))),
  power = list(names = "alpha", lo = 1e-3, hi = 10,
               starts = list(0.2, 0.5, 1, 2))
)

.family_benefit <- function(kind, theta) {
  switch(kind,
    linear = function(i, n) linear_benefit(i, n),
    logistic = function(i, n) logistic_benefit(i, n, theta[1], theta[2]),
    power = function(i, n) power_benefit(i, n, theta[1]),
    stop("unknown benefit kind '", kind, "'"))
}

# least squares for y ~ w0 + A f with A > 0
.linear_part <- function(f, y) {
  X <- cbind(1, f)
  coef <- tryCatch(qr.solve(X, y), error = function(e) c(mean(y), 1e-9))
  if (!is.finite(coef[2]) || coef[2] <= 0) coef <- c(mean(y), 1e-9)
  r <- as.vector(X %*% coef) - y
  list(rss = sum(r^2), coef = as.numeric(coef))
}

.vp_fit <- function(feat, y, lo, hi, starts) {
  if (length(lo) == 0) return(list(theta = numeric(0), lin = .linear_part(feat(numeric(0)), y)))
  obj <- function(th) {
    v <- .linear_part(feat(th), y)$rss
    if (is.finite(v)) v else 1e300
  }
  best <- NULL
  for (st in starts) {
    o <- tryCatch(stats::optim(st, obj, method = "L-BFGS-B", lower = lo, upper = hi,
                               control = list(maxit = 1000, factr = 1e5)),
                  error = function(e) NULL)
    if (!is.null(o) && (is.null(best) || o$value < best$value)) best <- o
  }
  list(theta = best$par, lin = .linear_part(feat(best$par), y))
}

.stderr <- function(feat, y, theta, coef, rss) {
  p <- c(coef, theta)
  resid <- function(pp) pp[1] + pp[2] * feat(pp[-(1:2)]) - y
  J <- sapply(seq_along(p), function(j) {
    h <- 1e-6 * max(1, abs(p[j]))
    up <- p; dn <- p; up[j] <- up[j] + h; dn[j] <- dn[j] - h
    (resid(up) - resid(dn)) / (2 * h)
  })
  dof <- max(length(y) - length(p), 1)
  s <- svd(crossprod(J))
  inv <- s$v %*% diag(ifelse(s$d > max(s$d) * 1e-12, 1 / s$d, 0), length(s$d)) %*% t(s$u)
  sqrt(abs(diag(inv * rss / dof)))
}

.aic <- function(rss, m, k) m * log(max(rss, 1e-300) / m) + 2 * k

.pack <- function(kind, n, names, theta, lin, extra, c_fixed, feat, y, data_kind) {
  all_names <- c(extra, names)
  params <- stats::setNames(c(lin$coef, theta), all_names)
  se <- stats::setNames(.stderr(feat, y, theta, lin$coef, lin$rss), all_names)
  if (!is.null(c_fixed)) params["c"] <- c_fixed
  k <- length(lin$coef) + length(theta)
  b_theta <- if ("c" %in% names) theta[-length(theta)] else theta
  structure(list(kind = kind, n = n, data_kind = data_kind, params = params, stderr = se,
                 rss = lin$rss, n_obs = length(y), n_params = k,
                 aic = .aic(lin$rss, length(y), k),
                 benefit = .family_benefit(kind, b_theta)),
            class = "nlpgg_fit")
}

.with_c_starts <- function(starts) {
  unlist(lapply(starts, function(s) list(c(s, 0.05), c(s, 0.2))), recursive = FALSE)
}

#' @describeIn fitting Fit whole-population fitness of mixtures.
#' @param x cooperator (producer) fraction of each mixture
#' @param w measured fitness / growth / yield of each mixture (replicates as repeated x)
#' @param c cost, if measured independently; \code{NULL} to estimate it (large standard error)
#' @export
fit_mean_fitness <- function(x, w, n, kind = "logistic", c = NULL) {
  fam <- .families[[kind]]
  fit_c <- is.null(c)
  P <- binom_pmf(n, x)
  names <- c(fam$names, if (fit_c) "c")
  lo <- c(fam$lo, if (fit_c) 0)
  hi <- c(fam$hi, if (fit_c) 1)
  starts <- if (fit_c) .with_c_starts(fam$starts) else fam$starts
  feat <- function(th) {
    tb <- if (fit_c) th[-length(th)] else th
    cc <- if (fit_c) th[length(th)] else c
    as.vector(P %*% .bvals(.family_benefit(kind, tb), n)) - cc * x
  }
  res <- .vp_fit(feat, w, lo, hi, starts)
  .pack(kind, n, names, res$theta, res$lin, c("w0", "A"), c, feat, w, "mean-fitness")
}

#' @describeIn fitting Jointly fit cooperator and defector fitness; identifies c.
#'   Use NA where a type is absent (x = 0 or 1).
#' @param w_coop,w_def fitness of cooperators and of defectors in each mixture
#' @export
fit_type_fitness <- function(x, w_coop, w_def, n, kind = "logistic") {
  fam <- .families[[kind]]
  mc <- !is.na(w_coop); md <- !is.na(w_def)
  Pm <- binom_pmf(n - 1, x)
  y <- c(w_coop[mc], w_def[md])
  feat <- function(th) {
    bv <- .bvals(.family_benefit(kind, th[-length(th)]), n)
    c(as.vector(Pm %*% bv[-1])[mc] - th[length(th)], as.vector(Pm %*% bv[-(n + 1)])[md])
  }
  res <- .vp_fit(feat, y, c(fam$lo, 0), c(fam$hi, 1), .with_c_starts(fam$starts))
  .pack(kind, n, c(fam$names, "c"), res$theta, res$lin, c("w0", "A"), NULL, feat, y,
        "type-specific-fitness")
}

#' @describeIn fitting Fit y = y0 + A b(i) to a benefit measured at i cooperators.
#' @param i number of cooperators (may be non-integer, e.g. p * n)
#' @param y measured benefit
#' @export
fit_benefit_curve <- function(i, y, n, kind = "logistic") {
  fam <- .families[[kind]]
  feat <- function(th) .family_benefit(kind, th)(i, n)
  res <- .vp_fit(feat, y, fam$lo, fam$hi, fam$starts)
  .pack(kind, n, fam$names, res$theta, res$lin, c("y0", "A"), NULL, feat, y, "benefit-curve")
}

#' Equilibria implied by a fit (cost and group size can be overridden)
#' @param fit an \code{nlpgg_fit}
#' @param c,n cost and group size; default to the fitted or fixed values
#' @export
fitted_equilibria <- function(fit, c = NULL, n = NULL) {
  c <- if (is.null(c)) unname(fit$params["c"]) else c
  if (is.null(c) || is.na(c)) stop("cost c was not estimated; pass c explicitly")
  equilibria(fit$benefit, if (is.null(n)) fit$n else n, c)
}

#' @export
print.nlpgg_fit <- function(x, ...) {
  cat(sprintf("%s fit, benefit = %s, n = %d\n", x$data_kind, x$kind, x$n))
  cat(sprintf("  observations = %d, parameters = %d, RSS = %.4g, AIC = %.2f\n",
              x$n_obs, x$n_params, x$rss, x$aic))
  for (nm in names(x$params)) {
    if (nm %in% names(x$stderr)) {
      cat(sprintf("  %6s = %.4g  (SE %.2g)\n", nm, x$params[[nm]], x$stderr[[nm]]))
    } else {
      cat(sprintf("  %6s = %.4g  (fixed)\n", nm, x$params[[nm]]))
    }
  }
  if (!is.na(x$params["c"])) {
    e <- tryCatch(fitted_equilibria(x), nlpgg_neutral = function(cond) NULL)
    if (is.null(e)) {
      cat("  equilibria: neutral (the gradient of selection is zero for every x)\n")
    } else {
      cat("  equilibria:", paste(sprintf("%.3f (%s)", e$x, ifelse(e$stable, "stable", "unstable")),
                                 collapse = ", "), "\n")
    }
  }
  invisible(x)
}

#' Fit several benefit families and rank them by AIC
#'
#' A linear model that is not clearly worse than the nonlinear ones means the data cannot
#' distinguish a nonlinear public good from Hardin's commons.
#' @param fit_fn function of the benefit kind returning a fit, e.g.
#'   \code{function(k) fit_mean_fitness(x, w, n = 10, kind = k, c = 0.1)}
#' @param kinds benefit families to compare
#' @return list with \code{table} (sorted by AIC) and \code{fits}
#' @export
compare_models <- function(fit_fn, kinds = c("linear", "power", "logistic")) {
  fits <- stats::setNames(lapply(kinds, fit_fn), kinds)
  aic <- vapply(fits, function(f) f$aic, 0)
  tab <- data.frame(kind = kinds, delta_aic = aic - min(aic), aic = aic,
                    rss = vapply(fits, function(f) f$rss, 0), row.names = NULL)
  tab <- tab[order(tab$delta_aic), ]
  rownames(tab) <- NULL
  list(table = tab, fits = fits[tab$kind])
}

#' Refit for each group size; look at how flat AIC is and whether the conclusion changes
#' @param fit_fn function of n returning a fit
#' @param ns group sizes
#' @export
profile_group_size <- function(fit_fn, ns) stats::setNames(lapply(ns, fit_fn), ns)

.classify <- function(b, n, c) {
  e <- tryCatch(equilibria(b, n, c, grid = 801), nlpgg_neutral = function(cond) NULL)
  if (is.null(e)) return(-1L)
  if (any(e$stable & e$x > 0 & e$x < 1)) 1L else if (e$stable[nrow(e)]) 2L else 0L
}

#' Classify the dynamics over group sizes and costs
#'
#' Outcome codes: -1 neutral, the gradient of selection is zero for every x (a
#' bifurcation point, e.g. a linear benefit with c = 1/n); 0 defection fixes from every
#' start (Tragedy); 1 stable coexistence; 2 cooperation fixes from some start, no stable
#' interior point.
#' @param b benefit function (same at every n)
#' @param ns group sizes
#' @param costs costs
#' @return list with \code{ns}, \code{costs} and the matrix \code{outcome} (rows = n)
#' @export
conclusion_map <- function(b, ns = c(5, 10, 20, 50), costs = seq(0.01, 0.5, length.out = 50)) {
  out <- t(sapply(ns, function(n) sapply(costs, function(c) .classify(b, n, c))))
  list(ns = ns, costs = costs, outcome = matrix(out, nrow = length(ns)))
}

#' @describeIn conclusion_map refit the benefit at each n with \code{fit_fn(n)}
#' @param fit_fn function of n returning a fit
#' @export
conclusion_map_fits <- function(fit_fn, ns, costs) {
  out <- t(sapply(ns, function(n) {
    b <- fit_fn(n)$benefit
    sapply(costs, function(c) .classify(b, n, c))
  }))
  list(ns = ns, costs = costs, outcome = matrix(out, nrow = length(ns)))
}
