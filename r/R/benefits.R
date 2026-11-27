#' Benefit functions for public goods games in groups of size n
#'
#' Each function returns the benefit to every member of a group containing
#' \code{i} cooperators (0 <= i <= n), with the maximum normalised to 1, so the
#' cost \code{c} of cooperating is a cost/benefit ratio. All are vectorised over
#' \code{i}. \code{make_benefit()} returns a function \code{b(i, n)} that the
#' dynamics and fitting functions accept.
#'
#' @param i number of cooperators in the group (vector)
#' @param n group size
#' @param h inflection point, as a fraction of the group (h -> 0 concave, h -> 1 convex)
#' @param s steepness (s -> 0 linear, s -> Inf threshold at k = h n)
#' @name benefits
NULL

.S_LINEAR <- 1e-6

.logistic <- function(i, n, h, s) 1 / (1 + exp(s * (h - i / n)))

#' @rdname benefits
#' @export
logistic_benefit <- function(i, n, h, s) {
  if (s < .S_LINEAR) return(i / n)
  # [l(i) - l(0)] / [l(n) - l(0)] simplifies exactly to
  #   sinh(s i/2n) cosh(s (1-h)/2) / [sinh(s/2) cosh(s (i/n - h)/2)],
  # evaluated here in log space. The direct form divides 0 by 0 when the curve is saturated
  # at both ends (e.g. h = -0.4, s = 150, inside the fitting bounds); this one does not.
  a <- abs(s)
  b <- exp(.log_sinh(a * i / (2 * n)) - .log_sinh(a / 2) +
           .log_cosh(a * (1 - h) / 2) - .log_cosh(a * (i / n - h) / 2))
  # exact values lie in [0, 1]; pmin only removes rounding just above 1
  ifelse(i <= 0, 0, ifelse(i >= n, 1, pmin(b, 1)))
}

# log(sinh(x)) for x >= 0 (-Inf at 0) and log(cosh(x)), without overflow
.log_sinh <- function(x) suppressWarnings(x + log1p(-exp(-2 * x)) - log(2))
.log_cosh <- function(x) abs(x) + log1p(exp(-2 * abs(x))) - log(2)

#' @rdname benefits
#' @export
linear_benefit <- function(i, n) i / n

#' @rdname benefits
#' @param k threshold: number of cooperators needed (k = 1 is the Volunteer's Dilemma)
#' @export
threshold_benefit <- function(i, n, k) as.numeric(i >= k)

#' @rdname benefits
#' @param alpha exponent; alpha < 1 gives diminishing returns (Gore et al. 2009: 0.15)
#' @export
power_benefit <- function(i, n, alpha) (i / n)^alpha

#' @rdname benefits
#' @param h1,s1,h2,s2 parameters of the two logistic components
#' @param w weight of the first component
#' @export
double_logistic_benefit <- function(i, n, h1, s1, h2, s2, w) {
  w * logistic_benefit(i, n, h1, s1) + (1 - w) * logistic_benefit(i, n, h2, s2)
}

#' Make a benefit function b(i, n)
#'
#' @param family one of "logistic", "linear", "threshold", "power", "double_logistic"
#'   (named \code{family}, not \code{kind}, so that \code{k = 3} is not partially matched to it)
#' @param ... parameters of that family, e.g. \code{h = 0.5, s = 10}
#' @return a function \code{b(i, n)}
#' @examples
#' b <- make_benefit("logistic", h = 0.5, s = 10)
#' b(0:10, 10)
#' @export
make_benefit <- function(family, ...) {
  p <- list(...)
  switch(family,
    logistic = function(i, n) logistic_benefit(i, n, p$h, p$s),
    linear = function(i, n) linear_benefit(i, n),
    threshold = function(i, n) threshold_benefit(i, n, p$k),
    power = function(i, n) power_benefit(i, n, p$alpha),
    double_logistic = function(i, n) double_logistic_benefit(i, n, p$h1, p$s1, p$h2, p$s2, p$w),
    stop("unknown benefit family '", family, "'; choose logistic, linear, threshold, power or double_logistic")
  )
}
