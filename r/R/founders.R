#' Groups founded by a few random individuals: Simpson's paradox
#'
#' When groups are founded by a Poisson(lambda) number of individuals drawn from a pool
#' with producer frequency p0, each group grows by w(p) and producers change by dp(p) within
#' it, the global change over one round is
#' sum w(p_g)(p_g + dp(p_g)) / sum w(p_g) - mean(p_g). Producers can increase globally
#' even though dp(p) < 0 in every group (Chuang, Rivoire & Leibler 2009).
#' @param w vectorised function: growth of a group with producer fraction p
#' @param dp vectorised function: within-group change in producer fraction
#' @param lambda mean number of founders (empty groups ignored)
#' @param p0 producer frequency in the pool
#' @param n_max largest group size considered
#' @export
global_change_poisson <- function(w, dp, lambda, p0 = 0.5,
                                  n_max = ceiling(lambda + 10 * sqrt(lambda) + 20)) {
  Ns <- seq_len(n_max)
  wN <- stats::dpois(Ns, lambda); wN <- wN / sum(wN)
  num <- 0; den <- 0; pin <- 0
  for (j in seq_along(Ns)) {
    N <- Ns[j]
    k <- 0:N
    pk <- stats::dbinom(k, N, p0)
    q <- k / N
    wq <- w(q)
    pin <- pin + wN[j] * sum(pk * q)
    num <- num + wN[j] * sum(pk * wq * (q + dp(q)))
    den <- den + wN[j] * sum(pk * wq)
  }
  num / den - pin
}
