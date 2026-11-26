#' Public goods games in a genuinely well-mixed population (Karolyi & Scheuring)
#'
#' Karolyi A, Scheuring I (2023) Threshold public goods game in well mixed populations:
#' cooperation in density independent and density dependent cases. bioRxiv
#' 10.1101/2023.09.26.559593; published in J Evol Biol 37:451-463 (2024).
#'
#' There are no demes. Two focal individuals are drawn; each collects a payoff from its
#' own N - 1 random neighbours; one copies the other with the pairwise-comparison rule
#' p_ij = 1/2 + (s/2)(pi_j - pi_i)/Delta_pi (K&S Eq. 1). In the deterministic limit this
#' is the replicator equation of the random-group model.
#' @name wellmixed
NULL

.payoff_range <- function(b, sizes, c) {
  v <- unlist(lapply(sizes, function(m) b(0:m, m)))
  max(v) - min(v) + c
}

#' Group sizes N - l .. N + l with equal weights
#' @param N mean group size
#' @param l half-width of the range
#' @return list with \code{sizes} and \code{weights}
#' @export
group_size_weights <- function(N, l = 0) {
  if (N - l < 2) stop("need N - l >= 2")
  sizes <- (N - l):(N + l)
  list(sizes = sizes, weights = rep(1 / length(sizes), length(sizes)))
}

#' Gradient when each focal's group size is drawn independently from \code{sizes}
#'
#' beta(x) = sum_N w_N [benefit gradient at size N] - c. \code{b} is called as b(i, N):
#' a threshold benefit keeps an absolute k, a logistic keeps its inflection as a fraction.
#' @inheritParams dynamics
#' @param sizes,weights group sizes and their probabilities
#' @export
gradient_variable_n <- function(x, b, c, sizes, weights = rep(1 / length(sizes), length(sizes))) {
  Reduce(`+`, Map(function(m, w) w * benefit_gradient(x, b, m), sizes, weights)) - c
}

#' @describeIn gradient_variable_n equilibria with variable group size
#' @export
equilibria_variable_n <- function(b, c, sizes, weights = rep(1 / length(sizes), length(sizes))) {
  equilibria_of(function(z) gradient_variable_n(z, b, c, sizes, weights))
}

#' Density-dependent model: gradient in q, the cooperator frequency among individuals
#'
#' At population equilibrium a fraction 1 - d of the K sites is occupied (K&S Eq. 17) and
#' empty sites contribute nothing, like defectors, so the gradient is beta(q (1 - d)).
#' @inheritParams dynamics
#' @param q cooperator frequency among individuals
#' @param d death rate
#' @export
density_dependent_gradient <- function(q, b, n, c, d) selection_gradient(q * (1 - d), b, n, c)

#' @describeIn density_dependent_gradient equilibria in q at death rate d
#' @export
density_dependent_equilibria <- function(b, n, c, d) {
  equilibria_of(function(z) density_dependent_gradient(z, b, n, c, d))
}

#' @describeIn density_dependent_gradient stable cooperator frequency reached from q0
#' @param q0 starting cooperator frequency
#' @export
density_dependent_outcome <- function(b, n, c, d, q0 = 0.5) {
  e <- density_dependent_equilibria(b, n, c, d)
  g0 <- density_dependent_gradient(q0, b, n, c, d)
  if (g0 > 0) {
    cand <- e$x[e$stable & e$x >= q0]
    return(if (length(cand)) min(cand) else 1)
  }
  if (g0 < 0) {
    cand <- e$x[e$stable & e$x <= q0]
    return(if (length(cand)) max(cand) else 0)
  }
  q0
}

#' Death rates at which the density-dependent outcome changes (K&S section 3)
#'
#' With x_u < x_s the unstable and stable interior equilibria of the fixed-n game:
#' d < 1 - x_s coexistence at x_s/(1 - d); 1 - x_s <= d < 1 - x_u cooperators fix;
#' d >= 1 - x_u cooperators collapse.
#' @inheritParams dynamics
#' @return list with \code{d_fix} and \code{d_collapse} (NA when absent)
#' @export
critical_death_rates <- function(b, n, c) {
  e <- equilibria(b, n, c)
  e <- e[e$x > 0 & e$x < 1, ]
  xs <- e$x[e$stable]; xu <- e$x[!e$stable]
  list(d_fix = if (length(xs)) 1 - max(xs) else NA,
       d_collapse = if (length(xu)) 1 - min(xu) else NA)
}

#' Agent-based well-mixed pairwise-comparison model (density independent)
#'
#' One generation is K/2 pairwise comparisons, applied one at a time. For each, two focal
#' individuals are drawn; each gets N - 1 neighbours drawn without replacement from the
#' other K - 1 individuals (with l > 0 each focal's group size is uniform on N - l .. N + l);
#' one adopts the other's strategy according to K&S Eq. 1.
#' @param b benefit function
#' @param N group size
#' @param c cost
#' @param x0 initial cooperator frequency
#' @param K population size
#' @param s strength of selection, 0 < s <= 1
#' @param generations number of generations
#' @param l half-width of the group-size range
#' @param seed random seed (optional)
#' @return vector of cooperator frequencies, one per generation (plus the start)
#' @export
simulate_pairwise <- function(b, N, c, x0 = 0.5, K = 2000, s = 0.6, generations = 200,
                              l = 0, seed = NULL) {
  if (!is.null(seed)) set.seed(seed)
  sizes <- (N - l):(N + l)
  if (min(sizes) < 2) stop("need N - l >= 2")
  dpi <- .payoff_range(b, sizes, c)
  btab <- lapply(seq_len(max(sizes)), function(m) if (m %in% sizes) b(0:m, m) else NULL)
  nC <- round(x0 * K)
  traj <- numeric(generations + 1); traj[1] <- nC / K
  steps <- K %/% 2
  for (g in seq_len(generations)) {
    if (nC > 0 && nC < K) {
      u <- matrix(stats::runif(steps * 5), ncol = 5)
      for (t in seq_len(steps)) {
        if (nC == 0 || nC == K) break
        ci <- u[t, 1] < nC / K
        cj <- u[t, 2] < (nC - ci) / (K - 1)
        if (ci == cj) next
        pi_ij <- numeric(2)
        coops <- c(ci, cj)
        for (f in 1:2) {
          m <- if (l > 0) sizes[floor(u[t, 2 + f] * length(sizes)) + 1] else N
          others <- nC - coops[f]
          k_nb <- stats::rhyper(1, others, K - 1 - others, m - 1)
          bt <- btab[[m]]
          pi_ij[f] <- if (coops[f]) bt[k_nb + 2] - c else bt[k_nb + 1]
        }
        if (u[t, 5] < 0.5 + 0.5 * s * (pi_ij[2] - pi_ij[1]) / dpi) {
          nC <- nC + if (cj) 1 else -1     # i becomes j
        } else {
          nC <- nC + if (ci) 1 else -1     # j becomes i
        }
      }
    }
    traj[g + 1] <- nC / K
  }
  traj
}

#' Agent-based density-dependent model (K&S section 4.2)
#'
#' K sites, initially \code{fill} of them occupied with cooperator fraction q0. Each
#' generation, with n the population at its start: n pairwise comparisons, each focal
#' collecting payoffs from N - 1 random sites (empty sites contribute nothing); the winner's
#' offspring settles if its random site was empty, probability (K - n)/K; then each
#' individual alive at the start dies with probability d; offspring join at the end of the
#' generation. Expected change n(1 - n/K) - d n (K&S Eq. 17), equilibrium K(1 - d).
#' @inheritParams simulate_pairwise
#' @param d death rate
#' @param q0 initial cooperator frequency
#' @param fill initial fraction of occupied sites
#' @return data frame with columns \code{x} (cooperator frequency) and \code{n} (population size)
#' @export
simulate_density_dependent <- function(b, N, c, d, K = 5000, s = 0.6, generations = 1000,
                                       q0 = 0.5, fill = 0.5, seed = NULL) {
  if (!is.null(seed)) set.seed(seed)
  n0 <- round(fill * K)
  nC <- round(q0 * n0); nD <- n0 - nC
  bt <- b(0:N, N)
  dpi <- max(bt) - min(bt) + c
  xs <- numeric(generations + 1); ns <- integer(generations + 1)
  xs[1] <- nC / max(nC + nD, 1); ns[1] <- nC + nD
  for (g in seq_len(generations)) {
    n <- nC + nD
    bC <- 0; bD <- 0
    if (n >= 2) {
      ci <- stats::runif(n) < nC / n
      cj <- stats::runif(n) < (nC - ci) / (n - 1)
      oi <- nC - ci; oj <- nC - cj
      ki <- stats::rhyper(n, oi, K - 1 - oi, N - 1)
      kj <- stats::rhyper(n, oj, K - 1 - oj, N - 1)
      pii <- ifelse(ci, bt[ki + 2] - c, bt[ki + 1])
      pij <- ifelse(cj, bt[kj + 2] - c, bt[kj + 1])
      adopt <- stats::runif(n) < 0.5 + 0.5 * s * (pij - pii) / dpi
      win_c <- ifelse(adopt, cj, ci)
      settle <- stats::runif(n) < (K - n) / K
      bC <- sum(win_c & settle); bD <- sum(!win_c & settle)
      free <- K - n
      if (bC + bD > free) {
        keep <- stats::rhyper(1, bC, bD, free)
        bC <- keep; bD <- free - keep
      }
    }
    nC <- nC - stats::rbinom(1, nC, d) + bC
    nD <- nD - stats::rbinom(1, nD, d) + bD
    xs[g + 1] <- nC / max(nC + nD, 1); ns[g + 1] <- nC + nD
  }
  data.frame(x = xs, n = ns)
}

#' Mean of the last k values of a trajectory
#' @param x vector
#' @param k number of final values
#' @export
mean_last <- function(x, k = 100) mean(utils::tail(x, k))
