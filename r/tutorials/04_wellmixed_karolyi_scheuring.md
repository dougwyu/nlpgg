4. No demes needed: the well-mixed model of Károlyi & Scheuring
================

R version of `tutorials/04_wellmixed_karolyi_scheuring.ipynb`. Károlyi &
Scheuring (2023 bioRxiv; 2024 *J Evol Biol* 37:451) answer the objection
that randomly formed groups smuggle in group selection (manuscript Box
3). In their model there are **no demes**. Two focal individuals each
play with $N-1$ *different* random neighbours, then one copies the other
with the pairwise-comparison rule

$$p_{ij} = \tfrac12 + \tfrac{s}{2}\,(\pi_j - \pi_i)/\Delta\pi .$$

In the deterministic limit this gives exactly the replicator equation of
the random-group model. This tutorial

1.  checks that claim with the agent-based model,
2.  predicts the effect of **variable group size** (their Fig. 5, which
    they obtained by simulation only) from the replicator equation, and
3.  reproduces the **density-dependent** result: lower density raises
    the cooperator frequency until fixation, then cooperation collapses
    abruptly (their Fig. 7).

Threshold game: the good (value 1) is produced if at least $k$ of the
$N$ players cooperate; cooperators pay $c$.

## 1. The agent-based model reproduces the replicator equilibria

Parameters as in K&S: population $K = 2000$, selection strength
$s = 0.6$, $c = 0.1$.

``` r
cases <- list(c(8, 1), c(8, 3), c(12, 4), c(12, 6))
do.call(rbind, lapply(cases, function(p) {
  b <- make_benefit("threshold", k = p[2])
  e <- equilibria(b, p[1], 0.1)
  inner <- e$x > 0 & e$x < 1
  sim <- simulate_pairwise(b, p[1], 0.1, x0 = 0.8, K = 2000, s = 0.6, generations = 200, seed = 10 * p[1] + p[2])
  data.frame(N = p[1], k = p[2], unstable = paste(round(e$x[inner & !e$stable], 3), collapse = ", "),
             stable_replicator = round(e$x[inner & e$stable][1], 3),
             stable_agent_based = round(mean_last(sim, 100), 3))
}))
```

    ##    N k unstable stable_replicator stable_agent_based
    ## 1  8 1                      0.280              0.291
    ## 2  8 3    0.087             0.570              0.563
    ## 3 12 4    0.118             0.477              0.475
    ## 4 12 6     0.27             0.648              0.643

``` r
b3 <- make_benefit("threshold", k = 3)
x0s <- c(0.05, 0.12, 0.5, 0.95)
cols <- c("#2a6fdb", "#e08a00", "#2a9d55", "#c43c39")
plot(NA, xlim = c(0, 150), ylim = c(0, 1), xlab = "generation", ylab = "cooperator frequency",
     main = "N = 8, k = 3, c = 0.1")
for (k in seq_along(x0s))
  lines(0:150, simulate_pairwise(b3, 8, 0.1, x0 = x0s[k], K = 2000, generations = 150, seed = k), col = cols[k], lwd = 2)
e <- equilibria(b3, 8, 0.1)
abline(h = e$x, lty = ifelse(e$stable, 1, 3), col = "grey50")
legend("topright", paste("x0 =", x0s), col = cols, lwd = 2, bty = "n", cex = 0.8)
```

![](04_wellmixed_karolyi_scheuring_files/figure-gfm/trajectories-1.png)<!-- -->

Starting below the unstable point (x ≈ 0.087) cooperators are lost;
starting above it the population converges to the stable mixture (x ≈
0.57) from both sides, with no group structure at all.

## 2. Variable group size (K&S Fig. 5)

Each focal’s group size is drawn uniformly from $N-l \ldots N+l$.
Because each focal draws its own size independently, the expected
gradient is the average of the fixed-size gradients
(`gradient_variable_n()`). This predicts the non-monotonic pattern K&S
found by simulation: for $k = 1$ more variance always helps cooperation;
for $k > 1$ it helps until the smallest possible group ($N - l$) is
smaller than $k$, and then it hurts.

``` r
N <- 12; cost <- 0.1; ls <- 0:10
op <- par(mfrow = c(1, 3))
for (k in c(1, 4, 6)) {
  b <- make_benefit("threshold", k = k)
  det <- sapply(ls, function(l) {
    w <- group_size_weights(N, l)
    e <- equilibria_variable_n(b, cost, w$sizes, w$weights)
    st <- e$x[e$stable & e$x > 0 & e$x < 1]
    if (length(st)) max(st) else if (e$stable[nrow(e)]) 1 else 0
  })
  sims <- sapply(seq(0, 10, 2), function(l)
    mean_last(simulate_pairwise(b, N, cost, x0 = 0.7, l = l, generations = 250, seed = l), 100))
  plot(ls, det, type = "l", lwd = 2, ylim = c(0, max(c(det, sims)) * 1.1), main = paste("k =", k),
       xlab = "l  (group size uniform on N-l ... N+l)", ylab = "stable cooperator frequency")
  points(seq(0, 10, 2), sims, pch = 19, col = "#e08a00")
  abline(v = N - k + 0.5, lty = 3, col = "grey50")
}
legend("bottomleft", c("replicator (averaged gradient)", "agent-based (1 run)"),
       lty = c(1, NA), pch = c(NA, 19), col = c("black", "#e08a00"), bty = "n")
```

![](04_wellmixed_karolyi_scheuring_files/figure-gfm/variable-n-1.png)<!-- -->

``` r
par(op)
```

The dotted line marks where $N - l$ drops below $k$. The turning point
K&S explained verbally falls out of the replicator equation directly; no
simulation is needed to predict it.

## 3. Density dependence (K&S Fig. 7)

With $K$ sites and death rate $d$, the population settles at $K(1-d)$
individuals whatever the strategy mix (K&S Eq. 17). Empty sites
contribute nothing, like defectors, so a neighbouring site holds a
cooperator with probability $q(1-d)$, where $q$ is the cooperator
frequency among individuals. Equilibria in $q$ are therefore
$x^\ast/(1-d)$. Parameters as in K&S Fig. 7: $N = 8$, $c = 0.2$.

``` r
N <- 8; cost <- 0.2
ds <- seq(0, 0.95, length.out = 191)
d_sim <- c(0.1, 0.3, 0.5, 0.65, 0.75, 0.85)
op <- par(mfrow = c(1, 2))
for (k in c(1, 4)) {
  b <- make_benefit("threshold", k = k)
  plot(ds, sapply(ds, function(d) density_dependent_outcome(b, N, cost, d, q0 = 0.9)), type = "l", lwd = 2,
       ylim = c(0, 1.05), xlab = "death rate d (lower density ->)", ylab = "cooperator frequency",
       main = paste("k =", k))
  sims <- sapply(d_sim, function(d) mean_last(simulate_density_dependent(
    b, N, cost, d, K = 2000, generations = 500, q0 = 0.9, seed = round(100 * d))$x, 100))
  points(d_sim, sims, pch = 15, col = "#e08a00")
  crit <- unlist(critical_death_rates(b, N, cost))
  abline(v = crit[!is.na(crit)], lty = 3, col = "grey50")
  print(round(crit, 3))
}
```

    ##      d_fix d_collapse 
    ##      0.795         NA

    ##      d_fix d_collapse 
    ##      0.407      0.726

``` r
legend("bottomleft", c("replicator, start q0 = 0.9", "agent-based (K = 2000)"),
       lty = c(1, NA), pch = c(NA, 15), col = c("black", "#e08a00"), bty = "n", cex = 0.8)
```

![](04_wellmixed_karolyi_scheuring_files/figure-gfm/density-1.png)<!-- -->

``` r
par(op)
```

For $k = 1$ cooperation rises as density falls and then fixes. For
$k > 1$ it rises, fixes once $d$ passes `d_fix` $= 1 - x_s$, and then
**collapses abruptly**: the density below which $k$ cooperators can no
longer reliably meet. This is the regime shift K&S propose as testable
in microbial populations.

The collapse point depends on the starting state. `d_collapse`
$= 1 - x_u$ is where even an all-cooperator population falls below the
unstable point; a population starting at $q_0 = 0.9$ collapses slightly
earlier, where $0.9(1-d) < x_u$ ($d \approx 0.70$ here).

The population really does sit at $K(1-d)$ in the simulation, and the
cooperator frequency fluctuates around the prediction (finite-population
drift):

``` r
b4 <- make_benefit("threshold", k = 4)
r <- simulate_density_dependent(b4, 8, 0.2, d = 0.3, K = 2000, generations = 800, q0 = 0.9, seed = 0)
op <- par(mfrow = c(1, 2))
plot(r$n, type = "l", xlab = "generation", ylab = "population size"); abline(h = 2000 * 0.7, lty = 3)
plot(r$x, type = "l", xlab = "generation", ylab = "cooperator frequency")
abline(h = density_dependent_outcome(b4, 8, 0.2, 0.3, q0 = 0.9), lty = 3)
```

![](04_wellmixed_karolyi_scheuring_files/figure-gfm/population-1.png)<!-- -->

``` r
par(op)
```

### Implementation note

Each simulated generation of the density-dependent model is synchronous:
comparisons use the population at the start of the generation, offspring
settle in sites that were empty at the start, and only that starting
cohort is exposed to death. This gives the expected change
$n(1 - n/K) - dn$ of K&S Eq. 17. If newborns could also die in their
birth generation, the discrete-time equilibrium would be
$K(1-2d)/(1-d)$, and the population would go extinct for $d \ge 0.5$,
contrary to K&S Fig. 6B ($d = 0.73$).
