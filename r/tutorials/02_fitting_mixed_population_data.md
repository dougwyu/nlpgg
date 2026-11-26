2. Fitting the benefit function to mixed-population data
================

R version of `tutorials/02_fitting_mixed_population_data.ipynb`. Most
experiments measure growth of populations mixed at different cooperator
(producer) fractions. This tutorial shows how to

1.  fit the benefit curve to **mean fitness** of mixtures
    (`fit_mean_fitness()`; Fig. 3A of the manuscript),
2.  fit **cooperator and defector fitness separately**
    (`fit_type_fitness()`), which also identifies the cost $c$,
3.  compare the nonlinear fit with the **linear (Hardin) null model**
    (`compare_models()`), and
4.  report how the conclusion depends on the group size $n$, which
    mixed-population data rarely identify (`profile_group_size()`,
    `conclusion_map_fits()`).

> **The data here are synthetic**: simulated from known parameters, so
> you can see whether they are recovered. Replace them with your own
> measurements (CSV templates are in `data/templates/` of the
> repository). Random numbers differ from the Python version, so
> individual values differ slightly; the conclusions do not.

## Simulate an experiment

True values: logistic benefit with $h = 0.4$, $s = 10$, group size
$n = 10$, cost $c = 0.1$. Ten mixing ratios, three replicates each, with
measurement noise.

``` r
set.seed(42)
b_true <- make_benefit("logistic", h = 0.4, s = 10)
x <- rep(seq(0.05, 0.95, length.out = 10), each = 3)
sd <- 0.01
w_coop <- 0.2 + fitness_cooperator(x, b_true, 10, 0.1) + rnorm(length(x), 0, sd)
w_def  <- 0.2 + fitness_defector(x, b_true, 10) + rnorm(length(x), 0, sd)
w_mean <- 0.2 + mean_fitness(x, b_true, 10, 0.1) + rnorm(length(x), 0, sd)
plot(x, w_mean, pch = 19, ylim = range(c(w_mean, w_coop, w_def)),
     xlab = "producer fraction x", ylab = "growth")
points(x, w_coop, col = "#2a6fdb", pch = 19, cex = 0.7)
points(x, w_def, col = "#e08a00", pch = 19, cex = 0.7)
legend("topleft", c("mean (mixture)", "cooperators", "defectors"), pch = 19,
       col = c("black", "#2a6fdb", "#e08a00"), bty = "n")
```

![](02_fitting_mixed_population_data_files/figure-gfm/simulate-1.png)<!-- -->

Mean growth here is sigmoid in the producer fraction. With a lower
inflection point or a higher cost it would instead peak at an
**intermediate** fraction, which a linear public good cannot produce.

## Fit 1: cooperator and defector fitness measured separately

``` r
fit_t <- fit_type_fitness(x, w_coop, w_def, n = 10)
fit_t
```

    ## type-specific-fitness fit, benefit = logistic, n = 10
    ##   observations = 60, parameters = 5, RSS = 0.007564, AIC = -528.73
    ##       w0 = 0.2024  (SE 0.0066)
    ##        A = 0.9914  (SE 0.0093)
    ##        h = 0.3996  (SE 0.0031)
    ##        s = 10.27  (SE 0.39)
    ##        c = 0.09807  (SE 0.0031)
    ##   equilibria: 0.000 (stable), 0.136 (unstable), 0.655 (stable), 1.000 (unstable)

## Fit 2: mean fitness only, cost known

The common situation (and that of Fig. 3A): the cost is fixed at its
true value, as if measured independently.

``` r
fit_m <- fit_mean_fitness(x, w_mean, n = 10, c = 0.10)
fit_m
```

    ## mean-fitness fit, benefit = logistic, n = 10
    ##   observations = 30, parameters = 4, RSS = 0.001679, AIC = -285.73
    ##       w0 = 0.2021  (SE 0.0055)
    ##        A = 1.001  (SE 0.0083)
    ##        h = 0.4  (SE 0.003)
    ##        s = 9.711  (SE 0.36)
    ##        c = 0.1  (fixed)
    ##   equilibria: 0.000 (stable), 0.137 (unstable), 0.652 (stable), 1.000 (unstable)

``` r
p <- fit_m$params
xs <- seq(0, 1, length.out = 200)
plot(x, w_mean, pch = 19, xlab = "producer fraction x", ylab = "mean growth")
lines(xs, p["w0"] + p["A"] * mean_fitness(xs, fit_m$benefit, 10, p["c"]), lwd = 2)
```

![](02_fitting_mixed_population_data_files/figure-gfm/fit-mean-1.png)<!-- -->

## Is the nonlinearity real? Compare with the linear null model

``` r
cm <- compare_models(function(k) fit_mean_fitness(x, w_mean, n = 10, kind = k, c = 0.10))
cm$table
```

    ##       kind delta_aic       aic        rss
    ## 1 logistic    0.0000 -285.7269 0.00167876
    ## 2    power  118.8480 -166.8789 0.09428490
    ## 3   linear  128.5094 -157.2175 0.13907820

$\Delta$AIC \> 10 against the linear model is strong evidence for a
nonlinear benefit. If the linear model is within a few AIC units of the
best, **the data cannot distinguish a nonlinear public good from
Hardin’s commons**, and you should say so.

## What mean fitness cannot tell you: group size

Refit the same data assuming different group sizes. If AIC barely
changes, the data do not identify $n$; what matters is whether the
*conclusion* (is there stable coexistence, and where?) changes.

``` r
ns <- c(3, 5, 10, 20, 40, 80)
prof <- profile_group_size(function(m) fit_mean_fitness(x, w_mean, n = m, c = 0.10), ns)
do.call(rbind, lapply(prof, function(f) {
  e <- fitted_equilibria(f)
  data.frame(n = f$n, AIC = round(f$aic, 1), h = round(f$params[["h"]], 3), s = round(f$params[["s"]], 2),
             stable_coexistence = paste(round(e$x[e$stable & e$x > 0 & e$x < 1], 3), collapse = ", "))
}))
```

    ##     n    AIC     h     s stable_coexistence
    ## 3   3 -205.8 0.349 37.39              0.917
    ## 5   5 -276.6 0.400 68.64              0.788
    ## 10 10 -285.7 0.400  9.71              0.652
    ## 20 20 -287.2 0.396  7.79                   
    ## 40 40 -287.2 0.394  7.10                   
    ## 80 80 -286.9 0.392  6.80

How often does mean fitness pick the wrong group size? Repeat the
experiment many times:

``` r
picked <- sapply(1:40, function(seed) {
  set.seed(seed)
  w <- 0.2 + mean_fitness(x, b_true, 10, 0.1) + rnorm(length(x), 0, sd)
  aic <- sapply(ns, function(m) fit_mean_fitness(x, w, n = m, c = 0.10)$aic)
  ns[which.min(aic)]
})
table(picked)
```

    ## picked
    ##  5 10 20 80 
    ##  2 25  9  4

Usually the right $n$ is picked, but not reliably. With mean-fitness
data alone, $n$ must come from biology (diffusion range, neighbourhood
size, measured group size), or results should be reported over a range
of $n$.

With the cost also estimated from the mean-fitness data, its estimate
moves with $n$ and its standard error is large:

``` r
do.call(rbind, lapply(profile_group_size(function(m) fit_mean_fitness(x, w_mean, n = m), ns), function(f)
  data.frame(n = f$n, AIC = round(f$aic, 1), c = round(f$params[["c"]], 3), SE_c = round(f$stderr[["c"]], 3))))
```

    ##     n    AIC     c  SE_c
    ## 3   3 -241.9 0.863 0.005
    ## 5   5 -275.8 0.134 0.034
    ## 10 10 -283.9 0.060 0.104
    ## 20 20 -285.3 0.129 0.100
    ## 40 40 -285.8 0.170 0.097
    ## 80 80 -286.0 0.191 0.094

Mean fitness alone does not pin down the cost: measure it separately, or
use type-specific fitness (Fit 1).

## Report the conclusion over a range of n and c

``` r
m <- conclusion_map_fits(function(k) fit_mean_fitness(x, w_mean, n = k, c = 0.10),
                         ns = c(3, 5, 10, 20, 40), costs = seq(0.01, 0.4, length.out = 40))
plot_conclusion_map(m)
```

![](02_fitting_mixed_population_data_files/figure-gfm/map-1.png)<!-- -->

## Using your own data

``` r
d <- read.csv("my_mixtures.csv")          # columns: x, w_mean (replicates as rows)
fit <- fit_mean_fitness(d$x, d$w_mean, n = YOUR_N, c = YOUR_COST)   # or c = NULL to estimate
fit
compare_models(function(k) fit_mean_fitness(d$x, d$w_mean, n = YOUR_N, kind = k, c = YOUR_COST))
```
