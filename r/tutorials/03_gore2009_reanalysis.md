3. Gore et al. (2009): the yeast snowdrift game as a nonlinear public
good
================

R version of `tutorials/03_gore2009_reanalysis.ipynb`. Gore, Youk & van
Oudenaarden (2009, *Nature* 459:253) showed coexistence of
invertase-producing (cooperator) and non-producing (cheater) yeast in
well-mixed sucrose cultures. They modelled growth with a capture
efficiency $\varepsilon \approx 0.01$, a concave response to glucose
with exponent $\alpha \approx 0.15$, and a cost $c$:

$$P_C = [\varepsilon + x(1-\varepsilon)]^{\alpha} - c, \qquad P_D = [x(1-\varepsilon)]^{\alpha}$$

This is a **nonlinear public goods game** with $b(i) = (i/n)^{\alpha}$
and effective group size $n = 1/\varepsilon \approx 100$, evaluated at
the mean group composition. The “private benefit” $\varepsilon$ is the
$1/n$ share of its own contribution that any cooperator in a group of
$n$ receives.

## The mapping is exact at the mean group composition

A focal cooperator in a random group of $n$ expects $1 + (n-1)x$
cooperators; a defector expects $(n-1)x$.

``` r
eqv <- gore_nlpgg_equivalent()
x <- seq(0.01, 0.99, length.out = 50)
p <- gore_payoffs(x)
c(n_eff = eqv$n,
  max_diff_coop = max(abs(p$pc - eqv$b(1 + (eqv$n - 1) * x, eqv$n))),
  max_diff_def = max(abs(p$pd - eqv$b((eqv$n - 1) * x, eqv$n))))
```

    ##         n_eff max_diff_coop  max_diff_def 
    ##  1.000000e+02  1.110223e-16  1.110223e-16

## Equilibrium vs cost: Gore’s shortcut vs the full game

The full game averages $b$ over the binomial spread of group
compositions, which matters because $b$ is strongly concave. Both
predict a single stable interior equilibrium.

``` r
costs <- seq(0.002, 0.12, length.out = 60)
x_gore <- sapply(costs, gore_equilibrium)
x_full <- sapply(costs, gore_equilibrium, model = "full")
plot(costs, x_gore, type = "l", lwd = 2, xlab = "cost of cooperation c", ylab = "stable cooperator fraction")
lines(costs, x_full, lwd = 2, lty = 2)
legend("topright", c("Gore et al. model (mean composition)", "nonlinear PGG, n = 1/eps = 100"),
       lty = 1:2, lwd = 2, bty = "n")
```

![](03_gore2009_reanalysis_files/figure-gfm/vs-cost-1.png)<!-- -->

``` r
data.frame(c = c(0.005, 0.01, 0.02, 0.04, 0.08),
           gore = sapply(c(0.005, 0.01, 0.02, 0.04, 0.08), gore_equilibrium),
           full_nlpgg = sapply(c(0.005, 0.01, 0.02, 0.04, 0.08), gore_equilibrium, model = "full"))
```

    ##       c        gore full_nlpgg
    ## 1 0.005 0.240008252 0.24718329
    ## 2 0.010 0.103429805 0.11221426
    ## 3 0.020 0.043076515 0.05663862
    ## 4 0.040 0.016539627 0.03555729
    ## 5 0.080 0.005165067 0.02324153

## What ε (group size) does

As $\varepsilon \to 0$ ($n \to \infty$) a cooperator’s own share of the
good vanishes and the coexistence frequency falls towards zero.

``` r
eps <- c(0.1, 0.05, 0.01, 0.001)
data.frame(eps = eps, n = round(1 / eps),
           gore = sapply(eps, function(e) gore_equilibrium(0.02, eps = e)),
           full_nlpgg = sapply(eps, function(e) gore_equilibrium(0.02, eps = e, model = "full")))
```

    ##     eps    n        gore  full_nlpgg
    ## 1 0.100   10 0.737728716 0.764072702
    ## 2 0.050   20 0.306326135 0.344795242
    ## 3 0.010  100 0.043076515 0.056638620
    ## 4 0.001 1000 0.002689837 0.004440654

## Confronting the model with Gore et al.’s data

Two datasets were extracted from the vector graphics of the paper’s
Supplementary Information:

- `gore2009/equilibria_supfig12.csv`: equilibrium cooperator fraction
  for 6 histidine levels × 7 glucose concentrations (SI Fig. 12; ±
  s.e.m.; *extinct* = $f < 3\times10^{-5}$);
- `gore2009/growth_vs_histidine_supfig6.csv`: growth of each strain
  against histidine in 2% glucose (SI Fig. 6), giving the imposed cost
  $c_{his} = 1 - r_C/r_D$.

The invertase cost (~2.5%, SI Fig. 5) is added to every condition.
Glucose enters as $g = (\text{glucose \%} + 0.0001\%)/G_0$, where $G_0$,
the glucose concentration equivalent to complete hydrolysis, is unknown.

``` r
eq <- read.csv(nlpgg_data("gore2009/equilibria_supfig12.csv"))
growth <- read.csv(nlpgg_data("gore2009/growth_vs_histidine_supfig6.csv"))
chis <- gore_histidine_costs(growth)
round(chis, 3)
```

    ##      1    0.2   0.05   0.02   0.01  0.005 
    ## -0.021  0.054  0.177  0.521  0.695  0.598

``` r
levels <- unique(eq$histidine_X)
cols <- hcl.colors(length(levels), "Dark 3")
plot(NA, xlim = range(eq$glucose_pct), ylim = c(1e-5, 1), log = "y",
     xlab = "glucose (%)", ylab = "equilibrium cooperator fraction",
     main = "Gore et al. 2009, SI Fig. 12 (x = extinct)")
for (k in seq_along(levels)) {
  d <- eq[eq$histidine_X == levels[k], ]
  ok <- d$extinct == 0
  lines(d$glucose_pct[ok], d$f_eq[ok], type = "b", pch = 19, col = cols[k])
  points(d$glucose_pct[!ok], rep(1e-5, sum(!ok)), pch = 4, col = cols[k])
}
legend("topright", paste0(levels, "X his"), col = cols, pch = 19, bty = "n", cex = 0.8)
```

![](03_gore2009_reanalysis_files/figure-gfm/data-1.png)<!-- -->

### Test 1: published parameters and measured costs

With $\varepsilon = 0.01$, $\alpha = 0.15$ and the measured costs, the
model predicts far too little cooperation: about 2× too little at 1X
histidine, 20–90× too little at 0.2X and 0.05X, and extinction at the
three lowest histidine levels, where coexistence was observed.

``` r
data.frame(histidine_X = levels,
           cost = GORE_INVERTASE_COST + chis[as.character(levels)],
           observed = sapply(levels, function(h) eq$f_eq[eq$histidine_X == h & eq$glucose_pct == 0]),
           predicted = sapply(levels, function(h)
             gore_equilibrium(GORE_INVERTASE_COST + chis[[as.character(h)]], g = GORE_GLUCOSE_BACKGROUND)),
           row.names = NULL)
```

    ##   histidine_X        cost observed    predicted
    ## 1       1.000 0.004395254 0.601700 0.2800248913
    ## 2       0.200 0.079223016 0.109800 0.0051631126
    ## 3       0.050 0.202277367 0.020850 0.0002394151
    ## 4       0.020 0.545987497 0.012230 0.0000000000
    ## 5       0.010 0.720139066 0.007151 0.0000000000
    ## 6       0.005 0.623494514 0.008215 0.0000000000

### Test 2: what parameters do the data want?

Fit $\log_{10}\varepsilon$, $\alpha$, a scale factor $\kappa$ on the
histidine cost ($c = 0.025 + \kappa\,c_{his}$) and $\log_{10} G_0$ by
minimising the squared $\log_{10}$ error over all 42 conditions (extinct
conditions count only if the prediction is above the detection limit).
Compare Gore’s mean-field model, the full random-group game with
$n = 1/\varepsilon$, a **linear** benefit ($\alpha = 1$, the Hardin null
model), and $\kappa = 1$ (costs exactly as measured).

The misfit has plateaus and several local minima, so
`gore_fit_equilibria()` uses a seeded global search (differential
evolution within the limits in `gore_fit_bounds`) rather than a local
search from one starting point. The full game is the slowest fit (a few
minutes).

``` r
fits <- list(
  "mean-field" = gore_fit_equilibria(eq, chis, x0 = c(-2, 0.16, 0.17, 0.4)),
  "linear benefit (alpha = 1)" = gore_fit_equilibria(eq, chis, fixed = list(alpha = 1), x0 = c(-1.5, 1, 0.01, -1)),
  "measured cost (kappa = 1)" = gore_fit_equilibria(eq, chis, fixed = list(kappa = 1), x0 = c(-1.5, 0.15, 1, 0.6)))
fits[["full game, n = 1/eps"]] <- gore_fit_equilibria(eq, chis, model = "full",
                                                      x0 = fits[["mean-field"]]$params, maxit = 300)
do.call(rbind, lapply(names(fits), function(k) {
  p <- fits[[k]]$params
  data.frame(model = k, misfit = round(fits[[k]]$misfit, 1), eps = signif(10^p[["log10_eps"]], 3),
             n_eff = round(10^-p[["log10_eps"]]), alpha = round(p[["alpha"]], 3),
             kappa = round(p[["kappa"]], 3), G0_pct = round(10^p[["log10_G0"]], 2))
}))
```

    ##                        model misfit     eps n_eff alpha kappa G0_pct
    ## 1                 mean-field   14.4 0.00978   102 0.152 0.134   1.54
    ## 2 linear benefit (alpha = 1)  199.0 0.20300     5 1.000 0.286   0.05
    ## 3  measured cost (kappa = 1)  142.6 0.31600     3 0.195 1.000  10.00
    ## 4       full game, n = 1/eps   16.5 0.00505   198 0.174 0.126   3.36

``` r
eq$predicted <- gore_predict_equilibria(eq, chis, fits[["mean-field"]]$params)
plot(NA, xlim = range(eq$glucose_pct), ylim = c(1e-6, 1), log = "y", xlab = "glucose (%)",
     ylab = "cooperator fraction", main = "data (points) vs best-fitting mean-field model (lines)")
for (k in seq_along(levels)) {
  d <- eq[eq$histidine_X == levels[k], ]
  points(d$glucose_pct[d$extinct == 0], d$f_eq[d$extinct == 0], pch = 19, col = cols[k])
  lines(d$glucose_pct, pmax(d$predicted, 1e-6), col = cols[k], lwd = 2)
}
legend("topright", paste0(levels, "X"), col = cols, pch = 19, bty = "n", cex = 0.8, ncol = 3)
```

![](03_gore2009_reanalysis_files/figure-gfm/best-fit-1.png)<!-- -->

### What the data say

- A **linear** benefit cannot fit these data (misfit ~14× larger). With
  $\alpha = 1$ the gradient, $(1 - g)\varepsilon - c$, no longer depends
  on $x$, so there is no interior equilibrium at all: either cooperators
  fix or they go extinct. The nonlinearity is essential, as Gore et
  al. argued. Because every prediction is then 0 or 1, the misfit is a
  step function and many $(\varepsilon, \kappa)$ pairs fit equally well:
  only the misfit of this row is meaningful, not its $\varepsilon$ and
  $\kappa$.
- With the cost scale free, the best fit recovers **Gore et al.’s own
  parameters** ($\varepsilon \approx 0.01$, so $n_{eff} \approx 100$,
  and $\alpha \approx 0.15$). The two independent measurements agree.
- But the fit requires the histidine cost acting during competition in
  sucrose to be only about 1/7 of the cost measured for growth in 2%
  glucose ($\kappa \approx 0.13$). With costs as measured, the model
  fails badly (misfit ~10× larger). That fit ends at the upper limits of
  $\varepsilon$ and $G_0$; with much wider limits its misfit falls to
  about 105, but only at $\varepsilon \approx 0.44$, far from Gore et
  al.’s 0.01.
- Even the best fit misses by about an order of magnitude at high
  histidine, and its response to added glucose is much flatter than
  observed. The full random-group game does not fit better than Gore’s
  shortcut.

The qualitative claims hold (coexistence, decline with cost and with
glucose, an extinction boundary), but the one-parameter power-law model
does not explain the magnitudes.
