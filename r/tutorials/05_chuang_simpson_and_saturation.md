5. Chuang, Rivoire & Leibler (2009, 2010): Simpson’s paradox and a
saturating benefit
================

R version of `tutorials/05_chuang_simpson_and_saturation.ipynb`. Chuang
et al. built a synthetic *E. coli* system: producers make an autoinducer
that induces chloramphenicol (Cm) resistance in everyone, and
nonproducers do not. Three datasets, extracted from the vector graphics
in the PDFs, are bundled:

- `chuang2009_fig2a_subpopulations.csv`: 21 trials × 13 mixtures;
  initial producer fraction, normalised growth and final fraction (2009
  Fig. 2A);
- `chuang2009_fig3a_global_change.csv`: global change in producers
  against founder number (2009 Fig. 3A);
- `chuang2010_growth_vs_autoinducer_fig3b.csv`: growth of nonproducers
  against autoinducer, control and “extra rhlR” strains at three Cm
  levels (2010 Fig. 3B).

## 2009: producers lose inside every group

Within each mixture (a single well-mixed culture, i.e. one very large
group) the producer fraction falls. This is point 1 of the primer’s
intuitive explanation.

``` r
d <- read.csv(nlpgg_data("chuang2009_fig2a_subpopulations.csv"))
d$dp <- d$p_final - d$p_initial
inner <- d$dp[d$p_initial > 0.05 & d$p_initial < 0.95]
c(subpopulations = nrow(d), fraction_dp_negative = mean(inner < 0), median_dp = median(inner))
```

    ##       subpopulations fraction_dp_negative            median_dp 
    ##             273.0000               1.0000              -0.0322

``` r
op <- par(mfrow = c(1, 2))
plot(d$p_initial, d$growth_w, pch = 19, cex = 0.6, col = d$trial,
     xlab = "initial producer fraction p", ylab = "growth w (normalised)")
plot(d$p_initial, d$dp, pch = 19, cex = 0.6, col = d$trial,
     xlab = "initial producer fraction p", ylab = "within-group change dp"); abline(h = 0, col = "grey50")
```

![](05_chuang_simpson_and_saturation_files/figure-gfm/within-1.png)<!-- -->

``` r
par(op)
```

## How nonlinear is the benefit?

A single culture is one large group, so its growth traces the benefit
curve directly (`fit_benefit_curve()` with a large $n$).

``` r
nB <- 100
cm <- compare_models(function(k) fit_benefit_curve(d$p_initial * nB, d$growth_w, n = nB, kind = k))
cm$table
```

    ##       kind delta_aic       aic       rss
    ## 1 logistic   0.00000 -1788.561 0.3785762
    ## 2    power  72.71934 -1715.842 0.4977583
    ## 3   linear 116.87588 -1671.685 0.5894478

``` r
lapply(cm$fits, function(f) round(f$params, 3))
```

    ## $logistic
    ##    y0     A     h     s 
    ## 0.097 0.896 0.366 3.222 
    ## 
    ## $power
    ##    y0     A alpha 
    ## 0.071 0.948 0.862 
    ## 
    ## $linear
    ##    y0     A 
    ## 0.114 0.922

``` r
q <- seq(0, 1, length.out = 200)
plot(d$p_initial, d$growth_w, pch = 19, cex = 0.5, col = "grey60", xlab = "producer fraction p", ylab = "growth w")
cols <- c("#2a6fdb", "#e08a00", "#2a9d55")
for (k in seq_along(cm$fits)) {
  f <- cm$fits[[k]]
  lines(q, f$params[1] + f$params[2] * f$benefit(q * nB, nB), col = cols[k], lwd = 2)
}
legend("topleft", names(cm$fits), col = cols, lwd = 2, bty = "n")
```

![](05_chuang_simpson_and_saturation_files/figure-gfm/shape-1.png)<!-- -->

The benefit is only weakly sigmoid (shallow steepness): statistically
better than linear, but close to it. With one large group and a
near-linear benefit, the theory predicts that producers decline, and
they do.

## Simpson’s paradox: random small groups

Producers increased globally only when cultures were founded by a few
cells (Poisson mean $\lambda$). That is the random-group model with
random group size. Using only the Fig. 2A curves (a smooth fit of $w(p)$
and of the within-group change $dp(p)$), `global_change_poisson()`
predicts the global change for each $\lambda$ **with no free
parameters**, which can be compared with Fig. 3A.

``` r
best <- cm$fits[[1]]
W <- function(q) best$params[[1]] + best$params[[2]] * best$benefit(q * nB, nB)
co <- coef(lm(dp ~ 0 + I(p_initial * (1 - p_initial)) + I(p_initial^2 * (1 - p_initial)), data = d))
DP <- function(q) q * (1 - q) * (co[[1]] + co[[2]] * q)
g <- read.csv(nlpgg_data("chuang2009_fig3a_global_change.csv"))
g$predicted <- sapply(g$poisson_mean_lambda, function(l) global_change_poisson(W, DP, l))
g[, c("poisson_mean_lambda", "delta_p_global", "predicted")]
```

    ##   poisson_mean_lambda delta_p_global    predicted
    ## 1                 2.4         0.2709  0.178441540
    ## 2                 4.8         0.1403  0.071751025
    ## 3                 9.6         0.0451  0.006617494
    ## 4                19.2        -0.0019 -0.021452928
    ## 5               200.0        -0.0280 -0.044391456

``` r
lams <- exp(seq(log(1.5), log(300), length.out = 60))
plot(lams, sapply(lams, function(l) global_change_poisson(W, DP, l)), type = "l", lwd = 2, log = "x",
     ylim = range(c(g$delta_p_global, -0.05, 0.3)),
     xlab = "mean founders per group, lambda", ylab = "global change in producers")
points(g$poisson_mean_lambda, g$delta_p_global, pch = 19, col = "#c43c39")
abline(h = 0, col = "grey50")
legend("topright", c("predicted from Fig. 2A", "observed (Fig. 3A)"), lty = c(1, NA), pch = c(NA, 19),
       col = c("black", "#c43c39"), bty = "n")
```

![](05_chuang_simpson_and_saturation_files/figure-gfm/simpson-1.png)<!-- -->

The prediction has the right shape: a large gain with few founders, a
sign change near $\lambda \approx 10$–20, and a loss with many. It
underestimates the magnitude, plausibly because the real founding
compositions (insets of Fig. 3A) were more variable than the binomial
50:50 draw assumed here.

**Note for the primer.** Chuang et al. 2009 show Simpson’s paradox with
a near-linear benefit and very small founding groups. Producers rose
towards fixation (\>95%, their Fig. 3B), not to a stable mixture. The
paper is a clean demonstration that random group formation without
assortment can favour producers (Box 1 intuition, points 1–4). It is not
evidence of a sigmoid benefit or of stable coexistence.

## 2010: a saturating benefit reverses selection

In the 2010 paper the nonproducers were made more sensitive to the
autoinducer (“extra rhlR”). The growth response to autoinducer is the
benefit function expressed in signal units. Fit a Hill curve to each
strain and Cm level (half-saturation constrained to 10^-9 to 10^-3 M and
Hill coefficient to 0.2 to 5):

``` r
r <- read.csv(nlpgg_data("chuang2010_growth_vs_autoinducer_fig3b.csv"))
r$L <- log10(r$autoinducer_M); r$y <- 1000 * r$growth_rate_per_min
groups <- split(r, list(r$strain, r$Cm_ug_per_ml), drop = TRUE)
hill <- lapply(groups, function(q)
  nls(y ~ y0 + A / (1 + 10^(hn * (l50 - L))), data = q,
      start = list(y0 = min(q$y), A = diff(range(q$y)), l50 = -6, hn = 1),
      algorithm = "port", lower = c(-Inf, 0, -9, 0.2), upper = c(Inf, Inf, -3, 5),
      control = nls.control(maxiter = 500)))
data.frame(group = names(hill),
           EC50_M = signif(sapply(hill, function(m) 10^coef(m)[["l50"]]), 2),
           hill_n = round(sapply(hill, function(m) coef(m)[["hn"]]), 2), row.names = NULL)
```

    ##             group  EC50_M hill_n
    ## 1    control.6.25 5.5e-06   0.91
    ## 2 extra_rhlR.6.25 1.1e-07   0.96
    ## 3       control.9 8.3e-06   1.07
    ## 4    extra_rhlR.9 1.4e-07   0.94
    ## 5    control.12.5 2.1e-05   0.90
    ## 6 extra_rhlR.12.5 2.0e-07   0.91

``` r
cols <- hcl.colors(length(groups), "Dark 3")
plot(NA, xlim = c(1e-9, 1e-4), ylim = range(r$y), log = "x", xlab = "autoinducer (M)",
     ylab = "growth rate (x 1e-3 /min)")
rect(3e-7, -1, 3e-5, 100, col = adjustcolor("magenta", 0.08), border = NA)
Ls <- seq(-9, -4, length.out = 200)
for (k in seq_along(groups)) {
  q <- groups[[k]]
  points(q$autoinducer_M, q$y, pch = ifelse(q$strain[1] == "extra_rhlR", 19, 15), col = cols[k])
  lines(10^Ls, predict(hill[[k]], newdata = data.frame(L = Ls)), col = cols[k])
}
legend("topleft", names(groups), col = cols, pch = ifelse(grepl("extra", names(groups)), 19, 15),
       bty = "n", cex = 0.7)
```

![](05_chuang_simpson_and_saturation_files/figure-gfm/hill-plot-1.png)<!-- -->

Both strains respond roughly hyperbolically (Hill $n \approx 1$), but
the extra-rhlR half-saturation point is 50–100× lower. Over the
autoinducer range cells actually experienced (shaded), the extra-rhlR
benefit is already saturated: a strongly **concave** benefit
($h \to 0$). The control benefit is still rising almost linearly. In one
large group a saturated benefit gives producers no advantage, and indeed
the 2010 paper found that producers then declined globally even under
the dilution protocol (their Fig. 2C). The *shape* of the benefit
function, not relatedness alone, decided the direction of selection.
That is the primer’s central point, here demonstrated by deliberately
engineering the shape.
