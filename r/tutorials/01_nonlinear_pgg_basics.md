1. Nonlinear public goods: dynamics in well-mixed populations
================

Companion to Archetti, Scheuring & Yu, *A Primer on Nonlinear Public
Goods* (Box 1, Fig. 2). R version of
`tutorials/01_nonlinear_pgg_basics.ipynb`.

A population with cooperator frequency $x$ is split at random into
groups of size $n$. Every member of a group with $i$ cooperators
receives benefit $b(i)$ (maximum 1); cooperators pay cost $c$.
Cooperators increase when the gradient of selection

$$\beta(x) = \sum_{i=0}^{n-1} p_{i,n-1}(x)\,[b(i+1) - b(i)] - c$$

is positive. A **linear** benefit always gives Hardin’s Tragedy, while a
**sigmoid** benefit gives stable coexistence of cooperators and
defectors with no assortment and no enforcement.

## Benefit functions

The normalised logistic $b(i)$ has an inflection point $h$ (fraction of
the group) and steepness $s$; $s \to 0$ gives the linear N-person
Prisoner’s Dilemma and $s \to \infty$ a threshold game.

``` r
n <- 10
bs <- list(
  "linear" = make_benefit("linear"),
  "logistic h=0.5, s=10" = make_benefit("logistic", h = 0.5, s = 10),
  "logistic h=0.2, s=10" = make_benefit("logistic", h = 0.2, s = 10),
  "threshold k=5" = make_benefit("threshold", k = 5),
  "power alpha=0.3" = make_benefit("power", alpha = 0.3))
matplot(0:n, sapply(bs, function(b) b(0:n, n)), type = "b", pch = 19, lty = 1,
        col = 1:5, xlab = "cooperators in the group, i", ylab = "benefit b(i)")
legend("topleft", names(bs), col = 1:5, lty = 1, pch = 19, bty = "n", cex = 0.8)
```

![](01_nonlinear_pgg_basics_files/figure-gfm/benefits-1.png)<!-- -->

## Linear vs sigmoid (manuscript Fig. 2A)

Same group size ($n = 10$) and cost ($c = 0.15$).

``` r
cost <- 0.15
op <- par(mfrow = c(1, 2))
plot_fitnesses(make_benefit("linear"), n, cost, main = "linear (NPD)")
plot_fitnesses(make_benefit("logistic", h = 0.5, s = 10), n, cost, main = "sigmoid h = 0.5, s = 10")
```

![](01_nonlinear_pgg_basics_files/figure-gfm/fig2a-1.png)<!-- -->

``` r
par(op)
```

``` r
equilibria(make_benefit("linear"), n, cost)
```

    ##   x stable
    ## 1 0   TRUE
    ## 2 1  FALSE

``` r
equilibria(make_benefit("logistic", h = 0.5, s = 10), n, cost)
```

    ##           x stable
    ## 1 0.0000000   TRUE
    ## 2 0.3598653  FALSE
    ## 3 0.6401347   TRUE
    ## 4 1.0000000  FALSE

The linear game has only $x = 0$ stable: the Tragedy. The sigmoid game
has an unstable interior point (the threshold cooperators must exceed)
and a **stable interior equilibrium** where cooperators and defectors
coexist.

## Effect of h and s (manuscript Fig. 2B)

Equilibria are where the benefit gradient crosses the cost line (filled
= stable, open = unstable).

``` r
op <- par(mfrow = c(1, 2))
cols <- c("#2a6fdb", "black", "#e08a00")
for (k in 1:3) plot_gradient(make_benefit("logistic", h = c(0.3, 0.5, 0.7)[k], s = 10), n, cost,
                             add = k > 1, col = cols[k], main = "s = 10", ylim = c(-0.16, 0.45))
legend("topright", paste("h =", c(0.3, 0.5, 0.7)), col = cols, lwd = 2, bty = "n")
for (k in 1:3) plot_gradient(make_benefit("logistic", h = 0.5, s = c(5, 10, 20)[k]), n, cost,
                             add = k > 1, col = cols[k], main = "h = 0.5", ylim = c(-0.16, 0.45))
legend("topright", paste("s =", c(5, 10, 20)), col = cols, lwd = 2, bty = "n")
```

![](01_nonlinear_pgg_basics_files/figure-gfm/fig2b-1.png)<!-- -->

``` r
par(op)
```

## When does cooperation survive? Critical cost and the (n, c) map

`critical_cost()` is the highest cost at which cooperation is favoured
anywhere; `conclusion_map()` classifies the outcome over a grid of group
sizes and costs.

``` r
b <- make_benefit("logistic", h = 0.5, s = 10)
data.frame(n = c(5, 10, 20, 50), critical_cost = sapply(c(5, 10, 20, 50), function(m) critical_cost(b, m)))
```

    ##    n critical_cost
    ## 1  5     0.2930662
    ## 2 10     0.1763910
    ## 3 20     0.1014142
    ## 4 50     0.0455814

``` r
plot_conclusion_map(conclusion_map(b, ns = c(5, 10, 20, 50), costs = seq(0.01, 0.5, length.out = 60)))
```

![](01_nonlinear_pgg_basics_files/figure-gfm/critical-1.png)<!-- -->

Smaller groups and lower costs make coexistence possible over a wider
range. Trajectories from several starting frequencies:

``` r
tr <- lapply(c(0.3, 0.5, 0.9), function(x0) simulate_replicator(x0, b, 10, 0.15, t_max = 300))
plot(NA, xlim = c(0, 300), ylim = c(0, 1), xlab = "time", ylab = "cooperator frequency")
for (k in 1:3) lines(tr[[k]]$t, tr[[k]]$x, col = cols[k], lwd = 2)
legend("right", paste("x0 =", c(0.3, 0.5, 0.9)), col = cols, lwd = 2, bty = "n")
```

![](01_nonlinear_pgg_basics_files/figure-gfm/trajectories-1.png)<!-- -->
