"""Generate the tutorial notebooks for the nlpgg repo (run from anywhere)."""
import sys
from pathlib import Path

import nbformat as nbf

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)


def nb(cells):
    book = nbf.v4.new_notebook()
    book.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3",
                                   "language": "python"}
    book.cells = [nbf.v4.new_markdown_cell(c[3:]) if c.startswith("md:") else
                  nbf.v4.new_code_cell(c) for c in cells]
    return book


SETUP = """import numpy as np
import matplotlib.pyplot as plt
import nlpgg
from nlpgg import dynamics as dyn, plotting
from nlpgg.benefits import make_benefit
plt.rcParams["figure.dpi"] = 110"""

# ---------------------------------------------------------------- 01
nb1 = nb([
"""md:# 1. Nonlinear public goods: dynamics in well-mixed populations

Companion to Archetti, Scheuring & Yu, *A Primer on Nonlinear Public Goods* (Box 1, Fig. 2).

A population with cooperator frequency `x` is split at random into groups of size `n`. Every member of a group with `i` cooperators receives benefit `b(i)` (maximum 1); cooperators pay cost `c`. Cooperators increase when the gradient of selection

β(x) = Σ p<sub>i,n−1</sub>(x) [b(i+1) − b(i)] − c

is positive. This notebook shows why a **linear** benefit always gives Hardin's Tragedy, while a **sigmoid** benefit gives stable coexistence of cooperators and defectors with no assortment and no enforcement.""",
SETUP,
"""md:## Benefit functions

The normalised logistic `b(i)` has an inflection point `h` (fraction of the group) and steepness `s`. `s → 0` gives the linear N-person Prisoner's Dilemma and `s → ∞` a threshold game.""",
"""n = 10
i = np.arange(n + 1)
for kind, p in [("linear", {}), ("logistic", dict(h=0.5, s=10)),
                ("logistic", dict(h=0.2, s=10)), ("threshold", dict(k=5)),
                ("power", dict(alpha=0.3))]:
    plt.plot(i, make_benefit(kind, **p)(i, n), "o-", label=f"{kind} {p}")
plt.xlabel("cooperators in the group, i"); plt.ylabel("benefit b(i)")
plt.legend(frameon=False, fontsize=8);""",
"""md:## Linear vs sigmoid (manuscript Fig. 2A)

Same group size (n = 10) and cost (c = 0.15).""",
"""c = 0.15
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
plotting.plot_fitnesses(make_benefit("linear"), n, c, ax=ax[0]); ax[0].set_title("linear (NPD)")
plotting.plot_fitnesses(make_benefit("logistic", h=0.5, s=10), n, c, ax=ax[1]); ax[1].set_title("sigmoid h=0.5, s=10")
plt.tight_layout()""",
"""for name, b in [("linear", make_benefit("linear")),
                ("sigmoid", make_benefit("logistic", h=0.5, s=10))]:
    print(name, dyn.equilibria(b, n, c))""",
"""md:The linear game has only `x = 0` stable: the Tragedy. The sigmoid game has an unstable interior point (the "origin problem" threshold) and a **stable interior equilibrium** where cooperators and defectors coexist.

## Effect of h and s (manuscript Fig. 2B)

Equilibria are where the benefit gradient crosses the cost line (filled = stable, open = unstable).""",
"""fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for h in (0.3, 0.5, 0.7):
    plotting.plot_gradient(make_benefit("logistic", h=h, s=10), n, c, ax=ax[0], label=f"h={h}")
for s in (5, 10, 20):
    plotting.plot_gradient(make_benefit("logistic", h=0.5, s=s), n, c, ax=ax[1], label=f"s={s}")
ax[0].legend(frameon=False); ax[1].legend(frameon=False)
ax[0].set_title("s = 10"); ax[1].set_title("h = 0.5"); plt.tight_layout()""",
"""md:## When does cooperation survive? Critical cost and the (n, c) map

`critical_cost` is the highest cost at which cooperation is favoured anywhere. `conclusion_map` classifies the outcome over a grid of group sizes and costs.""",
"""b = make_benefit("logistic", h=0.5, s=10)
for nn in (5, 10, 20, 50):
    print(f"n = {nn:3d}  critical cost = {dyn.critical_cost(b, nn):.3f}")
m = nlpgg.conclusion_map(b, ns=(5, 10, 20, 50), costs=np.linspace(0.01, 0.5, 60))
plotting.plot_conclusion_map(m);""",
"""md:Smaller groups and lower costs make coexistence possible over a wider range, as stated in the main text. A trajectory from inside the basin of attraction:""",
"""for x0 in (0.3, 0.5, 0.9):
    t, x = dyn.simulate(x0, b, 10, 0.15, t_max=300)
    plt.plot(t, x, label=f"x0 = {x0}")
plt.xlabel("time"); plt.ylabel("cooperator frequency"); plt.legend(frameon=False);""",
])

# ---------------------------------------------------------------- 02
nb2 = nb([
"""md:# 2. Fitting the benefit function to mixed-population data, and what the data can and cannot tell you

Most experiments measure growth of populations mixed at different cooperator (producer) fractions. This notebook shows how to

1. fit the benefit curve to **mean fitness** of mixtures (`fit_mean_fitness`; Fig. 3A of the manuscript),
2. fit **cooperator and defector fitness separately** (`fit_type_fitness`), which also identifies the cost `c`,
3. compare the nonlinear fit against the **linear (Hardin) null model** (`compare_models`), and
4. report how the conclusion depends on the group size `n`, which mixed-population data rarely identify (`profile_group_size`, `conclusion_map`).

> **The data in this notebook are synthetic.** They are simulated from known parameters so you can see whether the parameters are recovered. Replace them with your own measurements using the CSV templates in `data/templates/`.""",
SETUP + "\nimport pandas as pd",
"""md:## Simulate an experiment

True values: logistic benefit with h = 0.4 and s = 10, group size n = 10, cost c = 0.1. Ten mixing ratios, three replicates each, with measurement noise.""",
"""TRUE = dict(h=0.4, s=10.0, n=10, c=0.10)
rng = np.random.default_rng(42)
b_true = make_benefit("logistic", h=TRUE["h"], s=TRUE["s"])
x = np.repeat(np.linspace(0.05, 0.95, 10), 3)
sd = 0.01
w_coop = 0.2 + dyn.fitness_cooperator(x, b_true, TRUE["n"], TRUE["c"]) + rng.normal(0, sd, x.size)
w_def  = 0.2 + dyn.fitness_defector(x, b_true, TRUE["n"]) + rng.normal(0, sd, x.size)
w_mean = 0.2 + dyn.mean_fitness(x, b_true, TRUE["n"], TRUE["c"]) + rng.normal(0, sd, x.size)
data = pd.DataFrame(dict(x=x, w_coop=w_coop, w_def=w_def, w_mean=w_mean))
plt.plot(x, w_mean, "k.", label="mean (mixture)")
plt.plot(x, w_coop, "b.", alpha=.5, label="cooperators")
plt.plot(x, w_def, "y.", alpha=.5, label="defectors")
plt.xlabel("producer fraction x"); plt.ylabel("growth"); plt.legend(frameon=False);""",
"""md:Mean growth here is sigmoid in the producer fraction. With a lower inflection point or a higher cost it would instead peak at an **intermediate** fraction, which a linear public good cannot produce (linear theory puts the maximum at x = 1).

## Fit 1: cooperator and defector fitness measured separately""",
"""fit_t = nlpgg.fit_type_fitness(data.x, data.w_coop, data.w_def, n=10)
print(fit_t.summary())
print("true:", TRUE)""",
"""md:## Fit 2: mean fitness only, cost known

This is the common situation (and the situation of Fig. 3A). Here the cost is fixed at its true value, as if it had been measured independently.""",
"""fit_m = nlpgg.fit_mean_fitness(data.x, data.w_mean, n=10, c=0.10)
print(fit_m.summary())
xs = np.linspace(0, 1, 200)
p = fit_m.params
plt.plot(data.x, data.w_mean, "k.")
plt.plot(xs, p["w0"] + p["A"] * dyn.mean_fitness(xs, fit_m.benefit, 10, p["c"]), "k-")
plt.xlabel("producer fraction x"); plt.ylabel("mean growth");""",
"""md:## Is the nonlinearity real? Compare with the linear null model""",
"""for kind, f, dAIC in nlpgg.compare_models(nlpgg.fit_mean_fitness, data.x, data.w_mean, n=10, c=0.10):
    print(f"{kind:9s} ΔAIC = {dAIC:7.1f}   RSS = {f.rss:.4g}")""",
"""md:ΔAIC > 10 against the linear model is strong evidence for a nonlinear benefit. If the linear model is within a few AIC units of the best, **the data cannot distinguish a nonlinear public good from Hardin's commons**, and you should say so.

## What the mean-fitness data cannot tell you: group size

Refit the same mean-fitness data assuming different group sizes. If AIC barely changes, the data do not identify `n`; what matters is whether the *conclusion* (is there stable coexistence, and where?) changes.""",
"""ns = [3, 5, 10, 20, 40, 80]
rows = []
for f in nlpgg.profile_group_size(nlpgg.fit_mean_fitness, ns, data.x, data.w_mean, c=0.10):
    st = [round(e.x, 3) for e in f.equilibria() if e.stable and 0 < e.x < 1]
    rows.append(dict(n=f.n, AIC=round(f.aic, 1), h=round(f.params["h"], 3),
                     s=round(f.params["s"], 2), stable_coexistence=st))
pd.DataFrame(rows)""",
"""md:In this simulated experiment the best-fitting group size is **not** the true one (n = 10), and at the larger n the fitted curve predicts **no** stable coexistence. The model fits almost as well, but the conclusion is the opposite. How often does that happen? Repeat the experiment many times:""",
"""from collections import Counter
picked = []
for seed in range(40):
    r = np.random.default_rng(seed)
    w = 0.2 + dyn.mean_fitness(x, b_true, 10, 0.10) + r.normal(0, sd, x.size)
    aic = {nn: nlpgg.fit_mean_fitness(x, w, n=nn, c=0.10).aic for nn in ns}
    picked.append(min(aic, key=aic.get))
print("group size chosen by AIC in 40 simulated experiments:", dict(sorted(Counter(picked).items())))""",
"""md:Usually the right `n` is picked, but not reliably. The lesson: with mean-fitness data alone, `n` must come from biology (diffusion range, neighbourhood size, measured group size), or results should be reported over a range of `n`, as below.

And the same exercise when the cost is also estimated from the mean-fitness data:""",
"""rows = []
for f in nlpgg.profile_group_size(nlpgg.fit_mean_fitness, ns, data.x, data.w_mean):
    rows.append(dict(n=f.n, AIC=round(f.aic, 1), c=round(f.params["c"], 3),
                     c_SE=round(f.stderr["c"], 3)))
pd.DataFrame(rows)""",
"""md:With the cost free, its estimate moves with the assumed `n` and its standard error is large. Mean fitness alone does not pin down the cost: measure it separately, or use type-specific fitness (Fit 1).

## Report the conclusion over a range of n and c

Refit the benefit at each `n`, then classify the outcome over a range of costs. This is the honest way to present Fig. 3-type results when `n` and `c` are not measured.""",
"""m = nlpgg.conclusion_map(ns=(3, 5, 10, 20, 40), costs=np.linspace(0.01, 0.4, 40),
                         fit_fn=nlpgg.fit_mean_fitness, fit_args=(data.x, data.w_mean),
                         fit_kwargs=dict(c=0.10))
plotting.plot_conclusion_map(m);""",
"""md:## Using your own data

Fill in one of the templates in `data/templates/` and load it with pandas:

```python
df = pd.read_csv("my_mixtures.csv")          # columns: x, w_mean (replicates as rows)
fit = nlpgg.fit_mean_fitness(df.x, df.w_mean, n=YOUR_N, c=YOUR_COST_OR_None)
print(fit.summary())
```""",
])

# ---------------------------------------------------------------- 03
nb3 = nb([
"""md:# 3. Gore et al. (2009): the yeast "snowdrift game" as a nonlinear public good

Gore, Youk & van Oudenaarden (2009, *Nature* 459:253) showed coexistence of invertase-producing (cooperator) and non-producing (cheater) yeast in well-mixed sucrose cultures. They modelled growth with a capture efficiency ε ≈ 0.01 (the share of a cell's own glucose it takes up), a concave response to glucose with exponent α ≈ 0.15, and a cost c (varied by histidine limitation of the cooperator strain):

P<sub>C</sub> = [ε + x(1 − ε)]<sup>α</sup> − c, &nbsp;&nbsp; P<sub>D</sub> = [x(1 − ε)]<sup>α</sup>

and called the interaction a snowdrift game made stable by a *private benefit* ε.

This notebook shows that the model is a **nonlinear public goods game** with benefit b(i) = (i/n)<sup>α</sup> and effective group size **n = 1/ε ≈ 100**, evaluated at the mean group composition. The "private benefit" is the 1/n share of its own contribution that any cooperator in a group of n receives.""",
SETUP + "\nfrom nlpgg import gore2009 as gore\nimport pandas as pd",
"""md:## The mapping is exact at the mean group composition

A focal cooperator in a random group of n expects 1 + (n−1)x cooperators; a defector expects (n−1)x. With ε = 1/n, b evaluated at those means is exactly Gore's P<sub>C</sub> + c and P<sub>D</sub>.""",
"""b, n = gore.nlpgg_equivalent(alpha=gore.ALPHA_GORE, eps=gore.EPS_GORE)
x = np.linspace(0.01, 0.99, 50)
pc, pd_ = gore.payoffs(x, c=0)
print("n_eff =", n)
print("max |P_C - b(mean_i_coop)| =", np.abs(pc - b(1 + (n - 1) * x, n)).max())
print("max |P_D - b(mean_i_def)|  =", np.abs(pd_ - b((n - 1) * x, n)).max())""",
"""md:## Equilibrium cooperator fraction vs cost: Gore's shortcut vs the full game

The full game averages b over the binomial spread of group compositions (Jensen's inequality matters because b is strongly concave). Both predict a single stable interior equilibrium, as concave benefits must (main text, Box 1).""",
"""costs = np.linspace(0.002, 0.12, 60)
x_gore = [gore.equilibrium(c=c) for c in costs]
x_full = [(dyn.stable_interior_equilibria(b, n, c) or [np.nan])[0] for c in costs]
plt.plot(costs, x_gore, label="Gore et al. model (mean composition)")
plt.plot(costs, x_full, "--", label="nonlinear PGG, n = 1/ε = 100")
plt.xlabel("cost of cooperation c"); plt.ylabel("stable cooperator fraction")
plt.legend(frameon=False);""",
"""pd.DataFrame(dict(c=[0.005, 0.01, 0.02, 0.04, 0.08],
                  gore=[round(gore.equilibrium(c=c), 4) for c in [0.005, 0.01, 0.02, 0.04, 0.08]],
                  full_nlpgg=[round(dyn.stable_interior_equilibria(b, n, c)[0], 4)
                              for c in [0.005, 0.01, 0.02, 0.04, 0.08]]))""",
"""md:## What ε (group size) does

As ε → 0 (n → ∞) a cooperator's own share of the good vanishes and the coexistence frequency falls towards zero. Nonlinearity alone cannot rescue cooperation in an infinitely large group; it works through the cooperator's 1/n share of the steep part of the curve.""",
"""for eps in (0.1, 0.05, 0.01, 0.001):
    bb, nn = gore.nlpgg_equivalent(eps=eps)
    print(f"eps = {eps:<6} n = {nn:<5} Gore x* = {gore.equilibrium(eps=eps, c=0.02):.4f}   "
          f"full NLPGG x* = {dyn.stable_interior_equilibria(bb, nn, 0.02)[0]:.4f}")""",
"""md:## Using Gore's data

Gore et al. (Fig. 3) report equilibrium cooperator fractions at several histidine concentrations. Given those fractions (digitised from the figure into `data/templates/gore2009_equilibria_template.csv`), `cost_from_equilibrium` infers the implied cost at each histidine level under either model, which can then be compared with the independently measured growth-rate cost.

> No Gore data are bundled here. The cell below runs only when the CSV has been filled in.""",
"""from pathlib import Path
f = Path("../data/gore2009_equilibria.csv")
if f.exists():
    df = pd.read_csv(f)
    df["c_implied_gore"] = [gore.cost_from_equilibrium(v) for v in df.x_eq]
    df["c_implied_nlpgg"] = [float(dyn.benefit_gradient(v, b, n)[0]) for v in df.x_eq]
    display(df)
else:
    print("Fill in data/templates/gore2009_equilibria_template.csv and save it as data/gore2009_equilibria.csv")""",
"""md:## Reading

Gore et al. were right that the benefit is nonlinear and that this explains coexistence. Their framing differs from the primer's in labelling the mechanism a snowdrift game with a private benefit. In the public-goods framing, ε is simply 1/n, and the same model sits in the same family as the cancer-cell, bacterial and wolf examples, so it can be analysed with the same tools.""",
])

for name, book in [("01_nonlinear_pgg_basics.ipynb", nb1),
                   ("02_fitting_mixed_population_data.ipynb", nb2),
                   ("03_gore2009_reanalysis.ipynb", nb3)]:
    nbf.write(book, OUT / name)
print("written to", OUT)
