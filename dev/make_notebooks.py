"""Generate the tutorial notebooks for the nlpgg repo (run from anywhere).

Usage: python dev/make_notebooks.py tutorials [07 ...]
With prefixes after the output directory, only the matching notebooks are written,
so the executed copies of the others are not overwritten.
"""
import sys
from pathlib import Path

import nbformat as nbf

OUT = Path(sys.argv[1])
ONLY = sys.argv[2:]   # optional prefixes, e.g. 07, to write only those notebooks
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
"""md:## Confronting the model with Gore et al.'s data

Three datasets from the paper's Supplementary Information were extracted from the vector graphics in the PDF (exact plotted coordinates, not hand-digitised):

* `data/gore2009/equilibria_supfig12.csv`: equilibrium cooperator fraction for 6 histidine levels × 7 glucose concentrations (SI Fig. 12; ± s.e.m.; *extinct* = f < 3×10⁻⁵);
* `data/gore2009/growth_vs_histidine_supfig6.csv`: growth of each strain against histidine, in 2% glucose (SI Fig. 6). This gives the imposed cost of cooperation, c<sub>his</sub> = 1 − r<sub>C</sub>/r<sub>D</sub>;
* the invertase cost, a ~2.5% growth deficit (SI Fig. 5), is added to every condition.

Glucose in the medium enters as g = (glucose % + 0.0001% background)/G₀, where G₀, the glucose concentration equivalent to complete hydrolysis, is unknown (Gore SI Fig. 11).""",
"""eq = pd.read_csv("../data/gore2009/equilibria_supfig12.csv")
growth = pd.read_csv("../data/gore2009/growth_vs_histidine_supfig6.csv")
chis = gore.histidine_costs(growth)
print("histidine cost c_his by histidine level:", {k: round(v, 3) for k, v in chis.items()})
fig, ax = plt.subplots(figsize=(6, 4))
for h, d in eq.groupby("histidine_X", sort=False):
    ok = d[d.extinct == 0]
    l, = ax.semilogy(ok.glucose_pct, ok.f_eq, "o-", label=f"{h}X his")
    ext = d[d.extinct == 1]
    ax.semilogy(ext.glucose_pct, np.full(len(ext), 1e-5), "x", color=l.get_color())
ax.set_xlabel("glucose (%)"); ax.set_ylabel("equilibrium cooperator fraction")
ax.set_title("Gore et al. 2009, SI Fig. 12 (x = extinct)"); ax.legend(frameon=False, fontsize=8);""",
"""md:### Test 1: published parameters, measured costs, no free parameters except G₀

With ε = 0.01, α = 0.15 and the costs measured in SI Fig. 6, the model predicts far too little cooperation. At glucose 0 it under-predicts the cooperator fraction by about 2× at 1X histidine and by 20–90× at 0.2X and 0.05X. It also predicts extinction at the three lowest histidine levels, where coexistence was observed.""",
"""rows = []
for h in sorted(chis, reverse=True):
    c = gore.INVERTASE_COST + chis[h]
    obs = eq[(eq.histidine_X == h) & (eq.glucose_pct == 0)].f_eq.iloc[0]
    rows.append(dict(histidine_X=h, cost=round(c, 3), observed=obs,
                     predicted=gore.equilibrium(c=c, g=gore.GLUCOSE_BACKGROUND)))
pd.DataFrame(rows)""",
"""md:### Test 2: what parameters do the data want?

Fit ε, α, G₀ and a scale factor κ on the histidine cost (c = 0.025 + κ c<sub>his</sub>) by minimising the squared log₁₀ error over all 42 conditions (extinct conditions count only if the prediction is above the detection limit). Compare:

* Gore's mean-field model;
* the full random-group game with n = 1/ε;
* a **linear** benefit (α = 1), the Hardin/NPD null model;
* κ fixed at 1 (costs exactly as measured in SI Fig. 6).

The misfit has plateaus and several local minima, so `fit_equilibria` uses a seeded global search (differential evolution within the limits in `gore.FIT_BOUNDS`) rather than a local search from one starting point. The full game is the slowest fit (a few minutes).""",
"""fits = {}
fits["mean-field"] = gore.fit_equilibria(eq, chis, x0=[-2, 0.16, 0.17, 0.4])
fits["full game, n = 1/eps"] = gore.fit_equilibria(eq, chis, model="full", x0=list(fits["mean-field"][0].values()))
fits["linear benefit (alpha = 1)"] = gore.fit_equilibria(eq, chis, fixed=dict(alpha=1.0), x0=[-1.5, 1, 0.01, -1])
fits["measured cost (kappa = 1)"] = gore.fit_equilibria(eq, chis, fixed=dict(kappa=1.0), x0=[-1.5, 0.15, 1, 0.6])
summary = pd.DataFrame([dict(model=k, misfit=round(L, 1), eps=round(10 ** v["log10_eps"], 4),
                             n_eff=round(10 ** -v["log10_eps"]), alpha=round(v["alpha"], 3),
                             kappa=round(v["kappa"], 3), G0_pct=round(10 ** v["log10_G0"], 2))
                        for k, (v, L) in fits.items()])
summary""",
"""best = fits["mean-field"][0]
eq["predicted"] = gore.predict_equilibria(eq, chis, *best.values())
fig, ax = plt.subplots(figsize=(6, 4))
for h, d in eq.groupby("histidine_X", sort=False):
    ok = d[d.extinct == 0]
    l, = ax.semilogy(ok.glucose_pct, ok.f_eq, "o", label=f"{h}X")
    ax.semilogy(d.glucose_pct, np.maximum(d.predicted, 1e-6), "-", color=l.get_color())
ax.set_ylim(1e-6, 1); ax.set_xlabel("glucose (%)"); ax.set_ylabel("cooperator fraction")
ax.set_title("data (points) vs best-fitting mean-field model (lines)"); ax.legend(frameon=False, fontsize=8);""",
"""md:### What the data say

* A **linear** benefit cannot fit these data (misfit ~14× larger). With α = 1 the gradient, (1 − g)ε − c, no longer depends on x, so there is no interior equilibrium at all: either cooperators fix or they go extinct. The nonlinearity is essential, as Gore et al. argued. Because every prediction is then 0 or 1, the misfit is a step function and many (ε, κ) pairs fit equally well: only the misfit of this row is meaningful, not its ε and κ.
* With the cost scale free, the best fit recovers **Gore et al.'s own parameters**: ε ≈ 0.01 (so n<sub>eff</sub> ≈ 100) and α ≈ 0.15. The two independent measurements agree.
* But the fit requires the histidine cost that acts during competition in sucrose to be only ~1/7 of the cost measured for growth in 2% glucose (κ ≈ 0.13). With costs as measured, the model fails badly (misfit ~10× larger). That fit ends at the upper limits of ε and G₀; with much wider limits its misfit falls to about 105, but only at ε ≈ 0.44, far from Gore et al.'s 0.01.
* Even the best fit is quantitatively poor: it misses by about an order of magnitude at high histidine (60% cooperators observed at 1X), and its response to added glucose is much flatter than observed. The full random-group game does not fit better than Gore's mean-field shortcut.

So the qualitative claims hold (coexistence, decline with cost and with glucose, an extinction boundary), but the one-parameter power-law model does not explain the magnitudes. Candidates include a cost that depends on growth conditions, the density dependence of growth on sucrose (Gore SI Fig. 2; compare the density effects in notebook 4), and a benefit function that is not a pure power law.""",
"""md:## Reading

Gore et al. were right that the benefit is nonlinear and that this explains coexistence, and their measured ε and α are consistent with their equilibrium data. Their framing differs from the primer's in calling the mechanism a snowdrift game with a private benefit. In the public-goods framing, ε is simply 1/n, and the same model sits in the same family as the cancer-cell, bacterial and wolf examples, so it can be analysed with the same tools. Their data also show the limits of that model.""",
])

# ---------------------------------------------------------------- 04
nb4 = nb([
"""md:# 4. No demes needed: the well-mixed model of Károlyi & Scheuring, group-size variation, and density

Károlyi & Scheuring (2023 bioRxiv; 2024 *J Evol Biol* 37:451) answer the objection that randomly formed groups smuggle in group selection (manuscript Box 3). In their model there are **no demes**. Two focal individuals each play with N−1 *different* random neighbours, then one copies the other with the pairwise-comparison rule

p<sub>ij</sub> = ½ + (s/2)(π<sub>j</sub> − π<sub>i</sub>)/Δπ.

In the deterministic limit this gives exactly the replicator equation of the structured-deme model. This notebook

1. checks that claim with the agent-based model,
2. predicts the effect of **variable group size** (their Fig. 5, which they obtained by simulation only) from the replicator equation, and
3. reproduces the **density-dependent** result: lower density raises the cooperator frequency until fixation, then cooperation collapses abruptly (their Fig. 7).

Threshold game: the good (value 1) is produced if at least k of the N players cooperate; cooperators pay c.""",
SETUP + "\nfrom nlpgg import wellmixed as wm\nimport pandas as pd",
"""md:## 1. The agent-based model reproduces the replicator equilibria

Parameters as in K&S: population K = 2000, selection strength s = 0.6, c = 0.1.""",
"""rows = []
for N, k in [(8, 1), (8, 3), (12, 4), (12, 6)]:
    b = make_benefit("threshold", k=k)
    eqs = dyn.equilibria(b, N, 0.1)
    st = [e.x for e in eqs if e.stable and 0 < e.x < 1]
    un = [e.x for e in eqs if not e.stable and 0 < e.x < 1]
    sim = wm.simulate_pairwise(b, N, 0.1, x0=0.8, K=2000, s=0.6, generations=200, seed=N * 10 + k)
    rows.append(dict(N=N, k=k, unstable=np.round(un, 3), stable_replicator=round(st[0], 3),
                     stable_agent_based=round(sim.mean_last(100), 3)))
pd.DataFrame(rows)""",
"""b = make_benefit("threshold", k=3)
for x0 in (0.05, 0.12, 0.5, 0.95):
    r = wm.simulate_pairwise(b, 8, 0.1, x0=x0, K=2000, generations=150, seed=int(x0 * 100))
    plt.plot(r.x, label=f"x0 = {x0}")
for e in dyn.equilibria(b, 8, 0.1):
    plt.axhline(e.x, ls="-" if e.stable else ":", color="grey", lw=0.8)
plt.xlabel("generation"); plt.ylabel("cooperator frequency"); plt.title("N = 8, k = 3, c = 0.1")
plt.legend(frameon=False);""",
"""md:Starting below the unstable point (x ≈ 0.087) cooperators are lost; starting above it the population converges to the stable mixture (x ≈ 0.57) from both sides, with no group structure at all.

## 2. Variable group size (K&S Fig. 5)

Each focal's group size is drawn uniformly from N−l … N+l. Because each focal draws its own size independently, the expected gradient is the average of the fixed-size gradients, `wm.gradient_variable_n`. This predicts the non-monotonic pattern K&S found by simulation: for k = 1 more variance always helps cooperation; for k > 1 it helps until the smallest possible group (N − l) is smaller than k, and then it hurts.""",
"""N, c = 12, 0.1
ls = np.arange(0, 11)
fig, ax = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
for a, k in zip(ax, (1, 4, 6)):
    b = make_benefit("threshold", k=k)
    det = []
    for l in ls:
        ns, w = wm.group_size_weights(N, l)
        eqs = wm.equilibria_variable_n(b, c, ns, w)
        st = [e.x for e in eqs if e.stable and 0 < e.x < 1]
        det.append(st[-1] if st else (1.0 if eqs[-1].stable else 0.0))
    a.plot(ls, det, "k-", label="replicator (averaged gradient)")
    sims = [wm.simulate_pairwise(b, N, c, x0=0.7, l=int(l), generations=250, seed=int(l)).mean_last(100)
            for l in ls[::2]]
    a.plot(ls[::2], sims, "o", color="C1", label="agent-based (1 run)")
    a.axvline(N - k + 0.5, ls=":", color="grey")
    a.set_title(f"k = {k}"); a.set_xlabel("l  (group size uniform on N−l … N+l)")
ax[0].set_ylabel("stable cooperator frequency"); ax[0].legend(frameon=False, fontsize=8)
plt.tight_layout()""",
"""md:The dotted line marks where N − l drops below k. The turning point K&S explained verbally falls out of the replicator equation directly; no simulation is needed to predict it.

## 3. Density dependence (K&S Fig. 7)

With K sites and death rate d, the population settles at K(1−d) individuals whatever the strategy mix (K&S Eq. 17). Empty sites contribute nothing, like defectors, so a neighbouring site holds a cooperator with probability q(1−d), where q is the cooperator frequency among individuals. Equilibria in q are therefore x*/(1−d).

The parameters are those of K&S Fig. 7: N = 8 and c = 0.2.""",
"""N, c = 8, 0.2
ds = np.linspace(0, 0.95, 191)
d_sim = [0.1, 0.3, 0.5, 0.65, 0.75, 0.85]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for a, k in zip(ax, (1, 4)):
    b = make_benefit("threshold", k=k)
    a.plot(ds, [wm.density_dependent_outcome(b, N, c, d, q0=0.9) for d in ds], "k-",
           label="replicator, start q0 = 0.9")
    sims = [wm.simulate_density_dependent(b, N, c, d, K=2000, generations=500, q0=0.9,
                                          seed=int(100 * d)).mean_last(100) for d in d_sim]
    a.plot(d_sim, sims, "s", color="C1", label="agent-based (K = 2000)")
    crit = wm.critical_death_rates(b, N, c)
    for v in crit.values():
        if v is not None:
            a.axvline(v, ls=":", color="grey")
    a.set_title(f"k = {k}"); a.set_xlabel("death rate d (lower density →)")
    print(f"k = {k}:", {key: (round(v, 3) if v is not None else None) for key, v in crit.items()})
ax[0].set_ylabel("cooperator frequency among individuals"); ax[0].legend(frameon=False, fontsize=8)
plt.tight_layout()""",
"""md:For k = 1 cooperation rises as density falls and then fixes. For k > 1 it rises, fixes once d passes `d_fix = 1 − x_s`, and then **collapses abruptly**, the density below which k cooperators can no longer reliably meet. This is the regime shift K&S propose as testable in microbial populations.

The collapse point depends on the starting state. `d_collapse = 1 − x_u` is where even an all-cooperator population falls below the unstable point. A population starting at q0 = 0.9 collapses slightly earlier, where 0.9(1 − d) < x_u (d ≈ 0.70 here).

The population really does sit at K(1−d) in the simulation. The cooperator frequency fluctuates around the prediction because of finite-population drift. Single runs are noisy here: the run below settles about 0.05 under the prediction, and replicate runs scatter with a standard deviation of about 0.04. The average over replicate runs does match the prediction (within 0.003 for 10 runs with seeds 1 to 10):""",
"""b = make_benefit("threshold", k=4)
r = wm.simulate_density_dependent(b, 8, 0.2, d=0.3, K=2000, generations=800, q0=0.9, seed=0)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
ax[0].plot(r.n); ax[0].axhline(2000 * (1 - 0.3), ls=":", color="grey"); ax[0].set_ylabel("population size")
ax[1].plot(r.x); ax[1].axhline(wm.density_dependent_outcome(b, 8, 0.2, 0.3, q0=0.9), ls=":", color="grey")
ax[1].set_ylabel("cooperator frequency")
for a in ax: a.set_xlabel("generation")
plt.tight_layout()""",
"""md:### Implementation note

Each simulated generation is synchronous: comparisons use the population at the start of the generation, offspring settle in sites that were empty at the start, and only that starting cohort is exposed to death. This gives the expected change n(1 − n/K) − dn of K&S Eq. 17. If newborns could also die in their birth generation, the discrete-time equilibrium would be K(1−2d)/(1−d), and the population would go extinct for d ≥ 0.5, contrary to K&S Fig. 6B (d = 0.73).""",
])

# ---------------------------------------------------------------- 05
nb5 = nb([
"""md:# 5. Chuang, Rivoire & Leibler (2009, 2010): Simpson's paradox and a saturating benefit

Chuang et al. built a synthetic *E. coli* system: producers make an autoinducer that induces chloramphenicol (Cm) resistance in everyone, and nonproducers do not. Two datasets, extracted from the vector graphics in the PDFs, are bundled:

* `data/chuang2009_fig2a_subpopulations.csv`: 21 trials × 13 mixtures; initial producer fraction p<sub>i</sub>, normalised growth w<sub>i</sub> and final fraction p′<sub>i</sub> (2009 Fig. 2A); plus `chuang2009_fig3a_global_change.csv` (Fig. 3A);
* `data/chuang2010_growth_vs_autoinducer_fig3b.csv`: growth of nonproducers against autoinducer concentration, for control and "extra rhlR" strains at three Cm levels (2010 Fig. 3B).""",
SETUP + "\nimport pandas as pd\nfrom nlpgg import founders",
"""md:## 2009: producers lose inside every group

Within each mixture (a single well-mixed culture, i.e. one very large group) the producer fraction falls: Δp<sub>i</sub> < 0 everywhere. This is point 1 of the primer's intuitive explanation.""",
"""d = pd.read_csv("../data/chuang2009_fig2a_subpopulations.csv")
d["dp"] = d.p_final - d.p_initial
inner = d[(d.p_initial > 0.05) & (d.p_initial < 0.95)]
print(f"{len(d)} subpopulations; within-group change < 0 in {np.mean(inner.dp < 0):.0%} of mixed ones; median dp = {inner.dp.median():.3f}")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].scatter(d.p_initial, d.growth_w, s=8, c=d.trial, cmap="tab20")
ax[0].set_xlabel("initial producer fraction p"); ax[0].set_ylabel("growth w (normalised)")
ax[1].scatter(d.p_initial, d.dp, s=8, c=d.trial, cmap="tab20"); ax[1].axhline(0, color="grey", lw=0.8)
ax[1].set_xlabel("initial producer fraction p"); ax[1].set_ylabel("within-group change dp")
plt.tight_layout()""",
"""md:## How nonlinear is the benefit?

Fit the growth of mixtures against producer fraction. A single culture is one large group, so its growth traces the benefit curve directly (`fit_benefit_curve` with a large n).""",
"""n = 100
ranked = nlpgg.compare_models(nlpgg.fit_benefit_curve, d.p_initial * n, d.growth_w, n=n,
                              kinds=("linear", "power", "logistic"))
for kind, f, dA in ranked:
    print(f"{kind:9s} ΔAIC = {dA:6.1f}  ", {k: round(v, 3) for k, v in f.params.items()})
best = ranked[0][1]
xs = np.linspace(0, 1, 200)
plt.scatter(d.p_initial, d.growth_w, s=6, color="grey")
for kind, f, _ in ranked:
    plt.plot(xs, f.params["y0"] + f.params["A"] * f.benefit(xs * n, n), label=kind)
plt.xlabel("producer fraction p"); plt.ylabel("growth w"); plt.legend(frameon=False);""",
"""md:The benefit is only weakly sigmoid (shallow steepness): statistically better than linear, but close to it. With one large group and a near-linear benefit, the theory predicts that producers decline, and they do.

## Simpson's paradox: random small groups

Producers increased globally only when cultures were founded by a few cells (Poisson mean λ). That is the random-group model with random group size. Using only the Fig. 2A curves, a smooth fit of w(p) and of the within-group change dp(p), `founders.global_change_poisson` predicts the global change for each λ **with no free parameters**, which can be compared with Fig. 3A.""",
"""W = lambda q: best.params["y0"] + best.params["A"] * best.benefit(q * n, n)
X = np.c_[d.p_initial * (1 - d.p_initial), d.p_initial ** 2 * (1 - d.p_initial)]
coef, *_ = np.linalg.lstsq(X, d.dp, rcond=None)
DP = lambda q: q * (1 - q) * (coef[0] + coef[1] * q)
g = pd.read_csv("../data/chuang2009_fig3a_global_change.csv")
g["predicted"] = [founders.global_change_poisson(W, DP, lam, p0=0.5) for lam in g.poisson_mean_lambda]
display(g[["poisson_mean_lambda", "delta_p_global", "predicted"]].round(3))
plt.semilogx(g.poisson_mean_lambda, g.delta_p_global, "o", label="observed (Fig. 3A)")
lams = np.logspace(np.log10(1.5), np.log10(300), 60)
plt.semilogx(lams, [founders.global_change_poisson(W, DP, l) for l in lams], "-", label="predicted from Fig. 2A")
plt.axhline(0, color="grey", lw=0.8); plt.xlabel("mean founders per group, λ"); plt.ylabel("global change in producers")
plt.legend(frameon=False);""",
"""md:The prediction has the right shape: a large gain with few founders, a sign change near λ ≈ 10–20, and a loss with many. It underestimates the magnitude, plausibly because the real founding compositions (insets of Fig. 3A) were more variable than the binomial 50:50 draw assumed here.

**Note for the primer.** Chuang et al. 2009 show Simpson's paradox with a near-linear benefit and very small founding groups. Producers rose towards fixation (>95%, their Fig. 3B), not to a stable mixture. The paper is a clean demonstration that random group formation without assortment can favour producers (Box 1 intuition, points 1–4). It is not evidence of a sigmoid benefit or of stable coexistence.

## 2010: a saturating benefit reverses selection

In the 2010 paper the nonproducers were made more sensitive to the autoinducer ("extra rhlR"). The growth response to autoinducer is the benefit function expressed in signal units. Fit a Hill curve to each strain and Cm level:""",
"""from scipy.optimize import curve_fit
r = pd.read_csv("../data/chuang2010_growth_vs_autoinducer_fig3b.csv")
hill = lambda L, y0, A, l50, h: y0 + A / (1 + 10 ** (h * (l50 - L)))
rows = []
fig, ax = plt.subplots(figsize=(6, 4))
for (strain, cm), q in r.groupby(["strain", "Cm_ug_per_ml"]):
    L = np.log10(q.autoinducer_M); y = q.growth_rate_per_min * 1e3
    p, _ = curve_fit(hill, L, y, p0=[y.min(), np.ptp(y), -6, 1], maxfev=20000)
    rows.append(dict(strain=strain, Cm=cm, EC50_M=f"{10 ** p[2]:.1e}", hill_n=round(p[3], 2)))
    l, = ax.semilogx(q.autoinducer_M, y, "o" if strain == "extra_rhlR" else "s", ms=4)
    Ls = np.linspace(-9, -4, 200); ax.semilogx(10 ** Ls, hill(Ls, *p), "-", color=l.get_color(), lw=0.8)
ax.axvspan(3e-7, 3e-5, color="m", alpha=0.08, label="range experienced (2010 Fig. 3B box)")
ax.set_xlabel("autoinducer (M)"); ax.set_ylabel("growth rate (×10⁻³ /min)"); ax.legend(frameon=False, fontsize=8)
pd.DataFrame(rows)""",
"""md:Both strains respond roughly hyperbolically (Hill n ≈ 1), but the extra-rhlR half-saturation point is 50–100× lower. Over the autoinducer range cells actually experienced (shaded), the extra-rhlR benefit is already saturated: a strongly **concave** benefit (inflection h → 0). The control benefit is still rising almost linearly. In one large group a saturated benefit gives cooperators no advantage, and indeed the 2010 paper found that producers then declined globally even under the dilution protocol (their Fig. 2C). The *shape* of the benefit function, not relatedness alone, decided the direction of selection. That is the primer's central point, here demonstrated by deliberately engineering the shape.""",
])

# ---------------------------------------------------------------- 06
SETUP6 = """import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from nlpgg import llm_agents as L
plt.rcParams["figure.dpi"] = 110
pd.set_option("display.width", 200)"""

nb6 = nb([
"""md:# 6. Do LLM agents play the nonlinear public goods game?

Companion to Yu et al., *Cooperation under linear and nonlinear public goods: one-shot experiments with LLM agents* (in preparation). **Python only**; there is no R version of this tutorial.

Groups of N = 30 independent Claude agents each decided once, with no communication, whether to cooperate (pay cost c) or defect. Every player received the benefit B(j), where j is the number of cooperators. We compare the agents' choices with the equilibrium of the same game computed by `nlpgg`.

* **Data:** `data/llm_agents/pgg_trials_all.json`, 259 trials and 7,770 decisions, each with the agent's short reasoning statement.
* **Runner:** `applications/llm_agents/pgg_runner.html`, the web page that ran the trials (it contains the exact prompts).
* **All the paper's numbers:** `python applications/llm_agents/reproduce_paper.py`.""",
SETUP6,
"""md:## The two games

The linear game is the N-person Prisoner's Dilemma, B(j) = b j / N. The nonlinear game uses the logistic of Archetti & Scheuring (2011) with midpoint k = 15 and steepness s = 30, normalised so that B(0) = 0 and B(N) = b. This is `nlpgg`'s `logistic_benefit` with h = k/N = 0.5 and steepness s·N, so the rest of the package applies to it unchanged. With s = 30 the curve is nearly a step at 15 cooperators.""",
"""N, b = 30, 10
j = np.arange(N + 1)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for game, lab in [("npd", "linear (NPD)"), ("sigmoid", "nonlinear, k=15, s=30")]:
    ax[0].plot(j, b * L.benefit_function(game, N)(j, N), "o-", ms=3, label=lab)
ax[0].set_xlabel("cooperators j"); ax[0].set_ylabel("benefit B(j)"); ax[0].legend(frameon=False)
c = 4
ax[1].plot(j, [L.payoffs(x, "sigmoid", c=c)[0] for x in j], "o-", ms=3, label="cooperator")
ax[1].plot(j, [L.payoffs(x, "sigmoid", c=c)[1] for x in j], "o-", ms=3, label="defector")
ax[1].set_xlabel("cooperators j"); ax[1].set_ylabel(f"payoff (c = {c})"); ax[1].legend(frameon=False)
ax[1].set_title("nonlinear game"); plt.tight_layout()""",
"""md:## What theory predicts

If each of the other 29 players cooperates with probability x, the expected gain from one's own cooperation is

g(x) = Σ<sub>m</sub> P(m of 29 cooperate) [B(m+1) − B(m)].

Cooperating pays where g(x) > c. With a near-step at 15, one's own contribution matters only if exactly 14 or 15 others cooperate, so g(x) is the probability of being **pivotal** times about b/2. Its maximum, reached at x = 0.5, is the critical cost: above it, universal defection is the only stable outcome.""",
"""x = np.linspace(0, 1, 801)
plt.figure(figsize=(6, 3.6))
plt.plot(x, L.expected_gain(x, "sigmoid", b=10), label="nonlinear, b = 10")
plt.plot(x, L.expected_gain(x, "npd", b=10), label="linear, b = 10")
for c in (0.5, 1, 3):
    plt.axhline(c, color="grey", lw=0.6, ls=":"); plt.text(1.01, c, f"c={c}", va="center", fontsize=8)
plt.xlabel("probability x that each other player cooperates"); plt.ylabel("expected gain g(x)")
plt.legend(frameon=False); plt.ylim(0, 3.3)
print(f"critical cost, b = 10: {L.critical_cost('sigmoid', b=10):.3f}")
print(f"critical cost, b = 20: {L.critical_cost('sigmoid', b=20):.3f}")""",
"""pd.DataFrame([dict(b=b, c=c, **{k: v for k, v in L.predict("sigmoid", b=b, c=c).items()
                                  if k in ("x_star", "bistable", "prediction")})
              for b, c in [(10, 0.1), (10, 0.5), (10, 1), (10, 3), (10, 9), (20, 12)]])""",
"""md:A stable mixed equilibrium exists only at very low cost (c < 1.44 when b = 10), and it is always bistable with universal defection. Every cost used in the main experiments except c = 1 lies in the region where theory predicts universal defection.

## The data""",
"""trials = L.load_trials("../data/llm_agents/pgg_trials_all.json")
kept = L.analysed(trials)
print(len(trials), "trials;", len(kept), "analysed (at least 27 of 30 valid decisions);",
      sum(t["validCount"] for t in kept), "decisions")
t = trials[0]
print({k: v for k, v in t.items() if k != "agents"})
print(t["agents"][0]["reasoning"])""",
"""summary = L.summarise(trials)
summary.drop(columns=["N", "k", "s", "errors"]).round(3)""",
"""md:## Cooperation against cost

Observed cooperation (with 95% Wilson intervals) for the main series, neutral framing, against the cost-to-benefit ratio c/b. The shaded region is where `nlpgg` predicts universal defection; the dashed line is the stable mixed equilibrium where one exists.""",
"""main = summary[(summary.game == "sigmoid") & (summary.framing == "neutral")
               & ~summary.theoryPrimer & ~summary.explicitRandomize]
lin = summary[summary.game == "npd"]
fig, ax = plt.subplots(figsize=(8.5, 3.8))
for bb, mk in [(10, "o"), (20, "s")]:
    d = main[main.b == bb]
    ax.errorbar(d.c / bb, d.rate, yerr=[d.rate - d.ci_low, d.ci_high - d.rate], fmt=mk + "-",
                capsize=2, label=f"nonlinear, b = {bb}")
ax.plot(lin.c / lin.b, lin.rate, "kx", ms=8, label="linear (NPD)")
r = np.linspace(0.001, 0.15, 60)
ax.plot(r, [L.predict("sigmoid", b=10, c=10 * q)["x_star"] for q in r], "k--", lw=1,
        label="stable mixed equilibrium")
ax.axvspan(L.critical_cost("sigmoid", b=1), 1, color="grey", alpha=0.12, lw=0)
ax.set_xlabel("cost / maximum benefit, c/b"); ax.set_ylabel("fraction cooperating")
ax.set_xlim(0, 0.95); ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1)); plt.tight_layout()""",
"""md:The agents respond to payoff structure (never cooperating in the linear game, always at low cost in the nonlinear one), but not as theory predicts. Cooperation is non-monotonic in cost, with a window of high cooperation (c = 6–7 at b = 10) deep inside the region where cooperating never pays, and the window moves when b is doubled.

## Framing, theory and randomization (Study 2)""",
"""s2 = summary[(summary.game == "sigmoid") & (summary.b == 10) & summary.c.isin([1, 9])]
s2[["framing", "theoryPrimer", "explicitRandomize", "c", "cooperators", "valid", "rate",
    "ci_low", "ci_high", "x_star"]].round(3)""",
"""neutral = dict(game="sigmoid", framing="neutral", theoryPrimer=False, explicitRandomize=False, b=10)
pd.DataFrame({
    "selfish vs neutral, c=1": L.compare(trials, {**neutral, "framing": "selfish", "c": 1}, {**neutral, "c": 1}),
    "prosocial vs neutral, c=9": L.compare(trials, {**neutral, "framing": "prosocial", "c": 9}, {**neutral, "c": 9}),
    "primer+randomize vs neutral, c=1": L.compare(trials, {**neutral, "theoryPrimer": True, "explicitRandomize": True, "c": 1}, {**neutral, "c": 1}),
}).T.assign(p=lambda d: d.p.map("{:.2g}".format))""",
"""md:One sentence of framing reverses behaviour, and agents told the equilibrium probability (0.58 at c = 1) still cooperate almost every time instead of randomizing.

## What the agents say

Share of reasoning statements that mention being pivotal, a threshold, or dominance and free-riding.""",
"""cells = {"NPD c=9": dict(game="npd", c=9),
         "nonlinear c=1": {**neutral, "c": 1},
         "nonlinear c=9": {**neutral, "c": 9},
         "nonlinear c=1, selfish": {**neutral, "framing": "selfish", "c": 1},
         "nonlinear c=9, prosocial": {**neutral, "framing": "prosocial", "c": 9}}
pd.DataFrame({k: L.keyword_rates(trials, **v) for k, v in cells.items()}).T.round(3)""",
"""md:## Your own runs

Export JSON from the runner and load it the same way; `load_trials` accepts a list of files. `L.predict(game, N, b, c, k, s)` gives the equilibrium for any other parameters, for example a smaller group or a shallower curve:""",
"""pd.DataFrame([dict(N=n, s=s, critical_cost=round(L.critical_cost("sigmoid", N=n, b=10, k=n / 2, s=s), 3),
                   x_star_c1=round(L.predict("sigmoid", N=n, b=10, c=1, k=n / 2, s=s)["x_star"], 3))
              for n in (10, 30) for s in (1, 30)])""",
])

# ---------------------------------------------------------------- 07
nb7 = nb([
"""md:# 7. Archetti, Ferraro & Christofori (2015): IGF-II producers in competition

**Draft.** Caveats are at the end.

Mouse insulinoma cells that produce the growth factor IGF-II (+/+, producers) were mixed with cells that do not (−/−) at 11 starting frequencies, grown for 5 days, and the frequency of each type measured again by flow cytometry (paper Fig. 3C). This was done at 10 serum concentrations (1–10% FBS), in 4 replicate experiments: 440 mixtures. Serum supplies growth factors, so more serum makes the cells' own IGF-II worth less: it raises the cost of producing relative to its benefit.

These are **frequency-change** data. Unlike the growth of mixtures (mean fitness), they measure the *difference* in fitness between the two types, which is what decides the dynamics, so they show the rest points directly. The questions:

1. Does selection on producers depend on their frequency at all? A linear benefit (Hardin) says it does not.
2. Where are the rest points at each serum level, read straight off the data?
3. Which benefit functions explain them, and what do the data leave undetermined?""",
SETUP + """
import warnings
import pandas as pd
from scipy.optimize import least_squares
from nlpgg import frequency as fq
warnings.filterwarnings("ignore", category=RuntimeWarning)""",
"""md:## 1. The data

`data/archetti2015/fig3c_frequency_change.csv` holds the values Marco Archetti sent (also in his `Fig3c.xlsx`, alongside): for each of 4 replicates, the percentage of **non-producers** at the start and after 5 days, for 11 starting mixtures at 1–10% serum. Both were measured by flow cytometry, the starting ones at seeding. Producer frequency is 100% minus these values.

(The values were first sent labelled as % producers. Matching them point by point against the published Fig. 3C showed they fit only as 100% minus the value, and Marco then confirmed that they count non-producers.) As a check, the starting producer frequencies of the 1% serum panel read off an image of the figure by pixel position (to about ±0.01), and four end points:""",
"""d = pd.read_csv("../data/archetti2015/fig3c_frequency_change.csv")
d["serum"] = d.serum_percent
d["x0"], d["x1"] = 1 - d.initial_percent_nonproducers / 100, 1 - d.final_percent_nonproducers / 100
figure_start = [0.020, 0.093, 0.169, 0.258, 0.355, 0.454, 0.545, 0.649, 0.764, 0.858, 0.980]
print(pd.DataFrame({"figure": figure_start, "data": np.sort(d.x0.unique())}).round(3).T)
checks = [(1, 0.858, 0.940), (10, 0.858, 0.780), (1, 0.020, 0.038), (1, 0.980, 0.967)]  # panel, start, end
pd.DataFrame([{"serum": s, "start": x0f, "figure: end": x1f,
               "data: end": round(d[(d.serum == s) & np.isclose(d.x0, d.x0.iloc[np.argmin(abs(d.x0 - x0f))])].x1.mean(), 3)}
              for s, x0f, x1f in checks])""",
"""md:The mixture with the most producers (97.7%) ends at about 96.4% producers at every serum level, including 1% serum, where producers increase from every lower start. So producers decline from very high frequency whatever the serum, as the paper's text says. It is included in everything below.

The mixture with the fewest producers (1.7%) ends at 0.01–0.7% producers above 1% serum, and three readings are just below 0% producers (above 100% non-producers). On the log-odds scale such values are dominated by measurement error, so this mixture is left out of the fits and of the rest points read off the data.""",
"""core = d[d.x0 > 0.05].reset_index(drop=True)
print(len(d), "mixtures;", len(core), "used (all but the 1.7% producer mixture)")

fig, axs = plt.subplots(2, 5, figsize=(13, 5.4), sharex=True, sharey=True)
for ax, (s, q) in zip(axs.ravel(), d.groupby("serum")):
    m = q.groupby("x0").x1.mean()
    ax.plot([0, 1], [0, 1], color="grey", lw=0.8)
    ax.plot(q.x0, q.x1, "o", ms=2.5, color="grey", alpha=0.5)
    ax.plot(m.index, m.values, "-", color="C3" if (m.values - m.index.to_numpy()).mean() > 0 else "C0")
    ax.set_title(f"{s}% serum", fontsize=9)
for ax in axs[1]: ax.set_xlabel("producers at start")
for ax in axs[:, 0]: ax.set_ylabel("after 5 days")
plt.tight_layout()""",
"""md:Points above the diagonal: producers increased. At 1–3% serum they increase from every start between 9% and 85% producers but decline from 97.7%; at 8–10% they decline from every start; in between, the direction depends on where they start.

## 2. Selection read straight off the data

Under the replicator dynamics the log-odds of producers changes at rate β(x), the fitness difference between producers and non-producers. So the change in log-odds over the experiment, plotted against the frequency halfway along the path, is a direct estimate of the selection gradient, with no model (`fq.selection_from_frequencies`).""",
"""core["beta"], core["xm"] = fq.selection_from_frequencies(core.x0, core.x1)
cmap = plt.get_cmap("coolwarm")
fig, ax = plt.subplots(figsize=(7, 4.5))
for s, q in core.groupby("serum"):
    m = q.groupby("x0")[["xm", "beta"]].mean()
    ax.plot(m.xm, m.beta, "o-", ms=3, color=cmap((s - 1) / 9), label=f"{s}%")
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel("producer frequency (midpoint of path)"); ax.set_ylabel("selection on producers\\n(change in log-odds per 5 days)")
ax.legend(title="serum", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(1, 1));""",
"""md:Two things are visible at once.

* **Serum shifts most of the curve up or down.** That is what a change in the cost does: β(x) = (benefit part) − cost. The paper's experimental logic holds.
* **Within each serum level the curve is hump-shaped**: selection on producers peaks at about 25–35% producers at most serum levels and falls at higher frequencies. This is the shape a sigmoid benefit predicts: an extra producer adds most when its group sits on the steep part of the benefit curve.
* **The exception is the 97.7% mixture.** There selection is strongly negative, about −0.5, and almost the same at every serum level.

Where a curve crosses zero, the population is at rest. `fq.rest_points_from_frequencies` finds the crossings of the replicate-mean curve:""",
"""rows = []
for s, q in core.groupby("serum"):
    piv = q.pivot(index="replicate", columns="x0", values="x1")
    rp = fq.rest_points_from_frequencies(piv.columns.values, piv.values)
    rows.append(dict(serum=s, stable=[round(x, 2) for x, st in rp if st],
                     unstable=[round(x, 2) for x, st in rp if not st]))
pd.DataFrame(rows).set_index("serum").T""",
"""md:At 1–7% serum the curve crosses zero from above, at a **stable mixture** that falls as serum rises: about 94%, 91%, 89% and 89% producers at 1–4% serum (between the 85% and 97.7% starts, so only roughly located), then 77% at 5%, 50% at 6% and 29% at 7%. At 4–7% serum it also crosses zero from below at low frequency. That is an **unstable threshold**: below it producers are lost. It rises with serum, from about 12% producers at 4% serum to 25% at 7%. At 7% the two points nearly meet; from 8% on they have gone and producers are lost from any start.

This is the pattern the paper describes and its Fig. 3A–B predict: a stable mixture short of fixation whenever producing has a cost, and, as the cost goes up, a threshold that appears and rises while the mixture falls, until the two meet and vanish.

## 3. Linear or nonlinear?

Fit the selection gradient with a benefit function shared by all serum levels and one cost per serum level (`fq.fit_frequency_change`). The **linear** benefit gives selection that does not depend on frequency (one constant per serum level): the Hardin null model. Group size *n* is unknown; section 4 shows that the fit and the equilibria are the same for any *n* from 3 to 30. We use *n* = 3, which fits as well as any and gives a steep sigmoid with costs that rise with serum. It is too small to be a literal group; sections 4 and 5 show what happens at realistic group sizes.""",
"""n = 3
fits = {k: fq.fit_frequency_change(core.x0, core.x1, core.serum, n=n, kind=k)
        for k in ("linear", "power", "logistic", "double_logistic")}
# benchmark with no benefit model at all: any shape in x, shifted by serum
g = core.groupby("x0").beta.transform("mean"); k_ = core.groupby("serum").beta.transform("mean")
rss_np = float(((core.beta - (g + k_ - core.beta.mean())) ** 2).sum()); m = len(core)
kp = core.x0.nunique() + core.serum.nunique() - 1
aicc_np = m * np.log(rss_np / m) + 2 * kp + 2 * kp * (kp + 1) / (m - kp - 1)
best = min(f.aicc for f in fits.values())
pd.DataFrame([dict(model=kk, parameters=f.n_params, RSS=round(f.rss, 2), dAICc=round(f.aicc - best, 1))
              for kk, f in fits.items()]
             + [dict(model="any shape + serum shift (no model)", parameters=kp, RSS=round(rss_np, 2),
                     dAICc=round(aicc_np - best, 1))])""",
"""md:* The linear model is rejected by about 270 AICc units: selection clearly depends on frequency.
* A power benefit (concave or convex, never S-shaped) does little better.
* A single sigmoid (logistic) halves the residual sum of squares. A double sigmoid converges to the same curve, so its extra parameters only cost AICc.
* An unconstrained shape plus a serum shift (no benefit model) fits better than the sigmoid by about 41 AICc units, so the sigmoid does not capture everything. Nearly half of its remaining misfit is at 97.7% producers (see below).

The single sigmoid, fitted lines against the data, and its benefit curve against the paper's:""",
"""f = fits["logistic"]
print(f.summary())
xs = np.linspace(0.01, 0.99, 300)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
for s, q in core.groupby("serum"):
    col = cmap((s - 1) / 9)
    mm = q.groupby("x0")[["xm", "beta"]].mean()
    ax[0].plot(mm.xm, mm.beta, "o", ms=3, color=col)
    ax[0].plot(xs, f.beta(xs, s), "-", color=col, lw=1)
ax[0].axhline(0, color="k", lw=0.8); ax[0].set_xlabel("producer frequency"); ax[0].set_ylabel("selection on producers")
ax[0].set_title(f"fitted sigmoid, n = {n} (lines), and data (points)", fontsize=9)
i = np.arange(n + 1); j = np.arange(31)
ax[1].plot(i / n, f.benefit(i, n), "o-", ms=4, label=f"sigmoid fitted here (n = {n})")
ax[1].plot(j / 30, make_benefit("logistic", h=0.2, s=10)(j, 30), "--", label="paper: h = 0.2, s = 10, n = 30")
ax[1].set_xlabel("fraction of producers in the group"); ax[1].set_ylabel("benefit b"); ax[1].legend(frameon=False)
plt.tight_layout()""",
"""md:What the single sigmoid predicts at each serum level (c is the cost as a fraction of the maximum benefit), and what the double sigmoid predicts:""",
"""def eq_table(fit):
    rows = []
    for s in sorted(core.serum.unique()):
        eq = [e for e in fit.equilibria(s) if 0 < e.x < 1]
        rows.append(dict(serum=s, c=round(fit.c(s), 3),
                         stable=[round(e.x, 2) for e in eq if e.stable],
                         unstable=[round(e.x, 2) for e in eq if not e.stable]))
    return pd.DataFrame(rows).set_index("serum")
pd.concat({"sigmoid": eq_table(fits["logistic"]), "double sigmoid": eq_table(fits["double_logistic"])}, axis=1)""",
"""md:At 3–6% serum the single sigmoid reproduces the model-free reading: a threshold rising from 2% to 26% producers and a stable mixture falling from 92% to 68%, and nothing at 7% and above (where the two observed points nearly meet). The double sigmoid gives the same rest points.

At 1–2% serum the sigmoid predicts fixation of producers, whereas the data show a stable mixture near 91–94%. The reason is the 97.7% mixture: there the data show selection of about −0.5 at every serum level, while any model in which serum changes only the cost makes selection near fixation track the cost (this fit predicts +0.41 at 1% serum and −0.86 at 10%).

## 4. What the data do not determine: group size, cost and the shape of the benefit

Refit the single sigmoid for a range of group sizes:""",
"""rows = []
for nn in (2, 3, 4, 5, 8, 15, 30):
    fn = fq.fit_frequency_change(core.x0, core.x1, core.serum, n=nn, kind="logistic")
    eq5 = [round(e.x, 2) for e in fn.equilibria(5) if 0 < e.x < 1]
    eq6 = [round(e.x, 2) for e in fn.equilibria(6) if 0 < e.x < 1]
    rows.append(dict(n=nn, dAICc=round(fn.aicc - fits["logistic"].aicc, 1), h=round(fn.params["h"], 2),
                     s=round(fn.params["s"], 2), A=round(fn.A, 1), c_6pct=round(fn.c(6), 3),
                     rest_points_5pct=eq5, rest_points_6pct=eq6))
pd.DataFrame(rows).set_index("n")""",
"""md:For any *n* from 3 to 30 the fit is equally good and the rest points are the same. The benefit curve and the cost behind them are not. At *n* = 3 the fit is a steep sigmoid (*s* ≈ 8), with costs rising from about 0.06 to 0.48 of the maximum benefit between 1% and 10% serum. From *n* = 4 up it drifts to a nearly linear benefit (*s* < 0.75) with a very large scale *A*, and costs pinned near 1/*n* at the edge of the range the fit allows. Only *n* = 2 is clearly worse. As with the growth of mixtures (tutorial 2), these data fix where the rest points are, not the group size or the shape of the benefit that produces them.

A group of 3 is not a realistic group for a growth factor that diffuses through the medium and reaches many neighbours; the paper's illustration used *n* = 30. So how does the steepness of the benefit fare at realistic group sizes? Hold *s* fixed, fit the inflection point *h*, the scale *A* and the costs, and compare (ΔAICc against the best entry of the table):""",
"""lev = sorted(core.serum.unique()); idx = np.searchsorted(lev, core.serum)
def fit_fixed_s(nn, s):
    def resid(v):
        G = dyn.benefit_gradient(core.xm.to_numpy(), make_benefit("logistic", h=v[0], s=s), nn)
        return core.beta - (v[1] * G - v[2:][idx])
    r = min((least_squares(resid, np.r_[h0, 1, np.full(10, 0.3)],
                           bounds=(np.r_[0, 0, [0] * 10], np.r_[1, 1e5, [50] * 10])) for h0 in (0.3, 0.5, 0.7)),
            key=lambda q: q.cost)
    k = 12   # h, A and 10 costs
    return m * np.log(2 * r.cost / m) + 2 * k + 2 * k * (k + 1) / (m - k - 1), r.x
rows = []
for nn in (3, 10, 30, 100):
    for s in (0.5, 2, 4, 8):
        a, v = fit_fixed_s(nn, s)
        rows.append(dict(n=nn, s=s, aicc=a, A=v[1]))
prof = pd.DataFrame(rows)
prof["dAICc"] = (prof.aicc - prof.aicc.min()).round(1)
pd.concat({"dAICc": prof.pivot(index="n", columns="s", values="dAICc"),
           "A": prof.pivot(index="n", columns="s", values="A").round(0)}, axis=1)""",
"""md:* At *n* = 3 any steepness from 2 to 8 fits equally well: three steps do not pin down the curve. The steep sigmoid of section 3 is one of many equivalent ones.
* From *n* = 10 up, with groups formed at random, the best fits are **nearly linear** (*s* ≈ 0.5; the free fits in the table above). A clearly S-shaped benefit (*s* = 4) is worse by about 16 AICc units at *n* = 10 and by 30–37 at *n* = 30–100; *s* = 8 is worse by 150–290.
* The nearly linear fits need a benefit scale *A* in the hundreds to thousands (change in log-odds over 5 days), growing with *n*. Each step of the benefit is then cancelled by the cost to within a few per cent, and the hump in selection is the small remainder.

Neither end works as a literal description. A group of 3 gives plausible sizes for the benefit and the cost but is too small; a realistic group fits only through an enormous benefit almost exactly cancelled by an enormous cost. What the data do fix is the selection gradient: close to a parabola that peaks near half producers and stays at about half its peak at both ends. With random groups of 3, every benefit function gives a parabola; with large groups, the gradient follows the slope of the benefit curve, and the slope of a logistic is a parabola only in its nearly linear limit (steeper ones give a bell shape, with flat tails, that fits worse). The costs here are limited to 50 (the fit's default), and from *n* = 4 up they reach that limit: without it the fits drift towards a still straighter benefit with a still larger scale. Two explanations remain open. One is positive assortment, since the populations were spatially structured (caveat 4; section 5). The other is that the benefit is not sigmoid. These data cannot tell the two apart, so *n* = 3 is best read as an effective group size, not a count of the cells that share IGF-II.

The same results drawn as steps, as in the video (`video/`): the *n* = 3 fit as a staircase (A), each step against the cost at each serum level (B), the steps averaged over random groups with the data in the same units (C), and a realistic group of 30 (D).""",
"""f3 = fits["logistic"]                                    # n = 3
f30 = fq.fit_frequency_change(core.x0, core.x1, core.serum, n=30, kind="logistic")
a4, v4 = fit_fixed_s(30, 4)                              # best S-shaped fit at n = 30
lev = sorted(core.serum.unique())
c3 = {s: f3.c(s) for s in lev}; c30 = [f30.c(s) for s in lev]
b3 = f3.benefit(np.arange(4), 3); st3 = np.diff(b3)
b30 = f30.benefit(np.arange(31), 30); st30 = np.diff(b30)
GREY, ORANGE = "0.6", "C1"

def staircase(ax, bv, **kw):
    for i in range(len(bv)):
        ax.plot([i - 0.5, i + 0.5], [bv[i]] * 2, **kw)
        if i < len(bv) - 1:
            ax.plot([i + 0.5] * 2, [bv[i], bv[i + 1]], **kw)

def logistic_curve(h, s, n):
    l = lambda u: 1 / (1 + np.exp(s * (h - u)))
    u = np.linspace(0, 1, 200)
    return u * n, (l(u) - l(0)) / (l(1) - l(0))

fig, axs = plt.subplots(2, 2, figsize=(13, 9.6))
(a, b), (c, e) = axs

# A: the n = 3 fit as a staircase, with Hardin's equal steps and two cost bars
a.plot(*logistic_curve(f3.params["h"], f3.params["s"], 3), color=GREY, lw=1.2)
staircase(a, np.linspace(0, 1, 4), color=GREY, lw=1.2, ls="--")
staircase(a, b3, color="C0", lw=2.4)
for i, h in enumerate(st3):
    a.annotate("", xy=(i + .5, b3[i + 1]), xytext=(i + .5, b3[i]), arrowprops=dict(arrowstyle="<->", lw=1))
    a.text(i + .5 + (-.07 if i == 1 else .07), (b3[i] + b3[i + 1]) / 2, f"{h:.2f}", va="center",
           ha="right" if i == 1 else "left", fontweight="bold")
for xb, s, col in ((1.58, 1, "#f5b392"), (1.74, 10, ORANGE)):
    a.add_patch(plt.Rectangle((xb, b3[1]), 0.1, c3[s], color=col, lw=0))
    a.text(1.9, b3[1] + c3[s], f"cost at {s}% serum: {c3[s]:.2f}", fontsize=9, va="center")
a.text(-0.4, 0.95, "dashed: Hardin's equal steps (0.33 each)\\ngrey curve: the fitted sigmoid", fontsize=9, va="top")
a.set_xticks(range(4)); a.set_xlim(-.6, 3.6); a.set_ylim(-.03, 1.06)
a.set_xlabel("producers in a group of 3"); a.set_ylabel("benefit to each member (fraction of maximum)")
a.set_title("A. The fitted sigmoid as steps, in an effective group of 3", loc="left")

# B: each step against the cost at each serum level
for i, h in enumerate(st3):
    b.bar(i + 1, h, width=0.62, color="C0", alpha=.85)
    b.text(i + 1, h - .012, f"{h:.2f}", ha="center", va="top", color="white", fontweight="bold")
for s in lev:
    b.plot([0.55, 3.45], [c3[s]] * 2, color=cmap((s - 1) / 9), lw=1.4)
    if s in (1, 2, 3, 4, 7, 10):
        b.text(3.5, c3[s], f"{s}% serum", fontsize=8.5, va="center")
b.set_xticks([1, 2, 3], ["1st producer", "2nd producer", "3rd producer"])
b.set_xlim(.4, 4.05); b.set_ylim(0, .8); b.set_ylabel("step height / cost (fraction of maximum benefit)")
b.set_title("B. Which steps are taller than the cost?", loc="left")
b.text(0.45, .785, "At 1-2% serum every step beats the cost, so the model predicts fixation.\\n"
       "From 3% only the middle step does: a threshold and a stable mixture.", fontsize=9, va="top")

# C: averaging the steps over random groups; the data in the same units
x = np.linspace(0, 1, 300)
for s in lev:
    c.axhline(c3[s], color=cmap((s - 1) / 9), lw=1, alpha=.6)
mm = core.groupby(["serum", "x0"])[["xm", "beta"]].mean().reset_index()
mm["y"] = (mm.beta + mm.serum.map(f3.kappa)) / f3.A
for s, q in mm.groupby("serum"):
    c.scatter(q.xm, q.y, s=30, color=cmap((s - 1) / 9), edgecolor="white", lw=.8, zorder=3,
              label=f"{s}%" if s in (1, 4, 7, 10) else None)
c.plot(x, dyn.benefit_gradient(x, f3.benefit, 3), color="k", lw=2.2, zorder=2)
c.annotate("fitted average step", xy=(.2, dyn.benefit_gradient(np.array([.2]), f3.benefit, 3)[0]), xytext=(.2, .12),
           ha="center", arrowprops=dict(arrowstyle="-", lw=.8))
c.annotate("97.7% start: spread out, because\\nselection there ignores serum", xy=(.962, .12), xytext=(.93, .04),
           ha="right", fontsize=8.5, arrowprops=dict(arrowstyle="-", lw=.8))
c.legend(title="serum (dots: replicate means)", ncol=4, loc="upper left", fontsize=8.5, title_fontsize=8.5, frameon=False)
c.text(.03, .76, "Each dot is selection plus that serum level's fitted cost,\\ndivided by the benefit scale A. "
       "Horizontal lines: the cost\\nat each serum level. Producers gain where the hump is\\nabove the cost line.",
       fontsize=8.5, va="top")
c.set_xlim(0, 1); c.set_ylim(0, .9)
c.set_xlabel("fraction of producers"); c.set_ylabel("average step height (fraction of maximum benefit)")
c.set_title("C. Average the steps over random groups", loc="left")

# D: a random group of 30
e.plot(*logistic_curve(v4[0], 4, 30), color=ORANGE, lw=1.8, ls="--")
staircase(e, b30, color="C0", lw=1.6)
e.set_xticks(range(0, 31, 5)); e.set_xlim(-.8, 30.8); e.set_ylim(-.03, 1.06)
e.set_xlabel("producers in a group of 30"); e.set_ylabel("benefit to each member (fraction of maximum)")
e.set_title("D. Random groups of 30: only a nearly straight benefit fits", loc="left")
e.text(-.3, .97, f"Blue: best fit at n = 30 (AICc {f30.aicc - f3.aicc:+.1f} against n = 3).\\n"
       f"Steps {st30.min():.4f} to {st30.max():.4f}, costs {min(c30):.4f} to {max(c30):.4f}: the cost\\n"
       f"cancels each step to within a few per cent, and the benefit\\n"
       f"scale A = {f30.A:.0f} (against {f3.A:.1f} at n = 3) magnifies the rest.\\n"
       "The costs sit at the fit's upper limit (section 4).", fontsize=9, va="top")
e.text(30.3, .34, f"Orange: best S-shaped fit\\nat n = 30 (s = 4),\\nworse by {a4 - prof.aicc.min():.0f} AICc units.\\n"
       "With positive assortment,\\na steep S fits (section 5).", fontsize=9, ha="right", va="top")
for ax in axs.ravel():
    ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(h_pad=2.2, w_pad=2.5)""",
"""md:## 5. Positive assortment

The cells grew as monolayers (caveat 4), so a producer's neighbours are probably more often producers than random mixing would give: **positive assortment**. `fq.fit_frequency_change(..., rho=)` adds it. Each group draws its own producer fraction from a beta distribution with mean *x*, so group-mates share a type more often than chance would give; *ρ* is the relatedness (*ρ* = 0: random groups). Group compositions are then beta-binomial instead of binomial (`fq.assorted_gradient`).

Assortment does two things:

* **It gives producers more of their own benefit.** With a straight benefit this is all it does: selection becomes the constant (1 + *ρ*(*n* − 1))/*n* times the benefit scale, minus the cost (Hamilton's rule). Producers then win or lose at every frequency, with no threshold and no stable mixture. So assortment cannot replace a curved benefit in explaining Fig. 3C.
* **It makes group compositions vary more.** Some groups are mostly producers and others mostly non-producers, whatever the population frequency. Averaged over that wider spread, a steep sigmoid gives the broad hump in selection that, in random groups of 30, only a nearly straight benefit gives.

Section 4 found that a realistic group without assortment fits only with an enormous benefit nearly cancelled by an enormous cost. So compare the models both with the default limits (cost up to 50, benefit scale up to 10,000, both as change in log-odds per 5 days) and with limits of plausible size (cost up to 5, scale up to 10; the *n* = 3 fit has costs of 0.2–1.4 and a scale of 3). ΔAICc is against the *n* = 3 fit of section 3:""",
"""starts = [[0.5, s] for s in (1.0, 4.0, 15.0)]
plaus = dict(kappa_max=5.0, A_max=10.0)
rows, af = [], {}
for label, kw in [("n = 3, random groups", dict(n=3)),
                  ("n = 30, random groups", dict(n=30)),
                  ("n = 30, random groups, plausible limits", dict(n=30, **plaus)),
                  ("n = 30, assortment, plausible limits", dict(n=30, rho=None, **plaus)),
                  ("n = 30, assortment, cost up to 10, scale up to 20", dict(n=30, rho=None, kappa_max=10.0, A_max=20.0))]:
    fr = fq.fit_frequency_change(core.x0, core.x1, core.serum, kind="logistic", starts=starts, **kw)
    kap = np.array(list(fr.kappa.values()))
    rows.append(dict(model=label, parameters=fr.n_params, dAICc=round(fr.aicc - fits["logistic"].aicc, 1),
                     s=round(fr.params["s"], 2), rho=round(fr.rho, 2), A=round(fr.A, 1),
                     cost=f"{kap.min():.2f}-{kap.max():.2f}",
                     rest_points_5pct=[round(e.x, 2) for e in fr.equilibria(5) if 0 < e.x < 1]))
    af[label] = fr
pd.DataFrame(rows).set_index("model")""",
"""md:Random groups of 30 with the same plausible limits, with the steepness of the benefit held fixed. "Peak" is the highest point of the benefit part of selection (*A* times the average step), and "ends" its values at 0% and 100% producers, in change of log-odds per 5 days:""",
"""def fit_fixed_s_limits(nn, s, kappa_max=5.0, A_max=10.0):
    def resid(v):
        G = dyn.benefit_gradient(core.xm.to_numpy(), make_benefit("logistic", h=v[0], s=s), nn)
        return core.beta - (v[1] * G - v[2:][idx])
    r = min((least_squares(resid, np.r_[h0, 5.0, np.full(10, 0.3)],
                           bounds=(np.r_[0, 0, [0] * 10], np.r_[1, A_max, [kappa_max] * 10])) for h0 in (0.3, 0.5, 0.7)),
            key=lambda q: q.cost)
    k = 12   # h, A and 10 costs
    return m * np.log(2 * r.cost / m) + 2 * k + 2 * k * (k + 1) / (m - k - 1), r.x
x01 = np.linspace(0, 1, 301)
rows = []
for s in (3.0, 6.6, 10.0, 20.0, 40.0):
    a, v = fit_fixed_s_limits(30, s)
    b_s = make_benefit("logistic", h=v[0], s=s)
    G = v[1] * dyn.benefit_gradient(x01, b_s, 30)
    k5 = v[2 + lev.index(5)]
    rows.append(dict(s=s, dAICc=round(a - fits["logistic"].aicc), A=round(v[1], 1), peak=round(G.max(), 2),
                     ends=f"{G[0]:.2f} / {G[-1]:.2f}",
                     rest_points_5pct=[round(e.x, 2) for e in dyn.equilibria_of(
                         lambda z: v[1] * dyn.benefit_gradient(z, b_s, 30) - k5) if 0 < e.x < 1]))
pd.DataFrame(rows).set_index("s")""",
"""md:In the plausible fit with assortment, switch assortment off while keeping its benefit curve and its costs:""",
"""fa = af["n = 30, assortment, plausible limits"]
rows = []
for s in lev:
    row = {"serum": s}
    for lab, r_ in (("with", fa.rho), ("without", 0.0)):
        g = lambda z: fa.A * fq.assorted_gradient(z, fa.benefit, 30, r_) - fa.kappa[s]
        row[f"max selection, {lab}"] = round(g(xs).max(), 2)
        row[f"rest points, {lab}"] = [round(e.x, 2) for e in dyn.equilibria_of(g) if 0 < e.x < 1]
    rows.append(row)
print(f"assortment rho = {fa.rho:.2f}, s = {fa.params['s']:.2f}, h = {fa.params['h']:.2f}, A = {fa.A:.1f}")
pd.DataFrame(rows).set_index("serum")""",
"""md:The fitted benefit, selection with assortment on and off at three serum levels, and the size of the benefit. In the model a pure producer culture out-grows a pure non-producer culture by *A* minus the cost over the 5 days (panel C, in e-folds of growth): a quantity that monoculture growth data could check.""",
"""fr30 = af["n = 30, random groups"]
fig, (a, b, cc) = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw=dict(width_ratios=[1.1, 1.1, 0.65]))
staircase(a, fr30.benefit(np.arange(31), 30), color="0.6", lw=1.2, ls="--")
staircase(a, fa.benefit(np.arange(31), 30), color="C0", lw=1.8)
a.text(30, 0.03, f"blue: with assortment (rho = {fa.rho:.2f}), s = {fa.params['s']:.1f}, A = {fa.A:.0f}\\n"
       f"dashed: random groups (section 4), s = {fr30.params['s']:.2f}, A = {fr30.A:,.0f}", fontsize=9,
       ha="right", va="bottom")
a.set_xticks(range(0, 31, 5)); a.set_xlim(-.8, 30.8); a.set_ylim(-.03, 1.06)
a.set_xlabel("producers in a group of 30"); a.set_ylabel("benefit to each member (fraction of maximum;\\ntimes A for e-folds of growth in 5 days)")
a.set_title("A. The fitted benefit in groups of 30", loc="left")
for s in (1, 5, 10):
    col = cmap((s - 1) / 9)
    q = mm[mm.serum == s]
    b.plot(q.xm, q.beta, "o", ms=4, color=col)
    b.plot(xs, fa.A * fq.assorted_gradient(xs, fa.benefit, 30, fa.rho) - fa.kappa[s], "-", color=col, lw=1.8,
           label=f"{s}% serum")
    b.plot(xs, fa.A * fq.assorted_gradient(xs, fa.benefit, 30, 0.0) - fa.kappa[s], "--", color=col, lw=1.2)
b.axhline(0, color="k", lw=0.8)
b.text(0.5, -2.6, "dashed: assortment switched off,\\nsame benefit and costs", ha="center", fontsize=9)
b.set_xlim(0, 1); b.set_xlabel("producer frequency")
b.set_ylabel("selection on producers\\n(change in log-odds per 5 days)")
b.set_title("B. Selection with assortment (solid) and without (dashed)", loc="left")
b.legend(frameon=False, fontsize=9, loc="center right")
# C: pure producer culture against pure non-producer culture, A - cost (e-folds over 5 days), over the serum levels
cands = [("random\\ngroups\\nof 3", fits["logistic"]), ("groups of\\n30 with\\nassortment", fa), ("random\\ngroups\\nof 30", fr30)]
for i, (lab, fr) in enumerate(cands):
    gap = fr.A - np.array(list(fr.kappa.values()))
    cc.plot([i, i], [gap.min(), gap.max()], color="C0", lw=3)
    cc.plot(i, np.sqrt(gap.min() * gap.max()), "o", ms=8, color="C0")
    cc.text(i, gap.max() * 1.3, f"{gap.min():,.1f}-{gap.max():,.1f}" if gap.max() < 100 else f"{gap.min():,.0f}",
            fontsize=8.5, ha="center", va="bottom")
cc.set_yscale("log"); cc.set_ylim(0.8, 8000); cc.set_xlim(-0.6, 2.6)
cc.set_xticks(range(3), [lab for lab, _ in cands], fontsize=8.5)
cc.axhline(3.5, color="k", lw=0.8, ls=":")
cc.text(1.3, 3.2, "most growth in 5 days\\nat one doubling a day", fontsize=8, va="top")
cc.set_ylabel("difference in 5-day growth (e-folds),\\npure producer vs pure non-producer culture")
cc.set_title("C. Size of the benefit", loc="left")
for ax in (a, b, cc):
    ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()""",
"""md:* **With plausible sizes, random groups of 30 fail.** They fit worse than no frequency dependence at all (ΔAICc 278, against 270 for the linear model). With the default limits they fit only through the enormous benefit and cost of section 4. The failure is not a lack of curvature: the best plausible random-group fit is already steep (*s* ≈ 6.6, like the *n* = 3 fit), and steeper curves fit worse (second table: fixing *s* at 10, 20 or 40 gives ΔAICc 330 to 505), because they narrow the hump in selection to a spike that falls to zero at both ends. Every fixed steepness still gives a threshold and a stable mixture at 5% serum; what fails is the size and shape of selection. The trouble is that in random groups of 30 each extra producer returns only about a thirtieth of its step to itself, so with a benefit of plausible size producers get too little back to match the selection the data show.
* **Assortment rescues them.** With *ρ* ≈ 0.45 and a steep sigmoid (*s* ≈ 6.3), a group of 30 fits within 4.6 AICc units of the *n* = 3 fit, about 2 of them the penalty for the extra parameter, with the same rest points. Allowing costs up to 10 gives *ρ* ≈ 0.54 and ΔAICc 3.2.
* **Switching assortment off makes producers lose everywhere.** With the same benefit curve and costs, selection on producers is −3.3 to −4.5 at every frequency and serum level. With assortment, it peaks at +1.05 at 1% serum and falls with serum; the curved benefit then gives a threshold and a stable mixture at 3–6% serum (0.17 and 0.77 at 5%), fixation at 1–2% and loss from 7%.

So if the effective group is closer to 30 than to 3, these data say that **assortment is what keeps the producers, and the curved benefit is what makes them coexist** with non-producers. Each is needed for a different reason:

* **Assortment keeps producers around.** Producers' group-mates are more often producers, so producers get back enough of their own benefit to overcome the cost.
* **Assortment alone would send producers to fixation** (or, at higher cost, to extinction): with a straight benefit, its bonus is the same at every frequency. The fit shows this regime at 1–2% serum, where producers go to fixation.
* **The curved benefit lets rare non-producers invade.** At the top of the sigmoid, when most group-mates already produce, one more producer adds little (diminishing returns). A rare non-producer then saves the cost and loses almost nothing, so non-producers increase, giving the stable mixture. At the bottom of the sigmoid the opposite holds (increasing returns): a rare producer adds little, so producers below the threshold are lost.

If it is closer to 3, a curved benefit does both and no assortment is needed. The data alone cannot choose; how far IGF-II acts, and how patchy the monolayers were, would.

Three cautions. The costs sit at their upper limit in both assortment fits, so the limits partly set where the fit lands, and *ρ* is only roughly located (about 0.45–0.55). The direct bonus that assortment gives producers is absorbed into the costs, so its size is fixed only by those limits. And "switching assortment off" holds the fitted benefit and costs fixed; it is a statement about the model, not an experiment.

## 6. The paper's illustrative curve

The paper illustrated Fig. 3 with a sigmoid of h = 0.2, s = 10, n = 30. It was an illustration, not a fit. Holding that shape and fitting only its scale and the costs:""",
"""G = dyn.benefit_gradient(core.xm.to_numpy(), make_benefit("logistic", h=0.2, s=10), 30)
r = least_squares(lambda v: core.beta - (v[0] * G - v[1:][idx]), np.r_[1, np.full(10, 0.3)],
                  bounds=(np.r_[0, [0] * 10], np.r_[1e4, [50] * 10]))
kp = 11; aicc_pub = m * np.log(2 * r.cost / m) + 2 * kp + 2 * kp * (kp + 1) / (m - kp - 1)
print(f"dAICc vs the best fit = {aicc_pub - best:.0f}; vs linear = {aicc_pub - fits['linear'].aicc:.0f}")
print("peak of its benefit gradient at x =", round(xs[np.argmax(dyn.benefit_gradient(xs, make_benefit('logistic', h=0.2, s=10), 30))], 2))""",
"""md:That curve fits worse than no frequency dependence. Its benefit gradient peaks at lower producer frequencies and is narrower than the hump in the data. The paper's qualitative predictions hold; this particular curve does not describe the data, which is unsurprising for a curve that was never fitted.

## 7. How sure are we?

Resample whole replicate experiments (200 bootstrap samples of the 4 experiments) and refit the single sigmoid:""",
"""rng = np.random.default_rng(1)
start = [[f.params["h"], f.params["s"]]]
out = {s: [] for s in (4, 5, 6, 7)}
for _ in range(200):
    bd = pd.concat([core[core.replicate == r_] for r_ in rng.integers(1, 5, 4)])
    fb = fq.fit_frequency_change(bd.x0, bd.x1, bd.serum, n=n, kind="logistic", starts=start)
    for s in out:
        eq = [e for e in fb.equilibria(s) if 0 < e.x < 1]
        out[s].append((next((e.x for e in eq if not e.stable), np.nan), next((e.x for e in eq if e.stable), np.nan)))
for s, v in out.items():
    v = np.array(v); ok = ~np.isnan(v[:, 1])
    txt = (f"threshold {np.nanpercentile(v[:, 0], [5, 95]).round(2)}, stable mixture {np.nanpercentile(v[:, 1], [5, 95]).round(2)}"
           if ok.any() else "")
    print(f"{s}% serum: threshold and mixture in {ok.mean():.0%} of samples  {txt}")""",
"""md:Within this model the rest points are tightly determined. With only four experiments, though, the bootstrap sees little of the variation between experiments, so these intervals are lower bounds. The larger uncertainty is the choice of model (section 3) and the questions below.

## Caveats and open questions

1. **Selection near fixation does not respond to serum.** From 97.7% producers, the producers fall to about 96.4% at every serum level (selection about −0.5), and these are ordinary measurements (Marco Archetti). A cost that changes with serum cannot produce that, so the fits miss the stable mixture the data show at 1–2% serum. What makes non-producers gain at that frequency whatever the serum is an open question.
2. **The 1.7% producer mixture is left out.** Near 0% producers (0.01–0.7% after 5 days above 1% serum, three readings just below 0%) the log-odds are dominated by measurement error.
3. **The cell lines are not isogenic** (Marco Archetti). The +/+ and −/− lines differ in much more than the *Igf2* gene, so they are not strictly producers and non-producers of an otherwise identical genotype. Today such lines would be made with CRISPR, which was not available then. Growth differences unrelated to IGF-II end up in the fitted costs, and in the fitted benefit if they depend on frequency.
4. **The populations were spatially structured** (Marco Archetti). The cells grew as monolayers, whereas the main fits assume groups formed at random. In a monolayer a cell's neighbours are probably more often its own kind (positive assortment). Section 5 adds assortment: for a realistic group of 30, with a benefit and costs of plausible size, it is needed. Whether the monolayers were patchy enough is an open question.
5. **The + IGF-II panel** (5% serum with exogenous IGF-II) of Fig. 3C is not in these data.
6. **Independence.** The AICc treats all 400 mixtures as independent, but mixtures from the same experiment share conditions, so the AICc differences are overstated. The rejection of the linear model is large enough to survive that; the smaller differences may not.
7. **The midpoint approximation.** The fit equates the change in log-odds over 5 days with β at the midpoint of the path. Tests on simulated competitions recover the equilibria to within a few per cent.""",
])

# ---------------------------------------------------------------- 08
nb8 = nb([
"""md:# 8. MacLean et al. (2010): the same workflow on a second yeast dataset

Notebook 3 fitted the nonlinear public goods game to Gore et al.'s (2009) yeast data. This notebook applies the same workflow to a second experiment on the same system: MacLean, Fuentes-Hernandez, Greig, Hurst & Gudelj (2010, *PLoS Biol* 8:e1000486), with *Saccharomyces cerevisiae* that secrete invertase (SUC2, producers) and an isogenic knockout that does not (suc2, non-producers), growing on sucrose. **Python only** for now; R and Mathematica versions are still to do.

The data are of the two kinds the package was built for:

1. **yield** of mixtures (final titre after the sucrose is used up) against producer frequency, which estimates mean fitness (`fit_mean_fitness`); it peaks at an intermediate frequency (their Fig. 1);
2. **relative fitness** of producers, the ratio W<sub>C</sub>/W<sub>D</sub> (`fit_relative_fitness`); it falls with producer frequency, so the two types coexist (their Fig. 2).

The workflow, as in notebooks 2, 3 and 5:

* **data**: extract the published figures (section 0);
* **linear null vs nonlinear**: fit both kinds of data with the linear (N-person Prisoner's Dilemma) benefit and with nonlinear ones (sections 1 and 2);
* **what is identifiable**: which of the stable mixture, the group size n and the cost c the data pin down (sections 1 and 2);
* **consistency checks**: fit both datasets with one model, and apply exact bounds from `nlpgg.theory` (sections 3 and 4); then ask what benefit shape the data need (section 5);
* **comparison** with notebook 3 (section 6).""",
SETUP + """
import pandas as pd
from scipy.stats import chi2 as chi2dist
from nlpgg import maclean2010 as M, theory as T
import warnings; warnings.filterwarnings("ignore", category=RuntimeWarning)""",
"""md:## 0. Data

Five series, all extracted from the PDFs (`dev/extract_maclean2010.py`; details in `data/README.md`):

* `maclean2010_fig1_titre.csv`: yield against initial producer frequency on 2% sucrose agar, log<sub>10</sub>(titre) divided by the largest log<sub>10</sub>(titre) in each set-up, mean ± s.e.m. of 9 replicates (Fig. 1, a raster image, so read from the pixels; precision about 0.0002);
* `maclean2010_fig2_relative_fitness.csv`: relative fitness of producers (ratio of doublings, measured by qPCR) at 20 to 80% producers, for two treatments on 2% sucrose agar: *mixed* (every inoculum spot the same mixture; well mixed, high m) and *structured* (each spot pure SUC2 or pure suc2; poorly mixed, low m); mean ± s.e.m. of 3 replicates (Fig. 2, raster; precision about 0.001);
* `maclean2010_si_titre.csv`: log<sub>10</sub>(titre) at 0.01% and 0.1% sucrose on agar and at 2% in shaken liquid (Supplementary Figs. 3a, 3b and 4 of Text S1, vector graphics; the type of error bar is not stated).""",
"""d = M.load()
f1, f2, si = d["fig1"], d["fig2"], d["si"]
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
ax[0].errorbar(f1.x, f1.w_mean, f1.se, fmt="o-", capsize=3)
ax[0].set_title("Fig. 1: yield, 2% sucrose agar"); ax[0].set_ylabel("log titre / max log titre")
for trt, q in f2.groupby("treatment"):
    ax[1].errorbar(q.x, q.rel_fitness, q.se, fmt="o-", capsize=3, label=trt)
ax[1].axhline(1, color="grey", lw=0.8); ax[1].legend(frameon=False)
ax[1].set_title("Fig. 2: relative fitness of producers"); ax[1].set_ylabel("producer / non-producer")
for (suc, cul), q in si.groupby(["sucrose_pct", "culture"]):
    ax[2].errorbar(q.x, q.log10_titre - q.log10_titre.mean(), q.se, fmt="o-", capsize=3,
                   label=f"{suc:g}% sucrose, {cul}")
ax[2].set_title("SI: yield (centred)"); ax[2].set_ylabel("log10 titre - mean"); ax[2].legend(frameon=False, fontsize=8)
for a in ax: a.set_xlabel("initial producer frequency x")
plt.tight_layout()""",
"""md:## 1. Yield of mixtures: the linear null model

Yield is fitted as mean fitness, w(x) = w<sub>0</sub> + A [Σ<sub>j</sub> p<sub>j,n</sub>(x) b(j) − c x] (`fit_mean_fitness`). Fitness here is doublings: log titre is the log of the inoculum plus the number of doublings, so log titre is affine in mean fitness (treating the log of the mean as the mean of the logs, which is close because the two types differ by less than 15%).

With a **linear** benefit the mean fitness is a straight line in x, so any curvature rejects it. The table gives AIC (n = 10; the ranking hardly changes with n) and, because the data are means with error bars, the χ² of the linear fit against its 4 degrees of freedom. `min c` is the smallest cost that any non-decreasing benefit allows (section 4).""",
"""def chi2_yield(f, x, y, se):
    p = f.params
    pred = p["w0"] + p["A"] * dyn.mean_fitness(x, f.benefit, f.n, p["c"])
    return float((((y - pred) / se) ** 2).sum())

sets = {"Fig. 1: 2% sucrose, agar": (f1.x, f1.w_mean, f1.se)}
for (suc, cul), q in si.groupby(["sucrose_pct", "culture"]):
    sets[f"SI: {suc:g}% sucrose, {cul}"] = (q.x, q.log10_titre, q.se)
rows = []
for name, (x, y, se) in sets.items():
    x, y, se = (np.asarray(v, float) for v in (x, y, se))
    fits = {k: T.multistart(nlpgg.fit_mean_fitness, x, y, n=10, kind=k) for k in ("linear", "power", "logistic")}
    chi_lin = chi2_yield(fits["linear"], x, y, se)
    rows.append({"data": name, **{f"AIC {k}": round(f.aic, 1) for k, f in fits.items()},
                 "chi2 linear (4 df)": round(chi_lin, 1), "p linear": f"{chi2dist.sf(chi_lin, 4):.1g}",
                 "min c": round(T.min_cost_from_yield(x, y), 2)})
pd.DataFrame(rows)""",
"""md:* On agar the linear null is rejected at all three sucrose levels: a hump at 2% (Fig. 1) and 0.1%, and a convex rise with no hump at 0.01% (as the authors predicted for low sucrose, where yeast use glucose efficiently).
* In shaken liquid the yield does not change with producer frequency at all (χ² = 1 on 4 df): there is no signal for any model to explain, so no benefit shape can be inferred. (Its `min c` of 1 comes only from noise around a flat line.)

So far this supports a nonlinear benefit. But the hump in Fig. 1 needs something else as well. A fit to yield alone wants a cost close to the whole benefit. With the cost fixed at smaller values the hump cannot be reproduced (χ² of 24 to 64 on about 3 df); when the cost is high enough to reproduce it (c = 0.9), producers either die out or persist at 5% or less, far below the 37 to 46% of Fig. 2.""",
"""x1, y1, s1 = f1.x.to_numpy(), f1.w_mean.to_numpy(), f1.se.to_numpy()
rows = []
for n in (3, 10, 30):
    for c in (0.05, 0.15, 0.3, 0.6, 0.9):
        f = T.multistart(nlpgg.fit_mean_fitness, x1, y1, n=n, kind="logistic", c=c)
        st = [round(e.x, 3) for e in f.equilibria() if e.stable and 0 < e.x < 1]
        rows.append(dict(n=n, c=c, chi2=round(chi2_yield(f, x1, y1, s1), 1),
                         stable_mixture=st or "none", outcome=T.CASES[T.classify_outcome(f.benefit, n, c)]))
pd.DataFrame(rows)""",
"""md:## 2. Relative fitness of producers

If each type's fitness is w<sub>0</sub> + A W(x), relative fitness is

r(x) = (k + W<sub>C</sub>(x)) / (k + W<sub>D</sub>(x)), &nbsp;&nbsp; k = w<sub>0</sub>/A,

where k is the fitness of a pure non-producer population in units of the full benefit (`fit_relative_fitness`). r crosses 1 exactly where β(x) = W<sub>C</sub> − W<sub>D</sub> = 0, the interior rest point, whatever k is.

With a **linear** benefit β = 1/n − c is constant, so r − 1 never changes sign: the linear null cannot produce the stable mixture in Fig. 2, and it is rejected for any n.""",
"""def fit_rel(x, r, n, kind):
    starts = ([dict(k=k) for k in (0.01, 0.3, 3)] if kind == "linear" else
              [dict(k=k, h=h, s=s, c=c) for k in (0.01, 0.3, 3) for h in (0.1, 0.5)
               for s in (3, 30) for c in (0.1, 0.5)])
    return min((nlpgg.fit_relative_fitness(x, r, n, kind=kind, x0=st) for st in starts), key=lambda f: f.rss)

rows = []
for trt, q in f2.groupby("treatment"):
    x, r = q.x.to_numpy(), q.rel_fitness.to_numpy()
    for n in (2, 5, 10, 30):
        lin, lgt = fit_rel(x, r, n, "linear"), fit_rel(x, r, n, "logistic")
        st = [round(e.x, 3) for e in lgt.equilibria() if e.stable and 0 < e.x < 1]
        rows.append(dict(treatment=trt, n=n, AIC_linear=round(lin.aic, 1), AIC_logistic=round(lgt.aic, 1),
                         k=round(lgt.params["k"], 3), c=round(lgt.c, 3), stable_mixture=st))
pd.DataFrame(rows)""",
"""md:What Fig. 2 identifies:

* **the stable mixture**: about 0.37 (mixed) and 0.44 to 0.46 (structured) at every n, close to the authors' own 0.38 and 0.46, because it is simply where the data cross 1;
* **not n or c**: both move freely with n. With four points per treatment the logistic fits some of them exactly (AIC near −240), so its AIC says nothing there; the case against the linear null is the crossing of 1, not the AIC.

The fitted k is the warning sign: it is 0 in half of the fits and at most 1.5 in the others. The reason is a bound that holds for every non-decreasing benefit: β ≥ −c, so

r(x) ≥ 1 − c / (k + W<sub>D</sub>(x)),

that is, producers can trail non-producers by no more than the cost. The paper measured both quantities that fix k and c independently. Pure producers grow 0.56 doublings per hour on sucrose agar, pure non-producers 0.46, so k = (1 − c)/(0.56/0.46 − 1) ≈ 4.6 (1 − c). In a glucose chemostat, where only the cost acts, non-producers were 4% fitter; if the cost is the same share of growth on sucrose, c ≈ 0.15 and k ≈ 3.9.""",
"""c_m = M.cost_from_chemostat(); k_m = M.baseline_from_growth_rates(c_m)
print(f"independent estimates: c = {c_m:.3f}, k = {k_m:.2f}")
print(f"floor on relative fitness at any x, any n: {M.relative_fitness_floor(0.8, 2, c_m, k_m):.3f}")
print("observed at x = 0.8:", dict(zip(f2[f2.x == 0.8].treatment, f2[f2.x == 0.8].rel_fitness)))
rows = []
for trt in ("mixed", "structured"):
    for n in (2, 3, 5, 10, 30):
        f = M.fit_joint(n, "logistic", trt, use_fig1=False, k_from_growth_rates=True)
        rows.append(dict(treatment=trt, n=n, chi2=round(f.chi2, 1), c=round(f.c, 2), k=round(f.k, 2),
                         cost_share_of_growth=round(f.c / f.k, 2)))
pd.DataFrame(rows)""",
"""md:With the baseline tied to the measured growth rates, Fig. 2 can only be fitted with groups of two (χ² of 1 to 2.5, against 20 to 48 at n = 3), and with a cost of 0.5 to 0.6 of the full benefit: 23 to 31% of the non-producers' growth, 6 to 8 times the 4% measured in the chemostat. At 80% producers, non-producers outgrow producers by 8% (structured) and 14% (mixed); a 4% cost allows at most about 4%.

## 3. Both measurements at once

Fit Fig. 1 and Fig. 2 together with one benefit, one cost and one k, weighting by the published standard errors (`maclean2010.fit_joint`). The minimised sum is then a χ² to compare with its degrees of freedom. `monotone` is *any* non-decreasing benefit with b(0) = 0 and b(n) = 1 (n − 1 free values), so for small n it is the most flexible benefit the primer's model allows.""",
"""rows = []
for trt in ("mixed", "structured"):
    for kind, ns in [("monotone", (2, 3, 4, 5)), ("logistic", (10, 30)), ("power", (10, 30, 100))]:
        for n in ns:
            f = M.fit_joint(n, kind, trt)
            st = [round(e.x, 3) for e in f.equilibria() if e.stable and 0 < e.x < 1]
            rows.append(dict(treatment=trt, benefit=kind, n=n, chi2_fig1=round(f.chi2_fig1, 1),
                             chi2_fig2=round(f.chi2_fig2, 1), dof=f.dof, p=f"{f.p_value:.1g}",
                             stable_mixture=st))
pd.DataFrame(rows)""",
"""md:Every benefit tried fails (p < 10<sup>-9</sup>): any non-decreasing benefit for n = 2 to 5, and the logistic and power families for larger groups. For the non-decreasing benefits almost all of the misfit is in Fig. 1. Each dataset can be fitted on its own; they cannot be fitted together. The next section shows that this holds for every non-decreasing benefit at every group size.

## 4. Why: two bounds that hold for any group size

Two exact results (`nlpgg.theory`) need no fitting at all:

* **Yield needs a large cost.** Mean fitness is B<sub>n</sub>[b](x) − c x, and the Bernstein polynomial of a non-decreasing b never decreases, so yield can fall by at most c per unit of x, while the pure populations differ by 1 − c. In Fig. 1 the drop D from 40% to 100% producers (0.045) is seven times the difference Δ between the pure populations (0.006), which needs c ≥ D / (D + 0.6 Δ) ≈ 0.92; the steepest pair of points (80% to 100%) needs c ≥ 0.94 (`min_cost_from_yield`).
* **A stable mixture needs a small cost.** At a rest point x*, c = Σ p<sub>i,n−1</sub>(x*) Δb<sub>i</sub>, a weighted mean of binomial probabilities, so c ≤ max(x*, 1 − x*) for every n (`max_cost_at_rest_point`): at most 0.63 for x* = 0.37 and 0.54 for x* = 0.46.

Resampling the Fig. 1 means within their standard errors shows how firm the first bound is:""",
"""rng = np.random.default_rng(1)
draws = np.array([T.min_cost_from_yield(f1.x, rng.normal(f1.w_mean, f1.se)) for _ in range(4000)])
print(f"min c from Fig. 1: {T.min_cost_from_yield(f1.x, f1.w_mean):.2f} "
      f"(resampled: median {np.median(draws):.2f}, 5th percentile {np.percentile(draws, 5):.2f})")
for x_star in (0.37, 0.46):
    print(f"stable mixture at {x_star}: c <= {T.max_cost_at_rest_point(x_star):.2f}; "
          f"share of draws that need more: {np.mean(draws > T.max_cost_at_rest_point(x_star)):.4f}")
plt.hist(draws, bins=60, color="grey")
for x_star in (0.37, 0.46):
    plt.axvline(T.max_cost_at_rest_point(x_star), color="C3", ls="--")
plt.xlabel("smallest cost allowed by the Fig. 1 yields"); plt.ylabel("draws")
plt.title("dashed: largest cost allowing a stable mixture at 0.37 or 0.46");""",
"""md:The two bounds do not overlap. With a constant cost and a benefit that never decreases, a yield that falls this steeply when producers are common and a stable mixture near one half are incompatible, whatever the group size. (At 0.1% sucrose the same bound is only c ≥ 0.37; no relative fitness data exist there.)

## 5. What does fit: a benefit that falls when producers dominate

Drop the requirement that b increase (`kind="free"`: b(1), ..., b(n−1) free, with b(0) = 0 and b(n) = 1):""",
"""rows, best = [], {}
for trt in ("mixed", "structured"):
    for n in (2, 3, 4):
        f = M.fit_joint(n, "free", trt)
        best[(trt, n)] = f
        st = [round(e.x, 3) for e in f.equilibria() if e.stable and 0 < e.x < 1]
        bv = f.benefit_values
        rows.append(dict(treatment=trt, n=n, chi2=round(f.chi2, 1), dof=f.dof, p=round(f.p_value, 2),
                         stable_mixture=st, b=np.round(bv, 2),
                         loss_all_producer_groups=round((bv.max() - bv[-1]) / f.k, 2),
                         cost_share_of_growth=round(f.c / f.k, 3)))
pd.DataFrame(rows)""",
"""fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
xs = np.linspace(0, 1, 201)
q = f2[f2.treatment == "mixed"]
ax[0].errorbar(f1.x, f1.w_mean, f1.se, fmt="ko", capsize=3)
ax[1].errorbar(q.x, q.rel_fitness, q.se, fmt="ko", capsize=3)
for lab, f in [("any non-decreasing b, n = 3", M.fit_joint(3, "monotone", "mixed")),
               ("free b, n = 3", best[("mixed", 3)])]:
    p = f.params
    ax[0].plot(xs, p["a"] + p["B"] * (p["k"] + dyn.mean_fitness(xs, f.benefit, f.n, p["c"])), label=lab)
    ax[1].plot(xs[5:-5], nlpgg.relative_fitness(xs[5:-5], f.benefit, f.n, p["c"], p["k"]), label=lab)
ax[0].set_ylabel("Fig. 1 yield"); ax[1].set_ylabel("Fig. 2 relative fitness (mixed)")
ax[1].axhline(1, color="grey", lw=0.8)
for a in ax: a.set_xlabel("producer frequency x"); a.legend(frameon=False, fontsize=8)
plt.tight_layout()""",
"""md:A benefit that peaks in mixed groups fits both datasets (p = 0.14 to 0.74). The individual values of b(i) are not identified (several sit at the bound of 10), but every fit agrees that groups made only of producers get much less benefit than the best mixed groups, a loss of 13 to 44% of the non-producers' baseline growth (`loss_all_producer_groups`). The stable mixture stays at 0.35 to 0.42 (mixed) and 0.46 to 0.48 (structured). And the cost these fits need is small: 4 to 7% of baseline growth in the mixed treatment, close to the 4% measured in the chemostat, and under 2% in the structured one (`cost_share_of_growth`).

This is the authors' own explanation in public-goods language. A benefit that falls when producers are common is what their mechanism produces (glucose wasted when it is abundant, invertase made after the sucrose is gone); equivalently, the cost of producing rises with producer frequency. In their two-player notation it is S + T > 2R. It lies outside the family the primer treats (constant cost, non-decreasing benefit), and these are the first data in this repository to need it.

One statement in the paper does not hold in general. Citing Gore et al.'s snowdrift model, they write that the games predicting polymorphism also predict the highest population fitness when cheats are absent. In the nonlinear game with a non-decreasing benefit, yield can peak at an intermediate mixture whenever the cost exceeds the slope of the benefit near full production (section 1 reproduces their Fig. 1 that way, with a high cost). What that game cannot do is combine a yield decline this steep with a stable mixture near 0.4 (section 4).

## 6. Comparison with Gore et al. (2009)

| | Gore et al. 2009 (notebook 3) | MacLean et al. 2010 (this notebook) |
|---|---|---|
| culture | shaken liquid | agar (and shaken liquid in the SI) |
| measurement | equilibrium frequency vs cost | yield and relative fitness vs frequency |
| linear benefit | rejected | rejected (yield on agar; relative fitness for any n) |
| benefit shape | concave, non-decreasing, n ≈ 100 | must fall when producers dominate; n not identified |
| measured cost vs cost acting in competition | competition needs about 1/7 of the measured histidine cost | 6 to 8 times the chemostat cost if the benefit never decreases; about the chemostat cost (well mixed) if it can fall |

In shaken liquid MacLean et al. saw no effect of producer frequency on yield at all, whereas Gore et al. saw strong frequency dependence of growth in liquid; the conditions differ (sucrose concentration, strains, how growth was measured), so the two are not in direct conflict. In Gore et al. a cost measured in a separate assay did not carry over to the competition; here it carries over only once the benefit is allowed to fall.

## Summary

The workflow of notebook 3 carries over to this dataset unchanged, and gives:

* **Linear null vs nonlinear.** The linear benefit is rejected by the yield data on agar (χ² from 20 to 200 on 4 df) and, for any group size, by the relative fitness data, which cross 1. As in Gore et al. (notebook 3), the public good is nonlinear.
* **Identified.** The stable mixture, about 0.37 in well-mixed and 0.46 in structured cultures (the authors' own estimates are 0.38 and 0.46); and, from the yield decline, a cost close to the full benefit if the benefit never decreases.
* **Not identified.** Group size n, the shape of the benefit within a family, and (from yield alone) the cost. Relative fitness measured at only four frequencies leaves n and c free, as mixture growth did in notebook 2.
* **Consistency check.** No constant-cost game with a non-decreasing benefit explains yield and relative fitness together, at any n; two exact bounds show why without fitting. A benefit that falls when producers dominate fits both, with a cost close to the one measured in the chemostat. This agrees with the authors' mechanism.
* **Shaken liquid.** Producer frequency had no detectable effect on yield, so no benefit shape can be inferred there.
* **Caveats.** Figs. 1 and 2 are read from raster images; Fig. 1 pools two experimental designs and is normalised by the largest log titre; the structured treatment is not random group formation; and yield is treated as affine in log titre.""",
])

# ---------------------------------------------------------------- 10 (Python only)
nb10 = nb([
"""md:# 10. Mielke et al. (2019): snake alarm calls as a volunteer's dilemma

**Python only.** Mielke, Crockford & Wittig (2019) *Animal Behaviour* 158:201-209 presented model vipers to a wild community of sooty mangabeys (*Cercocebus atys atys*) in Taï National Park and recorded, for every individual that saw the snake, whether it gave a snake alarm call and how many others were present at that moment. They concluded that calling follows a volunteer's dilemma: individuals called more when fewer others were present.

This is the first behavioural case in these tutorials, and the same `nlpgg` workflow applies:

1. write the public good as a benefit function `b(i)`;
2. get the predicted cooperator frequency from the replicator dynamics, here as a function of group size `n`;
3. fit it to the data and compare it with the linear (Hardin) null model;
4. ask what the data can and cannot identify.

The public good is information about where the snake is. One call is enough to provide it, so the benefit is the **threshold benefit with k = 1**. Because the data give calling *probability* against *audience size*, the fit estimates the cost/benefit ratio c/b, not just n.

Data: the raw data deposited by the authors (Mendeley Data, doi:10.17632/2c62k4xgsb.1, CC BY 4.0), not digitised values.""",
SETUP + "\nimport pandas as pd\nfrom scipy.stats import chi2\nfrom nlpgg import theory as th, mielke2019 as M",
"""md:## The data

`data/mielke2019/detections.csv` has one row per individual per snake-model trial: arrival and leaving times, whether it saw the snake (`saw_snake`), whether it called (`called`), the number of other individuals present when it arrived (`audience`), whether another individual had called in the previous 30 s (`call_heard_30s`), and sex, age, rank and social covariates. `M.detections()` keeps the rows in which the individual saw the snake or called.""",
"""raw = M.load("../data/mielke2019/detections.csv")
d = M.detections(raw)
a = d.audience.to_numpy(float)          # others present
y = d.called.to_numpy(float)            # 1 = gave a snake alarm call
print(f"{len(d)} detections, {int(y.sum())} calling decisions, "
      f"{d.individual.nunique()} individuals, {d.trial.nunique()} trials")
tab = M.calling_table(a, y, bins=[0, 1, 2, 3, 4, 6, 8, 10, 13, 26])
tab.round(3)""",
"""md:Three things about the deposited data are worth knowing before fitting.

* The paper reports 316 detections and 45 calling decisions in 16 trials; the file has 306 detections (rows with `saw_snake = 1`, plus one individual coded as not having seen the snake although it called and monitored it), 44 calls and 15 trials.
* The paper describes audience size as the number present when the individual *detected* the snake, including those that had left in the previous 15 s. The deposited `audience` column is reproduced exactly by counting the others present at the individual's *arrival*, with no window (`M.audience(raw, "arrival", 0)`); the paper's definition gives about one more individual on average. We use the deposited column and treat the other definitions as part of the sensitivity analysis.
* Cameras recorded individuals within about 10 to 15 m of the snake, so audience size is measured noisily and is more likely too low than too high.""",
"""print("deposited column reproduced:", np.array_equal(M.audience(raw, "arrival", 0), raw.audience))
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.errorbar(tab.audience_mean, tab.rate, yerr=[tab.rate - tab.ci_low, tab.ci_high - tab.rate],
            fmt="o", color="k", capsize=2, label="observed (95% Wilson interval)")
for xx, yy, nn in zip(tab.audience_mean, tab.rate, tab.detections):
    ax.annotate(str(nn), (xx, yy), textcoords="offset points", xytext=(5, 4), fontsize=7, color="grey")
ax.set_xlabel("others present at arrival, a"); ax.set_ylabel("probability of calling")
ax.set_ylim(0, 0.7); ax.legend(frameon=False, fontsize=8); plt.tight_layout()""",
"""md:Calling falls steeply with audience size, from about 40% for an individual that arrives alone to a few per cent with ten or more others present (grey numbers: detections per bin).

## The volunteer's dilemma in `nlpgg`

With the threshold benefit k = 1, only the first cooperator matters, so b(i+1) - b(i) is 1 for i = 0 and 0 otherwise and the gradient of selection is

β(x) = (1 − x)<sup>n−1</sup> − c.

It is positive at x = 0 and decreasing, so there is a single stable mixture, x* = 1 − c<sup>1/(n−1)</sup>, the probability of calling in the symmetric mixed equilibrium (Diekmann 1985; Archetti 2009). Equivalently, **c/b = (1 − p)<sup>n−1</sup>**: at equilibrium the cost equals the chance that none of the other n − 1 calls. `th.volunteers_dilemma_equilibrium(n, c)` is this closed form; it agrees with the root found numerically by `nlpgg.equilibria`.""",
"""vd = make_benefit("threshold", k=1)
for n, c in [(3, 0.4), (10, 0.4), (25, 0.1)]:
    print(f"n = {n:2d}, c = {c}: nlpgg.equilibria -> {dyn.stable_interior_equilibria(vd, n, c)[0]:.6f}, "
          f"closed form -> {th.volunteers_dilemma_equilibrium(n, c):.6f}")
lin = make_benefit("linear")
print("linear benefit, n = 4:", [(c, [e.x for e in dyn.equilibria(lin, 4, c) if e.stable]) for c in (0.2, 0.3)])""",
"""md:The linear benefit b(i) = i/n behaves differently: its gradient is the constant 1/n − c, so the only stable states are pure (everybody calls if c < 1/n, nobody otherwise). The linear model can produce a calling *probability* only if costs vary between individuals or occasions.

## Models

Each detection is a decision in a group of n = a + 1 + m: the focal individual, the a others recorded, and m ≥ 0 others not recorded. m soaks up the undercount of the audience. The models (all in `nlpgg.mielke2019`) are

* `constant`: no effect of audience size;
* `logistic`: descriptive logistic regression on a (a benchmark, no theory);
* `linear`: linear benefit b(i) = i/n with log-normal costs (median c, log-s.d. σ), so p(n) = Φ((−log n − log c)/σ);
* `vd`: volunteer's dilemma, p(n) = 1 − (c/b)<sup>1/(n−1)</sup>;
* `redundancy`: b(i) = 1 − q<sup>i</sup>, each call informing independently with probability 1 − q. q = 0 is the volunteer's dilemma and calls add up almost linearly as q → 1, so this family nests the VD inside a range of more general saturating benefits.

All are fitted by maximum likelihood to the 0/1 calls.""",
"""cmp_ = M.compare(a, y)
cmp_[["k", "loglik", "AIC", "AICc", "dAIC", "c", "m", "sigma", "q"]].round(3)""",
"""f_vd = M.fit_calling(a, y, "vd")
f_vd0 = M.fit_calling(a, y, "vd", m=0)
print(f"VD with m = 0: log-likelihood {f_vd0.loglik:.1f} (vs {f_vd.loglik:.1f} with m free)")
fits = {k: M.fit_calling(a, y, k) for k in ("constant", "logistic", "linear", "vd")}
aa = np.linspace(0, 26, 200)
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.errorbar(tab.audience_mean, tab.rate, yerr=[tab.rate - tab.ci_low, tab.ci_high - tab.rate],
            fmt="o", color="k", capsize=2, label="observed")
styles = {"constant": ":", "logistic": "-.", "linear": "--", "vd": "-"}
for k, f in fits.items():
    ax.plot(aa, f.predict(aa), styles[k], lw=1.6 if k == "vd" else 1.1,
            label=f"{k}" + (f" (c/b = {f.params['c']:.2f}, m = {f.params['m']:.2f})" if k == "vd" else ""))
ax.plot(aa, f_vd0.predict(aa), color="grey", lw=0.8, label="vd with m = 0")
ax.set_xlabel("others present at arrival, a"); ax.set_ylabel("probability of calling")
ax.set_ylim(0, 1.02); ax.legend(frameon=False, fontsize=8); plt.tight_layout()""",
"""md:**What the fits show.**

* Audience size matters: every model with an audience effect beats `constant` by about 30 AIC units.
* The volunteer's dilemma fits as well as the descriptive logistic curve (ΔAIC ≈ 1), with **c/b ≈ 0.45**.
* The `redundancy` family puts its best fit at q = 0, exactly the volunteer's dilemma: given the audience effect, the data favour complete redundancy among calls over any degree of additivity.
* The VD needs m > 0. With m = 0 an individual that arrives alone has nobody else who could call, so the VD predicts it should always call, but only 8 of 20 lone arrivals did; the log-likelihood collapses from −110 to −428. With about one unrecorded individual (m ≈ 1.3) the model fits. This m is not just camera error: an individual that is really alone also has nobody to warn, so its benefit from calling is smaller than the model assumes.
* The linear benefit with variable costs fits about as well (ΔAIC ≈ 0.1 from the VD). **Audience size alone does not separate the two.** Both predict that the share of callers falls with group size: the VD because others might call instead, the linear model because each call's share of the benefit falls as 1/n. The test that does separate them is below (calls already heard).

## How c/b depends on the unrecorded audience m

c/b and m trade off: a larger hidden audience means each individual's call is less pivotal, so a given calling rate implies a smaller cost.""",
"""prof = M.profile_offset(a, y, ms=np.arange(0, 9))
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
ax[0].plot(prof.m, prof.c, "o-"); ax[0].set_xlabel("unrecorded audience m (fixed)"); ax[0].set_ylabel("estimated c/b")
ax[1].plot(prof.m[1:], prof.dloglik[1:], "o-"); ax[1].axhline(-1.92, color="grey", lw=0.8, ls="--")
ax[1].set_xlabel("unrecorded audience m (fixed)"); ax[1].set_ylabel("log-likelihood − max")
plt.tight_layout(); prof.round(3)""",
"""md:Values of m from about 0.6 to 3.3 are within 1.92 log-likelihood units of the best fit (the dashed line, an approximate 95% interval), and over that range c/b runs from about 0.55 down to 0.29. Because the audience is undercounted, m is not a nuisance parameter that can be fixed at 0: it carries most of the uncertainty in c/b.

## Repeated measures: individuals differ a lot

Each individual contributes up to 12 detections and each trial up to 40, so the 306 decisions are not independent. Mielke et al. found strong individual differences (in their mixed model the random effects took R² from 0.40 to 0.91). Three ways of taking this into account:

1. **Cluster bootstrap**: resample whole individuals (or whole trials) with replacement and refit, so the interval includes the variation between clusters.
2. **Random effects**: let logit(c/b) vary normally between individuals and integrate it out (`M.fit_vd_random`, Gauss-Hermite quadrature, as in a GLMM).
3. **Influence**: refit without the four individuals that gave almost half the calls.""",
"""ind = d.groupby("individual").called.agg(detections="size", calls="sum").sort_values("calls", ascending=False)
top4 = ind.index[:4]
print(f"{(ind.calls == 0).sum()} of {len(ind)} individuals never called; the top four gave "
      f"{ind.calls[:4].sum()} of {int(y.sum())} calls")
boot = {k: M.cluster_bootstrap(a, y, d[k], B=500, seed=1) for k in ("individual", "trial")}
f_re = M.fit_vd_random(a, y, d.individual)
keep = ~d.individual.isin(top4).to_numpy()
f_drop = M.fit_calling(a[keep], y[keep], "vd")
rows = [dict(analysis="VD, detections independent", c=f_vd.params["c"], m=f_vd.params["m"], AIC=f_vd.aic)]
for k, b in boot.items():
    lo, hi = b.c.quantile([0.05, 0.95])
    rows.append(dict(analysis=f"cluster bootstrap by {k}: 90% interval", c=f"{lo:.2f} to {hi:.2f}",
                     m="{:.2f} to {:.2f}".format(*b.m.quantile([0.05, 0.95]))))
rows.append(dict(analysis=f"random effects (median c/b; sigma = {f_re.params['sigma']:.2f} on logit scale)",
                 c=f_re.params["c"], m=f_re.params["m"], AIC=f_re.aic))
rows.append(dict(analysis="without the top four callers", c=f_drop.params["c"], m=f_drop.params["m"]))
pd.DataFrame(rows).set_index("analysis").round(3)""",
"""fig, ax = plt.subplots(figsize=(6, 3))
for k, b in boot.items():
    ax.hist(b.c, bins=30, alpha=0.5, label=f"resampling {k}s")
ax.axvline(f_vd.params["c"], color="k", lw=1); ax.set_xlabel("c/b (volunteer's dilemma)")
ax.set_ylabel("bootstrap replicates"); ax.legend(frameon=False, fontsize=8); plt.tight_layout()""",
"""md:* Resampling individuals widens the interval for c/b to roughly 0.30 to 0.65; resampling trials gives roughly 0.33 to 0.55. We report the wider one, by individual.
* The random-effects model is much better (AIC lower by about 15). The spread is large (σ ≈ 1.8 on the logit scale), so a few individuals behave as if calling were cheap and most as if it were expensive. The **median** individual has c/b ≈ 0.67, higher than the pooled estimate because the pooled fit is pulled down by the frequent callers.
* Without the four most frequent callers c/b rises to about 0.63.

The symmetric mixed equilibrium assumes that everyone has the same cost and randomises. The mangabeys look more like the asymmetric volunteer's dilemma (Diekmann 1993), in which the individuals for whom volunteering is cheapest do most of it. Treating each individual as playing the symmetric equilibrium for its own c/b, as the random-effects model does, is an approximation; with private costs the exact equilibrium is a cost cut-off.

## Calls already heard: the test that separates the VD from the linear model

In the volunteer's dilemma a call that has just been given already provides the good, so an individual that heard one should be less likely to call. In the linear model calls add up, and what others have done does not change the payoff of calling. With m fixed at its pooled estimate, we fit c/b separately for detections with and without a call in the previous 30 s:""",
"""h = d.call_heard_30s.to_numpy()
m0 = f_vd.params["m"]
pooled = M.fit_calling(a, y, "vd", m=m0)
split = {k: M.fit_calling(a[h == k], y[h == k], "vd", m=m0) for k in (0, 1)}
LR = 2 * (pooled.nll - split[0].nll - split[1].nll)
print(f"likelihood ratio = {LR:.2f}, 1 d.f., P = {chi2.sf(LR, 1):.3f}")
pd.DataFrame({"detections": [int((h == k).sum()) for k in (0, 1)],
              "calls": [int(y[h == k].sum()) for k in (0, 1)],
              "c/b (VD, m fixed)": [split[k].params["c"] for k in (0, 1)]},
             index=["no call heard", "call heard in previous 30 s"]).round(3)""",
"""md:After a call the implied c/b rises from about 0.36 to 0.60: given the audience, individuals that have just heard a call are less likely to call (likelihood ratio test, P ≈ 0.03; Mielke et al. found the same effect with their mixed model). This is what the volunteer's dilemma predicts and the linear model does not. It is one binary covariate and the effect is modest, so it supports the VD rather than proving it.

## Sensitivity to noise in audience size

Three checks:

1. **Definition.** Count the audience at arrival or at detection, with windows of 0, 15 or 30 s for individuals that had just left.
2. **Proportional undercount.** Suppose the cameras recorded only a fraction φ of those present, so the true audience is a/φ.
3. **Classical error (SIMEX).** Add extra normal error to a, refit, and extrapolate back to zero error (Cook & Stefanski 1994), for an assumed error s.d. of 1, 2 or 3 individuals.""",
"""det = ((raw.saw_snake == 1) | (raw.called == 1)).to_numpy()
rows = []
for at in ("arrival", "detection"):
    for w in (0, 15, 30):
        aw = M.audience(raw, at, w)[det]
        f = M.fit_calling(aw, y, "vd")
        rows.append(dict(check=f"audience at {at}, window {w} s", c=f.params["c"], m=f.params["m"],
                         dAIC_vs_logistic=f.aic - M.fit_calling(aw, y, "logistic").aic))
for phi in (0.8, 0.6, 0.5):
    f = M.fit_calling(a / phi, y, "vd")
    rows.append(dict(check=f"cameras record a fraction {phi} of those present", c=f.params["c"], m=f.params["m"]))
for sd in (1, 2, 3):
    r = M.simex(a, y, sd, B=60, seed=2)
    rows.append(dict(check=f"SIMEX, error s.d. {sd}", c=r["corrected"]["c"], m=r["corrected"]["m"]))
sens = pd.DataFrame(rows).set_index("check")
sens.round(3)""",
"""md:* The **definition** of the audience matters little: c/b stays between about 0.38 and 0.46, and the VD stays within about 2 AIC units of the logistic curve.
* A **proportional undercount** matters most. If the cameras missed a fifth of those present, c/b falls to about 0.37; if they missed half, to about 0.21.
* **Classical error** works the other way, as regression dilution: correcting for it steepens the decline and raises c/b, to about 0.47, 0.53 and 0.60 for error s.d. of 1, 2 and 3. At s.d. 3 the extrapolated m falls below 0, outside the model, which suggests that heavy classical error could also account for part of the low calling of lone arrivals.

## Summary

* The **volunteer's dilemma fits** calling against audience size as well as a descriptive logistic curve, and the more general redundancy family settles exactly on the VD (q = 0).
* **c/b ≈ 0.45**. With individuals resampled, the 90% interval is roughly 0.30 to 0.65. Plausible measurement error moves it from about 0.2 (proportional undercount by half) to about 0.6 (classical error of ±3 individuals). So calling costs a mangabey somewhere between a fifth and two thirds of what it gains when the snake's location is known. Like n in the microbial cases, c/b is identified only up to how well group size is measured.
* **Surprises.** (i) A pure VD with the recorded audience is rejected outright: lone arrivals call only 40% of the time, whereas the VD predicts they always call. The model needs about one unrecorded individual, or a lower benefit when nobody is around to warn. (ii) Audience size alone does not separate the VD from a linear benefit with variable costs; the evidence for redundancy comes from the drop in calling after a call has been heard. (iii) Individuals differ much more than the symmetric equilibrium allows, and the median individual behaves as if c/b were about 0.67. (iv) The deposited audience variable counts others at arrival, not at detection as described.
* **Comparison with the microbial cases.** As with growth of mixtures, the shape of the response pins down the benefit function (here a single threshold, k = 1), while the absolute cost depends on how well group size is known.""",
])

# ---------------------------------------------------------------- 13
# Written by Marco Archetti for his code review (dev/review_checks/REVIEW_2026-11-26.md).
nb13 = nb([
"""md:# 13. What the theory predicts, and what mixture data can and cannot tell you

*By Marco Archetti*, written for his code review of November 2026.

Companion to Archetti, Scheuring & Yu, *A Primer on Nonlinear Public Goods* (Box 1). It uses exact results from Archetti (in preparation), *Persistence, position and cost of cooperation in nonlinear public goods games: exact results from Bernstein polynomials*. The functions are in `nlpgg.theory`. **Python only**; there is no R version of this tutorial.

1. **Five outcomes, not three.** Stable coexistence comes in two kinds: reached from any start, or reached only after a threshold is crossed (the "origin problem"). Three numbers decide which.
2. **Growth peaks above the stable mixture.** This is a prediction you can test with the same experiment.
3. **What growth of mixtures cannot tell you.** Different costs give *exactly* the same growth curve but different conclusions. We show what fixes this.
4. **How large can groups be?** Simple rules give the largest group in which producers persist.""",
SETUP + """
import pandas as pd
from nlpgg import theory as th
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", None)""",
"""md:## 1. Five outcomes

The gains from producing, d<sub>i</sub> = b(i+1) − b(i) − c, are the coefficients of the gradient of selection in Bernstein form. When they rise and then fall, as they do for every sigmoid benefit, the outcome can be read from three numbers: the **first gain**, the **last gain** and the **largest value of the gradient** (max β).

| first gain d<sub>0</sub> | last gain d<sub>n−1</sub> | outcome |
|---|---|---|
| (max β < 0) | | 1 producers lost (Tragedy) |
| < 0 | < 0 | 2 bistable: x = 0 or a stable mixture (origin problem) |
| < 0 | > 0 | 3 x = 0 or x = 1 (tipping point, no stable mixture) |
| > 0 | < 0 | 4 stable mixture reached from any start |
| > 0 | > 0 | 5 non-producers lost |

`classify_from_gains` applies this rule. `classify_outcome` finds the rest points instead. They agree:""",
"""rows = []
for h, c in [(0.5, 0.30), (0.5, 0.15), (0.8, 0.15), (0.2, 0.15), (0.5, 0.001)]:
    b = make_benefit("logistic", h=h, s=10)
    d = th.gains(b, 10, c)
    rows.append(dict(h=h, c=c, first_gain=round(d[0], 3), last_gain=round(d[-1], 3),
                     from_gains=th.classify_from_gains(b, 10, c), from_rest_points=th.classify_outcome(b, 10, c),
                     outcome=th.CASES[th.classify_outcome(b, 10, c)]))
pd.DataFrame(rows)""",
"""md:Case 3 needs the inflection point above the middle of the group (h > ½). Case 4, the only case with no origin problem, needs it below (h < ½). The map over inflection point and cost:""",
"""from matplotlib.colors import ListedColormap
H = np.linspace(0.02, 0.98, 97); C = np.geomspace(1e-3, 0.4, 90)
Z = np.array([[th.classify_outcome(make_benefit("logistic", h=h, s=10), 10, c, grid=401) for h in H] for c in C])
cm = ListedColormap(["white", "#d9d9d9", "#9ecae1", "#fdd49e", "#a1d99b", "#fbb4c4"])
plt.pcolormesh(H, C, Z, cmap=cm, vmin=-0.5, vmax=5.5, shading="auto")
plt.yscale("log"); plt.xlabel("inflection point h"); plt.ylabel("cost c")
for k, (x, y) in {1: (0.5, 0.3), 2: (0.5, 0.08), 3: (0.85, 0.004), 4: (0.13, 0.004), 5: (0.5, 0.0015)}.items():
    plt.text(x, y, str(k), ha="center", va="center")
plt.title("outcome for n = 10, s = 10 (numbers as in the table)", fontsize=10);""",
"""md:## 2. Growth peaks above the stable mixture

With a constant cost, the slope of mean fitness at every interior rest point is exactly (n − 1)c, which is positive. So the population stops while mean fitness is still rising, and mixtures grow fastest at a producer frequency **above** the stable mixture. If an experiment finds the stable frequency above the growth peak, the model (constant cost, random groups) is wrong for that system.""",
"""b = make_benefit("logistic", h=0.4, s=10); n, c = 10, 0.1
r = th.growth_peak_check(b, n, c)
print("stable mixture:", np.round(r["stable_mixtures"], 3), " growth peak:", round(r["x_peak"], 3))
print("slope of mean fitness at rest points:", {k: round(v, 4) for k, v in r["slope_at_rest_points"].items()},
      " predicted (n-1)c =", r["predicted_slope"])
xs = np.linspace(0, 1, 400); W = dyn.mean_fitness(xs, b, n, c)
plt.plot(xs, W, "k-")
for x in r["stable_mixtures"]:
    plt.axvline(x, color="tab:blue", ls="--", label="stable mixture")
plt.axvline(r["x_peak"], color="tab:red", ls=":", label="growth peak")
plt.xlabel("producer fraction x"); plt.ylabel("mean fitness"); plt.legend(frameon=False);""",
"""md:## 3. What growth of mixtures cannot tell you

Growth of mixtures is w(x) = w0 + A[B<sub>n</sub>b(x) − c x], where B<sub>n</sub>b(x) is the expected benefit in a random group of size n. Moving a straight line from the cost into the benefit leaves w(x) exactly unchanged. For any λ, the benefit (b(j) + λ j/n)/(1 + λ), the scale A(1 + λ) and the cost (c + λ)/(1 + λ) give the same curve. But the gradient of selection changes, and with it the equilibria.

Here we fit the simulated experiment of tutorial 2 with the cost known, then list the parameter sets that fit **identically**:""",
"""TRUE = dict(h=0.4, s=10.0, n=10, c=0.10)
rng = np.random.default_rng(42)
b_true = make_benefit("logistic", h=TRUE["h"], s=TRUE["s"])
x = np.repeat(np.linspace(0.05, 0.95, 10), 3); sd = 0.01
w_coop = 0.2 + dyn.fitness_cooperator(x, b_true, TRUE["n"], TRUE["c"]) + rng.normal(0, sd, x.size)
w_def  = 0.2 + dyn.fitness_defector(x, b_true, TRUE["n"]) + rng.normal(0, sd, x.size)
w_mean = 0.2 + dyn.mean_fitness(x, b_true, TRUE["n"], TRUE["c"]) + rng.normal(0, sd, x.size)
fit = nlpgg.fit_mean_fitness(x, w_mean, n=10, c=0.10)
fam = th.equivalent_fits(fit, lams=[-0.02, 0, 0.02, 0.05, 0.08, 0.1, 0.2, 0.5])
pd.DataFrame([dict(lam=r["lam"], cost=round(r["c"], 3), max_difference_in_growth=f"{r['max_abs_difference']:.0e}",
                   stable=np.round(r["stable"], 3), unstable=np.round(r["unstable"], 3),
                   outcome=th.CASES[r["outcome"]]) for r in fam])""",
"""md:Every row fits the data equally well: the growth curves differ by less than 10⁻¹⁵. Yet the predicted stable mixture runs from 0.69 down to 0.45, and then disappears (the Tragedy). A logistic fit with the cost free picks one row only because of the logistic shape, not because of the data. That is why tutorial 2 found the free cost so unstable.

**The slope rule.** Since w′(x) = A[nβ(x) + (n − 1)c], rest points are where the growth curve has slope (n − 1)κ, with κ = A c the cost of producing *in units of growth*. Any smooth curve through the data will do, so no benefit model is needed. What is needed is κ:""",
"""wfun = th.fitted_growth_curve(fit)
for kappa in (0.05, 0.08, 0.10, 0.12):
    eq = th.rest_points_from_growth_curve(wfun, 10, kappa)
    print(f"cost in growth units kappa = {kappa:.2f}:", [(round(e.x, 3), 'stable' if e.stable else 'unstable') for e in eq if 0 < e.x < 1] or "no interior rest point")
xs = np.linspace(0, 1, 400); slope = np.gradient(wfun(xs), xs)
plt.plot(xs, slope, "k-", label="slope of fitted growth curve")
for kappa, col in zip((0.05, 0.10, 0.12), ("tab:green", "tab:blue", "tab:red")):
    plt.axhline(9 * kappa, ls=":", color=col, label=f"(n−1)κ, κ = {kappa}")
plt.xlabel("producer fraction x"); plt.ylabel("w′(x)"); plt.legend(frameon=False, fontsize=8);""",
"""md:So the cost has to be measured in the same units as growth. One way is the growth difference between producers and non-producers when both receive the public good in excess. Measuring the fitness of the two types separately does the same job. A residual bootstrap shows how often each kind of data supports stable coexistence:""",
"""rows = []
for label, kw in [("mean fitness, cost free", dict(w_mean=w_mean)),
                  ("mean fitness, cost known", dict(w_mean=w_mean, c=0.10)),
                  ("producer and non-producer fitness", dict(w_coop=w_coop, w_def=w_def))]:
    r = th.bootstrap_equilibria(x, 10, B=100, seed=1, **kw)
    rows.append(dict(data=label, share_with_coexistence=r["share_coexistence"],
                     stable_mixture_90pct=np.round(r["interval_90"], 3)))
pd.DataFrame(rows)""",
"""md:## 4. How large can groups be?

Producers persist only while the largest value of the gradient exceeds the cost. For the normalised logistic with the inflection point inside the group, the largest group is about s/(4cD), where D = l(1) − l(0) and l is the logistic curve before normalisation. So it grows as **1/c**. For a threshold at a fixed fraction κ of the group (a different κ from section 3), it is about 1/(2πc²κ(1 − κ)), so it grows as **1/c²**. Switch-like public goods therefore tolerate much larger groups when the cost is small.""",
"""b = make_benefit("logistic", h=0.4, s=10)
kap = 0.4
bt = lambda i, n: (np.asarray(i) >= int(round(kap * n))).astype(float)
rows = []
for c in (0.05, 0.02, 0.01, 0.005):
    rows.append(dict(c=c, logistic_exact=th.critical_group_size(b, c), logistic_rule=round(th.n_max_logistic(0.4, 10, c)),
                     threshold_exact=th.critical_group_size(bt, c, n_hi=20000) if c >= 0.02 else "(not computed: slow)",
                     threshold_rule=round(th.n_max_threshold(kap, c))))
pd.DataFrame(rows)""",
"""md:## Summary for experimenters

* Report which of the five outcomes the fitted model predicts, not only "coexistence or not". Only case 4 has no origin problem.
* If you measure growth of mixtures, also locate its peak. Theory puts it above the stable mixture.
* Growth of mixtures fixes the equilibria only once the cost is known in units of growth. Measure the cost directly, or measure producers and non-producers separately. Otherwise, report the outcome over a range of costs (`nlpgg.conclusion_map`, `th.outcome_map`, `th.equivalent_fits`).""",
])

for name, book in [("01_nonlinear_pgg_basics.ipynb", nb1),
                   ("02_fitting_mixed_population_data.ipynb", nb2),
                   ("03_gore2009_reanalysis.ipynb", nb3),
                   ("04_wellmixed_karolyi_scheuring.ipynb", nb4),
                   ("05_chuang_simpson_and_saturation.ipynb", nb5),
                   ("06_llm_agents.ipynb", nb6),
                   ("07_archetti2015_igf2.ipynb", nb7),
                   ("08_maclean2010_reanalysis.ipynb", nb8),
                   ("10_mielke2019_reanalysis.ipynb", nb10),
                   ("13_what_the_theory_predicts.ipynb", nb13)]:
    if ONLY and not any(name.startswith(k) for k in ONLY):
        continue
    nbf.write(book, OUT / name)
print("written to", OUT)

# ---------------------------------------------------------------- 09
# Kept self-contained (its own write call) so that branches adding other tutorials
# merge without touching the list above.
nb9 = nb([
"""md:# 9. *Myxococcus* cooperators and cheaters (Smith, Van Dyken & Zee 2010)

**Python only**; there is no R or Mathematica version of this tutorial yet.

This tutorial applies the same workflow as tutorials 2, 3 and 5 to another system, and checks the result against a published analysis of the same data.

Smith et al. (2010, *Science* 328:1700) mixed a cooperator strain of *Myxococcus xanthus* (GJV10) with a cheater (GJV206.3) at cooperator frequencies G = 0, 1, 10, 50, 90, 99 and 100%, let each mixture form fruiting bodies, and counted each strain's spores. A strain's fitness is its sporulation efficiency (spores per cell plated), so **cooperator and cheater fitness are measured separately**, the best case for identifying a public goods game (tutorial 2).

The authors analysed these data with their own generalisation of Hamilton's rule, which allows strongly non-additive fitness:

r · b − c + m · d > 0,

where **b** and **d** are the Taylor coefficients of cheater fitness and of the cooperator-minus-cheater difference, and **r** and **m** are moments of the distribution of G among groups. Their analysis is independent of ours, so it is a check: does the `nlpgg` workflow, run blind on the same data, recover what they found?

Workflow:

1. fit the benefit function to the type-specific fitness data, testing the linear (Hardin) null and the assumption that both types get the same benefit;
2. draw conclusions about the dynamics from the fit;
3. compare with their published results.

Data, extracted from the vector graphics of the PDF by `dev/extract_smith2010.py`:

* `data/smith2010_fig2a_sporulation.csv`: the 48 replicate sporulation efficiencies (Fig. 2A);
* `data/smith2010_fig2c_groups.csv`: the 14 groups of the population used for their inclusive fitness calculation (Fig. 2C);
* `data/smith2010_fig3a_inclusive_fitness.csv`: their 15 × 15 grid of the inclusive fitness effect in an island model (Fig. 3A), as colour bins.

The model code is in `nlpgg.smith2010`.""",
SETUP + "\nimport pandas as pd\nfrom nlpgg import fit as F, smith2010 as S",
"""md:## 1. The data

Sporulation efficiency spans seven orders of magnitude. The cheater gains far more than the cooperator from a cooperative group: alone it barely sporulates (10<sup>−6.7</sup>), but at G = 0.99 it beats the cooperator 50-fold.""",
"""d = pd.read_csv("../data/smith2010_fig2a_sporulation.csv")
d["coop"] = d.genotype == "cooperator"
print(d.groupby(["genotype", "x"]).log10_sporulation.agg(["count", "mean", "std"]).round(2).unstack(0))
COL = {"cooperator": "tab:blue", "cheater": "tab:red"}
MK = {"cooperator": "o", "cheater": "D"}
def plot_data(ax):
    for g, s in d.groupby("genotype"):
        ax.plot(s.x_plotted, s.log10_sporulation, MK[g], mfc="none", color=COL[g], label=g)
    ax.set_xlabel("cooperator frequency G"); ax.set_ylabel("log10 sporulation efficiency")
fig, ax = plt.subplots(figsize=(5, 3.8)); plot_data(ax); ax.legend(frameon=False);""",
"""md:## 2. Fitting the benefit function

The primer's model (Box 1) says that cooperators and cheaters in the same group get the **same** benefit b(G) from the public good, and cooperators pay a **constant** cost: w<sub>C</sub> = w<sub>0</sub> + A b(G) − c, w<sub>D</sub> = w<sub>0</sub> + A b(G). Each mixture is one large group (≈ 5 × 10<sup>7</sup> cells on a plate), so b is evaluated at the group's composition G.

First, `fit_type_fitness` as in tutorial 2, with least squares on the raw scale. Here it fails: it is pulled entirely by the few values near 1 (cheaters at G = 0.99) and predicts negative fitness for many points.""",
"""wc = np.where(d.coop, d.sporulation, np.nan)
wd = np.where(~d.coop, d.sporulation, np.nan)
n = 100
for kind, fr, daic in F.compare_models(F.fit_type_fitness, d.x, wc, wd, n=n):
    b = fr.benefit(np.arange(n + 1), n); P = dyn.binom_pmf(n - 1, d.x)
    pred = np.where(d.coop, fr.params["w0"] + fr.params["A"] * (P @ b[1:] - fr.params["c"]),
                    fr.params["w0"] + fr.params["A"] * (P @ b[:-1]))
    print(f"{kind:9s} dAIC = {daic:4.1f}; negative predicted fitness for {(pred <= 0).sum()} of 48 points")""",
"""md:When fitness spans orders of magnitude the error is multiplicative, so we fit on the log10 scale with `S.fit_type_fitness_log`. Because both types are measured, the data can also test the Box 1 assumption that they share the benefit. Three versions, from the most to the least restrictive:

* `shared`: the Box 1 model;
* `amplitude`: one benefit curve, but each type turns it into spores at its own rate A<sub>C</sub> or A<sub>D</sub>;
* `separate`: each type has its own curve.

Each is fitted with the linear (Hardin) null, a power and a logistic benefit, and ranked by AIC.""",
"""fits = {(gt, kind): S.fit_type_fitness_log(d.x, wc, wd, kind=kind, genotype=gt)
        for gt in ("shared", "amplitude", "separate") for kind in ("linear", "power", "logistic")}
tab = pd.DataFrame([dict(model=f"{gt} {kind}", k=f.n_params, AIC=round(f.aic, 1), c=f"{f.c:.2g}")
                    for (gt, kind), f in fits.items()])
tab["dAIC"] = (tab.AIC - tab.AIC.min()).round(1)
tab.sort_values("AIC")""",
"""print(fits[("shared", "logistic")].summary()); print()
print(fits[("amplitude", "logistic")].summary())
fa = fits[("amplitude", "logistic")].params
print(f"\\ncheaters convert the public good into spores {fa['A_D'] / fa['A_C']:.1f} times as efficiently as cooperators")""",
"""md:What the fits say:

* **The benefit is strongly nonlinear.** The linear null is worse than any nonlinear benefit by about 100 AIC units, whatever the genotype structure.
* **Increasing returns.** The shared logistic has its inflection at h ≈ 0.79 with steepness s ≈ 16: little benefit until most of the group cooperates.
* **A negative cost.** The cooperator's baseline is above the cheater's (c ≈ −3 × 10<sup>−6</sup>): a lone cooperator among cheaters does better than a cheater does.
* **The two types do not share the benefit.** With a shared benefit and a negative cost, cooperators would be fitter than cheaters in every group; the data reject this by ΔAIC ≈ 20 to 40. Cheaters turn the cooperators' good into spores about 6 times as efficiently as cooperators do (`amplitude`), and separate curves fit better still. So cheaters win by benefiting **more** from cooperative groups, not by avoiding a cost.""",
"""Gs = np.linspace(0, 1, 201)
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for a, key in zip(ax, [("shared", "logistic"), ("amplitude", "logistic"), ("separate", "power")]):
    mod = fits[key]
    plot_data(a)
    a.plot(Gs, np.log10(mod.w_coop(Gs)), color=COL["cooperator"])
    a.plot(Gs, np.log10(mod.w_def(Gs)), color=COL["cheater"])
    a.set_title(" ".join(key) + (" (Box 1)" if key[0] == "shared" else ""), fontsize=10); a.set_ylim(-8, 1)
ax[0].legend(frameon=False, loc="upper left")
plt.tight_layout()""",
"""md:In the left panel the two shared-benefit curves coincide above G ≈ 0.2, which is why that model misses the cheaters' advantage at high G.

## 3. Conclusions from the fit

For the dynamics we take the genotype-specific fits within 25 AIC units of the best. Mean fitness of cooperators minus that of cheaters, E<sub>C</sub>[w<sub>C</sub>(G)] − E<sub>D</sub>[w<sub>D</sub>(G)], decides whether cooperators increase; it depends on how G is distributed among groups. We ask three questions, using the population structures of the experiment and of Smith et al.'s Fig. 3A so that the answers can be compared with theirs:

1. In the experimental population of Fig. 2C (14 groups, most of them nearly pure), are cooperators favoured?
2. In an island model with first-order relatedness r1 (group compositions Beta-distributed; r1 = 0 is well mixed), how much relatedness stops cheaters invading a cooperator population?
3. In a well-mixed population, where do the two types coexist?""",
"""g2c = pd.read_csv("../data/smith2010_fig2c_groups.csv")
f3 = pd.read_csv("../data/smith2010_fig3a_inclusive_fitness.csv")
R1 = np.linspace(0, 1, 101)

def conclusions(wC, wD):
    ife = np.array([S.ife_island(wC, wD, p, r)[0] for r, p in zip(f3.r1, f3.p)])
    return {"Fig. 2C population: cooperators favoured by": round(S.ife_groups(wC, wD, g2c.x, g2c.n_groups), 4),
            "island model: cheaters cannot invade above r1 =": next(r for r in R1 if S.ife_island(wC, wD, 0.9999, r)[0] > 0),
            "well mixed: stable coexistence at": [round(e.x, 2) for e in S.equilibria_island(wC, wD, 0.0) if e.stable and 0 < e.x < 1],
            "Fig. 3A grid: sign as published in": f"{((ife >= 0) == (f3.cooperators_favoured == 1)).mean():.0%}",
            "_ife": ife}

use = [k for k, f in fits.items() if k[0] != "shared" and f.aic < tab.AIC.min() + 25]
res = {" ".join(k): conclusions(fits[k].w_coop, fits[k].w_def) for k in use}
pd.DataFrame({k: {q: v for q, v in r.items() if q != "_ife"} for k, r in res.items()})""",
"""md:## 4. Check against the published analysis

Smith et al. report (main text, Fig. 3A): cooperators favoured in the Fig. 2C population by 0.014 spores per cell (95% CI 0.004 to 0.021; observed 0.0135); cheaters invade only when r1 < 0.6; cooperators coexist with cheaters in a well-mixed population and remain "at least 40%" wherever cheaters can invade; and a cost c = −1.73 × 10<sup>−6</sup>.

To compare like with like we also refit their own statistical model (from the SOM: an ANCOVA on log10 fitness with intercept, G, genotype g, g × G and G²) to the digitised points. It reproduces their F statistics and cost, so the digitised data carry the same information as their raw data. Their F statistics are sequential (R's `anova`), with terms in the order g, G, G², g × G.""",
"""m = S.fit_ancova(d.x, d.coop, d.log10_sporulation)
Fs = S.sequential_f(d.x, d.coop, d.log10_sporulation)
print(f"their model refitted: AIC = {m.aic:.1f} (same log10 scale as the table in section 2)")
pd.DataFrame({"refit": {**{f"F({k})": round(v, 2) for k, v in Fs.items()}, "c (x1e-6)": round(m.c * 1e6, 3)},
              "published": {**{f"F({k})": v for k, v in S.F_PUBLISHED.items()}, "c (x1e-6)": S.C_PUBLISHED * 1e6}})""",
"""res["Smith et al. model (refit)"] = conclusions(m.w_coop, m.w_def)
published = {"Fig. 2C population: cooperators favoured by": "0.014 (CI 0.004-0.021)",
             "island model: cheaters cannot invade above r1 =": "~0.6",
             "well mixed: stable coexistence at": ">= 0.4",
             "Fig. 3A grid: sign as published in": "100%"}
cmp = pd.DataFrame({k: {q: v for q, v in r.items() if q != "_ife"} for k, r in res.items()})
cmp["published"] = pd.Series(published)
cmp""",
"""fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
panels = [("published", 2 * f3.cooperators_favoured.values - 1),
          ("Smith et al. model (refit)", np.sign(res["Smith et al. model (refit)"]["_ife"])),
          ("separate power", np.sign(res["separate power"]["_ife"]))]
for a, (title, z) in zip(ax, panels):
    zz = pd.DataFrame({"r1": f3.r1, "p": f3.p, "z": z}).pivot(index="p", columns="r1", values="z")
    a.pcolormesh(zz.columns, zz.index, zz.values, cmap="coolwarm_r", vmin=-1.5, vmax=1.5, shading="nearest")
    a.set_xlabel("first-order relatedness r1"); a.set_title(title + " (blue: cooperators favoured)", fontsize=9)
ax[0].set_ylabel("global cooperator frequency p");""",
"""md:The NLPGG fits recover the published conclusions that rest on the measured frequencies: cooperators are favoured in the experimental population by 0.010 to 0.022 spores per cell, inside their confidence interval or at its upper edge, cheaters are kept out only by strong relatedness (r1 ≈ 0.5 to 0.7 against their 0.6), and the map of Fig. 3A comes out 89 to 96% the same. Their own model, refitted from the figure, reproduces Fig. 3A exactly.

The conclusion that does **not** carry over is the level of coexistence in a well-mixed population. Their model puts it at 0.43; three NLPGG fits put it between 0.15 and 0.52, and the separate logistic, as good a fit as theirs, has two stable states (0.17 and 0.75). The reason is in the design: no mixtures were made between G = 0.1 and 0.5 or between 0.5 and 0.9, and at G = 0.5 the two strains sporulate equally (10<sup>−3.05</sup> vs 10<sup>−3.07</sup>). In their model the G² term is shared by both genotypes, so the log fitness ratio is linear in G and the crossing has a closed form, G* = −b<sub>g</sub> / b<sub>gG</sub>. Its bootstrap interval measures only sampling error under that functional form:""",
"""rng = np.random.default_rng(1)
cells = [s for _, s in d.groupby(["genotype", "x"])]
boot = []
for _ in range(1000):
    bs = pd.concat([s.sample(len(s), replace=True, random_state=rng.integers(1 << 31)) for s in cells])
    mb = S.fit_ancova(bs.x, bs.coop, bs.log10_sporulation)
    boot.append(-mb.coef["g"] / mb.coef["gG"])
print(f"G* = {-m.coef['g'] / m.coef['gG']:.3f}, bootstrap 95% interval {np.percentile(boot, 2.5):.2f} to {np.percentile(boot, 97.5):.2f}")""",
"""md:So the data establish coexistence when the population is well mixed; the claim that cooperators remain at least 40% depends on how the fitness curves are interpolated between the tested frequencies. A mixture at G = 0.3 and one at 0.7 would settle it.

Their Taylor-series terms are one more check. `S.taylor` expands their fitted model as they did in Mathematica: the largest terms are of order 10 to 15, the same increasing-returns signal as the NLPGG's inflection at h ≈ 0.8, and r · b − c + m · d for the Fig. 2C population equals the exact mean fitness difference.""",
"""t = S.taylor(m, 30)
k = np.arange(1, 31)
fig, ax = plt.subplots(figsize=(5, 3.2))
ax.plot(k, t["b"], "D", color="tab:green", label="b (cheater)")
ax.plot(k, t["d"], "o", color="tab:purple", label="d (cooperator − cheater)")
ax.axhline(0, color="k", lw=0.5); ax.set_xlabel("Taylor coefficient order"); ax.set_ylabel("coefficient")
ax.legend(frameon=False)
mom = S.group_moments(g2c.x, g2c.n_groups, 30)
print("largest |b| at order", k[np.argmax(abs(t["b"]))], "; largest |d| at order", k[np.argmax(abs(t["d"]))])
print(f"r1 of the Fig. 2C population = {mom['r'][0]:.3f} (published ~{S.R1_PUBLISHED})")
print(f"r.b - c + m.d (30 terms) = {S.generalised_rule(t, mom):.4f}; exact = {S.ife_groups(m.w_coop, m.w_def, g2c.x, g2c.n_groups):.4f}")""",
"""md:## 5. Population structure: random groups and the island model

The NLPGG and the generalised Hamilton's rule share the same fitness accounting, E<sub>C</sub>[w<sub>C</sub>(G)] − E<sub>D</sub>[w<sub>D</sub>(G)]. They differ in the population structure assumed.

* **NLPGG:** groups of n form at random. A cooperator sees G = (1 + K)/n and a cheater G = K/n, with K ~ Bin(n − 1, p), so r1 = 1/n. `S.gradient_random_groups` takes any pair of fitness functions.
* **Smith et al.:** an island model with Beta-distributed G, at any r1.

At the same r1 the two structures differ only in the higher moments. Smith et al. argued that with steep nonadditivity those moments matter more than r1; the comparison tests this (using their fitted model; the NLPGG fits behave the same way).""",
"""ns = np.arange(1, 31)
rg = [[e.x for e in S.equilibria_random_groups(m.w_coop, m.w_def, int(k)) if e.stable] for k in ns]
r1s = np.linspace(0, 0.9, 46)
isl = [[e.x for e in S.equilibria_island(m.w_coop, m.w_def, r) if e.stable] for r in r1s]
fig, ax = plt.subplots(figsize=(6, 3.8))
for r, xs in zip(r1s, isl):
    ax.plot([r] * len(xs), xs, "s", color="0.6", ms=4)
for k, xs in zip(ns, rg):
    ax.plot([1 / k] * len(xs), xs, "o", color="tab:orange", ms=5)
ax.plot([], [], "s", color="0.6", label="island model (Smith et al.)")
ax.plot([], [], "o", color="tab:orange", label="random groups of n, r1 = 1/n (NLPGG)")
ax.set_xlabel("first-order relatedness r1"); ax.set_ylabel("stable cooperator frequency")
ax.legend(frameon=False, fontsize=8)
print(pd.DataFrame({"n": ns[:8], "r1": (1 / ns[:8]).round(3),
                    "random groups": [[round(x, 2) for x in xs] for xs in rg[:8]],
                    "island, same r1": [[round(e.x, 2) for e in S.equilibria_island(m.w_coop, m.w_def, 1 / k) if e.stable] for k in ns[:8]]}).to_string(index=False))""",
"""md:The two structures agree when groups are large (small r1: coexistence near 0.4) and disagree sharply at intermediate relatedness. In random groups of n ≤ 4 (r1 ≥ 0.25) cheaters cannot invade at all, whereas the island model needs r1 > 0.6. The reason is the one Smith et al. gave: cheaters profit only in groups with more than about 70% cooperators. In a random group of 2, 3 or 4, a cheater never finds itself among enough cooperators, while the Beta distribution puts many cheaters into nearly all-cooperator groups even at moderate r1. So r1 alone does not predict the outcome; the NLPGG's group size n carries the higher moments implicitly.

## Summary

* **The workflow carries over.** Fitting type-specific fitness, testing the linear null and comparing benefit forms by AIC works on *Myxococcus* sporulation once the fit is made on the log scale.
* **It recovers the published result.** Run independently of their analysis, the fit finds a strongly nonlinear, increasing-returns benefit (linear rejected by ≈ 100 AIC units), a small direct benefit to rare cooperators (c < 0), cooperators favoured in the experimental population by 0.010 to 0.022 spores per cell (theirs 0.014, CI 0.004 to 0.021), cheaters excluded only above r1 ≈ 0.5 to 0.7 (theirs 0.6), and coexistence in a well-mixed population.
* **It also tests an assumption.** Because both types were measured, the data reject the Box 1 form in which both types share the benefit: cheaters convert the cooperators' good into spores several times more efficiently. This is the same finding as their large negative d, reached by a different route; the NLPGG needs a genotype-specific benefit to represent it.
* **Identifiability.** Type-specific data identify both fitness functions at the tested frequencies, hence c, the sign of d and the shape of the benefit. Neither approach identifies the population structure (their r and m come from an assumed island model, ours from an assumed group size), and neither pins down the level of well-mixed coexistence, which depends on interpolation between G = 0.1, 0.5 and 0.9.""",
])
nbf.write(nb9, OUT / "09_smith2010_reanalysis.ipynb")
print("written", OUT / "09_smith2010_reanalysis.ipynb")

# ---------------------------------------------------------------- 11
# Kept self-contained (its own write call), like tutorial 09.
nb11 = nb([
"""md:# 11. Kennedy et al. (2021): diminishing returns to helping in paper wasps

Kennedy, Sumner, Botha, Welton, Higginson & Radford (2021) *Diminishing returns drive altruists to help extended family*. Nature Ecology & Evolution 5:468-479, doi:10.1038/s41559-020-01382-z. **Python only**; there is no R version of this tutorial yet.

In the Neotropical paper wasp *Polistes canadensis*, many workers "drift" between colonies and help rear brood to which they are less related. Kennedy et al. argue that diminishing returns to helping make this adaptive. On a colony that already has many workers per brood cell, one more worker adds little, so a worker can gain more inclusive fitness on a less related colony that is short of workers. They tracked more than 20,000 brood cells on 91 wild colonies in Panama and modelled brood development as a Markov chain whose transition rates depend on worker number, worker-to-brood ratio and brood-cell emptiness.

This is a supporting example, not a reinterpretation. We apply the same NLPGG workflow as in the microbial tutorials to the published transition data and ask three things. Is the benefit of helping a diminishing-returns curve? How strongly? And what does the fitted shape predict about drifting?

* **Data:** `data/kennedy2021_brood_transitions.csv`, the 471 colony-observations (85 colonies) behind the paper's payoff model. Each row gives the number of brood cells that moved between each pair of developmental states during a 5-day interval. The file was reformatted from the paper's supplementary files by `dev/kennedy2021_extract.py`, with values unchanged.
* `data/kennedy2021_benefit_curve.csv` is the binned benefit curve derived below, in the format of `data/templates/benefit_curve_template.csv`.""",
SETUP + """
import pandas as pd
from scipy.optimize import least_squares
from nlpgg.fit import _aic""",
"""md:## The data

Brood states are 1 egg, 2-6 larval stages, 7 pupa, 8 new adult and 9 death; 8 and 9 are absorbing. `females` is the female group size interpolated from night censuses, and `brood` is the number of prepupal brood cells (states 1-6). The worker-to-brood ratio is ψ = females / brood, as in the authors' code (their `femaleELratio`).""",
"""D = pd.read_csv("../data/kennedy2021_brood_transitions.csv")
NCOLS = [c for c in D if c.startswith("n_")]
IJ = [tuple(int(v) - 1 for v in c.split("_")[1:]) for c in NCOLS]
E = np.zeros((len(D), 9, 9))
for c, (i, j) in zip(NCOLS, IJ):
    E[:, i, j] = D[c]
print(f"{len(D)} colony-observations on {D.colony.nunique()} colonies, "
      f"{int(E.sum()):,} brood transitions (the paper reports 123,116)")
D[["females", "brood", "psi", "prop_empty"]].describe().round(3)""",
"""md:## From transitions to a benefit

We follow the paper's Methods ('Expected time to adulthood'). A transition to death is sent back to the egg state, so that variation between queens in re-laying does not count. The expected number of 5-day steps from egg to adult is then the first row sum of the fundamental matrix (I - Q)<sup>-1</sup> over the transient states 1-7. The inverse of that time (eMFPT, in days) is the **per-brood productivity** f: new adults per brood cell per day.

Whole-colony productivity is B f(W / B) for W workers and B brood (the paper's Fig. 3c). If f depends only on the ratio ψ = W / B, adding one worker to a colony raises its productivity by

∂[B f(W / B)] / ∂W = f′(ψ).

This is the paper's "payoff" (its Fig. 3e), the benefit b in Hamilton's rule. So the shape of f(ψ) is the whole question. A linear f means every worker adds the same amount, like the linear public goods game. A concave f means diminishing returns.

One colony-observation has too few cells in some states to estimate a chain, so we pool the transitions of all colony-observations within a bin of ψ.""",
"""def per_brood_rate(C):
    \"\"\"New adults per brood cell per day from pooled 9x9 counts (death sent back to egg).\"\"\"
    C = np.array(C, float)
    C[:, 0] += C[:, 8]
    C[:, 8] = 0
    P = C[:7] / C[:7].sum(1, keepdims=True)
    return 1 / (5 * np.linalg.inv(np.eye(7) - P[:, :7])[0].sum())


def binned_curve(rows, nbins=10, edges=None):
    \"\"\"Mean psi and pooled per-brood rate in equal-count bins of psi.\"\"\"
    psi = D.psi.to_numpy()[rows]
    if edges is None:
        edges = np.quantile(psi, np.linspace(0, 1, nbins + 1))
    b = np.digitize(psi, edges[1:-1])
    x = np.array([psi[b == k].mean() for k in range(len(edges) - 1)])
    y = np.array([per_brood_rate(E[rows][b == k].sum(0)) for k in range(len(edges) - 1)])
    return x, y


print(f"all colonies pooled: eMFPT = {1 / per_brood_rate(E.sum(0)):.0f} days")
everyone = np.arange(len(D))
x_all, y_all = binned_curve(everyone, nbins=12)
edges_all = np.quantile(D.psi, np.linspace(0, 1, 13))
empty_all = [D.prop_empty[(D.psi >= a) & (D.psi <= b)].mean() for a, b in zip(edges_all[:-1], edges_all[1:])]
plt.figure(figsize=(6, 3.6))
sc = plt.scatter(x_all, y_all, c=empty_all, cmap="viridis", s=40)
plt.colorbar(sc, label="mean proportion of empty cells")
plt.xlabel("worker-to-brood ratio ψ"); plt.ylabel("new adults per brood cell per day")
plt.title("all 471 colony-observations, 12 bins");""",
"""md:Productivity rises with ψ up to about 0.3 and then falls. The highest bin is made up of colonies with many empty cells (yellow). Such colonies are in decline, losing brood faster than workers, so they have a high ratio and poor brood survival for reasons unrelated to how much each worker helps. Across colony-observations, ψ and emptiness are strongly correlated (shown below). The paper deals with this by including emptiness as a predictor and predicting at its mean. Here we keep the colony-observations with fewer than 20% empty cells, and test this choice at the end.""",
"""print(f"correlation of psi with emptiness: {np.corrcoef(D.psi, D.prop_empty)[0, 1]:.2f}")
keep = np.flatnonzero(D.prop_empty < 0.2)
print(f"kept {keep.size} of {len(D)} colony-observations on {D.colony[keep].nunique()} colonies")
edges = np.quantile(D.psi[keep], np.linspace(0, 1, 11))
x, y = binned_curve(keep, edges=edges)
curve = pd.read_csv("../data/kennedy2021_benefit_curve.csv")
assert np.allclose(x, curve.psi, atol=1e-6) and np.allclose(y, curve.y, atol=1e-6)
curve.drop(columns="source")""",
"""md:`y_lo` and `y_hi` are 95% intervals from a bootstrap that resamples whole colonies, because the colony-observations of one colony are not independent.

## Mapping ψ onto the package's i/n

`fit_benefit_curve` expects a benefit measured at i cooperators out of n. The linear, power and logistic benefits depend only on i/n, so we set **i/n = ψ**. This normalises the benefit to 1 at one worker per brood cell, the upper end of the paper's model (0 < ψ ≤ 1). The group size n = 100 is just a unit, and any other n gives the same fit (shown below). First, the fit straight out of the box:""",
"""n = 100
for kind, f, dA in nlpgg.compare_models(nlpgg.fit_benefit_curve, x * n, y, n=n):
    print(f"{kind:9s} ΔAIC = {dA:4.1f}  ",
          {k: f"{v:.3g} ± {f.stderr[k]:.2g}" for k, v in f.params.items()})""",
"""md:The power fit runs to α → 0 with an intercept far below zero and enormous standard errors. The reason is that `fit_benefit_curve` estimates a free intercept y0, and the data contain no points below ψ ≈ 0.1. For small α, ψ<sup>α</sup> ≈ 1 + α ln ψ, so the power family becomes a log curve, and the intercept is pure extrapolation. AIC cannot rank shapes that disagree only where there are no data.

Biology fixes the intercept: with no workers, no brood are reared, so f(0) = 0. `fit_benefit_curve` has no option to fix y0, so we fit y = A b(ψ) directly. We use the package's benefit functions, the same least squares and the same AIC (`nlpgg.fit._aic`). We also add the authors' own family, b(ψ) = 1 - (1 - ψ)<sup>T</sup>. This is their K = 1 - (1 - h)<sup>T</sup>, with the help per brood cell h taken to be ψ. T = 1 is linear, and larger T means stronger diminishing returns. The paper assumed T = 3 in its simulations and T = 4 in its worked example.""",
"""FAMILIES = {  # params, start, lower, upper
    "linear": ([], [], [], []),
    "power": (["alpha"], [0.5], [1e-3], [10.0]),
    "logistic": (["h", "s"], [0.3, 10.0], [-0.5, 1e-3], [1.5, 200.0]),
    "kennedy": (["T"], [3.0], [1.0], [200.0]),
}


def bfun(kind, theta):
    \"\"\"Benefit b(psi), normalised to b(1) = 1.\"\"\"
    if kind == "kennedy":
        return lambda psi: 1 - (1 - np.asarray(psi)) ** theta[0]
    b = make_benefit(kind, **dict(zip(FAMILIES[kind][0], theta)))
    return lambda psi: b(np.asarray(psi) * n, n)


def fit_anchored(kind, x, y):
    \"\"\"Least-squares fit of y = A b(psi), i.e. y0 fixed at 0.\"\"\"
    names, start, lo, hi = FAMILIES[kind]
    A0 = y.max() / bfun(kind, start)(x.max())
    res = least_squares(lambda p: p[0] * bfun(kind, p[1:])(x) - y, [A0] + start,
                        bounds=([1e-9] + lo, [np.inf] + hi))
    s2 = 2 * res.cost / max(len(y) - res.x.size, 1)
    se = np.sqrt(np.diag(np.linalg.pinv(res.jac.T @ res.jac) * s2))
    return dict(kind=kind, theta=res.x, se=se, names=["A"] + names,
                aic=_aic(2 * res.cost, len(y), res.x.size), b=bfun(kind, res.x[1:]))


fits = {k: fit_anchored(k, x, y) for k in FAMILIES}
best = min(f["aic"] for f in fits.values())
pd.DataFrame([{"family": k, "ΔAIC": round(f["aic"] - best, 2),
               **{p: f"{v:.3g} ± {s:.2g}" for p, v, s in zip(f["names"], f["theta"], f["se"])}}
              for k, f in sorted(fits.items(), key=lambda t: t[1]["aic"])]).fillna("")""",
"""md:With the intercept anchored, every saturating family fits better than linear, and the estimates make biological sense. The power exponent is α ≈ 0.8, below 1, which means concave. The authors' family gives T ≈ 3, which is the strength of diminishing returns the paper *assumed*, now estimated from its own data. The logistic is best by AIC. Its inflection at ψ ≈ 0.12 sits inside the data, so it describes slightly accelerating returns among the most understaffed colonies, then saturation.

But the margins are small. With 10 points, ΔAIC over linear is 4.7 for the logistic, 1.9 for the authors' family and only 0.5 for the power, and the standard errors are wide. A bootstrap that resamples colonies shows how well the shape is pinned down:""",
"""def bootstrap(reps=500, seed=1):
    rng = np.random.default_rng(seed)
    cols = D.colony[keep].unique()
    out = []
    for _ in range(reps):
        pick = np.concatenate([keep[D.colony.to_numpy()[keep] == c] for c in rng.choice(cols, cols.size)])
        xb, yb = binned_curve(pick, edges=edges)
        fb = {k: fit_anchored(k, xb, yb) for k in FAMILIES}
        out.append(dict(alpha=fb["power"]["theta"][1], T=fb["kennedy"]["theta"][1],
                        h=fb["logistic"]["theta"][1], s=fb["logistic"]["theta"][2],
                        **{f"{k}_beats_linear": fb[k]["aic"] < fb["linear"]["aic"] - 2
                           for k in ("power", "kennedy", "logistic")},
                        fits=fb))
    return pd.DataFrame(out)


boot = bootstrap()
print(boot[["alpha", "T", "h", "s"]].quantile([0.025, 0.5, 0.975]).round(3))
print("\\nshare of resamples in which a family beats linear by ΔAIC > 2:")
print(boot.filter(like="beats").mean().round(2).to_string())""",
"""xs = np.linspace(0, 0.6, 300)
lo_hi = [curve.y - curve.y_lo, curve.y_hi - curve.y]
fig, ax = plt.subplots(figsize=(6.5, 4))
grey = np.flatnonzero(D.prop_empty >= 0.2)
xg, yg = binned_curve(grey, nbins=4)
ax.plot(xg, yg, "s", color="grey", mfc="none", label="colonies ≥ 20% empty (not fitted)")
ax.errorbar(curve.psi, curve.y, yerr=lo_hi, fmt="ko", capsize=2, label="colonies < 20% empty")
for k, f in fits.items():
    ax.plot(xs, f["theta"][0] * f["b"](xs), label=f"{k} (ΔAIC {f['aic'] - best:.1f})")
ax.set_xlabel("worker-to-brood ratio ψ"); ax.set_ylabel("new adults per brood cell per day")
ax.set_xlim(0, 0.6); ax.set_ylim(0, 0.03); ax.legend(frameon=False, fontsize=8);""",
"""md:## What can and cannot be identified

Within the data (ψ from 0.1 to 0.3) the four curves are almost indistinguishable. They part company only below and above it.

* **The shape** (α, T, or h and s, in units of ψ) is identified, but only loosely. In the bootstrap, the 95% interval for α is 0.55 to 1.05, and for T it is 1.0 to 5.9. A saturating family beats linear by more than 2 AIC units in only 18% to 37% of resamples. In some resamples the logistic inflection moves below zero, and that curve is then concave throughout. With the intercept free, the shape is not identified at all.
* **The scale A** is identified, but it is the productivity at ψ = 1, well beyond the data.
* **The group size n is not identified at all**, and here it is not even defined. The abscissa is a ratio, and n only sets the unit in which i is counted:""",
"""for nn in (10, 100, 1000):
    f = nlpgg.fit_benefit_curve(x * nn, y, n=nn, kind="logistic")
    print(f"n = {nn:4d}: AIC = {f.aic:.3f}, h = {f.params['h']:.4f}, s = {f.params['s']:.3f}")""",
"""md:* **The cost c of helping is not in these data at all.** The data say what a worker gives the brood, not what it gives up. A worker's cost could be forgone reproduction, or survival spent foraging. So the equilibrium of a within-colony helping game cannot be computed from them, only mapped over assumed costs (`conclusion_map`). Relatedness, which Hamilton's rule also needs, comes from the paper's genetic estimates, not from these data.

## What the shape predicts about drifting

A worker gains by moving from its home colony (ratio ψ<sub>1</sub>, relatedness r<sub>1</sub> to the brood) to a partner colony (ψ<sub>2</sub>, r<sub>2</sub>) if r<sub>2</sub> f′(ψ<sub>2</sub>) > r<sub>1</sub> f′(ψ<sub>1</sub>). So drifting pays if the relative relatedness d = r<sub>2</sub>/r<sub>1</sub> exceeds

d* = f′(ψ<sub>1</sub>) / f′(ψ<sub>2</sub>).

d* is 1 for a linear benefit, so drifting never pays. The more concave the benefit, the smaller d* becomes. Take a well-staffed home colony at the 90th percentile of ψ and an understaffed partner at the 10th percentile. For comparison, the paper cites r = 0.56 at home and r = 0.19 on partner colonies, a ratio of d = 0.34. A partner colony founded by the home queen's sister gives d ≈ 1/2.""",
"""psi1, psi2 = np.quantile(D.psi[keep], [0.9, 0.1])
print(f"home psi1 = {psi1:.3f}, partner psi2 = {psi2:.3f}")


def dstar(f, h=1e-4):
    fp = lambda p: (f["b"](p + h) - f["b"](p - h)) / (2 * h)
    return fp(psi1) / fp(psi2)


rows = []
for k in ("power", "kennedy", "logistic"):
    ds = np.array([dstar(fb[k]) for fb in boot.fits])
    rows.append(dict(family=k, d_star=round(dstar(fits[k]), 3),
                     ci_95=f"{np.quantile(ds, 0.025):.3f} to {np.quantile(ds, 0.975):.3f}",
                     drift_pays_at_d_0_34=f"{np.mean(ds < 0.34):.0%} of resamples",
                     drift_pays_at_d_0_5=f"{np.mean(ds < 0.5):.0%} of resamples"))
pd.DataFrame(rows)""",
"""md:This is where the shape matters, and where the data cannot decide. Under the power and the authors' families, the marginal payoff differs by less than a factor of two between understaffed and well-staffed colonies. That gap is too small for drifting to pay at d = 0.34, and usually also at d = 1/2. The logistic family fits the same points as well or better, but because its inflection lies inside the data, its marginal payoffs differ by a much larger factor. Drifting then pays at d = 0.34 in about half of the resamples, and at d = 1/2 in most. The three families make nearly the same predictions about the brood, yet they disagree about the behaviour. Pinning the answer down needs data at low ψ, where the families part company.

The paper's equation (3) gives the evolutionarily stable fraction y* of worker effort sent to a partner colony. The fitted T can replace the assumed one, using the paper's worked example: home ψ = 1, a partner with half the workforce (g = 1/2), d = 1/2, x = 3/4 of females are workers and a sex ratio z = 1/4. With T = 4 this reproduces the paper's y* = 0.132.""",
"""def y_star(T, d=0.5, g=0.5, psi=1.0, x=0.75, z=0.25):
    q = d ** (1 / (T - 1))
    return max(0.0, (1 - q * g - (1 - q) / (psi * x * (1 - z))) / (1 + q))


T_boot = boot["T"].to_numpy()
ys = np.array([y_star(t) if t > 1.001 else 0.0 for t in T_boot])
print(f"paper, assumed T = 4: y* = {y_star(4):.3f}")
print(f"fitted T = {fits['kennedy']['theta'][1]:.2f}: y* = {y_star(fits['kennedy']['theta'][1]):.3f} "
      f"(95% bootstrap interval {np.quantile(ys, 0.025):.3f} to {np.quantile(ys, 0.975):.3f})")""",
"""md:With the fitted T, the paper's model still predicts some cooperative drifting, about half as much as with the assumed T = 4 (y* ≈ 0.07 rather than 0.13). The interval is wide, though, and it includes no drifting at all (T close to 1). The worked example also assumes a home colony at ψ = 1, far above any colony that is not in decline.

## Does the ratio alone set productivity?

The mapping above assumes that f depends on W/B only. The paper's model also has a separate effect of worker number. Split the colonies at the median brood number and refit each half:""",
"""med = D.brood[keep].median()
rows = []
fig, ax = plt.subplots(figsize=(5.5, 3.6))
for name, sub in [("brood < median", keep[D.brood.to_numpy()[keep] < med]),
                  ("brood ≥ median", keep[D.brood.to_numpy()[keep] >= med])]:
    xb, yb = binned_curve(sub, nbins=6)
    ax.plot(xb, yb, "o-", label=name)
    rows.append(dict(half=name, alpha=round(fit_anchored("power", xb, yb)["theta"][1], 2),
                     T=round(fit_anchored("kennedy", xb, yb)["theta"][1], 2)))
ax.set_xlabel("worker-to-brood ratio ψ"); ax.set_ylabel("new adults per brood cell per day")
ax.legend(frameon=False)
pd.DataFrame(rows)""",
"""md:Both halves have a similar curvature, but at the same ratio the larger colonies rear brood faster. This is the separate worker-number effect in the paper's model (its Extended Data Fig. 4). So f(ψ) is an average over colony sizes, and the ratio is not the whole story.

Finally, the 20% emptiness cut-off. If no declining colonies are excluded, the saturating families beat linear far more strongly, but that is because the fall at high ψ comes from declining colonies, not from diminishing returns:""",
"""for label, rows_ in [("all colonies", everyone), ("< 5% empty", np.flatnonzero(D.prop_empty < 0.05)),
                     ("< 20% empty (used above)", keep)]:
    xb, yb = binned_curve(rows_, nbins=10)
    fb = {k: fit_anchored(k, xb, yb) for k in FAMILIES}
    print(f"{label:26s} ΔAIC(linear - best) = {fb['linear']['aic'] - min(f['aic'] for f in fb.values()):5.1f}, "
          f"alpha = {fb['power']['theta'][1]:.2f}, T = {fb['kennedy']['theta'][1]:.2f}")""",
"""md:## Summary

* The NLPGG workflow recovers the paper's diminishing returns from its own transition data. Per-brood productivity is a concave function of the worker-to-brood ratio, with α ≈ 0.8 for a power benefit and T ≈ 3 for the authors' family. That matches the T = 3 to 4 the paper assumed.
* The curvature is only loosely identified. A saturating family beats linear by more than 2 AIC units in only a fifth to a third of the bootstrap resamples, and the interval for α reaches 1. The free-intercept fit is degenerate until biology anchors f(0) = 0.
* Neither n nor c can be identified from a benefit curve. n is only a unit here, and the data contain no cost of helping.
* The fit adds a quantitative prediction: how much richer in workers a home colony must be before helping a less related colony pays. Between typical understaffed and well-staffed colonies, the power and authors' families say drifting does not pay at the relatedness the paper reports, and the logistic says it often does. All three fit the brood data almost equally well. The answer depends on the curve's shape at low ψ, where there are few data, so that is where new measurements would be most informative.
* With the fitted T, the paper's own model predicts about half the drifting of its worked example (y* ≈ 0.07 rather than 0.13), with an interval that includes zero.""",
])
if not ONLY or any("11_kennedy2021_reanalysis.ipynb".startswith(k) for k in ONLY):
    nbf.write(nb11, OUT / "11_kennedy2021_reanalysis.ipynb")
    print("written", OUT / "11_kennedy2021_reanalysis.ipynb")

# ---------------------------------------------------------------- 12
# Kept as its own block with its own write call, after the loop above, so that it
# merges cleanly with other tutorials added in parallel.
SETUP12 = SETUP + """
import warnings
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from nlpgg import fit as F, theory as th
pd.set_option("display.width", 200)
warnings.filterwarnings("ignore", category=RuntimeWarning)
aic = lambda rss, m, k: m * np.log(rss / m) + 2 * k"""

nb12 = nb([
"""md:# 12. Ross-Gillespie et al. (2007): frequency-dependent cheating in *Pseudomonas*

Ross-Gillespie, Gardner, West & Griffin (2007) *Am Nat* 170:331 (doi:10.1086/519860). **Python only**; there is no R or Mathematica version of this tutorial yet.

*Pseudomonas aeruginosa* secretes pyoverdine, a siderophore that scavenges iron for any cell nearby. Non-producing mutants ("cheaters") were competed against producers at initial cheater:producer ratios from 1:1000 to 100:1, for three independent strain pairs (A, B, C), in shaken iron-limited medium. The relative fitness of cheaters, v (the change in their odds over 24 h), and the final density of the mixture both fell as cheaters became more common.

This tutorial runs the system through the same workflow as tutorials 2, 3 and 5: get the data, fit a linear benefit (the null) and a saturating one, and ask what the data can identify. The new feature is that the data are **relative fitness** from competition assays rather than growth of mixtures, which needs one more fitting function, `nlpgg.fit_log_relative_fitness`.

**The paper's interpretation.** Their models give two routes to frequency dependence under strong selection: (1) *population structure*, where a cell's social environment is enriched for its own genotype (relatedness r between 0 and 1, their Eq. 7 and Fig. 1); and (2) *cooperation-dependent growth*, where cultures with more producers grow for more generations, so cheaters have longer to exploit them (their Eqs. 10-16, Fig. 2). Both are presented as kin selection models with strong selection. They shook the cultures to remove (1) and concluded that the data support (2): the experiment was designed to exclude relatedness through population structure, not to demonstrate it. Because their models make predictions for the same quantities, the fitted NLPGG can be compared with them directly; that comparison is a by-product of applying the tool, made in the second half.

**Steps.** (1) Data, and a check against the published regressions. (2) Linear null vs saturating benefit, fitted to relative fitness. (3) What relative fitness alone identifies. (4) Comparison with the paper's models. (5) Adding productivity: fitness of each type. (6) The shorter-growth experiment.""",
SETUP12,
"""md:## The data

Both figures are embedded JPEG images, so the plotted circles were located in the pixels (`dev/extract_rossgillespie2007.py`, using `dev/rasterdots.py`): a union of discs is fitted to each column of markers and the axes are calibrated on the tick marks. One pixel is about 1.7% in v. Markers hidden almost exactly behind another cannot be recovered, so some replicates are missing (the `source` column gives the count for each strain pair).

* `rossgillespie2007_fig3a_relative_fitness.csv`: cheater relative fitness v, three strain pairs, 24 h;
* `rossgillespie2007_fig3b_productivity.csv`: final density of the mixed culture (cells/ml), same cultures;
* `rossgillespie2007_fig4a_relative_fitness.csv` and `..._fig4b_productivity.csv`: strain pair A after 6 h or 24 h.

The fitness and density panels show the same cultures, but the figure does not say which point is which, so only treatment means can be paired.""",
"""fa = pd.read_csv("../data/rossgillespie2007_fig3a_relative_fitness.csv")
fb = pd.read_csv("../data/rossgillespie2007_fig3b_productivity.csv")
f4a = pd.read_csv("../data/rossgillespie2007_fig4a_relative_fitness.csv")
f4b = pd.read_csv("../data/rossgillespie2007_fig4b_productivity.csv")
print(fa.source.iloc[0])
fig, ax = plt.subplots(2, 3, figsize=(11, 6), sharex=True)
for j, pair in enumerate("ABC"):
    a, b = fa[fa.pair == pair], fb[fb.pair == pair]
    ax[0, j].loglog(a.cheater_frac, a.v, "o", ms=4); ax[0, j].axhline(1, color="grey", lw=0.8)
    ax[1, j].loglog(b.cheater_frac, b.density, "o", ms=4)
    ax[0, j].set_title(f"strain pair {pair} ({len(a)} + {len(b)} points)")
    ax[1, j].set_xlabel("initial cheater proportion")
ax[0, 0].set_ylabel("cheater relative fitness v"); ax[1, 0].set_ylabel("final density (cells/ml)")
plt.tight_layout()""",
"""md:### Check against the published regressions

The paper reports a power law v = a x<sup>k</sup> and an exponential G = G<sub>0</sub> e<sup>kx</sup> for each pair (x = initial cheater proportion). Refitting them to the extracted points reproduces the published values closely, except for the noisy 6 h relative fitness. Two things in the published equations need care: the power-law intercepts for Fig. 3 only match if x is in **percent** (Fig. 4 uses proportions), and two numbers in the text are misprinted: pair C productivity is about 1.0 × 10<sup>8</sup> e<sup>−2.1x</sup>, not 1.04 × 10<sup>9</sup>, and the 6 h productivity exponent is about +0.38, not +3.824.""",
"""def power_law(x, v, pct):
    k, a = np.polyfit(np.log(x * (100 if pct else 1)), np.log(v), 1)
    return np.exp(a), k

def expo(x, g):
    k, a = np.polyfit(x, np.log(g), 1)
    return np.exp(a), k

published = {"A": (4.200, -0.442, 3.56e8, -1.97), "B": (1.856, -0.123, 2.82e8, -2.38),
             "C": (2.270, -0.176, 1.04e9, -2.13)}
rows = []
for pair in "ABC":
    a, b = fa[fa.pair == pair], fb[fb.pair == pair]
    pa, pk = power_law(a.cheater_frac.values, a.v.values, pct=True)
    ea, ek = expo(b.cheater_frac.values, b.density.values)
    P = published[pair]
    rows.append(dict(figure="3", pair=pair, v_a=round(pa, 2), v_a_pub=P[0], v_k=round(pk, 3), v_k_pub=P[1],
                     G0=f"{ea:.2g}", G0_pub=f"{P[2]:.3g}", G_k=round(ek, 2), G_k_pub=P[3]))
for h, P in [(24, (1.303, -0.241, 1.01e8, -2.779)), (6, (1.117, -0.0361, 1.68e6, 3.824))]:
    a, b = f4a[f4a.hours == h], f4b[f4b.hours == h]
    pa, pk = power_law(a.cheater_frac.values, a.v.values, pct=False)
    ea, ek = expo(b.cheater_frac.values, b.density.values)
    rows.append(dict(figure=f"4, {h} h", pair="A", v_a=round(pa, 2), v_a_pub=P[0], v_k=round(pk, 3), v_k_pub=P[1],
                     G0=f"{ea:.2g}", G0_pub=f"{P[2]:.3g}", G_k=round(ek, 2), G_k_pub=P[3]))
pd.DataFrame(rows)""",
"""md:## Relative fitness in the nonlinear game

In the model of `nlpgg.dynamics` the gradient of selection β(x) = W<sub>C</sub>(x) − W<sub>D</sub>(x) is the advantage of producers at producer frequency x. If fitness accrues over the assay, the log relative fitness of cheaters is

ln v(x) = −A β(x) = A [c − Σ p<sub>i,n−1</sub>(x) (b(i+1) − b(i))],

with A the length of the assay in units of the benefit. `nlpgg.fit_log_relative_fitness` fits this. Two consequences follow at once:

* **Linear benefit (the N-person Prisoner's Dilemma): ln v is constant.** This is Hamilton's frequency independence, the paper's Eq. 3.
* **Saturating (concave) benefit: v falls as cheaters become common.** When producers are rare, a producer's own contribution is on the steep part of the curve, so it gains most from producing exactly where cheaters are common. v = 1 where β = 0, so a sign change in ln v marks a stable mixture.

No relatedness and no change in growth period is needed. The fits below use every replicate, with x = 1 − cheater proportion.""",
"""def models_rel(a, ns=(2, 3, 5, 10, 30)):
    x, y = 1 - a.cheater_frac.values, np.log(a.v.values)
    out = [("linear (constant ln v)", F.fit_log_relative_fitness(x, y, n=2, kind="linear"))]
    for n in ns:
        for kind in ("power", "logistic"):
            out.append((f"{kind}, n = {n}", th.multistart(F.fit_log_relative_fitness, x, y, n=n, kind=kind)))
    return out

rel = {pair: models_rel(fa[fa.pair == pair]) for pair in "ABC"}
tab = []
for pair, fits in rel.items():
    for name, f in fits:
        st = [] if f.kind == "linear" else [round(1 - e.x, 2) for e in f.equilibria() if e.stable and 0 < e.x < 1]
        tab.append(dict(pair=pair, model=name, k=f.n_params, AIC=round(f.aic, 1),
                        stable_cheater_freq=st, **{p: round(v, 3) for p, v in f.params.items() if p != "k"}))
tab = pd.DataFrame(tab)
tab["dAIC"] = tab.AIC - tab.groupby("pair").AIC.transform("min")
tab.sort_values(["pair", "AIC"]).groupby("pair").head(4)[["pair", "model", "k", "AIC", "dAIC", "A", "c", "alpha", "h", "s", "stable_cheater_freq"]]""",
"""md:The linear null is far worse for pair A (ΔAIC > 20) and for pair C (ΔAIC ≈ 11). For pair B a constant fits best: its apparent frequency dependence rests on the 1:1000 treatment alone (the paper's own R² is 0.24).

Parameter values at larger n run to the edge of the parameter space (A in the thousands, α → 1, c → 1/n). That is not a numerical failure: it is the identifiability problem of the next section.

The observed treatment means bracket the stable mixture without any model: for pair A, v > 1 at 66% cheaters and v < 1 at 99.7%.""",
"""xs = np.linspace(0, 1, 400)
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
for j, pair in enumerate("ABC"):
    a = fa[fa.pair == pair]
    m = a.assign(lv=np.log(a.v)).groupby("cheater_frac").lv.agg(["mean", "sem"])
    ax[j].plot(a.cheater_frac, np.log(a.v), "o", color="0.7", ms=4)
    ax[j].errorbar(m.index, m["mean"], yerr=m["sem"], fmt="ks", ms=5, capsize=2)
    fits = dict(rel[pair])
    for name in ("linear (constant ln v)", "power, n = 2", "logistic, n = 3"):
        ax[j].plot(1 - xs, F.log_relative_fitness_curve(fits[name], xs), label=name)
    ax[j].set_xscale("log"); ax[j].axhline(0, color="grey", lw=0.8); ax[j].set_title(f"pair {pair}")
    ax[j].set_xlabel("initial cheater proportion"); ax[j].set_xlim(5e-4, 1.2)
ax[0].set_ylabel("ln v"); ax[0].legend(frameon=False, fontsize=8); plt.tight_layout()""",
"""md:## What relative fitness can and cannot identify

`theory.equivalent_log_relative_fits` returns a family of parameter sets that give *exactly* the same ln v at every x: add a linear term to the benefit, b → (b + λ i/n)/(1 + λ), and adjust c and A. Within the family β is only rescaled, so:

* **identified:** where v = 1 (the equilibria) and their stability; the sign of the benefit's curvature, because the slope of ln v against x is −A (n − 1) times a weighted average, with positive weights, of the second differences of b (so cheaters doing better when producers are common means a concave, saturating benefit); and the product of the duration A and that curvature;
* **not identified:** the cost c (it trades exactly against a linear part of the benefit), A separately from the curvature, and the group size n (it trades against steepness).""",
"""f = dict(rel["A"])["power, n = 2"]
fam = pd.DataFrame(th.equivalent_log_relative_fits(f, lams=[-0.3, 0, 0.5, 1, 3, 10]))
fam[["lam", "A", "c", "max_abs_difference", "stable"]].round(4)""",
"""prof = tab[tab.model != "linear (constant ln v)"].assign(n=lambda d: d.model.str.extract(r"n = (\\d+)").astype(int),
                                                       kind=lambda d: d.model.str.split(",").str[0])
prof.pivot_table(index="n", columns=["pair", "kind"], values="AIC").round(1)""",
"""md:Beyond n = 3 the AIC changes little: the data do not tell a pair of interacting cells apart from a neighbourhood of 30. The family above keeps the stable mixture fixed while A changes more than ten-fold and the cost moves towards 1/n; how strongly the benefit saturates, as opposed to how long selection acted, is not determined.

## Comparison with the paper's models

### Mechanism (2): cooperation-dependent growth

In the paper's model cheaters grow at rate 1 + b and producers at 1 for T producer generations, so ln v = b T (their Eq. 13), and frequency dependence comes only from T falling as cheaters become common. Two predictions follow: **v ≥ 1 at every frequency** (with b > 0), and **ln v is proportional to T**.

T can be computed from the data. The type-specific log fold growth of each type follows from the initial proportion, v and the final density (`nlpgg.type_fitness_from_competition`); the paper gives the initial density (about 10<sup>6</sup> cells in 60 µl, added to 6 ml, so 1.65 × 10<sup>5</sup> cells/ml). For producers, T = ln(final/initial producer density).""",
"""N0 = 1e6 / 6.06

def treatment_means(a, b):
    lv = a.assign(lv=np.log(a.v)).groupby("cheater_frac").lv.mean()
    # match each density column to the nearest fitness column (pair C has two rounds at 1:1000)
    t = [lv.index[np.argmin(np.abs(np.log(lv.index) - np.log(q)))] for q in b.cheater_frac]
    lg = b.assign(lg=np.log(b.density), t=t).groupby("t").lg.mean()
    T = pd.DataFrame({"p": lv.index, "ln_v": lv.values, "ln_G": lg.loc[lv.index].values})
    T["w_coop"], T["w_cheat"] = F.type_fitness_from_competition(1 - T.p, np.exp(T.ln_v), np.exp(T.ln_G), N0)
    return T

means = {pair: treatment_means(fa[fa.pair == pair], fb[fb.pair == pair]) for pair in "ABC"}
pd.concat(means, names=["pair"]).round(2)""",
"""md:In all three pairs the producers' own fold growth (`w_coop`, about 2<sup>9</sup> to 2<sup>11</sup>-fold) changes much less across frequencies than ln v does. Fitting ln v = b T to the replicates:""",
"""def growth_mechanism(a, T, scale=1.0):
    # ln v = b * T_C, T_C = producer log fold growth of the replicate's treatment
    Tc = dict(zip(T.p, T.w_coop - np.log(scale)))
    X = np.array([Tc[q] for q in a.cheater_frac]); y = np.log(a.v.values)
    bg = X @ y / (X @ X)
    return bg, aic(((y - bg * X) ** 2).sum(), len(y), 1), X

def structure_model(a):
    # the paper's Eq. 7 with h linear (their Fig. 1): v = (g_D/g_C) (1-r)(1-p) / [r + (1-r)(1-p)]
    p, y = a.cheater_frac.values, np.log(a.v.values)
    pred = lambda q: q[0] + np.log((1 - q[1]) * (1 - p)) - np.log(q[1] + (1 - q[1]) * (1 - p))
    r = min((least_squares(lambda q: pred(q) - y, [g, r0], bounds=([-5, 1e-6], [10, 1 - 1e-6]))
             for g in (0, 1, 2) for r0 in (1e-3, 1e-2, 0.1, 0.5)), key=lambda s: s.cost)
    return r.x, aic(2 * r.cost, len(y), 2)

rows = []
for pair in "ABC":
    a, T = fa[fa.pair == pair], means[pair]
    y, p = np.log(a.v.values), a.cheater_frac.values
    bg, aic_g, _ = growth_mechanism(a, T)
    (g, r), aic_s = structure_model(a)
    k, a0 = np.polyfit(np.log(p), y, 1)
    best = min((f for _, f in rel[pair][1:]), key=lambda f: f.aic)
    rows.append({"pair": pair,
                 "linear null (1)": dict(rel[pair])["linear (constant ln v)"].aic,
                 "growth, ln v = b T (1)": aic_g,
                 "structure, Eq. 7 (2)": aic_s,
                 "NLPGG, best of table (≤4)": best.aic,
                 "their power law in p (2)": aic(((y - a0 - k * np.log(p)) ** 2).sum(), len(y), 2),
                 "b (growth)": bg, "r (Eq. 7)": r,
                 "T last/T first": T.w_coop.iloc[-1] / T.w_coop.iloc[0],
                 "ln v last/ln v first": T.ln_v.iloc[-1] / T.ln_v.iloc[0]})
cmp = pd.DataFrame(rows).set_index("pair").round(2)
cmp""",
"""md:Numbers of parameters are in brackets. The growth mechanism improves on the linear null by less than 1 AIC unit for pairs A and B, and by 2.6 for C. Its ln v can only fall by the ratio in `T last/T first` (to 90%, 68% and 60% of its value at 1:1000), whereas the observed ln v falls to 9% (B) or 29% (C), and for pair A changes sign. A sign change is impossible in this model with b > 0, and pair A's cheaters lose to producers when common (the paper reports this for pair A).

The structured model (their Eq. 7) can produce v < 1, and it beats the growth mechanism for pair A. But it concentrates the frequency dependence where cheaters are near fixation, and for pair A it needs relatedness r ≈ 0.03 in a shaken culture.

The paper's descriptive power law in log cheater proportion fits best in all three pairs, decisively for A. Much of that is the 1:1000 treatment, where v depends on an initial proportion estimated from very few cheater colonies: an error there shifts all six replicates together. Refitting without it:""",
"""rows = []
for pair in "ABC":
    a = fa[(fa.pair == pair) & (fa.cheater_frac > 0.002)]
    T = means[pair][means[pair].p > 0.002]
    fits = models_rel(a, ns=(2, 3, 5))
    y, p = np.log(a.v.values), a.cheater_frac.values
    k, a0 = np.polyfit(np.log(p), y, 1)
    rows.append({"pair": pair, "n points": len(a),
                 "linear null": fits[0][1].aic, "growth, ln v = b T": growth_mechanism(a, T)[1],
                 "structure, Eq. 7": structure_model(a)[1],
                 "NLPGG best": min(f.aic for _, f in fits[1:]),
                 "power law in p": aic(((y - a0 - k * np.log(p)) ** 2).sum(), len(y), 2)})
pd.DataFrame(rows).set_index("pair").round(1)""",
"""md:Without the 1:1000 treatment the nonlinear game fits pair A much better than the power law (ΔAIC ≈ 14) and pair C somewhat worse (ΔAIC ≈ 4), and the growth mechanism stays within about 2 AIC units of the null in all three pairs.

The initial density matters for T. A higher starting density than stated would make T smaller and its relative changes larger, which favours the growth mechanism. The AIC barely moves:""",
"""pd.DataFrame({f"N0 x {s}": {pair: round(growth_mechanism(fa[fa.pair == pair], means[pair], s)[1], 1) for pair in "ABC"}
              for s in (1 / 3, 1, 3, 10)}).rename_axis("AIC of ln v = b T")""",
"""md:Even with a ten-fold higher starting density the growth mechanism stays well behind the nonlinear game for pairs A and C. (The 6 h cultures in Fig. 4B reached only about 2 × 10<sup>6</sup> cells/ml, so a starting density far above 1.65 × 10<sup>5</sup> is unlikely.)

## Adding productivity: fitness of each type

Treatment means of ln v and of final density give the log fold growth of producers and of cheaters separately. The initial density only shifts both by one constant, which `fit_type_fitness` absorbs into w<sub>0</sub>. With both types, the cost is no longer exactly confounded with a linear part of the benefit, because the linear term changes W<sub>D</sub> itself. The paper's logistic growth model (their Eqs. 15-16: producers grow at rate 1, cheaters at 1 + b, cheaters use 1 + a times the resources) predicts the same two quantities, so the models can be compared on the same ten numbers per pair.""",
"""def rg_logistic(par, p):
    b, a, lK, tau = par
    z0 = N0 / np.exp(lK)
    wc, wd = [], []
    for q in p:
        y0 = [z0 * (1 - q), z0 * q]
        rhs = lambda t, y: [y[0] * (1 - y[0] - (1 + a) * y[1]), (1 + b) * y[1] * (1 - y[0] - (1 + a) * y[1])]
        s = solve_ivp(rhs, (0, tau), y0, method="LSODA", rtol=1e-8, atol=1e-14)
        wc.append(np.log(s.y[0, -1] / y0[0])); wd.append(np.log(s.y[1, -1] / y0[1]))
    return np.array(wc), np.array(wd)

def fit_rg_logistic(T):
    res = lambda q: np.concatenate([u - v for u, v in zip(rg_logistic(q, T.p.values), (T.w_coop, T.w_cheat))])
    return min((least_squares(res, st, bounds=([-0.9, -0.99, np.log(1e6), 1], [5, 50, np.log(1e11), 200]))
                for st in [(0.2, 0.5, np.log(4e8), 20), (0.1, 3, np.log(1e9), 15)]), key=lambda s: s.cost)

rows, type_fits, rg_fits = [], {}, {}
for pair in "ABC":
    T = means[pair]; x = 1 - T.p.values
    r = fit_rg_logistic(T); rg_fits[pair] = r
    rows.append(dict(pair=pair, model="their logistic growth (Eqs. 15-16)", k=4, AIC=aic(2 * r.cost, 10, 4),
                     note=f"b = {r.x[0]:.2f}, a = {r.x[1]:.1f}"))
    for n in (2, 3, 5, 10):
        for kind in ("linear", "power", "logistic"):
            f = th.multistart(F.fit_type_fitness, x, T.w_coop.values, T.w_cheat.values, n=n, kind=kind)
            type_fits[pair, n, kind] = f
            try:
                st = [round(1 - e.x, 2) for e in f.equilibria() if e.stable and 0 < e.x < 1]
            except Exception:
                st = "neutral"
            rows.append(dict(pair=pair, model=f"NLPGG {kind}, n = {n}", k=f.n_params, AIC=f.aic,
                             note=f"c = {f.params['c']:.2f}, stable cheater freq {st}"))
tt = pd.DataFrame(rows)
tt["AICc"] = tt.AIC + 2 * tt.k * (tt.k + 1) / (10 - tt.k - 1)
tt["dAIC"] = tt.AIC - tt.groupby("pair").AIC.transform("min")
tt.sort_values(["pair", "AIC"]).groupby("pair").head(5).round(1)""",
"""for pair in "ABC":
    print(pair, "their model:", tt[(tt.pair == pair) & tt.model.str.startswith("their")][["AIC", "AICc"]].round(1).values.ravel(),
          " best NLPGG linear:", tt[(tt.pair == pair) & tt.model.str.contains("linear")].AIC.min().round(1))""",
"""md:With productivity added the picture is the same. For pair A a saturating benefit in pairs (n = 2) fits far better than a linear benefit (ΔAIC ≈ 11, still > 7 with the small-sample AICc) and far better than the paper's own growth model, which cannot produce the sign change (its fitted resource parameter a runs to the bound). Pair B is best described by a linear benefit: no detectable frequency dependence. For pair C the saturating benefit wins on AIC (ΔAIC ≈ 9), but with ten numbers the small-sample AICc slightly prefers the linear one.

Group size is now weakly identified for pair A (AIC rises from n = 2 to n = 10), because c is pinned by the gap between the two types. The cost estimates (about 0.5 of the maximum benefit for pair A) are large, as expected for strong selection on a single-gene knockout.""",
"""fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
for j, pair in enumerate("ABC"):
    T = means[pair]; f = type_fits[pair, 2, "power"]; p = f.params
    ax[j].plot(T.p, T.w_coop, "o", label="producers"); ax[j].plot(T.p, T.w_cheat, "s", label="cheaters")
    ax[j].plot(1 - xs, p["w0"] + p["A"] * dyn.fitness_cooperator(xs, f.benefit, 2, p["c"]), "C0-", lw=1)
    ax[j].plot(1 - xs, p["w0"] + p["A"] * dyn.fitness_defector(xs, f.benefit, 2), "C1-", lw=1)
    wc, wd = rg_logistic(rg_fits[pair].x, np.exp(np.linspace(np.log(1e-3), np.log(0.998), 40)))
    ax[j].plot(np.exp(np.linspace(np.log(1e-3), np.log(0.998), 40)), wc, "C0:", lw=1)
    ax[j].plot(np.exp(np.linspace(np.log(1e-3), np.log(0.998), 40)), wd, "C1:", lw=1)
    ax[j].set_xscale("log"); ax[j].set_title(f"pair {pair}: solid NLPGG power n = 2, dotted their model", fontsize=9)
    ax[j].set_xlabel("initial cheater proportion")
ax[0].set_ylabel("log fold growth over 24 h"); ax[0].legend(frameon=False); plt.tight_layout()""",
"""md:The panels show where the frequency dependence comes from. In pair A the producers grow about as much whatever the mixture; it is the cheaters whose growth collapses when they are common. In the nonlinear game that is what a saturating benefit with a large private share does: a producer gets most of what it needs from its own pyoverdine, a cheater only from producers nearby. In pairs B and C both types grow less when cheaters are common, and the gap between them changes less.

### Growth of mixtures peaks above the stable mixture

With a constant cost the theory predicts that the mixture that grows best has more producers than the stable mixture (`theory.growth_peak_check`). Pair A's final density is highest at 1.5% to 15% cheaters (the fit puts the peak at 10%), while v = 1 between 66% and 99.7% cheaters, as predicted.""",
"""f = type_fits["A", 2, "power"]
chk = th.growth_peak_check(f.benefit, 2, f.params["c"])
print("fitted (pair A, power, n = 2): growth peak at cheater freq %.2f, stable mixture at cheater freq %s"
      % (1 - chk["x_peak"], [round(1 - s, 2) for s in chk["stable_mixtures"]]))
print("observed mean density by treatment:")
print(np.exp(means["A"].set_index("p").ln_G).map("{:.2g}".format).to_string())""",
"""md:## Shorter growth (Fig. 4)

The paper's second test repeated pair A with 6 h and 24 h competitions: frequency dependence was weaker at 6 h. Any account in which selection acts in proportion to the growth that takes place predicts this, including the nonlinear game (A shrinks with the assay), so it does not discriminate between the mechanisms.

The repeat is informative in another way: at 100:1 the 24 h cultures in Fig. 4 have v ≈ 1, not v ≈ 0.3 as in Fig. 3A. Whether pair A's producers actually win when rare is therefore not reproducible across the two experiments, and the stable mixture inferred from Fig. 3A should be read with that in mind. The decline of ln v across frequencies is reproduced, and it is again larger than the growth mechanism allows.""",
"""rows = []
for h in (24, 6):
    a, b = f4a[f4a.hours == h], f4b[f4b.hours == h]
    T = treatment_means(a, b)
    T["ln_v_growth_pred"] = T.ln_v.iloc[0] * T.w_coop / T.w_coop.iloc[0]
    rows.append(T.assign(hours=h))
pd.concat(rows)[["hours", "p", "ln_v", "ln_v_growth_pred", "ln_G", "w_coop", "w_cheat"]].round(2)""",
"""md:`ln_v_growth_pred` is the growth mechanism's prediction, scaled to match the 1:1000 treatment: it falls too little at 24 h, and at 6 h, when the cultures had grown about ten-fold and equally at every frequency, it predicts no frequency dependence. The 6 h data are too noisy to say more.

## Summary

* **Data.** Relative fitness and productivity for three strain pairs, read from raster figures; refitting the published regressions reproduces the published exponents.
* **Linear null vs saturating benefit.** A linear benefit predicts relative fitness independent of frequency. A saturating benefit in a well-mixed population of random groups reproduces the observed decline of cheater fitness with cheater frequency: for pair A far better than the linear null (ΔAIC ≈ 23 on relative fitness; 11 on the fitness of each type), for pair C better but less decisively, and for pair B the linear null is enough (no frequency dependence beyond the 1:1000 treatment). Pair A's fit has a stable mixture of producers and cheaters, and its productivity peaks at more producers than that mixture, as the theory predicts.
* **Identifiable from relative fitness alone:** the equilibria and their stability, the sign of the benefit's curvature, and the product of assay length and curvature. **Not identifiable:** the cost (exactly confounded with a linear part of the benefit), the group size, and the degree of saturation. Adding final density identifies the cost and weakly the group size, but only up to the paired treatment means.
* **Comparison with the paper's interpretation.** The paper attributes the frequency dependence to cooperation-dependent growth. That mechanism predicts ln v proportional to producer generations, which change by 10% to 40% across frequencies, whereas ln v falls by 70% or more and, for pair A, changes sign; it fits about as well as the linear null. The paper's growth models (their Eq. 13 on relative fitness, Eqs. 15-16 on the fitness of each type) both fit worse than the saturating benefit for pairs A and C. Only the paper's descriptive power law in log cheater proportion fits ln v better than the NLPGG, and that advantage comes from the 1:1000 treatment.
* **Structure and nonlinearity.** In the paper's language the game in random groups of size n has relatedness r = 1/n: a cell's own contribution is part of its own environment. The best fit (n = 2) is a saturating benefit with a large private share, which in their terms is their mechanism (1) rather than (2).
* **Caveats.** The data are digitised from raster figures and some replicates are hidden; the fitness and density points cannot be paired within treatments; the 1:1000 treatment rests on very few cheater colonies; and pair A's v < 1 at 100:1 was not repeated in the Fig. 4 experiment. Strain A's cheater is a methionine auxotroph made by UV mutagenesis, so part of its cost may be pleiotropic; that affects c, not the frequency dependence.""",
])
nbf.write(nb12, OUT / "12_rossgillespie2007_reanalysis.ipynb")
print("written 12 to", OUT)
