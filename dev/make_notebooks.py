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

The population really does sit at K(1−d) in the simulation. The cooperator frequency fluctuates around the prediction (finite-population drift; across replicate runs the long-run mean is within about 0.01 of it):""",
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

# ---------------------------------------------------------------- 08
# Written by Marco Archetti for his code review (dev/review_checks/REVIEW_2026-11-26.md).
nb8 = nb([
"""md:# 8. What the theory predicts, and what mixture data can and cannot tell you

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
                   ("08_what_the_theory_predicts.ipynb", nb8)]:
    nbf.write(book, OUT / name)
print("written to", OUT)
