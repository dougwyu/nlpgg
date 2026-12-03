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

# ---------------------------------------------------------------- 11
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
nbf.write(nb11, OUT / "11_kennedy2021_reanalysis.ipynb")

for name, book in [("01_nonlinear_pgg_basics.ipynb", nb1),
                   ("02_fitting_mixed_population_data.ipynb", nb2),
                   ("03_gore2009_reanalysis.ipynb", nb3),
                   ("04_wellmixed_karolyi_scheuring.ipynb", nb4),
                   ("05_chuang_simpson_and_saturation.ipynb", nb5),
                   ("06_llm_agents.ipynb", nb6)]:
    nbf.write(book, OUT / name)
print("written to", OUT)
