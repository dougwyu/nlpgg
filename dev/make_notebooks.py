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

for name, book in [("01_nonlinear_pgg_basics.ipynb", nb1),
                   ("02_fitting_mixed_population_data.ipynb", nb2),
                   ("03_gore2009_reanalysis.ipynb", nb3),
                   ("04_wellmixed_karolyi_scheuring.ipynb", nb4),
                   ("05_chuang_simpson_and_saturation.ipynb", nb5),
                   ("06_llm_agents.ipynb", nb6)]:
    nbf.write(book, OUT / name)
print("written to", OUT)

# ---------------------------------------------------------------- 08
# Kept as its own block with its own write call, after the loop above, so that it
# merges cleanly with other tutorials added in parallel.
SETUP8 = SETUP + """
import warnings
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from nlpgg import fit as F, theory as th
pd.set_option("display.width", 200)
warnings.filterwarnings("ignore", category=RuntimeWarning)
aic = lambda rss, m, k: m * np.log(rss / m) + 2 * k"""

nb8 = nb([
"""md:# 8. Ross-Gillespie et al. (2007): frequency-dependent cheating in *Pseudomonas*

Ross-Gillespie, Gardner, West & Griffin (2007) *Am Nat* 170:331 (doi:10.1086/519860). **Python only**; there is no R or Mathematica version of this tutorial yet.

*Pseudomonas aeruginosa* secretes pyoverdine, a siderophore that scavenges iron for any cell nearby. Non-producing mutants ("cheaters") were competed against producers at initial cheater:producer ratios from 1:1000 to 100:1, for three independent strain pairs (A, B, C), in shaken iron-limited medium. The relative fitness of cheaters, v (the change in their odds over 24 h), and the final density of the mixture both fell as cheaters became more common.

This tutorial runs the system through the same workflow as tutorials 2, 3 and 5: get the data, fit a linear benefit (the null) and a saturating one, and ask what the data can identify. The new feature is that the data are **relative fitness** from competition assays rather than growth of mixtures, which needs one more fitting function, `nlpgg.fit_relative_fitness`.

**The paper's interpretation.** Their models give two routes to frequency dependence under strong selection: (1) *population structure*, where a cell's social environment is enriched for its own genotype (relatedness r between 0 and 1, their Eq. 7 and Fig. 1); and (2) *cooperation-dependent growth*, where cultures with more producers grow for more generations, so cheaters have longer to exploit them (their Eqs. 10-16, Fig. 2). Both are presented as kin selection models with strong selection. They shook the cultures to remove (1) and concluded that the data support (2): the experiment was designed to exclude relatedness through population structure, not to demonstrate it. Because their models make predictions for the same quantities, the fitted NLPGG can be compared with them directly; that comparison is a by-product of applying the tool, made in the second half.

**Steps.** (1) Data, and a check against the published regressions. (2) Linear null vs saturating benefit, fitted to relative fitness. (3) What relative fitness alone identifies. (4) Comparison with the paper's models. (5) Adding productivity: fitness of each type. (6) The shorter-growth experiment.""",
SETUP8,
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

with A the length of the assay in units of the benefit. `nlpgg.fit_relative_fitness` fits this. Two consequences follow at once:

* **Linear benefit (the N-person Prisoner's Dilemma): ln v is constant.** This is Hamilton's frequency independence, the paper's Eq. 3.
* **Saturating (concave) benefit: v falls as cheaters become common.** When producers are rare, a producer's own contribution is on the steep part of the curve, so it gains most from producing exactly where cheaters are common. v = 1 where β = 0, so a sign change in ln v marks a stable mixture.

No relatedness and no change in growth period is needed. The fits below use every replicate, with x = 1 − cheater proportion.""",
"""def models_rel(a, ns=(2, 3, 5, 10, 30)):
    x, y = 1 - a.cheater_frac.values, np.log(a.v.values)
    out = [("linear (constant ln v)", F.fit_relative_fitness(x, y, n=2, kind="linear"))]
    for n in ns:
        for kind in ("power", "logistic"):
            out.append((f"{kind}, n = {n}", th.multistart(F.fit_relative_fitness, x, y, n=n, kind=kind)))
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
        ax[j].plot(1 - xs, F.relative_fitness_curve(fits[name], xs), label=name)
    ax[j].set_xscale("log"); ax[j].axhline(0, color="grey", lw=0.8); ax[j].set_title(f"pair {pair}")
    ax[j].set_xlabel("initial cheater proportion"); ax[j].set_xlim(5e-4, 1.2)
ax[0].set_ylabel("ln v"); ax[0].legend(frameon=False, fontsize=8); plt.tight_layout()""",
"""md:## What relative fitness can and cannot identify

`theory.equivalent_relative_fits` returns a family of parameter sets that give *exactly* the same ln v at every x: add a linear term to the benefit, b → (b + λ i/n)/(1 + λ), and adjust c and A. Within the family β is only rescaled, so:

* **identified:** where v = 1 (the equilibria) and their stability; the sign of the benefit's curvature, because the slope of ln v against x is −A (n − 1) times a weighted average, with positive weights, of the second differences of b (so cheaters doing better when producers are common means a concave, saturating benefit); and the product of the duration A and that curvature;
* **not identified:** the cost c (it trades exactly against a linear part of the benefit), A separately from the curvature, and the group size n (it trades against steepness).""",
"""f = dict(rel["A"])["power, n = 2"]
fam = pd.DataFrame(th.equivalent_relative_fits(f, lams=[-0.3, 0, 0.5, 1, 3, 10]))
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
nbf.write(nb8, OUT / "08_rossgillespie2007_reanalysis.ipynb")
print("written 08 to", OUT)
