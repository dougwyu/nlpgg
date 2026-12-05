# nlpgg — nonlinear public goods games

Companion code to Archetti, Scheuring & Yu, *A Primer on Nonlinear Public Goods* (in preparation),
in **Python, R and Mathematica**.

Public goods in biology are almost never linear in the number of contributors. With a
nonlinear (e.g. sigmoid) benefit, cooperators and defectors can coexist stably in a
well-mixed population, with no assortment and no enforcement. This package turns that
argument into tools that you can apply to your own system:

* compute the replicator dynamics of public goods games in randomly formed groups of size
  *n* for any benefit function (linear, sigmoid, threshold, power, double sigmoid), with
  equilibria, their stability and critical costs;
* **fit the benefit function to data**: growth of mixed populations, cooperator and
  defector fitness measured separately or as their ratio (relative fitness), or benefit
  measured against the number of cooperators;
* test every fit against the **linear (Hardin / N-person Prisoner's Dilemma) null model**,
  so the tool can also tell you when your data do *not* support a nonlinear public good;
* report how the conclusion (Tragedy, stable coexistence, or fixation of cooperation)
  depends on group size and cost, which most datasets do not pin down;
* simulate a genuinely well-mixed population with no demes (Károlyi & Scheuring 2024),
  with variable group size and population density;
* predict the global outcome when groups are founded by a few random individuals
  (Simpson's paradox);
* re-analyse published experiments: Gore et al. (2009), Chuang et al. (2009, 2010) and
  MacLean et al. (2010) are included, with their data.

> **Status:** work in progress, private until the primer is submitted. See
> [`NEWS.md`](NEWS.md) for what has changed.

## Three versions

| | folder | tutorials | status |
|---|---|---|---|
| **Python** (main version) | `src/nlpgg/` | `tutorials/*.ipynb` (executed, with outputs) | 185 tests; the version [Paper2Agent](#paper2agent) turns into an agent |
| **R** | [`r/`](r/README.md) | `r/tutorials/*.Rmd`, rendered to [Markdown with figures](r/tutorials/) | tests against values from the Python version (49 checks); `R CMD check` passes cleanly |
| **Mathematica** | [`mathematica/`](mathematica/README.md) | `mathematica/*.nb` (tutorials 1–5) | tested in Mathematica 15.0.1: all five notebooks run without error messages, and the Gore fits agree with Python and R |

All three share the datasets in `data/` and give the same numbers. Random numbers differ, so
simulated datasets and single simulation runs differ in detail.

## Install

**Python** (≥ 3.10; numpy, scipy, matplotlib, pandas):

```bash
git clone https://github.com/dougwyu/nlpgg && cd nlpgg
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

**R** (≥ 4.0; base R only):

```r
remotes::install_github("dougwyu/nlpgg", subdir = "r")
# while the repository is private, from a local clone:
install.packages("nlpgg/r", repos = NULL, type = "source")
```

## Quick start (Python)

**Mathematica:** open a notebook in `mathematica/`; its first cell loads `NLPGG.wl`.

The R and Mathematica functions have the same names in their own style (`fit_mean_fitness()`
in R, `FitMeanFitness[]` in Mathematica); see the READMEs in `r/` and `mathematica/`.

```python
import nlpgg
from nlpgg.benefits import make_benefit

# Dynamics (manuscript Box 1, Eqs. 8-9)
b = make_benefit("logistic", h=0.5, s=10)
print(nlpgg.equilibria(b, n=10, c=0.15))
# x=0 stable, 0.36 unstable, 0.64 stable (coexistence), x=1 unstable
print(nlpgg.critical_cost(b, n=10))         # highest cost at which cooperation can persist

# Fit growth of mixed populations (x = producer fraction) and compare with the linear null
fit = nlpgg.fit_mean_fitness(x, growth, n=10, c=0.12)
print(fit.summary())
nlpgg.compare_models(nlpgg.fit_mean_fitness, x, growth, n=10, c=0.12)

# Better: cooperator and defector fitness measured separately (identifies the cost)
fit = nlpgg.fit_type_fitness(x, w_coop, w_def, n=10)

# How robust is the conclusion to the unknown group size and cost?
m = nlpgg.conclusion_map(ns=(3, 5, 10, 20, 40), fit_fn=nlpgg.fit_mean_fitness,
                         fit_args=(x, growth), fit_kwargs=dict(c=0.12))

# Well-mixed agent-based model with no demes (Károlyi & Scheuring)
from nlpgg import wellmixed
b = make_benefit("threshold", k=3)
sim = wellmixed.simulate_pairwise(b, N=8, c=0.1, x0=0.7, K=2000, s=0.6)
print(sim.mean_last(100))                   # ≈ 0.57, the replicator equilibrium
```

## Package layout (Python)

| module | content |
|---|---|
| `nlpgg.benefits` | benefit functions b(i): linear, logistic (normalised, as in the manuscript), threshold, power, double logistic |
| `nlpgg.dynamics` | W_C, W_D, mean fitness, gradient of selection, equilibria and stability, critical cost, cost scans, integration |
| `nlpgg.fit` | fitting to four kinds of data (mixture growth, type-specific fitness, relative fitness, benefit curve), AIC comparison with the linear null model, group-size profiles, (n, c) conclusion maps |
| `nlpgg.wellmixed` | Károlyi & Scheuring: pairwise-comparison agent-based model, variable group size, density dependence |
| `nlpgg.founders` | groups founded by a Poisson number of individuals (Simpson's paradox) |
| `nlpgg.frequency` | fitting changes in producer frequency from competition experiments (one cost per condition, optional positive assortment), and rest points read straight off such data (Python only for now) |
| `nlpgg.theory` | exact results as checks on data (Python only for now): the five outcomes of an S-shaped benefit, the slope rule and the growth-peak prediction, parameter sets that fit mixture growth equally well, bounds on the cost from yield and from a stable mixture, largest group size, AICc, multi-start and bootstrap helpers |
| `nlpgg.llm_agents` | one-shot public goods games played by LLM agents: payoffs, equilibrium predictions, per-condition summaries and tests for the trial data (Python only) |
| `nlpgg.gore2009` | Gore et al. (2009) model, its exact mapping to a nonlinear public goods game, and fitting to their data |
| `nlpgg.maclean2010` | MacLean et al. (2010) data, the paper's independent measurements (growth rates, chemostat cost), and a weighted joint fit of yield and relative fitness, including any non-decreasing and an unconstrained benefit (Python only) |
| `nlpgg.mielke2019` | Mielke et al. (2019) snake alarm calls as a volunteer's dilemma: audience size from arrival times, calling models (volunteer's dilemma, linear, redundancy, logistic), random effects, cluster bootstrap and SIMEX (Python only) |
| `nlpgg.smith2010` | Smith et al. (2010) generalised Hamilton's rule: their regression, Taylor terms and moments; island-model and random-group selection gradients for any pair of cooperator and cheater fitness functions; log-scale public goods fits with shared or genotype-specific benefit (Python only) |
| `nlpgg.plotting` | figures in the style of manuscript Figs. 2 and 3 |

## Tutorials

Tutorials 1–5 exist in Python (`tutorials/NN_*.ipynb`), R (`r/tutorials/NN_*.Rmd`) and
Mathematica (`mathematica/NN_*.nb`) with the same content; tutorials 6 onwards are Python only
(the R and Mathematica ports of tutorials 7 and 8 are still to do).

| notebook | content |
|---|---|
| `tutorials/01_nonlinear_pgg_basics.ipynb` | Linear vs sigmoid dynamics; effect of inflection and steepness; critical cost; (n, c) map (manuscript Fig. 2) |
| `tutorials/02_fitting_mixed_population_data.ipynb` | Fitting mixture data; recovering parameters; linear null model; why mean fitness alone does not identify group size or cost (synthetic data) |
| `tutorials/03_gore2009_reanalysis.ipynb` | Gore et al. (2009): their yeast model is a nonlinear public goods game with n = 1/ε ≈ 100; mean-field vs full game; test against their equilibrium data |
| `tutorials/04_wellmixed_karolyi_scheuring.ipynb` | Károlyi & Scheuring: no demes needed; variable group size; density dependence and abrupt collapse of cooperation |
| `tutorials/05_chuang_simpson_and_saturation.ipynb` | Chuang et al. (2009, 2010): producers lose within every group; Simpson's paradox predicted from group-level data; a saturating benefit reverses selection |
| `tutorials/06_llm_agents.ipynb` | **Python only.** LLM agents in one-shot linear and nonlinear games: observed cooperation against the equilibrium, framing, and the agents' reasoning (see [Applications](#applications-llm-agents)) |
| `tutorials/07_archetti2015_igf2.ipynb` | **Draft.** Archetti et al. (2015), IGF-II producers in cancer cells: a threshold and a stable mixture read straight off competition data at 10 serum levels, moving towards each other as the cost rises; linear rejected; rest points robust to group size, benefit shape not identified; at a realistic group size, positive assortment is needed. Python only |
| `tutorials/08_maclean2010_reanalysis.ipynb` | **Python only for now** (R and Mathematica ports to do). MacLean et al. (2010): yield and relative fitness of yeast invertase mixtures; linear null, what is identifiable, and two exact cost bounds that rule out every non-decreasing benefit |
| `tutorials/09_smith2010_reanalysis.ipynb` | **Python only.** Smith et al. (2010), *Myxococcus* cooperators and cheaters: log-scale fits of type-specific fitness with shared or genotype-specific benefit; conclusions checked against their generalised Hamilton's rule; random groups vs island model at the same relatedness |
| `tutorials/10_mielke2019_reanalysis.ipynb` | **Python only.** Mielke et al. (2019): sooty mangabey snake alarm calls as a volunteer's dilemma; calling probability against audience size estimates c/b; repeated measures and noise in audience size |
| `tutorials/11_kennedy2021_reanalysis.ipynb` | **Python only.** Kennedy et al. (2021), *Polistes canadensis* paper wasps: a benefit curve from brood-transition data, diminishing returns to helping against the worker-to-brood ratio, and what the fitted shape predicts about workers drifting between colonies |
| `tutorials/12_rossgillespie2007_reanalysis.ipynb` | **Python only.** Ross-Gillespie et al. (2007): cheater relative fitness in *Pseudomonas* fitted as ln v = −A β(x); linear null vs saturating benefit; what relative fitness alone identifies; comparison with the paper's models |
| `tutorials/13_what_the_theory_predicts.ipynb` | **Python only.** By Marco Archetti, for experimenters: the five outcomes of an S-shaped benefit; mixtures grow fastest above the stable mixture; why growth of mixtures cannot fix the equilibria without the cost; largest group size with producers (uses `nlpgg.theory`) |

## Applications: LLM agents

The same theory applied to AI agents. In one-shot games with 30 independent Claude agents, the agents
never cooperated under linear returns and always cooperated at low cost under sigmoid returns, but their
cooperation did not follow the equilibrium: it was non-monotonic in cost, and a single sentence of framing
reversed it. Data, the experiment runner, an evolutionary simulator and a script that reproduces the paper
are in [`applications/llm_agents/`](applications/llm_agents/README.md); start with tutorial 06.

## Video

A three-part explainer for microbiologists and behavioural ecologists is being planned in
[`video/`](video/) (see its [README](video/README.md) for the plan and decisions so far):

* [`video/episode1_storyboard.html`](video/episode1_storyboard.html): sketched storyboard for
  episode 1, *The model*, with draft narration.
* [`video/scene3_real_curves.mp4`](video/scene3_real_curves.mp4): a 26-second test animation
  in which Hardin's equal steps bend into the wolf and yeast benefit curves.

GitHub does not display either file, so download them and open them on your computer. Either
use **Code → Download ZIP** on the repository's front page, or open each file's page and click
the **Download raw file** arrow at the top right. Right-clicking a file name and saving the
link saves a GitHub web page, not the file.

## Model

A large, well-mixed population has a fraction $x$ of cooperators. It is split at random
into groups of $n$ individuals; there is no assortment, so the number of *other*
cooperators in a focal individual's group is binomial,

```math
p_{i,m}(x) \;=\; \binom{m}{i}\, x^{i} (1-x)^{m-i}, \qquad m = n-1 .
```

Every member of a group with $i$ cooperators receives the benefit $b(i)$, scaled so that
$b(0)=0$ and $b(n)=1$; each cooperator pays the cost $c$, so $c$ is a cost/benefit ratio.
The expected fitness of a cooperator and of a defector are

```math
W_C(x) \;=\; \sum_{i=0}^{n-1} p_{i,n-1}(x)\, b(i+1) \;-\; c,
\qquad
W_D(x) \;=\; \sum_{i=0}^{n-1} p_{i,n-1}(x)\, b(i),
```

and the cooperator frequency follows the replicator equation

```math
\dot{x} \;=\; x(1-x)\,\beta(x),
\qquad
\beta(x) \;=\; W_C - W_D \;=\; \sum_{i=0}^{n-1} p_{i,n-1}(x)\,\Delta b_i \;-\; c,
\qquad
\Delta b_i = b(i+1) - b(i).
```

Rest points are $x=0$, $x=1$ and the roots of $\beta(x)=0$; an interior root is stable
when $\beta$ changes sign from $+$ to $-$. With a **linear** benefit, $b(i)=i/n$, the
gradient is constant, $\beta = 1/n - c$, so for $c > 1/n$ defectors always win (Hardin's
Tragedy). With a **sigmoid** benefit, $\beta(x)$ is hump-shaped and can cross zero twice,
giving an unstable threshold and a stable mixture of cooperators and defectors. The
default nonlinear benefit is the normalised logistic (manuscript Box 1)

```math
b(i) \;=\; \frac{\ell(i) - \ell(0)}{\ell(n) - \ell(0)},
\qquad
\ell(i) \;=\; \frac{1}{1 + e^{\,s\,(h - i/n)}},
```

with inflection point $h$ (concave as $h \to 0$, convex as $h \to 1$) and steepness $s$
(linear as $s \to 0$, a threshold at $k = hn$ as $s \to \infty$).

**What experiments measure.** The mean fitness of a mixed population is the Bernstein
polynomial of $b$, minus a linear cost term,

```math
\overline{W}(x) \;=\; x\,W_C + (1-x)\,W_D \;=\; \sum_{j=0}^{n} p_{j,n}(x)\, b(j) \;-\; c\,x ,
```

which is what growth of mixtures estimates (`fit_mean_fitness`). Because averaging smooths
$b$, mean fitness alone barely separates $n$ from the steepness $s$. It cannot separate $c$
from the curve at all: moving a straight line from the cost into the benefit leaves
$\overline{W}(x)$ exactly unchanged, but moves the equilibria (`theory.equivalent_fits`;
tutorial 13). Rest points are where the growth curve has slope $(n-1)$ times the cost in
units of growth, so the conclusion needs that cost. Fitting $W_C$ and $W_D$ separately
(`fit_type_fitness`) identifies all three.

**Variants included.**

* *Variable group size.* If each focal individual's group size $N$ is drawn from a
  distribution $w_N$, the gradient is the average $\bar\beta(x) = \sum_N w_N\,\beta_N(x)$
  (`wellmixed.gradient_variable_n`).
* *Density dependence* (Károlyi & Scheuring). With $K$ sites and death rate $d$, a
  fraction $1-d$ of sites is occupied at equilibrium and empty sites act like defectors,
  so with $q$ the cooperator frequency among individuals the gradient is
  $\beta\big(q(1-d)\big)$ and interior equilibria are $q^{\ast} = x^{\ast}/(1-d)$
  (`wellmixed.density_dependent_equilibria`).
* *Gore et al. (2009).* Their payoffs
  $P_C = [\varepsilon + x(1-\varepsilon)]^{\alpha} - c$ and
  $P_D = [x(1-\varepsilon)]^{\alpha}$ are exactly $b(i) = (i/n)^{\alpha}$ with
  $n = 1/\varepsilon$, evaluated at the mean group composition (`gore2009`).
* *Few founders* (Chuang et al. 2009). With groups founded by a Poisson number of
  individuals of mean $\lambda$, group growth $w(p)$ and within-group change $\Delta p(p)$,
  the global change is
  $\Delta \bar p = \dfrac{\mathbb{E}\left[w(p)\,\big(p + \Delta p(p)\big)\right]}{\mathbb{E}\left[w(p)\right]} - \mathbb{E}[p]$
  (`founders.global_change_poisson`).

## What the re-analyses show

* **Mean fitness alone is not enough** (notebook 2, simulated data). Growth of mixtures
  rarely identifies group size or cost, and a wrong group size can flip the conclusion
  from coexistence to Tragedy. Measuring cooperator and defector fitness separately
  recovers all parameters.
* **Gore et al. 2009** (notebook 3). Their snowdrift model is exactly a nonlinear public
  goods game with b(i) = (i/n)^α and n = 1/ε, evaluated at the mean group composition; the
  "private benefit" ε is a cooperator's 1/n share of its own contribution. Against their
  42 equilibrium measurements, a linear benefit fails. With the cost scale free, the fit
  recovers their published ε ≈ 0.01 and α ≈ 0.15, but only if the histidine cost acting
  in competition is about 1/7 of the cost they measured (κ ≈ 0.13). Even then the model
  misses the magnitudes at high histidine by about 10×.
* **Károlyi & Scheuring** (notebook 4). A population with no groups at all reproduces the
  replicator equilibria. The effect of variable group size, previously found by
  simulation only, follows directly from the replicator equation.
* **MacLean et al. 2010** (notebook 8). The workflow of notebook 3 applied to a second
  experiment on the same yeast system, with yield and relative fitness of mixtures on agar.
  The linear null is rejected (yield is curved at every sucrose level on agar; relative
  fitness of producers crosses 1), and the stable mixture is identified (about 0.37 well
  mixed, 0.46 structured, matching the authors). Group size and cost are not identified.
  Fitting both measurements with one model shows that the benefit must fall when producers
  dominate, as the authors' metabolic mechanism implies: no constant-cost game with a
  non-decreasing benefit fits both at any group size, while a benefit that peaks in mixed
  groups does, with a cost close to the one measured in a chemostat. In shaken liquid
  producer frequency had no detectable effect on yield.
* **Chuang et al. 2009–2010** (notebook 5). Producers lose inside every mixture, and
  growth is only weakly sigmoid; their global increase is Simpson's paradox in small
  founding groups, and it is predicted in shape from the group-level data. Making
  nonproducers more sensitive to the signal saturates the benefit 50–100× earlier, which
  explains why selection reversed.
* **Smith et al. 2010** (notebook 9). The same workflow on *Myxococcus* cooperators and
  cheaters, checked against the authors' own generalised Hamilton's rule. Fitted on the
  log scale, the benefit is strongly nonlinear with increasing returns (linear rejected
  by about 100 AIC units), and the fit recovers their published conclusions: cooperators
  favoured in the experimental population by 0.010 to 0.022 spores per cell (theirs 0.014), cheaters
  excluded only above r1 ≈ 0.5 to 0.7 (theirs 0.6), and coexistence when well mixed. Because
  both types were measured, the data also reject a shared benefit: cheaters convert the
  cooperators' good into spores about 6 times as efficiently (their negative d). The level
  of well-mixed coexistence (their ≥ 40%) is not identified, since no mixtures lie between
  10% and 50% or 50% and 90%.
* **Mielke et al. 2019** (notebook 10, the first behavioural case). Snake alarm calls in
  sooty mangabeys fit a volunteer's dilemma (threshold benefit, k = 1) as well as a
  descriptive curve, giving c/b ≈ 0.45 (90% interval about 0.30 to 0.65 with individuals
  resampled). Measurement error in audience size moves it from about 0.2 to 0.6, and the
  fit needs about one unrecorded individual per audience. Audience size alone does not
  separate the volunteer's dilemma from a linear benefit with variable costs; the drop in
  calling after a call has been heard does.
* **Kennedy et al. 2021** (notebook 11, *Polistes* wasps). From the paper's own brood
  transitions, per-brood productivity is a concave function of the worker-to-brood ratio
  (power α ≈ 0.8; the authors' family gives T ≈ 3, the value they assumed), once the curve
  is anchored at zero workers and declining colonies are set aside. The curvature is only
  loosely identified, and families that fit equally well disagree about whether helping a
  less related colony pays: the answer depends on the curve at low worker-to-brood ratios.
* **Ross-Gillespie et al. 2007** (notebook 12, Python only). *Pseudomonas* pyoverdine
  cheaters, with relative fitness from competition assays as the data. A saturating benefit
  in a well-mixed population reproduces the fall in cheater fitness with cheater frequency:
  much better than the linear null for strain pair A (ΔAIC ≈ 23), less decisively for C,
  and not needed for B. Relative fitness alone identifies the equilibria and the sign of
  the benefit's curvature, but not the cost or the group size. The paper's
  cooperation-dependent growth mechanism fits about as well as the linear null.

## Data

Published datasets are in `data/`. They were extracted from the vector graphics of the
PDFs (exact plotted coordinates, calibrated against axis ticks), not digitised by hand;
each CSV has a `source` column. `data/README.md` lists the files, the CSV templates for
your own data, and candidate datasets still to add. The extractor is `dev/vecfig.py`.

Published papers being considered for reanalysis next (Smith et al. 2010, Mielke et al. 2019, Kennedy et al. 2021, Sanchez & Gore 2013), with notes on data
availability and open decisions, are tracked in [TODO.md](TODO.md). Recent changes are in [NEWS.md](NEWS.md).

## Contributing

* **New reanalyses of published papers** go in `reanalyses/<key>/`, one folder and one
  pull request per paper, not in `tutorials/`. See [reanalyses/README.md](reanalyses/README.md)
  for the layout, the analysis rules and the `summary.yaml` schema; the generated index of
  every paper (the draft Supplementary Information table) is
  [reanalyses/INDEX.md](reanalyses/INDEX.md). Per-paper pull requests leave this README,
  `NEWS.md`, `TODO.md`, `data/README.md` and `dev/make_notebooks.py` alone.
* **Python is the reference version.** Change it first, then bring R and Mathematica into
  line; the R tests compare against numbers from the Python package, so they show what no
  longer matches.
* **Python tutorials** are generated by `dev/make_notebooks.py`. Edit that script,
  regenerate, and re-execute **all** notebooks, because regenerating overwrites the
  executed copies:

  ```bash
  python dev/make_notebooks.py tutorials
  for f in tutorials/*.ipynb; do jupyter nbconvert --to notebook --execute --inplace "$f"; done
  ```
* **R:** edit `r/R/*.R`; regenerate help pages with `roxygen2::roxygenise()`; re-render the
  tutorials (command in `r/README.md`); run `R CMD check`.
* **Mathematica** notebooks are generated by `dev/make_mathematica.py` (it syntax-checks every
  input cell if `pip install Mathics3` is available).
* **Data:** add CSV files to `data/` with a `source` column, then copy them into
  `r/inst/extdata/` so the R package bundles them.
* Run `pytest -q` (and the R tests, if R code changed) before pushing, and add a line to
  `NEWS.md`.

## Paper2Agent

The repository is laid out for [Paper2Agent](https://github.com/jmiao24/Paper2Agent),
which turns each tutorial notebook into a set of agent tools. Paper2Agent needs a public
repository; once this one is public, run it with this repository's URL and a project
directory (see the Paper2Agent README for the current command).

## Citation

Archetti M, Scheuring I, Yu DW. A primer on nonlinear public goods. (in preparation)

## License

MIT; see `LICENSE`.
