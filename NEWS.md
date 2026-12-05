# News

Changes to nlpgg, newest first. Python, R and Mathematica are versioned together; all are at
0.1.0 (development, not yet released).

## 2026-12-05

* **`reanalyses/`: one folder per published paper**, for the manuscript's Supplementary
  Information. Each holds an SI entry (`README.md`), a machine-readable `summary.yaml`, its
  data, extraction and analysis scripts, and a test. `reanalyses/build_index.py` checks every
  `summary.yaml` and writes `INDEX.md` and `index.csv`; `reanalyses/SEARCH.md` logs how
  datasets are found. The eight tutorial reanalyses have summary entries pointing at their
  notebooks. `pytest` now collects `reanalyses/` too, and `pyyaml` is in the `dev` extras.

## 2026-12-04

* **`pdfplumber` is now in the `dev` extras.** `tests/test_maclean2010.py` and the
  extraction scripts in `dev/` (`vecfig.py`, `extract_maclean2010.py`,
  `extract_smith2010.py`) need it; without it `pip install -e ".[dev]"` left one test failing.

## 2026-12-03

### MacLean et al. (2010) reanalysis (Python only)

* **New data**: `data/maclean2010_fig1_titre.csv` (yield of mixtures, Fig. 1),
  `maclean2010_fig2_relative_fitness.csv` (relative fitness of producers, two treatments,
  Fig. 2) and `maclean2010_si_titre.csv` (yield at 0.01% and 0.1% sucrose and in shaken
  liquid, Text S1). Figs. 1 and 2 are raster images and were read from the pixels; the SI
  figures are vector-extracted. `dev/extract_maclean2010.py` rebuilds all three. Copied to
  `r/inst/extdata/`.
* **New tutorial 8** (`tutorials/08_maclean2010_reanalysis.ipynb`, Python only; R and
  Mathematica ports to do): the workflow of tutorial 3 (Gore et al. 2009) applied to a
  second dataset from the same yeast system. The linear null is rejected and the stable
  mixture (about 0.37 well mixed, 0.46 structured) is identified; group size and cost are
  not. Fitting yield and relative fitness together needs a benefit that falls when
  producers dominate, as the authors' mechanism implies.
* **New**: `fit_relative_fitness()` and `relative_fitness()` in `nlpgg.fit`, for data
  given as cooperator fitness divided by defector fitness, r = (k + W_C)/(k + W_D).
* **New**: `theory.min_cost_from_yield()` and `theory.max_cost_at_rest_point()`, two bounds
  on the cost that hold for any non-decreasing benefit and any group size.
* **New module** `nlpgg.maclean2010`: data loader, the paper's independent measurements, and
  a weighted joint fit with `monotone` (any non-decreasing) and `free` benefits.

### Mielke et al. (2019): snake alarm calls as a volunteer's dilemma

* **New tutorial 10** (Python only), `tutorials/10_mielke2019_reanalysis.ipynb`: sooty
  mangabey snake alarm calls fitted as a volunteer's dilemma. The fit gives c/b ≈ 0.45
  (90% interval 0.30 to 0.65 with individuals resampled; 0.2 to 0.6 under plausible
  error in audience size). Includes a linear-benefit null with variable costs, a
  redundancy benefit b(i) = 1 − q^i that nests the volunteer's dilemma at q = 0, random
  effects for individuals, cluster bootstraps and a SIMEX correction.
* **New data**: `data/mielke2019/` (also in `r/inst/extdata/`), the raw data deposited on
  Mendeley Data (doi:10.17632/2c62k4xgsb.1, CC BY 4.0), tidied by `dev/mielke2019_tidy.py`.
* **New functions**: `theory.volunteers_dilemma_equilibrium(n, c)` (x* = 1 − c^(1/(n−1)),
  for real n) and its inverse `theory.volunteers_dilemma_cost(n, x)`; module
  `nlpgg.mielke2019` (not imported by `nlpgg/__init__.py`; use
  `from nlpgg import mielke2019`). Tests in `tests/test_mielke2019.py` check the closed
  forms against `nlpgg.dynamics`.

### Smith et al. (2010) reanalysis (tutorial 9, Python only)

* **New:** `data/smith2010_*.csv` (Figs. 2A, 2C and 3A of Smith, Van Dyken & Zee 2010,
  extracted from the PDF's vector graphics by `dev/extract_smith2010.py`; also in
  `r/inst/extdata/`).
* **New:** module `nlpgg.smith2010` (not imported by `nlpgg/__init__.py`; use
  `from nlpgg import smith2010`): their ANCOVA and sequential F tests, the Taylor terms
  b, c, d and the moments of their generalised Hamilton's rule, the island-model and
  random-group selection gradients for any cooperator and cheater fitness functions, and
  `fit_type_fitness_log`, a log-scale fit with a shared, amplitude-only or separate
  benefit per genotype. Tests in `tests/test_smith2010.py`.
* **New:** `tutorials/09_smith2010_reanalysis.ipynb`: the fitting workflow applied to
  *Myxococcus* cooperators and cheaters, with the conclusions checked against the
  authors' generalised Hamilton's rule (their model, refitted from the digitised figure,
  reproduces their F statistics, cost, inclusive fitness effect and Fig. 3A).

### Kennedy et al. 2021 re-analysis (tutorial 11, Python only)

* **New tutorial `11_kennedy2021_reanalysis.ipynb`** on *Polistes canadensis* paper wasps
  (Kennedy, Sumner, Botha, Welton, Higginson & Radford 2021 *Nat Ecol Evol* 5:468).
  Per-brood productivity is computed from the published brood-transition counts as a
  Markov chain, then fitted against the worker-to-brood ratio with i/n = ψ. With the
  intercept fixed at zero the benefit is concave (power α ≈ 0.8, the authors' family
  T ≈ 3), but only loosely identified; n and c are not identifiable from these data.
* **New data:** `data/kennedy2021_brood_transitions.csv` (471 colony-observations, reformatted
  from the paper's supplementary files by `dev/kennedy2021_extract.py`) and
  `data/kennedy2021_benefit_curve.csv` (the binned benefit curve, template format), also in
  `r/inst/extdata/`.

### Ross-Gillespie et al. 2007 reanalysis (tutorial 12)

* **New: tutorial 12** (`tutorials/12_rossgillespie2007_reanalysis.ipynb`, Python only):
  *Pseudomonas* pyoverdine cheaters run through the usual workflow (data, linear null vs
  saturating benefit, what relative fitness alone identifies), with a comparison against
  the paper's growth and structure models.
* **New: `fit_log_relative_fitness()`** fits the log relative fitness of defectors from
  competition assays, ln v = −A β(x); `log_relative_fitness_curve()` gives its predictions,
  `type_fitness_from_competition()` turns relative fitness plus final density into each
  type's log fold growth for `fit_type_fitness()`, and `theory.equivalent_log_relative_fits()`
  returns the exact family of fits that relative fitness cannot tell apart (the equilibria
  are the same in all of them; the cost is not). Python only for now; R and Mathematica
  have not been updated.
* **New data:** `data/rossgillespie2007_fig3a_relative_fitness.csv`,
  `..._fig3b_productivity.csv`, `..._fig4a_relative_fitness.csv` and
  `..._fig4b_productivity.csv`, also in `r/inst/extdata/`. The figures are raster images,
  so markers were located by fitting discs to the pixels (`dev/rasterdots.py`,
  `dev/extract_rossgillespie2007.py`); refitting the published regressions reproduces their
  exponents.

## 2026-11-29

### Fixes found while building the Paper2Agent MCP server

* **Fixed: a linear benefit at c = 1/n gave nonsense equilibria** (Python and R). There
  the gradient of selection is zero for every x (a cooperator's own contribution exactly
  repays its cost), but rounding left values of about 1e-16 with random signs.
  `equilibria()` read these as hundreds of rest points (for example 1001 at n = 5, half
  "stable"), or raised a root-finder error (n = 10), and `conclusion_map()` reported
  "stable coexistence" for these cells. `equilibria_of()` now detects a gradient that is
  zero to within 1e-12 everywhere and raises `NeutralDynamicsError` (Python, a
  `ValueError`) or an error of class `nlpgg_neutral` (R). Scans carry on: `conclusion_map()`
  gives the new code -1 (neutral), `phase_table()` has a `neutral` column,
  `theory.classify_outcome()` returns 0 (its code for a bifurcation point), the fit summary
  prints "equilibria: neutral", and Python's `plot_conclusion_map()` draws neutral cells
  white. Costs even 1e-6 away from 1/n are unaffected. The Mathematica version
  (`EquilibriaOf`, `ConclusionMap`) has not been updated yet.
* **Fixed: `llm_agents.predict()` always called the linear game "defect"**. In the linear
  game a player's own contribution returns b/N to itself, so cooperation is dominant when
  c/b < 1/N; the label now follows the equilibria, and c/b = 1/N is reported as neutral. The
  study's conditions (c/b = 0.1, N = 30) are unchanged.
* **Fixed: the Gore template had the wrong columns.**
  `data/templates/gore2009_equilibria_template.csv` now has the columns that
  `gore2009.predict_equilibria()` and `fit_equilibria()` read, the same as
  `data/gore2009/equilibria_supfig12.csv` (`histidine_X`, `glucose_pct`, `f_eq`, `f_lo`,
  `f_hi`, `extinct`, `source`); the old ones (`histidine`, `glucose_percent`, `x_eq`)
  failed with an AttributeError.
* **Corrected in tutorial 4**: the claim that the long-run cooperator frequency of the
  density-dependent simulation is "within about 0.01" of the prediction. Single runs scatter
  with a standard deviation of about 0.04 (the tutorial's own run ends 0.05 below); the mean
  of 10 replicate runs is within 0.003.

## 2026-11-27

### Tutorial 13: what the theory predicts (by Marco Archetti)

* **New tutorial** `tutorials/13_what_the_theory_predicts.ipynb` (Python only), Marco Archetti's
  draft from his code review, now generated by `dev/make_notebooks.py`. It shows, with
  `nlpgg.theory`, that an S-shaped benefit has five possible outcomes, not three; that mixtures
  grow fastest above the stable mixture (a testable prediction); that growth of mixtures gives
  exactly the same curve for different costs, so the equilibria are fixed only once the cost is
  measured in units of growth; and how the largest group with producers grows with the cost.
* Numbered 08 because 07 is taken by the IGF-II reanalysis (in progress).
* Its numbers are the same as in Marco's executed notebook. Only the wording, the table layout and
  one label changed.
* **Wording fixed** (review point 3): the README, the docstring of `fit.py` and the R help for the
  fitting functions said mean fitness "barely" separates the cost from the benefit curve. It cannot
  separate them at all: moving a straight line from the cost into the benefit leaves the growth
  curve exactly unchanged but moves the equilibria. The text now says so and points to the slope
  rule and `fit_type_fitness`. No code or results changed.

### Gore fit and logistic benefit: fixes found while testing the Mathematica version

* **Mathematica version restored**, now tested in Mathematica 15.0.1: all five notebooks run
  without error messages, and the Gore fits agree with Python and R (the full-game fit in
  notebook 3 is limited to 150 generations, so it stops at 16.6). Fixes: the logistic benefit
  and binomial weights in log space (division by zero and underflow messages in notebook 2);
  the same bounded global search for the Gore fit, with trial points reflected back inside
  the limits; a compiled mean-field Gore equilibrium (a fit now takes about a minute instead
  of 15–20); one hour per cell in `run_checks.wls`.
* **Fixed: the Gore fit stopped short of the best fit** (Python, R and Mathematica). A local
  Nelder–Mead search from one starting point is replaced by a seeded global search
  (differential evolution, then a bounded local polish) within fixed limits (`gore2009.FIT_BOUNDS` in
  Python, `gore_fit_bounds` in R). Python and R now give the same misfits in tutorial 3:
  mean-field 14.36 (was 14.9 in Python), full game 16.47 (16.8 in Python, 18.3 in R),
  linear benefit 199.0 (233 / 207) and κ = 1 142.6 (211 / 212). The conclusions are
  unchanged; κ is now 0.13 in both (about 1/7 of the measured cost). The R search is written
  in base R, so there is no new dependency. `x0` is now optional and seeds one member of the
  starting population.
* **Fixed: the logistic benefit divided 0 by 0** when the curve is saturated at both ends,
  for example h = −0.4 and s = 150, which is inside the fitting bounds (Python, R and
  Mathematica). It
  now uses the exact closed form sinh(s i/2n) cosh(s(1−h)/2) / [sinh(s/2) cosh(s(i/n−h)/2)]
  in log space, accurate to about 1e-13 relative. Tutorial 6 gives identical output.
* Tutorial 3 (Python and R): new results table, and two caveats in the text. With α = 1
  every prediction is 0 or 1, so only the misfit of the linear fit is meaningful, not its ε
  and κ. The κ = 1 fit ends at the upper limits of ε and G0; with much wider limits its
  misfit falls to about 105, but only at ε ≈ 0.44, far from Gore et al.'s 0.01.
* Two new Python tests (61 in total) and two new R tests.
* Checked: the other Python fits (`fit_mean_fitness`, `fit_type_fitness`,
  `fit_benefit_curve`) reach the same optimum from 40 random starting points on the
  tutorial 2 and Chuang et al. data, except for negligible differences (< 0.02% in RSS)
  in two poorly determined power-benefit fits with the cost free.

### Mathematica version removed

The Mathematica package, its five notebooks, `run_checks.wls` and the generator scripts
(`dev/make_mathematica.py`, `dev/wlparse.py`) have been removed. The authors use Mathematica mainly
for symbolic analysis, and the code could not be run or debugged without a Wolfram kernel. Python
remains the reference version, with R alongside it. The files are in the git history (last in commit
34d3ee5) if they are needed again.

### LLM agents: data, module and tutorial 06

* **New module `nlpgg.llm_agents`** (Python): payoffs of the linear and sigmoid games used with LLM
  agents, equilibrium predictions from `nlpgg.dynamics` (the sigmoid is `logistic_benefit` with
  h = k/N and steepness s·N), per-condition summaries with Wilson intervals, Fisher tests and keyword
  rates for the agents' reasoning.
* **New data** `data/llm_agents/pgg_trials_all.json` (259 trials, 7,770 decisions) and
  **`applications/llm_agents/`**: experiment runner, evolutionary simulator, developer brief, and
  `reproduce_paper.py`, which reproduces every number in the paper.
* **New tutorial** `tutorials/06_llm_agents.ipynb` (Python only).
* 15 new tests (59 in total), including a check that `reproduce_paper.py` matches the outputs of the original
  analysis scripts and that `nlpgg` gives the same equilibria as the paper's own solver.

### Draft: IGF-II reanalysis (Archetti, Ferraro & Christofori 2015)

* **New data** `data/archetti2015/fig3c_frequency_change.csv` (and Marco Archetti's `Fig3c.xlsx`):
  the percentage of **non-producers** at the start and after 5 days of competition, from 11 starting
  mixtures at 1–10% serum, 4 replicates. The values were first sent labelled as % producers; they
  matched the published figure only as 100% minus the value, and Marco then confirmed (PR #6) that
  they count non-producers. Columns `serum_percent`, `initial_percent_nonproducers`,
  `final_percent_nonproducers`.
* **New module** `nlpgg.frequency` (Python only for now): `fit_frequency_change` fits a shared benefit
  function and one cost per condition to changes in producer frequency; `rest_points_from_frequencies`
  reads rest points straight off the data. Tests recover the equilibria of simulated competitions.
  Frequencies of 0 or 100% (or beyond) raise a clear error unless `clip=` is given. Optional positive
  assortment: `rho=` (fixed, or `None` to estimate it) makes group compositions beta-binomial with
  relatedness rho (`assorted_gradient`); `kappa_max=` and `A_max=` set the limits on the costs and the
  benefit scale. Tests check the limits rho = 0 and a linear benefit (Hamilton's rule), a Monte Carlo
  simulation, and recovery of equilibria under assortment.
* **New tutorial 07** (draft). Read straight off the data: a stable mixture at every serum level up to
  7%, falling from about 94% producers at 1% serum to 29% at 7%, and from 4% serum an unstable
  threshold that rises from 12% to 25%, until both vanish at 8%: the pattern of the paper's Fig. 3A–B.
  Frequency-independent selection (linear benefit) is rejected by about 270 AICc units; a single
  sigmoid halves the residual sum of squares and reproduces the rest points at 3–6% serum. It misses
  the stable mixture at 1–2% serum, because from 97.7% producers selection is about −0.5 at every serum
  level, which no serum-dependent cost can produce. The rest points are the same for any group size
  from 3 to 30, but the group size, the costs and the steepness of the benefit are not identified. At
  realistic group sizes (n = 10 to 100) only a nearly linear benefit fits, with an enormous benefit
  scale almost exactly cancelled by the cost; a clearly S-shaped benefit (s = 4) is worse by 16 to 37
  AICc units. A new section on positive assortment: with benefit and costs of plausible size, random
  groups of 30 fail (worse than linear), but with relatedness of about 0.45 to 0.55 and a steep sigmoid
  they fit nearly as well as n = 3; with assortment switched off, producers lose at every serum level.
  So if the group is large, assortment keeps the producers and the curved benefit makes them coexist;
  if it is small, the curved benefit does both. The data alone cannot tell which. The
  paper's illustrative sigmoid (h = 0.2, s = 10, n = 30) fits worse than no frequency dependence. A
  bootstrap over whole replicate experiments replaces the residual bootstrap. The caveats include
  Marco's notes that the cell lines are not isogenic and that the cells grew as spatially structured
  monolayers. Only the 1.7% producer mixture is left out of the fits (its log-odds are dominated by
  measurement error).
* An earlier version of this draft read the values as % producers with column 1 = 10% serum, which
  gave the mirror image of the paper's result.
* `dev/make_notebooks.py` takes optional notebook prefixes (`python dev/make_notebooks.py tutorials 07`)
  so one notebook can be regenerated without overwriting the executed copies of the others. Fixed a
  missing bracket that stopped the script from running.

### Code review by Marco Archetti: fixes and a theory module

The review and the scripts behind its numbers are in `dev/review_checks/`.

* **Fixed:** binomial probabilities overflowed for groups larger than about 1,030, giving
  silently wrong gradients, equilibria and fits (Python only; now computed in log space).
* **Fixed:** rest points closer to 0 or 1 than one grid step (1/2000) were not reported
  (Python, R and Mathematica). Example: the Volunteer's dilemma with n = 3,000 and c = 0.5
  has a stable mixture at 0.00023.
* **New module `nlpgg.theory`** (Python): the five outcomes of an S-shaped benefit
  (`classify_outcome`, `outcome_map`); the slope rule, which finds rest points from any
  growth curve of mixtures (`rest_points_from_growth_curve`); the prediction that mixtures
  grow fastest above the stable mixture (`growth_peak_check`); the exact family of
  parameters that fit mixture growth equally well but predict different outcomes
  (`equivalent_fits`); largest group size with producers; `aicc`, `multistart` and
  `bootstrap_equilibria`. Based on Archetti (in preparation).
* 22 new Python tests (44 in total) and one new R test.
* `mathematica/run_checks.wls` runs every cell of every Mathematica notebook and logs the
  error messages to one file.
* No tutorial result changes, except the fitted steepness in tutorial 2 at n = 3 and 5
  (where it is poorly determined); the equilibria there are unchanged.

Still to do from the review: AICc, the founder-weighting option, tutorial 5 with a cost term,
and porting `theory` to R. (Tutorial 6 of the review is now tutorial 13.)

## 2026-11-26

### Video storyboard

* New folder `video/`: a sketched storyboard for episode 1 of a planned three-part explainer
  (`episode1_storyboard.html`, redrawn by `make_storyboard.py`), a 26-second test animation
  (`scene3_real_curves.mp4`), and a README with the plan and decisions so far.
* New dataset `data/macnulty2011_fig1d_success.csv`: wolf hunting success for 1 to 15
  hunters (MacNulty et al. 2011, Fig. 1d). The figure is a raster image, so the values
  were read by locating the plotted circles, to about 0.001.

### Reanalysis candidates

* [TODO.md](TODO.md) lists six published papers being considered for reanalysis: MacLean
  et al. 2010 (yeast invertase), Ross-Gillespie et al. 2007 (*Pseudomonas* siderophores),
  Smith, Van Dyken & Zee 2010 (*Myxococcus*), Mielke et al. 2019 (mangabey alarm calls),
  Kennedy et al. 2021 (*Polistes* wasps) and Sanchez & Gore 2013 (yeast eco-evolutionary
  feedback). Each entry notes the data source and what the reanalysis could show.

### R version (pull request #4)

* New pure-R package in `r/`, with no dependencies beyond base R: the same functions as
  the Python package, help pages for every function, and the published datasets bundled
  (`nlpgg_data()`).
* The five tutorials as R Markdown, each rendered to Markdown with figures that GitHub
  displays.
* 37 tests check the R functions against values from the Python package. `R CMD check`
  passes with no errors, warnings or notes.
* The R optimiser finds a slightly better fit to Gore et al.'s data than the Python one
  (misfit 14.4 vs 14.9; ε = 0.0098, α = 0.152, κ = 0.13). The conclusions are unchanged.

### Mathematica version (pull request #3)

* New Wolfram Language package `mathematica/NLPGG.wl` and the five tutorials as `.nb`
  notebooks, generated by `dev/make_mathematica.py`.
* Written without a Wolfram kernel. All code parses, and the core numerics agree with
  Python when run in Mathics. Plots, `NMinimize` fits, `NonlinearModelFit`,
  `NDSolveValue` and the random sampling in the simulations still need a first run in
  Mathematica.

### Documentation (pull request #2)

* README rewritten: package layout, quick start, summary of the re-analyses, data, and
  contributing.
* Model section restored, in LaTeX notation.

## 2026-11-25

### Published data and re-analyses (pull request #1)

* Data extracted from the vector graphics of the published PDFs:
  * Gore et al. 2009: equilibrium cooperator fractions (6 histidine × 7 glucose levels)
    and growth against histidine;
  * Chuang et al. 2009: 273 mixtures, and the global change against founder number;
  * Chuang et al. 2010: the autoinducer dose–response.
* `gore2009`: a glucose term, the full random-group version of the model, cost estimation,
  and fitting to the equilibrium data. Finding: the data need a nonlinear benefit and
  recover Gore et al.'s ε and α, but only if the histidine cost acting in competition is
  about 15% of the cost they measured.
* New module `founders`: global change with Poisson-founded groups (Simpson's paradox).
* Tutorial 3 gains a data section; new tutorial 5 on Chuang et al.
* `dev/vecfig.py`: the extractor used to build the datasets.

### Well-mixed model of Károlyi & Scheuring

* New module `wellmixed`: the pairwise-comparison agent-based model with no demes,
  variable group size, and density dependence.
* The effect of group-size variance, which K&S found by simulation, is predicted directly
  by the replicator equation.
* New tutorial 4.

### First version

* Dynamics for any benefit function: equilibria, stability, critical cost and cost
  scans.
* Fitting to mean fitness, to type-specific fitness and to benefit curves, with AIC
  comparison against the linear null model, group-size profiles and (n, c) conclusion
  maps.
* The Gore et al. (2009) model and its exact mapping to a nonlinear public goods game.
* Tutorials 1–3.

## Planned

* Wrap the tutorials as agent tools with [Paper2Agent](https://github.com/jmiao24/Paper2Agent)
  once the repository is public.
* Fit further published datasets, extending beyond the Gore 2009 case (candidates in
  [TODO.md](TODO.md)).
* Decide whether to add density dependence to the fitting tools (needed for Sanchez & Gore
  2013).
