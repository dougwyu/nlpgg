# Reanalyses

One folder per published paper. Together they are the Supplementary Information of "Measuring the Game" (Archetti, Scheuring & Yu): every published dataset that can test a linear or pairwise game against a nonlinear n-person public-goods game, plus every paper that was screened and set aside, with the reason.

The numbered notebooks in `tutorials/` teach the method and hold the first eight reanalyses. Their folders here hold only a `README.md` and a `summary.yaml` pointing at the tutorial, so that the index covers every system. New reanalyses go here, not in `tutorials/`.

## Layout

The folder name is the paper's key: the first author's surname in lowercase ASCII, with no spaces, hyphens or accents, followed by the year (`rossgillespie2007`, `vandermarel2019`). Add `a`, `b` if two papers share a key.

```
reanalyses/<key>/
  README.md        the SI entry, in prose
  summary.yaml     the same facts in fixed fields (schema below)
  data/            CSVs, each with a `source` column
  extract.py       rebuilds data/ from the deposit, or from a PDF given as an argument
  analysis.py      all fits, numbers and figures; writes results.json and figures/
  results.json     written by analysis.py
  figures/         written by analysis.py
  test_<key>.py    re-runs the fits and checks the numbers in results.json
```

A screened-out paper has only `README.md` and `summary.yaml`.

Copy `TEMPLATE/` to start a new folder, and rename `_test_key.py` to `test_<key>.py`.

## Rules

- Use the `nlpgg` package from this repository in plain Python. No calls to the MCP tools: anyone must be able to re-run `analysis.py`.
- Fixed random seeds. `analysis.py` must run from the repository root as `python reanalyses/<key>/analysis.py`.
- Never commit publisher PDFs. Commit deposited raw data only if its licence allows, and record the licence in `summary.yaml`. Otherwise give the DOI and the download step in `extract.py`.
- For values read from figures, record in the CSV's `source` column and in the README how they were read (vector coordinates, raster markers, by hand), their precision, and how many points were recovered against the published n.
- Always fit the linear (Hardin, N-person Prisoner's Dilemma) null and the logistic benefit. Fit the authors' own frame too wherever it can be written down quantitatively. Power, threshold or double-logistic benefits are robustness checks, labelled as such.
- Use AICc unless the sample is large (m/k above about 40), and report m (observations) and k (parameters) for every model.
- **Sign convention, without exception:** `delta_linear_minus_alt = AIC(c)(linear) - AIC(c)(alternative)`. Positive favours the nonlinear alternative.
- Where observations are clustered (same pack, colony, replicate experiment), say so. Fit with the cluster as a fixed or random effect where you can, and report both versions if they differ.
- Where group size is not identified, report how the conclusion changes over a plausible range of n.
- If a number differs from an earlier draft of the manuscript, do not tune anything to make it match. Say so in the PR, with both values.

## Tests

`pytest` collects `reanalyses/` as well as `tests/`. Test files must have unique names, hence `test_<key>.py`. Every folder's `analysis.py` has the same file name, so a test must not `import analysis`: Python would reuse whichever folder's module it loaded first. Load it by path under a unique name, as `TEMPLATE/_test_key.py` does, or just check `results.json`.

`test_index.py` checks every `summary.yaml` against the schema below. Run `python reanalyses/build_index.py --check` for the same check with readable messages.

## The index

`python reanalyses/build_index.py` writes `INDEX.md` (the draft SI table) and `index.csv` from all the `summary.yaml` files. **Per-paper pull requests do not commit these two files.** They are regenerated on `main` after merging, so that parallel PRs never conflict.

Per-paper PRs also leave the repository-wide files alone: `README.md`, `NEWS.md`, `TODO.md`, `data/README.md`, `dev/make_notebooks.py`, `tutorials/`. A change to `src/nlpgg/` (a new benefit family, a clustered fit) goes in its own PR, with tests, opened first.

## summary.yaml schema

Required fields:

- `key`: the folder name.
- `status`: `fitted`, `descriptive` (data shown but no model comparison possible) or `screened_out`.
- `citation`: authors, year, title, journal, volume, pages.
- `doi`: the paper's DOI, without `https://doi.org/`.
- `taxon`: a short label, such as `bacteria`, `fungi`, `cancer cells`, `insects`, `birds`, `mammals`.
- `system`: organism and cooperative trait.
- `data_type`: one or more of `mixture_mean_fitness`, `type_fitness`, `frequency_change`, `benefit_vs_group_size`, `equilibrium_frequency`, `other`.
- `data_source`: where the numbers came from (deposit DOI, supplement, figure read from the PDF).
- `licence`: of the deposited data, or `values read from published figures`.
- `found_via`: seed paper, citation chain (from which paper), a search logged in `SEARCH.md` (give its date), or a personal lead.
- `original_frame`: the authors' own game or model, if any.
- `screen_reason`: required if `status` is `screened_out`, otherwise `null`. One of `too_few_levels`, `no_identifiable_group`, `density_confounded`, `non_isogenic`, `regulatory_layer`, `over_aggregated`, `wrong_quantity`, `no_data_available`, `other`.
- `analysis`: path to the analysis (`reanalyses/<key>/analysis.py`, or the tutorial), or `null` if screened out.
- `linear_null`: `rejected`, `not_rejected`, `inconclusive` or `not_tested`.
- `headline`: one or two sentences.
- `main_text_candidate`: `flag` (`true` or `false`) and `reason`.

Optional:

- `comparison`: `statistic` (`AICc`, `AIC`, `chi2`, `misfit` or `none`), `n_obs`, `alternative` (the model compared with the linear null), `delta_linear_minus_alt`, `note`.
- `models`: a list of `name`, `k` and `value` (the AICc or other statistic) for every model fitted.
- `notes`: anything else.
