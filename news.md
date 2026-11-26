# News

Recent changes to `nlpgg`, newest first.

## 2026-11-26

- **Reanalysis candidates listed** in [TODO.md](TODO.md): MacLean et al. 2010 (yeast invertase), Ross-Gillespie et al. 2007 (*Pseudomonas* siderophores), Smith, Van Dyken & Zee 2010 (*Myxococcus*), Mielke et al. 2019 (mangabey alarm calls, a volunteer's dilemma), Kennedy et al. 2021 (*Polistes* wasps) and Sanchez & Gore 2013 (yeast eco-evolutionary feedback). Each entry notes the data source and what the reanalysis could show. Papers not yet chosen.
- **R version** (`r/`): a pure-R package with the same functions and the five tutorials as R Markdown; tests check it against the Python package.
- **Mathematica version** (`mathematica/`): `NLPGG.wl` and the five tutorials as notebooks; core numerics checked in Mathics, plots and fits still need a first run in Mathematica.
- **README rewritten**: package layout, quick start, the Model section in LaTeX, a summary of what the re-analyses show, and contributing notes.

## 2026-11-25

- **Published data added** (`data/`): Gore et al. 2009 equilibrium cooperator fractions (6 histidine × 7 glucose levels) and growth vs histidine; Chuang et al. 2009 subpopulation and global-change data; Chuang et al. 2010 growth vs autoinducer. Values were taken from the vector graphics of the PDFs, so precision is limited only by the original plots.
- **New tutorial 05**: Chuang et al. (2009, 2010). Producers lose within every group, Simpson's paradox is predicted from group-level data, and a saturating benefit reverses selection. Supported by the new `nlpgg.founders` module.
- **Well-mixed model** (`nlpgg.wellmixed`, tutorial 04): after Károlyi & Scheuring (2023), a population with no demes reproduces the replicator dynamics. Includes variable group size and density dependence, with abrupt collapse of cooperation.
- **Initial release (v0.1.0)**: benefit functions (linear, sigmoid, threshold, power, double sigmoid), replicator dynamics with equilibria, stability and critical cost, fitting to mixture data with a linear (Hardin) null model, group-size profiling, and a reanalysis of Gore et al. (2009) showing it is a nonlinear public goods game with n ≈ 100 (tutorials 01–03).
- Package metadata and README updated: package layout table, Chuang/Simpson's paradox description, repository status.

## Planned

- Wrap the tutorials as agent tools with [Paper2Agent](https://github.com/jmiao24/Paper2Agent) once the repository is public.
- Fit further published datasets, extending beyond the Gore 2009 case (candidates in [TODO.md](TODO.md)).
- Decide whether to add density dependence to the fitting tools (needed for Sanchez & Gore 2013).
