# Data

Each dataset is a CSV with a `source` column (paper, figure or table, and how the values were obtained).

## Bundled datasets

Values were extracted from the **vector graphics** of the published PDFs (the exact plotted coordinates, calibrated against the axis tick marks), not digitised by hand. Precision is therefore limited only by the original plotting.

| file | source | content |
|---|---|---|
| `gore2009/equilibria_supfig12.csv` | Gore, Youk & van Oudenaarden 2009 *Nature* 459:253, SI Fig. 12 | equilibrium cooperator fraction, 6 histidine × 7 glucose levels, ± s.e.m.; `extinct` = f < 3×10⁻⁵ |
| `gore2009/growth_vs_histidine_supfig6.csv` | same, SI Fig. 6 | growth rate of cooperator and cheater vs histidine (2% glucose), ± s.e.m. |
| `chuang2009_fig2a_subpopulations.csv` | Chuang, Rivoire & Leibler 2009 *Science* 323:272, Fig. 2A | 21 trials × 13 mixtures: initial producer fraction, normalised growth, final producer fraction |
| `chuang2009_fig3a_global_change.csv` | same, Fig. 3A | global change in producer fraction vs Poisson founder mean λ |
| `chuang2010_growth_vs_autoinducer_fig3b.csv` | Chuang, Rivoire & Leibler 2010 *Mol Syst Biol* 6:398, Fig. 3B | nonproducer growth vs autoinducer, control and extra-rhlR strains, 3 Cm levels |
| `archetti2015/fig3c_frequency_change.csv` | Archetti, Ferraro & Christofori 2015 *PNAS* (doi:10.1073/pnas.1414653112), Fig. 3C; raw values from M. Archetti (not extracted from the PDF) | % non-producers (−/−) at the start and after 5 days, from 11 starting mixtures at 1–10% serum (`serum_percent`), 4 replicates (`initial_percent_nonproducers`, `final_percent_nonproducers`); producer frequency is 100% minus these. Marco's spreadsheet is alongside as `Fig3c.xlsx` |
| `maclean2010_fig1_titre.csv` | MacLean, Fuentes-Hernandez, Greig, Hurst & Gudelj 2010 *PLoS Biol* 8:e1000486, Fig. 1 | yield of SUC2/suc2 mixtures on 2% sucrose agar: log10(titre) / max log10(titre) at 6 producer frequencies, ± s.e.m. (9 replicates). Raster figure: read from the error-bar caps (precision about 0.0002) |
| `maclean2010_fig2_relative_fitness.csv` | same, Fig. 2 | relative fitness of producers (ratio of doublings) at 4 producer frequencies, `mixed` and `structured` treatments, ± s.e.m. (3 replicates). Raster figure (precision about 0.001); the two marker shapes are ambiguous for 3 of the 8 points, and the assignment reproduces the equilibria the authors report |
| `maclean2010_si_titre.csv` | same, Text S1 Supplementary Figs. 3a, 3b, 4 | log10(titre) against producer frequency at 0.01% and 0.1% sucrose on agar and at 2% in shaken liquid; error bars as plotted (type not stated). Vector-extracted |
| `macnulty2011_fig1d_success.csv` | MacNulty et al. 2011 *Behav Ecol* 23:75, Fig. 1d | fitted probability of a kill per elk encounter for 1 to 15 wolves. The figure is a raster image, so these values were read by locating the plotted circles (precision about 0.001), not taken from vector coordinates |
| `rossgillespie2007_fig3a_relative_fitness.csv` | Ross-Gillespie, Gardner, West & Griffin 2007 *Am Nat* 170:331, Fig. 3A | cheater relative fitness v (change in cheater odds over 24 h) vs initial cheater proportion, *P. aeruginosa* pyoverdine, strain pairs A, B, C. Raster figure: markers located by fitting discs (`dev/extract_rossgillespie2007.py`), precision about 2%; replicates hidden behind another marker are missing (80 of 105) |
| `rossgillespie2007_fig3b_productivity.csv` | same, Fig. 3B | final density (cells/ml) of the same mixed cultures; not paired with Fig. 3A within treatments (88 of 111) |
| `rossgillespie2007_fig4a_relative_fitness.csv` | same, Fig. 4A | strain pair A, v after 6 h (open circles) or 24 h (filled); lower precision, open and filled markers overlap |
| `rossgillespie2007_fig4b_productivity.csv` | same, Fig. 4B | strain pair A, final density after 6 h or 24 h |
| `mielke2019/detections.csv`, `mielke2019/callers.csv` | Mielke, Crockford & Wittig 2019 *Anim Behav* 158:201; Mendeley Data doi:10.17632/2c62k4xgsb.1 (CC BY 4.0) | **raw data deposited by the authors, not digitised values** (only column names changed; built by `dev/mielke2019_tidy.py`). `detections.csv`: one row per individual per snake-model trial (314 rows, 15 trials): arrival and leaving times, saw the snake, called, number of calls, others present at arrival (`audience`), call heard in the previous 30 s, sex, age, rank, kin and grooming covariates. `callers.csv`: the 37 callers, with the audience when they called |
| `smith2010_fig2a_sporulation.csv` | Smith, Van Dyken & Zee 2010 *Science* 328:1700, Fig. 2A | sporulation efficiency of the cooperator (GJV10) and cheater (GJV206.3), 48 replicates at cooperator frequencies 0, 0.01, 0.1, 0.5, 0.9, 0.99, 1; long format (`x`, `genotype`, `log10_sporulation`, `sporulation`). Overlapping markers are counted twice, giving the published n = 48 |
| `smith2010_fig2c_groups.csv` | same, Fig. 2C | cooperator frequency of the 14 groups of the population used for their inclusive fitness calculation |
| `smith2010_fig3a_inclusive_fitness.csv` | same, Fig. 3A | inclusive fitness effect on their 15 × 15 grid of first-order relatedness and global cooperator frequency (island model), as the colour bin of each cell (0.016 wide; sign exact) |
| `kennedy2021_brood_transitions.csv` | Kennedy, Sumner, Botha, Welton, Higginson & Radford 2021 *Nat Ecol Evol* 5:468, supplementary files MOESM4 and MOESM5 | 471 colony-observations of *Polistes canadensis* (85 colonies): interpolated female group size, prepupal brood, worker-to-brood ratio ψ, proportion of empty cells, and brood-cell transition counts `n_i_j` between developmental states over each 5-day interval. Taken from the paper's supplementary data tables, not digitised; values unchanged (`dev/kennedy2021_extract.py`) |
| `kennedy2021_benefit_curve.csv` | derived from the file above | per-brood productivity (new adults per brood cell per day) in 10 equal-count bins of ψ, colonies with < 20% empty cells, with 95% colony bootstrap intervals; columns `i`, `n`, `y` as in `benefit_curve_template.csv` (i/n = ψ) |

`llm_agents/pgg_trials_all.json` is not a published figure but our own experiment: 259 one-shot public goods trials played by groups of 30 Claude agents (JSON, one record per trial; see `applications/llm_agents/README.md`).

The Smith et al. (2010) files are made by `dev/extract_smith2010.py`; their SOM confirms that no raw data were deposited.

Gore SI Fig. 10 (growth vs glucose, α = 0.15) is a raster image and was not extracted; the published α is used.

The MacLean et al. files are rebuilt by `python dev/extract_maclean2010.py MAIN.pdf SI.pdf`, which records the pixel rows read from the two raster figures and extracts the vector ones.

## Templates (`templates/`)

| file | use with | columns |
|---|---|---|
| `mixtures_mean_fitness_template.csv` | `fit_mean_fitness` | `x` producer fraction, `w_mean` growth/yield of the mixture |
| `mixtures_type_fitness_template.csv` | `fit_type_fitness` | `x`, `w_coop`, `w_def` (NaN where a type is absent) |
| `benefit_curve_template.csv` | `fit_benefit_curve` | `i` cooperators, `n` group size, `y` benefit |
| `gore2009_equilibria_template.csv` | `gore2009.fit_equilibria`, `tutorials/03` | `histidine_X` histidine (multiple of the standard concentration), `glucose_pct` added glucose (%), `f_eq` equilibrium cooperator fraction, `f_lo`/`f_hi` error bars, `extinct` 1 if the cooperators went extinct, `source`; same columns as `gore2009/equilibria_supfig12.csv` |

## Candidate datasets

Already held by the authors
- MacNulty et al. 2011 Behav Ecol (wolves hunting elk): benefit vs number of hunters (used in manuscript Fig. 3B)

Microbes (digitise from figures unless data are deposited)
- Smith, Van Dyken & Zee 2010 Science: Myxococcus sporulation across mixing ratios
- Sanchez & Gore 2013 PLoS Biol; Celiker & Gore 2012 Mol Syst Biol; Yurtsev et al. 2013 Mol Syst Biol: density and frequency trajectories
- Becker et al. 2018 Sci Rep; Lindsay et al. 2016 eLife

Behaviour (benefit vs group size; identifies n but not c)
- Mielke et al. 2019 Anim Behav (sooty mangabeys); Kennedy et al. 2021 Nat Ecol Evol (wasps);
  Padget et al. 2023 Proc B (guppies); Yip et al. 2008 PNAS (spiders); Creel 1997; Heinsohn & Packer 1995; Rabenold 1984
