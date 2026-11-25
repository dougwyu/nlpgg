# Data

No empirical data are bundled yet. Each dataset should go in its own CSV with a
`source` column (paper, figure or table, and whether values were digitised).

## Templates (`templates/`)

| file | use with | columns |
|---|---|---|
| `mixtures_mean_fitness_template.csv` | `fit_mean_fitness` | `x` producer fraction, `w_mean` growth/yield of the mixture |
| `mixtures_type_fitness_template.csv` | `fit_type_fitness` | `x`, `w_coop`, `w_def` (NaN where a type is absent) |
| `benefit_curve_template.csv` | `fit_benefit_curve` | `i` cooperators, `n` group size, `y` benefit |
| `gore2009_equilibria_template.csv` | `tutorials/03` | equilibrium cooperator fraction per histidine level |

## Candidate datasets

Already held by the authors
- Archetti, Ferraro & Christofori 2015 PNAS (IGF-II, pancreatic cancer cells): raw mixture growth data (MA)
- MacNulty et al. 2011 Behav Ecol (wolves hunting elk): benefit vs number of hunters (used in manuscript Fig. 3B)

Microbes (digitise from figures unless data are deposited)
- Gore, Youk & van Oudenaarden 2009 Nature: equilibrium fractions vs histidine and glucose; growth vs glucose
- Chuang, Rivoire & Leibler 2009 Science; Chuang et al. 2010 Mol Syst Biol: group growth vs producer fraction
- Ross-Gillespie et al. 2007 Am Nat: pyoverdine, relative fitness vs cooperator frequency
- MacLean et al. 2010 PLoS Biol: yeast productivity vs cooperator frequency
- Smith, Van Dyken & Zee 2010 Science: Myxococcus sporulation across mixing ratios
- Sanchez & Gore 2013 PLoS Biol; Celiker & Gore 2012 Mol Syst Biol; Yurtsev et al. 2013 Mol Syst Biol: density and frequency trajectories
- Becker et al. 2018 Sci Rep; Lindsay et al. 2016 eLife

Behaviour (benefit vs group size; identifies n but not c)
- Mielke et al. 2019 Anim Behav (sooty mangabeys); Kennedy et al. 2021 Nat Ecol Evol (wasps);
  Padget et al. 2023 Proc B (guppies); Yip et al. 2008 PNAS (spiders); Creel 1997; Heinsohn & Packer 1995; Rabenold 1984
