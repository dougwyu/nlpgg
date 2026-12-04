# NLPGG reanalysis to-do

Candidate papers to reanalyse with the NLPGG data-fitting tool. The papers aren't chosen yet. Order follows the current suggestion: core microbial cases first, then behaviour, then extensions.

## Decisions to make first

- [x] Framing: lead with "published interpretations were wrong" (Ross-Gillespie first) or "the tool works across systems" (MacLean, Smith, Mielke first)? **Decided: "the tool works across systems".**
- [x] Add density dependence to the tool now? (Sanchez & Gore 2013 needs it) **Decided: defer until MacLean, Ross-Gillespie and Smith have landed.**
- [ ] Final choice of papers from the list below

## Core microbial cases (frequency-only, fit the existing templates)

- [ ] **Archetti, Ferraro & Christofori 2015 PNAS** (IGF-II, mouse insulinoma cells). Fig. 3C competition data from Marco; draft in `tutorials/07_archetti2015_igf2.ipynb`. (Fig. 4C mixture growth dropped: Marco says those data may not be reliable.) A stable mixture falling with serum and, from 4% serum, a threshold rising with serum (as in the paper's Fig. 3A–B); linear rejected; rest points robust to group size, but n, the costs and the benefit's steepness are not identified. With a realistic group of 30 and a benefit and costs of plausible size, positive assortment (relatedness about 0.45–0.55) is also needed: assortment keeps the producers, the curved benefit makes them coexist (tutorial section 5).
  - [x] Which cell type do the values count? Non-producers (Marco, PR #6; labelled spreadsheet `data/archetti2015/Fig3c.xlsx`).
  - [x] A measurement floor? No (Marco): ordinary measurements. The 97.7% producer mixture is now in the fits.
  - [x] Were the starting frequencies measured? Yes, by flow cytometry at seeding (Marco).
  - [ ] From 97.7% producers, selection is about −0.5 at every serum level, so the fits miss the stable mixture at 1–2% serum. What could make non-producers gain there whatever the serum? (Asked on PR #6; waiting.)
  - [ ] How far does IGF-II act (on the producing cell, its neighbours, or across the well), and was n = 30 in the paper based on the biology? (Asked on PR #6; waiting.)
  - [ ] How patchy were the monolayers (images?): the n = 30 fit needs relatedness of about 0.45–0.55 between neighbours. (Asked on PR #6; waiting.)
  - [ ] Monoculture growth of the +/+ and −/− lines over 5 days at each serum level. The fits imply that pure producer cultures out-grow pure non-producer cultures by 1.6–2.8 e-folds (n = 3) or 4.0–5.3 e-folds (n = 30 with assortment). (Asked on PR #6; waiting.)
  - [ ] The +IGF-II panel of Fig. 3C (5% serum with IGF-II added): the benefit without the cost. (Asked on PR #6; waiting.)
  - [ ] Bootstrap the n = 30 assortment fit over replicate experiments to see how well relatedness is pinned. Slow, so keep it out of the notebook's default run.
  - [ ] Take tutorial 07 out of draft once Marco has answered.
  - [ ] Port `nlpgg.frequency` (with assortment) to R and Mathematica, if tutorial 07 is to have those versions.
- [x] **MacLean et al. 2010 PLoS Biol** (yeast invertase, SUC2). Productivity of mixtures vs cooperator frequency peaks at an intermediate mix, so `fit_mean_fitness` and `fit_type_fitness` apply directly. Same system as Gore 2009. In Zotero with PDF. Data: digitise from figures. **Done: `tutorials/08_maclean2010_reanalysis.ipynb`.**
- [x] **Ross-Gillespie et al. 2007 Am Nat** (*P. aeruginosa* pyoverdine). Cheater relative fitness and mixed-culture productivity both fall with cheater frequency. The authors explain this through kin selection; a saturating benefit gives the same pattern with no population structure. Relative fitness only, so b and c are only partly identifiable. In Zotero. Data: digitise. **Done: `tutorials/12_rossgillespie2007_reanalysis.ipynb`.**
- [x] **Smith, Van Dyken & Zee 2010 Science** (*Myxococcus*, generalised Hamilton's rule). The authors already allow non-additive b and c, so this is a validation case: does an explicit NLPGG fit recover their result? In Zotero with PDF. Data: digitise or check the supplement. **Done: `tutorials/09_smith2010_reanalysis.ipynb`.**

## Behavioural cases

- [x] **Mielke et al. 2019 Anim Behav** (sooty mangabey snake alarm calls). Volunteer's dilemma: calling probability vs audience size, so the fit could estimate c/b, not just n. Raw data on Mendeley (doi:10.17632/2c62k4xgsb.1). The PDF in Zotero has no proper entry. Caveat: audience size is measured noisily. **Done: `tutorials/10_mielke2019_reanalysis.ipynb`.**
- [x] **Kennedy et al. 2021 Nat Ecol Evol** (*Polistes canadensis*, diminishing returns). Concave benefit vs worker-to-brood ratio, with transition data in the SI. The paper is framed around workers drifting between nests, so this would be a supporting example rather than a reinterpretation. Not in Zotero (accepted manuscript on the Bristol/Exeter repositories). **Done: `tutorials/11_kennedy2021_reanalysis.ipynb`.**

## Extension (needs density in the model)

- [ ] **Sanchez & Gore 2013 PLoS Biol** (yeast eco-evolutionary feedback). Joint density–frequency trajectories: small populations collapse, large ones spiral to coexistence. Only if the tool gains density dependence. Not in Zotero (open access on PMC).

## Housekeeping

- [ ] Note: "Gudelj, McLean et al. PLoS Biol" and "MacLean et al. 2010" are the same paper
- [x] Add Ross-Gillespie 2007 to Zotero
- [ ] Add Sanchez & Gore 2013 and Kennedy 2021 to Zotero
- [ ] Give the Mielke 2019 PDF a proper Zotero entry
- [ ] Update `data/README.md` candidate list once the papers are chosen
- [ ] **Reorder the tutorials** into a logical sequence, with all the teaching tutorials before all the paper analyses. For example: teaching (01 basics, 02 fitting simulated data, 13 what the theory predicts, 04 Károlyi & Scheuring), then reanalyses (03 Gore, 05 Chuang, 07 IGF-II, 08 MacLean, 09 Smith, 12 Ross-Gillespie, 10 Mielke, 11 Kennedy), then 06 LLM agents. Renumbering touches the file names in `dev/make_notebooks.py`, the R and Mathematica versions of 1–5, README and NEWS, cross-references inside the notebooks (e.g. "tutorials 2, 3 and 5"), and the manuscript, which cites "tutorial 07" (the DY comments sent to Marco on 4 Dec also cite tutorial numbers). Best done before the manuscript's references are final.
