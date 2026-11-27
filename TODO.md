# NLPGG reanalysis to-do

Candidate papers to reanalyse with the NLPGG data-fitting tool. The papers aren't chosen yet. Order follows the current suggestion: core microbial cases first, then behaviour, then extensions.

## Decisions to make first

- [ ] Framing: lead with "published interpretations were wrong" (Ross-Gillespie first) or "the tool works across systems" (MacLean, Smith, Mielke first)?
- [ ] Add density dependence to the tool now? (Sanchez & Gore 2013 needs it)
- [ ] Final choice of papers from the list below

## Core microbial cases (frequency-only, fit the existing templates)

- [ ] **Archetti, Ferraro & Christofori 2015 PNAS** (IGF-II, mouse insulinoma cells). Fig. 3C competition data from Marco; draft in `tutorials/07_archetti2015_igf2.ipynb`. (Fig. 4C mixture growth dropped: Marco says those data may not be reliable.) Following the published figure's coding: a low unstable threshold rising with serum and a stable mixture falling with serum (bistability, as in the paper); linear rejected; rest points robust to group size, but n, the costs and the benefit's steepness are not identified. To confirm with Marco:
  - [ ] The values sent match the figure only as 100% minus the value, with column k = k% serum. Are they % non-producers, or is the figure mislabelled? Marco (PR #6) says the figure's y axis is % producers; awaiting his check of the values sent against it.
  - [x] The 2.3% (as sent) mixture ends at about 3.5% at every serum level: a measurement floor? No (Marco, PR #6): ordinary measurements, so producers decline from 97.7% at every serum level.
  - [x] Were the starting frequencies measured, or set when seeding? Measured by flow cytometry at seeding (Marco).
  - [ ] Include the 97.7% producer mixture in the main fits (preliminary refit: rest points at 4-6% serum move by at most 0.07; a stable mixture near 89-94% at 1-4% serum).
- [ ] **MacLean et al. 2010 PLoS Biol** (yeast invertase, SUC2). Productivity of mixtures vs cooperator frequency peaks at an intermediate mix, so `fit_mean_fitness` and `fit_type_fitness` apply directly. Same system as Gore 2009. In Zotero with PDF. Data: digitise from figures.
- [ ] **Ross-Gillespie et al. 2007 Am Nat** (*P. aeruginosa* pyoverdine). Cheater relative fitness and mixed-culture productivity both fall with cheater frequency. The authors explain this through kin selection; a saturating benefit gives the same pattern with no population structure. Relative fitness only, so b and c are only partly identifiable. Not in Zotero (free PDF on Andy Gardner's site). Data: digitise.
- [ ] **Smith, Van Dyken & Zee 2010 Science** (*Myxococcus*, generalised Hamilton's rule). The authors already allow non-additive b and c, so this is a validation case: does an explicit NLPGG fit recover their result? In Zotero with PDF. Data: digitise or check the supplement.

## Behavioural cases

- [ ] **Mielke et al. 2019 Anim Behav** (sooty mangabey snake alarm calls). Volunteer's dilemma: calling probability vs audience size, so the fit could estimate c/b, not just n. Raw data on Mendeley (doi:10.17632/2c62k4xgsb.1). The PDF in Zotero has no proper entry. Caveat: audience size is measured noisily.
- [ ] **Kennedy et al. 2021 Nat Ecol Evol** (*Polistes canadensis*, diminishing returns). Concave benefit vs worker-to-brood ratio, with transition data in the SI. The paper is framed around workers drifting between nests, so this would be a supporting example rather than a reinterpretation. Not in Zotero (accepted manuscript on the Bristol/Exeter repositories).

## Extension (needs density in the model)

- [ ] **Sanchez & Gore 2013 PLoS Biol** (yeast eco-evolutionary feedback). Joint density–frequency trajectories: small populations collapse, large ones spiral to coexistence. Only if the tool gains density dependence. Not in Zotero (open access on PMC).

## Housekeeping

- [ ] Note: "Gudelj, McLean et al. PLoS Biol" and "MacLean et al. 2010" are the same paper
- [ ] Add Ross-Gillespie 2007, Sanchez & Gore 2013 and Kennedy 2021 to Zotero
- [ ] Give the Mielke 2019 PDF a proper Zotero entry
- [ ] Update `data/README.md` candidate list once the papers are chosen
