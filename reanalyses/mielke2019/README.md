# Mielke, Crockford & Wittig 2019: sooty mangabey alarm calls

Mielke A, Crockford C, Wittig RM (2019) Snake alarm calls as a public good in sooty mangabeys. *Anim Behav* 158:201-209. doi:10.1016/j.anbehav.2019.10.001

**Status:** fitted. The full analysis is [tutorial 10](../../tutorials/10_mielke2019_reanalysis.ipynb); raw data deposited by the authors (CC BY 4.0) are in [`data/mielke2019/`](../../data/mielke2019/).

**Result.** Calling probability falls with audience size. The volunteer's dilemma fits as well as a descriptive logistic (delta AICc of about 1.2), and the more general redundancy family settles exactly on it. c/b is about 0.45, with a resampling interval of roughly 0.30 to 0.65 and plausible measurement error moving it between about 0.2 and 0.6. A linear benefit with variable costs fits about as well, so audience size alone does not reject the linear null; the evidence for redundancy comes from the drop in calling after a call has been heard.

**Caveats.** A pure volunteer's dilemma with the recorded audience is rejected (lone arrivals call only 40% of the time); the model needs about one unrecorded individual. Individuals differ much more than the symmetric equilibrium allows. The deposited audience counts others at arrival, not at detection.
