# Archetti, Ferraro & Christofori 2015: IGF-II in cancer cells

Archetti M, Ferraro DA, Christofori G (2015) Heterogeneity for IGF-II production maintained by public goods dynamics in neuroendocrine pancreatic cancer. *PNAS* 112:1833-1838. doi:10.1073/pnas.1414653112

**Status:** fitted (draft tutorial). The full analysis is [tutorial 07](../../tutorials/07_archetti2015_igf2.ipynb); the data are in [`data/archetti2015/`](../../data/archetti2015/).

**Result.** Frequency change of IGF-II producers and non-producers from 11 starting mixtures at 10 serum levels. Selection is hump-shaped in producer frequency; a linear benefit (no frequency dependence) is rejected by about 270 AICc units. Rest points are the same for group sizes from 2 to 30, but the benefit's shape and the cost scale are not identified. With n = 30 and plausible benefit and cost sizes, random groups fit worse than the linear null; positive assortment with relatedness of about 0.45 brings the fit within 4.6 AICc units of n = 3.

**Caveats.** The two cell lines are not isogenic. AICc treats all 400 mixtures as independent. The 97.7%-producer mixture is unexplained. Open questions to M. Archetti are listed in `TODO.md`.
