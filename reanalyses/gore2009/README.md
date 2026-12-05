# Gore, Youk & van Oudenaarden 2009: yeast invertase

Gore J, Youk H, van Oudenaarden A (2009) Snowdrift game dynamics and facultative cheating in yeast. *Nature* 459:253-256. doi:10.1038/nature07921

**Status:** fitted. The full analysis is [tutorial 03](../../tutorials/03_gore2009_reanalysis.ipynb); the data are in [`data/gore2009/`](../../data/gore2009/).

**Result.** The authors' "two-player" snowdrift game with private benefit epsilon is an n-person public-goods game evaluated at its mean group composition, with n = 1/epsilon (about 100). Fitting only the 42 equilibrium cooperator frequencies recovers their independently measured epsilon (about 0.01) and alpha (about 0.15). A linear benefit fits about 14 times worse and cannot produce an interior equilibrium. The fit needs the histidine cost acting in competition to be about 1/7 of the cost measured in monoculture; with the measured cost the misfit is about 10 times larger.

**Caveats.** Even the best fit misses by about an order of magnitude at high histidine, and its response to added glucose is flatter than observed. The misfit is not an AIC, so there is no delta-AIC for the index.
