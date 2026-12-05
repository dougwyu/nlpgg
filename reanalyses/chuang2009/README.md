# Chuang, Rivoire & Leibler 2009, 2010: engineered E. coli

Chuang JS, Rivoire O, Leibler S (2009) Simpson's paradox in a synthetic microbial system. *Science* 323:272-275. doi:10.1126/science.1166739

Chuang JS, Rivoire O, Leibler S (2010) Cooperation and Hamilton's rule in a simple synthetic microbial system. *Mol Syst Biol* 6:398. doi:10.1038/msb.2010.57

**Status:** fitted. The full analysis is [tutorial 05](../../tutorials/05_chuang_simpson_and_saturation.ipynb).

**Result.** Producers lose within every mixed culture. Growth of mixtures against producer fraction is only weakly sigmoid (logistic s of about 3.2), but the linear benefit is still rejected by about 117 AIC units. Using only the within-culture curves, the random-group model with Poisson founder numbers predicts the global rise in producers in cultures started from few cells with no free parameters; it gets the direction and the decline with founder number right but underestimates the size (0.18 against 0.27 at a founder mean of 2.4). Non-producers' sensitivity to the signal saturates far earlier than producers' (2010 data).

**Caveats.** Each culture is treated as one large group, so the fit traces the benefit curve directly but says nothing about n.
