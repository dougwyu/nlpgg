"""In a single large culture, growth of a mixture is b(p) - c p, not b(p).
How much does the inferred shape of the benefit depend on the assumed cost?"""
import numpy as np, pandas as pd, warnings
import nlpgg
warnings.filterwarnings("ignore")
d = pd.read_csv("data/chuang2009_fig2a_subpopulations.csv")
n = 100
f0 = nlpgg.fit_benefit_curve(d.p_initial * n, d.growth_w, n=n)
print("fit_benefit_curve (no cost term): h=%.3f s=%.2f RSS=%.4f" % (f0.params["h"], f0.params["s"], f0.rss))
for c in (0.0, 0.1, 0.2, 0.3, 0.5, None):
    f = nlpgg.fit_mean_fitness(d.p_initial, d.growth_w, n=n, c=c, x0=dict(h=0.4, s=3))
    print(f"c = {str(c):5s}: h = {f.params['h']:.3f}  s = {f.params['s']:6.2f}  c_est = {f.params['c']:.3f}  RSS = {f.rss:.4f}  AIC = {f.aic:.1f}")

print("--- trials are not independent: refit with trial means per mixture, and with trial offsets ---")
print(d.groupby("trial").size().describe()[["count","mean"]].to_dict(), "mixtures per trial;", d.p_initial.round(3).nunique(), "distinct p values")
# trial-centred data: remove each trial's mean growth (random-intercept proxy)
d["w_c"] = d.growth_w - d.groupby("trial").growth_w.transform("mean") + d.growth_w.mean()
for col in ("growth_w", "w_c"):
    r = nlpgg.compare_models(nlpgg.fit_benefit_curve, d.p_initial * n, d[col], n=n)
    print(col, [(k, round(dA, 1)) for k, f, dA in r])
# block bootstrap over trials: how often is logistic preferred over linear by > 10 AIC?
rng = np.random.default_rng(3); trials = d.trial.unique(); wins = []
for B in range(200):
    pick = rng.choice(trials, trials.size, replace=True)
    dd = pd.concat([d[d.trial == t] for t in pick])
    r = dict((k, dA) for k, f, dA in nlpgg.compare_models(nlpgg.fit_benefit_curve, dd.p_initial * n, dd.growth_w, n=n, kinds=("linear", "logistic")))
    wins.append(r["linear"])
wins = np.array(wins)
print("block bootstrap over trials: dAIC(linear - logistic) median %.1f, 5%% quantile %.1f; share > 10: %.2f" % (np.median(wins), np.percentile(wins, 5), np.mean(wins > 10)))
