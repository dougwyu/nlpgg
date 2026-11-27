"""Parameter recovery, local minima and standard-error coverage of nlpgg.fit."""
import numpy as np, warnings, time
import nlpgg
from nlpgg import dynamics as dyn
from nlpgg.benefits import make_benefit
from scipy.optimize import least_squares
warnings.filterwarnings("ignore")
TRUE = dict(h=0.4, s=10.0, n=10, c=0.10)
b = make_benefit("logistic", h=0.4, s=10.0)
x = np.repeat(np.linspace(0.05, 0.95, 10), 3); sd = 0.01
def stable(f, c=None):
    try: return [e.x for e in f.equilibria(c=c) if e.stable and 0 < e.x < 1]
    except Exception: return []
R = {"type_c": [], "type_cover": [], "type_eq": [], "mean_cfree_c": [], "mean_cfree_eq": [], "mean_cfix_eq": [], "local": 0}
t0 = time.time()
for seed in range(100):
    r = np.random.default_rng(1000 + seed)
    wc = 0.2 + dyn.fitness_cooperator(x, b, 10, 0.1) + r.normal(0, sd, x.size)
    wd = 0.2 + dyn.fitness_defector(x, b, 10) + r.normal(0, sd, x.size)
    wm = 0.2 + dyn.mean_fitness(x, b, 10, 0.1) + r.normal(0, sd, x.size)
    ft = nlpgg.fit_type_fitness(x, wc, wd, n=10)
    R["type_c"].append(ft.params["c"]); R["type_cover"].append(abs(ft.params["c"] - 0.1) < 1.96 * ft.stderr["c"])
    R["type_eq"].append((stable(ft) or [np.nan])[0])
    fm = nlpgg.fit_mean_fitness(x, wm, n=10)
    R["mean_cfree_c"].append(fm.params["c"]); R["mean_cfree_eq"].append((stable(fm) or [np.nan])[0])
    fk = nlpgg.fit_mean_fitness(x, wm, n=10, c=0.1)
    R["mean_cfix_eq"].append((stable(fk) or [np.nan])[0])
    # local minima: refit from several starts, compare RSS
    best = fm.rss
    for h0 in (0.1, 0.3, 0.6, 0.9):
        for s0 in (2, 8, 30):
            for c0 in (0.02, 0.2):
                g = nlpgg.fit_mean_fitness(x, wm, n=10, x0=dict(h=h0, s=s0))
                best = min(best, g.rss)
    if best < fm.rss * 0.98: R["local"] += 1
def summ(v):
    v = np.array(v, float); ok = ~np.isnan(v)
    return f"median {np.nanmedian(v):.3f}, 5-95% [{np.nanpercentile(v,5):.3f}, {np.nanpercentile(v,95):.3f}], missing {np.sum(~ok)}"
print("true stable mixture:", [round(e.x,3) for e in dyn.equilibria(b,10,0.1) if e.stable and 0<e.x<1])
print("type fitness  c:", summ(R["type_c"]), " 95% CI coverage:", np.mean(R["type_cover"]))
print("type fitness  x*:", summ(R["type_eq"]))
print("mean fitness, c free  c:", summ(R["mean_cfree_c"]))
print("mean fitness, c free  x*:", summ(R["mean_cfree_eq"]))
print("mean fitness, c fixed x*:", summ(R["mean_cfix_eq"]))
print("fits improved by multistart (c free, x0 varied):", R["local"], "/ 100", f"({time.time()-t0:.0f}s)")
