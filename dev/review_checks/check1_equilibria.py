"""Independent check of nlpgg.dynamics: rest points vs certified Bernstein root isolation."""
import numpy as np, bern1
from nlpgg import dynamics as dyn
from nlpgg.benefits import make_benefit
rng = np.random.default_rng(7)
mism = []; tot = 0
cases = []
for t in range(600):
    kind = rng.choice(["logistic", "threshold", "power"])
    n = int(rng.integers(2, 120))
    if kind == "logistic": p = dict(h=float(rng.uniform(-0.3, 1.3)), s=float(rng.uniform(0.5, 60)))
    elif kind == "threshold": p = dict(k=int(rng.integers(1, n + 1)))
    else: p = dict(alpha=float(rng.uniform(0.05, 3)))
    b = make_benefit(kind, **p); bv = b(np.arange(n + 1), n)
    d = np.diff(bv)
    cmax = dyn.critical_cost(b, n)
    c = float(rng.uniform(0, 1.2) * max(cmax, 1e-3))
    roots, _ = bern1.roots(d - c)
    mine = sorted(r for r in roots if 0 < r < 1)
    theirs = [e.x for e in dyn.equilibria(b, n, c) if 0 < e.x < 1]
    tot += 1
    if len(mine) != len(theirs) or (mine and np.max(np.abs(np.array(mine) - np.array(theirs))) > 1e-7):
        mism.append((kind, n, p, c, mine, theirs))
print("cases", tot, "mismatches", len(mism))
for m in mism[:10]: print(m)
# boundary-root example: Volunteer's dilemma, root within 1/2000 of x = 0 or 1
for n, c in [(3000, 0.5), (1000, 0.99), (2, 0.9995)]:
    b = make_benefit("threshold", k=1)
    print("VD n=%d c=%g exact x*=%.6f" % (n, c, 1 - c ** (1 / (n - 1))), "nlpgg:", [round(e.x, 6) for e in dyn.equilibria(b, n, c)])
