"""Mean fitness of mixtures cannot separate the cost from a linear part of the benefit.
Exact construction: b'(j) = (b(j) + lam*j/n)/(1+lam), A' = A(1+lam), c' = (c+lam)/(1+lam)
gives identical w(x) = w0 + A[B_n b(x) - c x] but a different gradient
beta' = (beta - lam (n-1)/n)/(1+lam), hence different equilibria."""
import numpy as np
from nlpgg import dynamics as dyn
from nlpgg.benefits import make_benefit
n, c, A, w0 = 10, 0.10, 1.0, 0.2
b = make_benefit("logistic", h=0.4, s=10)
bv = b(np.arange(n + 1), n)
x = np.linspace(0, 1, 401)
w = w0 + A * dyn.mean_fitness(x, b, n, c)
print("lam   c'      A'     max|w'-w|   stable/unstable interior rest points")
for lam in (-0.05, 0.0, 0.05, 0.1, 0.2):
    bp = (bv + lam * np.arange(n + 1) / n) / (1 + lam)
    if np.any(np.diff(bp) < 0): print(lam, "b' not increasing"); continue
    bf = lambda i, m, bp=bp: bp[np.asarray(i, int)]
    Ap, cp = A * (1 + lam), (c + lam) / (1 + lam)
    wp = w0 + Ap * dyn.mean_fitness(x, bf, n, cp)
    eq = [(round(e.x, 3), "s" if e.stable else "u") for e in dyn.equilibria(bf, n, cp)]
    print(f"{lam:5.2f} {cp:.4f} {Ap:.3f}  {np.abs(wp - w).max():.1e}   {eq}")
# slope rule: rest points are where the growth curve has slope (n-1)*A*c
wprime = np.gradient(w, x)
target = (n - 1) * A * c
cross = x[1:][np.sign(wprime[1:] - target) != np.sign(wprime[:-1] - target)]
print("slope rule (n-1)Ac =", target, "-> crossings near", np.round(cross, 3),
      "; true rest points", [round(e.x, 3) for e in dyn.equilibria(b, n, c) if 0 < e.x < 1])
xpk = x[np.argmax(w)]
print("growth peak at x =", round(xpk, 3), "; stable mixture at", [round(e.x, 3) for e in dyn.equilibria(b, n, c) if e.stable and 0 < e.x < 1])
