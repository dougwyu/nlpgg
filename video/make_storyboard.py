"""Draws the Episode 1 storyboard (video/episode1_storyboard.html).

Run: python video/make_storyboard.py   (needs numpy only)
Curves are computed from the model: groups of 10, logistic benefit (h=0.5, s=10), cost 0.15.
"""
from pathlib import Path
import numpy as np
from math import comb

N, H, S, C = 10, 0.5, 10, 0.15


def logistic(n=N, h=H, s=S):
    l = lambda i: 1 / (1 + np.exp(s * (h - i / n)))
    return np.array([(l(i) - l(0)) / (l(n) - l(0)) for i in range(n + 1)])


def linear(n=N):
    return np.arange(n + 1) / n


def concave(n=N, k=4):
    return np.array([(1 - np.exp(-k * i / n)) / (1 - np.exp(-k)) for i in range(n + 1)])


def threshold(n=N, t=5):
    return np.array([1.0 if i >= t else 0.0 for i in range(n + 1)])


def pmf(n, x):
    return np.array([comb(n - 1, i) * x**i * (1 - x) ** (n - 1 - i) for i in range(n)])


def exp_riser(b, x):
    return float(np.dot(pmf(len(b) - 1, x), np.diff(b)))


XS = np.linspace(0, 1, 201)
B = logistic()
G = np.array([exp_riser(B, x) for x in XS])
fine = np.linspace(0, 1, 4001)
gf = np.array([exp_riser(B, x) for x in fine])
PEAK = gf.max()
eq = fine[np.where(np.diff(np.sign(gf - C)) != 0)]
EQ_LO, EQ_HI = eq[0], eq[1]
AVG = {x: exp_riser(B, x) for x in (0.2, 0.5, 0.8)}


# ---------- svg helpers ----------
class P:
    def __init__(s, x0, y0, w, h, xmin, xmax, ymin, ymax):
        s.x0, s.y0, s.w, s.h, s.xmin, s.xmax, s.ymin, s.ymax = x0, y0, w, h, xmin, xmax, ymin, ymax

    def X(s, v):
        return s.x0 + (v - s.xmin) / (s.xmax - s.xmin) * s.w

    def Y(s, v):
        return s.y0 + s.h - (v - s.ymin) / (s.ymax - s.ymin) * s.h

    def axes(s, xl="", yl="", zero=None):
        o = f'<path class="ax" d="M{s.x0:.1f},{s.y0:.1f}V{s.y0+s.h:.1f}H{s.x0+s.w:.1f}"/>'
        if xl:
            o += f'<text class="ts tm mid" x="{s.x0+s.w/2:.1f}" y="{s.y0+s.h+34:.1f}">{xl}</text>'
        if yl:
            o += (f'<text class="ts tm mid" transform="translate({s.x0-12:.1f},{s.y0+s.h/2:.1f}) '
                  f'rotate(-90)">{yl}</text>')
        return o

    def poly(s, xs, ys, cls="ln"):
        pts = " ".join(f"{s.X(a):.1f},{s.Y(b):.1f}" for a, b in zip(xs, ys))
        return f'<polyline class="{cls}" points="{pts}"/>'

    def hline(s, v, cls="ln cs", x1=None, x2=None):
        x1 = s.xmin if x1 is None else x1
        x2 = s.xmax if x2 is None else x2
        return f'<line class="{cls}" x1="{s.X(x1):.1f}" y1="{s.Y(v):.1f}" x2="{s.X(x2):.1f}" y2="{s.Y(v):.1f}"/>'

    def xticks(s, vals, labels=None, dy=16):
        o = ""
        for k, v in enumerate(vals):
            lab = labels[k] if labels else f"{v:g}"
            o += f'<text class="tx tm mid" x="{s.X(v):.1f}" y="{s.y0+s.h+dy:.1f}">{lab}</text>'
        return o


def text(x, y, s, cls="t"):
    return f'<text class="{cls}" x="{x:.1f}" y="{y:.1f}">{s}</text>'


def stairs(p, b, riser_cls=None, tread_cls="ln", rw=None):
    """tread i spans [i-.5,i+.5] at height b[i]; riser i sits at i+.5."""
    n = len(b) - 1
    o = ""
    for i in range(n + 1):
        o += (f'<line class="{tread_cls}" x1="{p.X(i-.5):.1f}" y1="{p.Y(b[i]):.1f}" '
              f'x2="{p.X(i+.5):.1f}" y2="{p.Y(b[i]):.1f}"/>')
    for i in range(n):
        cls = riser_cls(i) if riser_cls else tread_cls
        o += (f'<line class="{cls}" x1="{p.X(i+.5):.1f}" y1="{p.Y(b[i]):.1f}" '
              f'x2="{p.X(i+.5):.1f}" y2="{p.Y(b[i+1]):.1f}"/>')
    return o


def bar(x, y1, y2, cls, w=9):
    return f'<rect class="{cls}" x="{x-w/2:.1f}" y="{min(y1,y2):.1f}" width="{w}" height="{abs(y2-y1):.1f}" rx="2"/>'


def arrow(x1, y1, x2, y2, cls="ar"):
    return f'<line class="{cls}" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" marker-end="url(#ah)"/>'


def svg(body, label):
    return (f'<svg viewBox="0 0 640 360" role="img" aria-label="{label}">'
            '<defs><marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" '
            'markerHeight="7" orient="auto-start-reverse"><path d="M0,0L10,5L0,10z" class="fin"/></marker></defs>'
            f'{body}</svg>')


# ---------- frames ----------
def tokens_yeast(cx, cy, r=62, seed=3, k=26, frac=0.55):
    rng = np.random.default_rng(seed)
    o = ""
    placed = []
    while len(placed) < k:
        a, d = rng.uniform(0, 2 * np.pi), r * np.sqrt(rng.uniform(0, 1))
        x, y = cx + d * np.cos(a), cy + d * np.sin(a) * 0.62
        if all((x - u) ** 2 + (y - v) ** 2 > 150 for u, v in placed):
            placed.append((x, y))
    for j, (x, y) in enumerate(placed):
        cls = "fco" if j < k * frac else "hol"
        o += f'<circle class="{cls}" cx="{x:.1f}" cy="{y:.1f}" r="5.5"/>'
    return o


def tokens_wolves(cx, cy, r=58, k=8, active=5):
    o = f'<ellipse class="elk" cx="{cx}" cy="{cy}" rx="22" ry="15"/>' + text(cx, cy + 4, "elk", "tx tm mid")
    for j in range(k):
        a = 2 * np.pi * j / k - np.pi / 2
        rr = r if j < active else r + 30
        x, y = cx + rr * np.cos(a) * 1.25, cy + rr * np.sin(a) * 0.8
        cls = "fco" if j < active else "hol"
        o += f'<path class="{cls}" d="M{x-8:.1f},{y+6:.1f}L{x:.1f},{y-9:.1f}L{x+8:.1f},{y+6:.1f}z"/>'
    return o


def f_hook():
    o = '<line class="gh" x1="320" y1="50" x2="320" y2="300"/>'
    o += text(160, 44, "Yeast in a flask", "t mid") + text(480, 44, "Wolves hunting elk", "t mid")
    o += ('<path class="ln" d="M130,66V120L78,236Q72,262 100,262H220Q248,262 242,236L190,120V66"/>'
          '<line class="ln" x1="122" y1="66" x2="198" y2="66"/>')
    o += tokens_yeast(160, 214)
    o += tokens_wolves(480, 170)
    o += ('<circle class="fco" cx="92" cy="296" r="5.5"/>' + text(104, 301, "pays the cost", "ts")
          + '<circle class="hol" cx="226" cy="296" r="5.5"/>' + text(238, 301, "free-rides", "ts"))
    o += ('<path class="fco" d="M402,302L410,285L418,302z"/>' + text(426, 301, "joins the hunt", "ts")
          + '<path class="hol" d="M536,302L544,285L552,302z"/>' + text(560, 301, "holds back", "ts"))
    o += text(320, 340, "Both share. Both have free-riders. Neither collapses.", "t mid b")
    return svg(o, "Split screen: yeast in a flask and wolves around an elk, each with payers and free-riders")


def stair_plot(b, ghost=None, show_cost=True, tall=None):
    p = P(70, 36, 420, 262, -0.5, N + 0.5, 0, 1.04)
    o = p.axes("contributors in the group", "benefit to each member")
    o += p.xticks(range(0, N + 1))
    if ghost is not None:
        o += p.poly(range(N + 1), ghost, "gh")
    d = np.diff(b)
    rc = (lambda i: "ln co rb" if d[i] > C else "ln mu") if tall else (lambda i: "ln co")
    o += stairs(p, b, rc)
    return p, o


def f_hardin():
    b = linear()
    p, o = stair_plot(b)
    i = 5
    x = p.X(i + .5)
    o += bar(x + 16, p.Y(b[i]), p.Y(b[i] + C), "fcs")
    o += arrow(540, 120, x + 26, p.Y(b[i] + C / 2))
    o += text(506, 96, "cost of", "t tk") + text(506, 114, "contributing: 0.15", "t tk")
    o += arrow(532, 222, x + 4, p.Y(b[i] + 0.05))
    o += text(506, 244, "one step: 0.10", "t tc") + text(506, 262, "(your own", "ts tm") + text(506, 278, "contribution)", "ts tm")
    o += text(92, 60, "Hardin: every step is the same height", "t b")
    return svg(o, "Linear staircase of benefit against contributors with a cost bar taller than each step")


def f_flat():
    p = P(70, 40, 500, 250, 0, 1, -0.12, 0.12)
    o = p.axes("fraction of cooperators in the population", "cooperator's advantage")
    o += p.xticks([0, .25, .5, .75, 1])
    o += p.hline(0, "ax")
    o += text(p.X(1) + 6, p.Y(0) + 4, "0", "tx tm")
    o += p.hline(0.10 - C, "ln co")
    o += text(p.X(0.5), p.Y(-0.05) - 12, "step 0.10 − cost 0.15 = −0.05, at every frequency", "t tc mid")
    for xv in (0.9, 0.6, 0.3):
        o += arrow(p.X(xv), p.Y(-0.078), p.X(xv - 0.16), p.Y(-0.078))
    o += text(p.X(0.5), p.Y(0.07), "cooperators gain above this line", "ts tm mid")
    o += text(p.X(0.5), p.Y(-0.104), "the tragedy: cooperators decline from any starting point", "ts mid b")
    return svg(o, "Flat line below zero: the cooperator's advantage in the linear game")


def f_bend():
    p, o = stair_plot(B, ghost=linear(), tall=True)
    d = np.diff(B)
    for i, dx in ((0, 14), (4, 16), (7, 16)):
        x = p.X(i + .5)
        o += bar(x + dx, p.Y(B[i]), p.Y(B[i] + C), "fcs")
    o += text(p.X(4.5) - 12, p.Y((B[4] + B[5]) / 2) + 4, f"{d[4]:.2f}", "ts tc end b")
    o += text(p.X(0.5) - 6, p.Y(0.04) - 10, f"{d[0]:.2f}", "ts tm mid")
    o += text(p.X(7.5) + 28, p.Y(0.82), f"{d[7]:.2f}", "ts tm")
    o += text(506, 96, "cost bar: 0.15", "t tk")
    o += text(506, 150, "middle steps", "t tc") + text(506, 168, "are taller", "t tc") + text(506, 186, "than the cost", "t tc")
    o += text(506, 232, "bottom and top", "ts tm") + text(506, 248, "steps are", "ts tm") + text(506, 264, "shorter", "ts tm")
    o += text(92, 60, "Real public goods: steps differ", "t b")
    o += text(92, 82, "schematic S: real curves are variations on it", "ts tm")
    return svg(o, "S-shaped staircase: middle steps taller than the cost bar, end steps shorter")


def f_hist():
    o = ""
    for k, x in enumerate((0.2, 0.5, 0.8)):
        x0 = 34 + k * 204
        p = P(x0, 44, 170, 140, -0.5, N + 0.5, 0, 1.04)
        q = P(x0, 206, 170, 62, -0.5, N + 0.5, 0, 0.42)
        o += text(x0 + 85, 30, f"{int(x*100)}% cooperators", "ts mid b")
        o += f'<path class="ax" d="M{p.x0},{p.y0+p.h}H{p.x0+p.w}"/>'
        w = pmf(N, x)
        d = np.diff(B)
        o += stairs(p, B, lambda i: "ln co rb" if w[i] > 0.12 else "ln mu", "lt")
        o += f'<path class="ax" d="M{q.x0},{q.y0+q.h}H{q.x0+q.w}"/>'
        for i in range(N):
            o += bar(q.X(i + .5), q.Y(0), q.Y(w[i]), "fmu", 11)
            if w[i] > 0.12:
                o += f'<line class="gd" x1="{p.X(i+.5):.1f}" y1="{p.Y(B[i]):.1f}" x2="{q.X(i+.5):.1f}" y2="{q.Y(w[i]):.1f}"/>'
        o += q.xticks([0.5, 4.5, 8.5], ["0", "4", "8"], 14)
        a = AVG[x]
        win = a > C
        o += text(x0 + 85, 306, f"average step {a:.2f}", "t mid " + ("tc b" if win else ""))
        o += text(x0 + 85, 326, ("&gt; cost 0.15: cooperators gain" if win else "&lt; cost 0.15: cooperators lose"), "ts mid " + ("tc" if win else "tm"))
    o += text(320, 350, "bars: how many of the other 9 group members cooperate", "tx tm mid")
    return svg(o, "Three panels: binomial histogram of group composition under the staircase at 20, 50 and 80 percent cooperators")


def f_eq():
    o = text(320, 54, "A cooperator's advantage at frequency x", "t mid b")
    boxes = [(58, 196, "how often you land", "on each step", "fmu2", "P(i others cooperate)"),
             (286, 176, "the height", "of that step", "fco2", "b(i+1) − b(i)"),
             (504, 100, "what you", "pay", "fcs2", "c")]
    o += text(22, 154, "Σ", "big")
    for x, w, l1, l2, cls, eqn in boxes:
        o += f'<rect class="{cls}" x="{x}" y="112" width="{w}" height="62" rx="8"/>'
        o += text(x + w / 2, 150, eqn, "eq mid")
        o += text(x + w / 2, 206, l1, "ts tm mid") + text(x + w / 2, 222, l2, "ts tm mid")
    o += text(270, 150, "×", "eq mid") + text(483, 150, "−", "eq mid")
    o += text(156, 250, "the bars", "t mid") + text(374, 250, "the staircase", "t tc mid") + text(554, 250, "the cost bar", "t tk mid")
    o += '<line class="gh" x1="40" y1="276" x2="600" y2="276"/>'
    o += text(320, 304, "Equal steps (Hardin): the average is the same at every x.", "ts mid")
    o += text(320, 326, "Unequal steps: the average changes with x, so the advantage can change sign.", "ts mid")
    return svg(o, "The model as an equation: sum over group compositions of probability times step height, minus cost")


def f_slope():
    p = P(70, 28, 500, 150, 0, 1, 0, 1.04)
    q = P(70, 214, 500, 96, 0, 1, 0, 2.8)
    o = p.axes("", "benefit")
    for n, cls in ((5, "lt mu2"), (20, "lt co")):
        b = logistic(n)
        xs, ys = [], []
        for i in range(n + 1):
            xs += [max(0, (i - .5) / n), min(1, (i + .5) / n)]
            ys += [b[i], b[i]]
        o += p.poly(xs, ys, cls)
    l = lambda x: 1 / (1 + np.exp(S * (H - x)))
    sm = (l(XS) - l(0)) / (l(1) - l(0))
    o += p.poly(XS, sm, "ln")
    o += text(p.X(0.03), p.Y(0.9), "groups of 5", "ts tm") + text(p.X(0.03), p.Y(0.9) + 17, "groups of 20", "ts tc") + text(p.X(0.03), p.Y(0.9) + 34, "very large groups", "ts b")
    o += q.axes("fraction of the group cooperating", "slope")
    o += q.xticks([0, .25, .5, .75, 1])
    sl = np.gradient(sm, XS)
    o += q.poly(XS, sl, "ln co")
    o += arrow(p.X(0.5), p.Y(0.5) + 8, p.X(0.5), q.Y(sl.max()) - 6)
    o += text(p.X(0.5) + 10, 200, "steepest here", "ts tm")
    o += text(p.X(0.8), q.Y(1.7), "step height", "ts tc mid") + text(p.X(0.8), q.Y(1.7) + 16, "becomes slope", "ts tc mid")
    return svg(o, "Staircases for groups of 5 and 20 converge to a smooth S curve; its slope below is a hump")


def hump_axes(ymax=0.24):
    p = P(70, 36, 500, 240, 0, 1, 0, ymax)
    o = p.axes("fraction of cooperators in the population", "average step height")
    o += p.xticks([0, .25, .5, .75, 1])
    return p, o


def f_cost():
    p, o = hump_axes()
    o += p.poly(XS, G, "ln co")
    o += p.hline(C, "ln cs")
    o += text(p.X(1) - 4, p.Y(C) + 18, "cost 0.15", "ts tk end")
    for xv, cls in ((EQ_LO, "open"), (EQ_HI, "solid")):
        o += f'<line class="gd" x1="{p.X(xv):.1f}" y1="{p.Y(C):.1f}" x2="{p.X(xv):.1f}" y2="{p.Y(0):.1f}"/>'
        o += f'<circle class="{cls}" cx="{p.X(xv):.1f}" cy="{p.Y(C):.1f}" r="7"/>'
    o += f'<circle class="solid" cx="{p.X(0):.1f}" cy="{p.Y(0):.1f}" r="7"/>'
    ya = p.Y(0.022)
    o += arrow(p.X(EQ_LO - 0.04), ya, p.X(0.06), ya)
    o += arrow(p.X(EQ_LO + 0.04), ya, p.X(EQ_HI - 0.04), ya)
    o += arrow(p.X(0.96), ya, p.X(EQ_HI + 0.04), ya)
    o += text(p.X(EQ_LO) - 12, p.Y(C) - 14, f"barrier ({EQ_LO:.2f})", "t end")
    o += text(p.X(EQ_HI) + 12, p.Y(C) - 14, f"stable mixture ({EQ_HI:.2f})", "t b")
    o += text(p.X(0.5), p.Y(PEAK) - 10, "cooperators gain", "ts tc mid")
    o += text(p.X(0.1), p.Y(0.105), "cooperators lose", "ts tm mid") + text(p.X(0.9), p.Y(0.105), "cooperators lose", "ts tm mid")
    return svg(o, "Hump of average step height with a horizontal cost line cutting it at a barrier and a stable mixture")


def f_slide():
    p, o = hump_axes()
    o += p.poly(XS, G, "ln co")
    o += p.hline(C, "lt cs")
    o += text(p.X(1) - 4, p.Y(C) + 16, "cost 0.15: two cuts", "ts tk end")
    hi = 0.205
    o += p.hline(hi, "ln cs")
    o += text(p.X(1) - 4, p.Y(hi) - 8, "cost 0.20: no cuts, cooperation collapses", "ts tk end b")
    o += p.hline(PEAK, "gh")
    o += text(p.X(0.02), p.Y(PEAK) - 6, f"critical cost {PEAK:.2f}", "ts")
    o += arrow(p.X(0.93), p.Y(C) - 26, p.X(0.93), p.Y(hi) + 4, "ar cs")
    fx = fine[gf > C]
    o += f'<circle class="open" cx="{p.X(EQ_LO):.1f}" cy="{p.Y(C):.1f}" r="6"/><circle class="solid" cx="{p.X(EQ_HI):.1f}" cy="{p.Y(C):.1f}" r="6"/>'
    o += arrow(p.X(EQ_LO) + 4, p.Y(C) - 12, p.X(0.455), p.Y(PEAK) + 8, "ar")
    o += arrow(p.X(EQ_HI) - 4, p.Y(C) - 12, p.X(0.545), p.Y(PEAK) + 8, "ar")
    o += text(p.X(0.5), p.Y(0.07), "as the cost rises the two cuts", "ts tm mid") + text(p.X(0.5), p.Y(0.07) + 16, "close in, meet, and vanish", "ts tm mid")
    return svg(o, "Raising the cost line above the top of the hump removes both crossings")


def f_shapes():
    o = ""
    specs = [("Saturating (alarm calls)", concave(), "one cut: stable mixture, no barrier"),
             ("All-or-nothing threshold", threshold(), "one step has all the height: a spike")]
    for k, (title, b, note) in enumerate(specs):
        x0 = 50 + k * 300
        p = P(x0, 46, 240, 96, -0.5, N + 0.5, 0, 1.06)
        g = np.array([exp_riser(b, x) for x in XS])
        q = P(x0, 178, 240, 110, 0, 1, 0, max(0.36, g.max() * 1.1))
        o += text(x0 + 120, 28, title, "t mid b")
        o += f'<path class="ax" d="M{p.x0},{p.y0}V{p.y0+p.h}H{p.x0+p.w}"/>' + stairs(p, b, lambda i: "lt co", "lt")
        o += text(x0 + 236, p.Y(0.1), "benefit", "tx tm end")
        o += q.axes() + q.poly(XS, g, "ln co") + q.hline(C, "ln cs")
        o += q.xticks([0, .5, 1], dy=15)
        o += text(x0 + 236, q.Y(C) - 6, "cost", "tx tk end")
        sg = np.sign(g - C)
        for j in np.where(np.diff(sg) != 0)[0]:
            cls = "solid" if sg[j] > 0 else "open"
            o += f'<circle class="{cls}" cx="{q.X(XS[j]):.1f}" cy="{q.Y(C):.1f}" r="6"/>'
        o += text(x0 + 120, 326, note, "ts mid")
    o += text(320, 350, "average step height against fraction of cooperators", "tx tm mid")
    return svg(o, "Two other benefit shapes and their average step curves with the cost line")


def f_close():
    p = P(215, 96, 210, 130, 0, 1, 0, 0.24)
    o = p.axes() + p.poly(XS, G, "ln co") + p.hline(C, "ln cs")
    o += f'<circle class="open" cx="{p.X(EQ_LO):.1f}" cy="{p.Y(C):.1f}" r="5"/><circle class="solid" cx="{p.X(EQ_HI):.1f}" cy="{p.Y(C):.1f}" r="5"/>'
    o += text(320, 60, "One picture, two fields", "t mid b")
    o += tokens_yeast(100, 150, r=44, k=14)
    o += tokens_wolves(540, 150, r=30, k=6, active=4)
    o += text(100, 236, "Microbiologists", "t mid b") + text(540, 236, "Behavioural ecologists", "t mid b")
    o += text(100, 260, "can measure the", "ts mid") + text(100, 276, "advantage", "ts tc mid")
    o += text(100, 300, "cannot see the", "ts tm mid") + text(100, 316, "group", "ts tm mid")
    o += text(540, 260, "can count the", "ts mid") + text(540, 276, "group", "ts tc mid")
    o += text(540, 300, "cannot measure the", "ts tm mid") + text(540, 316, "advantage", "ts tm mid")
    o += text(320, 270, "Next: testing", "t mid") + text(320, 290, "against data", "t mid")
    return svg(o, "Closing frame: the hump picture flanked by yeast and wolves, with what each field can and cannot measure")


d = np.diff(B)
FRAMES = [
    dict(n="1", t="0:00–0:45", title="Hook", svg=f_hook(),
         vo="Yeast cells secrete an enzyme that feeds the whole flask. Wolves bring down an elk that the whole pack eats. In both, some individuals pay and some do not. Hardin's tragedy of the commons says the ones who do not pay should take over. They don't. This episode explains why, with one picture.",
         screen="Both share. Both have free-riders. Neither collapses.",
         motion="Split screen. Free-riders fade from filled to hollow one at a time. Replace the tokens with footage or illustration in the final cut."),
    dict(n="2a", t="0:45–1:30", title="Hardin's game as a staircase", svg=f_hardin(),
         vo="Start with Hardin's game. Ten players. Each contributor adds the same amount to a pot that everyone shares. Plot what each member receives against the number of contributors and you get a staircase with equal steps. One step is what your own contribution adds to your own share: here, 0.10. Contributing costs 0.15. The step is always shorter than the cost.",
         screen="One step = your own contribution. Step 0.10, cost 0.15.",
         motion="Steps build left to right. The cost bar rides up the staircase, standing next to each step in turn, always taller."),
    dict(n="2b", t="1:30–2:15", title="The tragedy is a flat line", svg=f_flat(),
         vo="So a contributor is always 0.05 worse off than a free-rider, whatever the others do. Plot that advantage against how common cooperators are and you get a flat line below zero. Cooperators decline from any starting point. That is the tragedy, and it rests entirely on the steps being equal.",
         screen="Advantage = step − cost = −0.05, everywhere.",
         motion="The cost bar and step from 2a drop into this plot as a single gap, which then stretches into the line. Arrows sweep left."),
    dict(n="3", t="2:15–3:45", title="Bend the staircase", svg=f_bend(),
         vo="Real public goods do not have equal steps. The first few contributors achieve little, the middle ones a lot, and the last few add almost nothing because the job is already done. The staircase bends into an S. The S is a generalisation: real curves are variations on it, some rising steeply from the very first contributor, some turning down in large groups. Now some steps are taller than the cost and some are shorter. So the question changes from “should I contribute?” to “which step am I standing on?”",
         screen="Which step are you standing on? Small caption: schematic curve; real curves vary.",
         motion=f"The straight staircase (dashed) bends into the S. Steps taller than the cost bar light up: the middle four, {d[3]:.2f} to {d[4]:.2f}. The curve stays schematic here. The real wolf and yeast curves are shown in episode 2."),
    dict(n="4a", t="3:45–5:15", title="Your group decides your step", svg=f_hist(),
         vo="You do not choose your step. Your group does. Suppose groups of ten form at random. If a fifth of the population cooperates, the other nine members of your group usually include one or two cooperators, so you stand on a short step. At one half, you usually stand on the tall middle steps. At four fifths, the steps are short again. The bars show how often you land on each step. Average the step heights, weighted by the bars.",
         screen=f"Average step: {AVG[0.2]:.2f} at 20%, {AVG[0.5]:.2f} at 50%, {AVG[0.8]:.2f} at 80%. Cost: 0.15.",
         motion="One panel in the video, not three: a slider moves the population fraction from 0 to 1 and the histogram slides right under the staircase. A running readout shows the average step against the cost. State once that the bars count the other nine members; you are the tenth."),
    dict(n="4b", t="5:15–5:45", title="The model in one line", svg=f_eq(),
         vo="That is the whole model. A cooperator's advantage is the average step height, weighted by how often each group composition occurs, minus the cost. The bars are the binomial distribution. In Hardin's game every step is the same, so the average never changes. Here it does.",
         screen="advantage(x) = Σ P(i others) × [b(i+1) − b(i)] − c",
         motion="Each term of the equation appears as its picture first (bars, staircase, cost bar), then resolves into symbols."),
    dict(n="5", t="5:45–6:45", title="From steps to slope", svg=f_slope(),
         vo="With larger groups the steps get finer, and step height becomes the slope of the curve. An S-shaped curve is flat, then steep, then flat, so its slope is a hump. Cooperation pays wherever the curve is steep enough.",
         screen="Step height → slope. An S curve has a hump-shaped slope.",
         motion="Group size counts up 5, 10, 20, 100 and the staircase smooths. A tangent line slides along the curve and traces the hump below."),
    dict(n="6a", t="6:45–7:45", title="The cost line cuts the hump twice", svg=f_cost(),
         vo="Draw the cost as a horizontal line across the hump. Where the hump is above the line, cooperators gain. Below it, they lose. The line cuts twice. The left cut is a barrier: start below it and cooperators disappear. The right cut is a stable mixture. Cooperators and free-riders coexist, and nobody is enforcing anything.",
         screen=f"Barrier at {EQ_LO:.2f}. Stable mixture at {EQ_HI:.2f}. (Groups of 10, cost 0.15.)",
         motion="A dot is dropped at several starting frequencies and rolls along the axis to where the arrows take it. Open circle = unstable, filled = stable."),
    dict(n="6b", t="7:45–8:15", title="Slide the cost up", svg=f_slide(),
         vo="Raise the cost and the two cuts move toward each other. The stable mixture shifts down a little. Then the line clears the top of the hump, and cooperation collapses all at once. There is a critical cost, and the collapse is abrupt, not gradual.",
         screen=f"Critical cost here: {PEAK:.2f}.",
         motion="The cost line rises slowly. The two circles converge, merge and vanish; the rolling dot then runs all the way to zero."),
    dict(n="7", t="8:15–8:45", title="Other shapes, same rule", svg=f_shapes(),
         vo="The S is the general case, and other shapes are versions of it. If the benefit saturates from the start, as with alarm calls, the steps shrink steadily: one cut, a stable mixture, and no barrier. If the benefit is all-or-nothing, only one step has any height, and the hump becomes a spike.",
         screen="Same question every time: is the average step taller than the cost?",
         motion="The S staircase morphs into each shape in turn; the curve below redraws with it."),
    dict(n="8", t="8:45–9:15", title="Close", svg=f_close(),
         vo="This picture is the same for yeast and for wolves. But microbiologists can measure the advantage and cannot see the group, and behavioural ecologists can count the group and cannot measure the advantage. Next episode: how each field can test this against data.",
         screen="Next: testing against data.",
         motion="Return to the split screen from the hook, with the hump picture between the two."),
]

HERE = Path(__file__).resolve().parent
CSS = (HERE / "storyboard.css").read_text()
rows = ""
for f in FRAMES:
    rows += f'''
<article class="frame" id="scene-{f["n"]}">
  <header><span class="num">{f["n"]}</span><h2>{f["title"]}</h2><span class="time">{f["t"]}</span></header>
  <div class="body">
    <figure class="panel">{f["svg"]}</figure>
    <dl class="notes">
      <dt>Narration (draft)</dt><dd class="vo">{f["vo"]}</dd>
      <dt>On-screen text</dt><dd>{f["screen"]}</dd>
      <dt>Motion</dt><dd>{f["motion"]}</dd>
    </dl>
  </div>
</article>'''

HTML = f'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NLPGG Episode 1 storyboard</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>{CSS}</style></head><body>
<main>
<header class="top">
  <p class="eyebrow">Nonlinear public goods games · Episode 1 of 3</p>
  <h1>The model: which step are you standing on?</h1>
  <p class="lede">A sketched storyboard of 11 frames across 8 scenes, a little over 9 minutes. Each frame has a rough drawing, draft narration, on-screen text and a note on what moves. The drawings are placeholders for composition, not final art.</p>
  <dl class="facts">
    <div><dt>Running time</dt><dd>9:15</dd></div>
    <div><dt>Audience</dt><dd>Microbiologists and behavioural ecologists</dd></div>
    <div><dt>Maths on screen</dt><dd>One binomial sum, one derivative, both shown as pictures first</dd></div>
    <div><dt>Numbers in the sketches</dt><dd>Groups of 10, sigmoid benefit (inflection 0.5, steepness 10), cost 0.15</dd></div>
  </dl>
  <p class="key"><span class="sw coop"></span>cooperators and step heights <span class="sw cost"></span>cost <span class="sw open"></span>unstable point <span class="sw solid"></span>stable point</p>
</header>
{rows}
<section class="open-q">
  <h2>Decided</h2>
  <ol>
    <li><strong>Scene 3 keeps the schematic S</strong>, with a note in the narration and on screen that it is a generalisation. The real curves go to episode 2: wolf hunting success rises to four hunters and then falls, and yeast growth saturates from the first cooperator.</li>
    <li><strong>Groups of 10</strong> for the main example.</li>
    <li><strong>“Average step height”</strong> for the vertical axis through scene 6.</li>
  </ol>
</section>
</main></body></html>'''
(HERE / "episode1_storyboard.html").write_text(HTML)
print(len(HTML), EQ_LO, EQ_HI, PEAK, AVG)
