"""Plots in the style of the manuscript's Figs. 2 and 3."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from . import dynamics as dyn
from .benefits import BenefitFn


def plot_gradient(b: BenefitFn, n: int, c: float, ax=None, label=None):
    """Benefit gradient vs x with the cost line and equilibria (cf. Fig. 2B)."""
    ax = ax or plt.gca()
    xs = np.linspace(0, 1, 401)
    (line,) = ax.plot(xs, dyn.benefit_gradient(xs, b, n), label=label)
    ax.axhline(c, ls=":", color="grey")
    for e in dyn.equilibria(b, n, c):
        ax.plot(e.x, c, "o", color=line.get_color(), mfc="k" if e.stable else "w",
                mec="k", zorder=3)
    ax.set_xlabel("fraction of cooperators, x")
    ax.set_ylabel("benefit difference, cooperator - defector")
    return ax


def plot_fitnesses(b: BenefitFn, n: int, c: float, ax=None):
    """W_C, W_D and mean fitness vs x (cf. Fig. 2A)."""
    ax = ax or plt.gca()
    xs = np.linspace(0, 1, 401)
    ax.plot(xs, dyn.fitness_cooperator(xs, b, n, c), label="cooperators")
    ax.plot(xs, dyn.fitness_defector(xs, b, n), label="defectors")
    ax.plot(xs, dyn.mean_fitness(xs, b, n, c), "k", label="mean")
    ax.set_xlabel("fraction of cooperators, x")
    ax.set_ylabel("fitness")
    ax.legend(frameon=False)
    return ax


def plot_conclusion_map(cmap_result: dict, ax=None):
    """Heat map of outcome over (n, c) from ``fit.conclusion_map``.

    Neutral cells (code -1, e.g. a linear benefit at c = 1/n) are drawn white.
    """
    from matplotlib.colors import ListedColormap

    ax = ax or plt.gca()
    out = np.ma.masked_less(cmap_result["outcome"], 0)
    ns, cs = cmap_result["ns"], cmap_result["costs"]
    cm = ListedColormap(["#f2c14e", "#5b8def", "#9bd18b"])
    cm.set_bad("white")
    ax.imshow(out, aspect="auto", origin="lower", cmap=cm, vmin=0, vmax=2,
              extent=[cs[0], cs[-1], -0.5, len(ns) - 0.5], interpolation="nearest")
    ax.set_yticks(range(len(ns)), [str(n) for n in ns])
    ax.set_xlabel("cost of cooperation, c")
    ax.set_ylabel("group size, n")
    ax.set_title("yellow: Tragedy   blue: stable coexistence   green: cooperation fixes",
                 fontsize=8)
    return ax
