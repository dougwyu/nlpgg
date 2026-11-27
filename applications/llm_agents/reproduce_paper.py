#!/usr/bin/env python3
"""Reproduce every number in the LLM-agent public goods paper from the trial data.

Usage (from the repository root, after `pip install -e .`):

    python applications/llm_agents/reproduce_paper.py [data/llm_agents/pgg_trials_all.json] [outdir]

Writes to outdir (default: applications/llm_agents/results/):
    conditions_summary.csv       cooperation per condition, Wilson CIs, nlpgg prediction (Tables 2-3)
    paper_tests.csv              the pairwise Fisher tests quoted in the Results
    reasoning_keyword_summary.csv  keyword percentages in the agents' reasoning
    trial_counts.csv             one row per trial, with the analysed flag

The theoretical predictions come from nlpgg.dynamics (see nlpgg.llm_agents).
reference_results/ holds the outputs of the original deposit scripts, and
tests/test_llm_agents.py checks that this script gives the same numbers.
"""
import re
import sys
from pathlib import Path

import pandas as pd

from nlpgg import llm_agents as L

ROOT = Path(__file__).resolve().parents[2]


def nl(c, b=10, framing="neutral", primer=False, randomize=False):
    return dict(game="sigmoid", framing=framing, theoryPrimer=primer,
                explicitRandomize=randomize, c=c, b=b)


def npd(c):
    return dict(game="npd", framing="neutral", theoryPrimer=False,
                explicitRandomize=False, c=c, b=10)


TESTS = [
    ("NPD c=9 vs nonlinear c=9", npd(9), nl(9)),
    ("NPD c=4 vs nonlinear c=4", npd(4), nl(4)),
    ("b=10: c=5 vs c=6", nl(5), nl(6)),
    ("b=10: c=7 vs c=8", nl(7), nl(8)),
    ("b=20: c=12 vs c=13", nl(12, 20), nl(13, 20)),
    ("b=20: c=13 vs c=14", nl(13, 20), nl(14, 20)),
    ("b=20: c=12 vs c=14", nl(12, 20), nl(14, 20)),
    ("b=20: c=14 vs c=15", nl(14, 20), nl(15, 20)),
    ("selfish c=1 vs neutral c=1", nl(1, framing="selfish"), nl(1)),
    ("prosocial c=9 vs neutral c=9", nl(9, framing="prosocial"), nl(9)),
    ("primer c=1 vs neutral c=1", nl(1, primer=True), nl(1)),
    ("primer+randomize c=1 vs neutral c=1", nl(1, primer=True, randomize=True), nl(1)),
]

CELLS = {
    "NPD c=4 (neutral)": dict(game="npd", c=4),
    "NPD c=9 (neutral)": dict(game="npd", c=9),
    "Nonlinear c=1 (neutral)": nl(1),
    "Nonlinear c=9 (neutral)": nl(9),
    "Nonlinear c=1 (selfish)": dict(game="sigmoid", framing="selfish", c=1),
    "Nonlinear c=9 (prosocial)": dict(game="sigmoid", framing="prosocial", c=9),
    "Nonlinear c=1 (primer+randomize)": dict(game="sigmoid", theoryPrimer=True,
                                             explicitRandomize=True, c=1),
}


def paper_tests(trials):
    rows = []
    for name, a, b in TESTS:
        r = L.compare(trials, a, b)
        (xa, na), (xb, nb) = L.pooled(trials, **a), L.pooled(trials, **b)
        (la, ha), (lb, hb) = L.wilson(xa, na), L.wilson(xb, nb)
        rows.append(dict(comparison=name, a_coop=xa, a_n=na, a_rate=round(100 * xa / na, 1),
                         a_ci=f"{100*la:.1f}-{100*ha:.1f}", b_coop=xb, b_n=nb,
                         b_rate=round(100 * xb / nb, 1), b_ci=f"{100*lb:.1f}-{100*hb:.1f}",
                         fisher_p=float(f"{r['p']:.3g}")))
    return pd.DataFrame(rows)


def keyword_table(trials):
    rows = []
    for name, cond in CELLS.items():
        st = L.statements(trials, **cond)
        row = {"cell": name, "n_statements": len(st)}
        for k, rx in L.KEYWORDS.items():
            hits = sum(bool(re.search(rx, s, re.I)) for s in st)
            row[k + "_n"] = hits
            row[k + "_pct"] = round(100 * hits / len(st), 1)
        rows.append(row)
    return pd.DataFrame(rows)


def main(path=ROOT / "data/llm_agents/pgg_trials_all.json",
         outdir=Path(__file__).resolve().parent / "results"):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    trials = L.load_trials(path)
    kept = L.analysed(trials)
    print(f"{len(trials)} trials, {len(kept)} analysed "
          f"({sum(t['validCount'] for t in kept)} valid decisions)")
    L.summarise(trials).to_csv(outdir / "conditions_summary.csv", index=False)
    paper_tests(trials).to_csv(outdir / "paper_tests.csv", index=False)
    keyword_table(trials).to_csv(outdir / "reasoning_keyword_summary.csv", index=False)
    L.trial_table(trials).to_csv(outdir / "trial_counts.csv", index=False)
    print(f"critical cost (b=10): {L.critical_cost('sigmoid', b=10):.3f}")
    print(f"written to {outdir}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
