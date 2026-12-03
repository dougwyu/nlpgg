"""Extract the data of Smith, Van Dyken & Zee (2010, Science 328:1700) from the
vector graphics of the published PDF.

    python dev/extract_smith2010.py PATH/TO/smith2010.pdf

Writes three CSVs to data/ (copy them to r/inst/extdata/ afterwards):

* smith2010_fig2a_sporulation.csv  Fig. 2A, 48 replicate sporulation efficiencies
* smith2010_fig2c_groups.csv       Fig. 2C, cooperator frequency of 14 groups
* smith2010_fig3a_inclusive_fitness.csv  Fig. 3A, 15 x 15 grid of the inclusive
                                         fitness effect (colour bin of each cell)

Axes are calibrated on the tick marks (vector line segments).  Requires pdfplumber.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pdfplumber

ROOT = Path(__file__).resolve().parents[1]
REF = "Smith, Van Dyken & Zee 2010 Science 328:1700"
FREQS = np.array([0.0, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0])  # mixing ratios (SOM)


def lin(p1, v1, p2, v2):
    a = (v2 - v1) / (p2 - p1)
    return lambda p: v1 + a * (p - p1)


def snap(x):
    """Nearest nominal mixing frequency."""
    return float(FREQS[np.argmin(np.abs(FREQS - x))])


def colour(c):
    """Fill colour of a filled path, stroke colour of a stroked one."""
    return c.get("non_stroking_color") if c["fill"] else c.get("stroking_color")


def fig2a(page):
    # tick marks: x 0 at 247.34, 1 at 360.00; y log10 0 at 490.75, -8 at 562.16
    fx = lin(247.34, 0.0, 360.00, 1.0)
    fy = lin(490.75, 0.0, 562.16, -8.0)
    rows = []
    for c in page.curves:
        w, h = c["x1"] - c["x0"], c["bottom"] - c["top"]
        cx, cy = (c["x0"] + c["x1"]) / 2, (c["top"] + c["bottom"]) / 2
        if not (243 < cx < 364 and 479 < cy < 565) or not (2.5 < w < 5.5) or abs(w - h) > 0.15:
            continue
        col = colour(c)
        if col is None or len(col) != 4 or col[3] > 0.5:
            continue
        # CMYK: red (0.106, 0.929, 0.831, 0.016), blue (1.0, 0.933, 0.094, 0.016);
        # white (0, 0, 0, 0) patches are knock-outs where markers overlap
        if col[0] > 0.9:
            geno = "cooperator"   # open circle: stroked (3.0 pt) or outlined ring (3.7 pt)
        elif col[0] < 0.2 and col[1] > 0.8:
            geno = "cheater"      # open diamond: stroked (3.8 pt) or outlined (4.9 pt)
        else:
            continue
        x = fx(cx)
        rows.append(dict(x=snap(x), x_plotted=round(x, 4), genotype=geno,
                         log10_sporulation=round(fy(cy), 3)))
    df = pd.DataFrame(rows).sort_values(["genotype", "x", "log10_sporulation"],
                                        ascending=[False, True, False])
    df["sporulation"] = 10 ** df["log10_sporulation"]
    df["source"] = (f"{REF}, Fig. 2A: sporulation efficiency (spores per cell plated) of the "
                    "cooperator GJV10 and cheater GJV206.3, one point per replicate. Extracted "
                    "from the vector graphics, calibrated on the axis ticks (precision about "
                    "0.01 log10 units). Points that overlap exactly are drawn as one stroked and "
                    "one outlined marker and are counted as two replicates (gives the published n = 48).")
    return df.reset_index(drop=True)


def fig2c(page):
    fx = lin(247.29, 0.0, 359.95, 1.0)
    fy = lin(692.0, 0.0, 605.24, 5.0)
    rows = []
    for c in page.curves:
        cx, cy = (c["x0"] + c["x1"]) / 2, (c["top"] + c["bottom"]) / 2
        if 243 < cx < 365 and 600 < cy < 692 and c["fill"]:
            rows.append(dict(x=snap(fx(cx)), n_groups=int(round(fy(cy)))))
    df = pd.DataFrame(rows).sort_values("x").reset_index(drop=True)
    df["source"] = (f"{REF}, Fig. 2C: initial cooperator frequency of the groups in the "
                    "experimental population used for the inclusive fitness calculation "
                    "(stem heights from the vector graphics).")
    return df


def fig3a(page):
    # colour bar: 50 bins from +0.4 (top, 475.83) to -0.4 (bottom, 568.11)
    bar = {}
    for r in page.rects:
        if 340 < r["x0"] < 360 and (r["bottom"] - r["top"]) < 3:
            k = int(round((r["top"] - 475.83) / ((568.11 - 475.83) / 50)))
            bar[tuple(np.round(r["non_stroking_color"], 3))] = k
    keys = np.array(list(bar))
    rows = {}
    for r in page.rects:
        if 220 < r["x0"] < 340 and 460 < r["top"] < 580 and (r["x1"] - r["x0"]) < 8:
            col = np.round(r["non_stroking_color"], 3)
            k = bar[tuple(keys[np.argmin(np.abs(keys - col).sum(1))])]
            hi = 0.4 - 0.016 * k
            r1 = ((r["x0"] + r["x1"]) / 2 - 225.9) / 105.76
            p = (568.11 - (r["top"] + r["bottom"]) / 2) / 92.28
            rows[(round(r1, 4), round(p, 4))] = (round(hi - 0.016, 3), round(hi, 3))
    df = pd.DataFrame([dict(r1=a, p=b, ife_lo=lo, ife_hi=hi) for (a, b), (lo, hi) in rows.items()])
    df["cooperators_favoured"] = (df["ife_lo"] >= 0).astype(int)
    df["source"] = (f"{REF}, Fig. 3A: inclusive fitness effect (spores per cell) in an island model "
                    "with Beta-distributed group composition, as the colour bin of each grid cell "
                    "(bins 0.016 wide; the sign is exact). r1 = first-order relatedness, "
                    "p = global cooperator frequency, both at cell centres.")
    return df.sort_values(["r1", "p"]).reset_index(drop=True)


def main(pdf_path):
    pdf = pdfplumber.open(pdf_path)
    out = {
        "smith2010_fig2a_sporulation.csv": fig2a(pdf.pages[1]),
        "smith2010_fig2c_groups.csv": fig2c(pdf.pages[1]),
        "smith2010_fig3a_inclusive_fitness.csv": fig3a(pdf.pages[2]),
    }
    for name, df in out.items():
        df.to_csv(ROOT / "data" / name, index=False)
        print(name, len(df), "rows")


if __name__ == "__main__":
    main(sys.argv[1])
