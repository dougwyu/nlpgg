"""Extract the data of Ross-Gillespie et al. 2007 (Am Nat 170:331), Figs 3 and 4.

Both figures are embedded JPEG images (200 ppi), so the markers are located in the
pixels (dev/rasterdots.py) rather than read from vector graphics.  Axis calibration
uses the tick marks, whose pixel positions were measured once from the images and are
recorded below.

Usage (needs poppler's ``pdfimages``):

    python dev/extract_rossgillespie2007.py PATH/TO/ross-gillespie2007.pdf

Writes data/rossgillespie2007_fig3a_relative_fitness.csv,
data/rossgillespie2007_fig3b_productivity.csv,
data/rossgillespie2007_fig4a_relative_fitness.csv and
data/rossgillespie2007_fig4b_productivity.csv.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).parent))
import rasterdots as rd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CITE = "Ross-Gillespie, Gardner, West & Griffin 2007 Am Nat 170:331"
R3 = 6.07   # marker radius in px, Fig. 3 (median of 37 isolated markers, range 6.05-6.09)
R4 = 5.6    # marker radius in px, Fig. 4

# ---------------------------------------------------------------- calibration
# (pixel, value) of the axis ticks in each panel; log10 axes throughout
DEC_X = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
FIG3 = {
    # panel: (bbox x0, y0, x1, y1), x-tick px, (y-tick px, y values)
    ("A", "fitness"): ((121, 5, 640, 428), [120, 243.5, 367, 490.5, 614],
                       ([18, 155, 292, 429], [100, 10, 1, 0.1])),
    ("B", "fitness"): ((121, 495, 640, 918), [120, 243.5, 367, 490.5, 614],
                       ([509, 646, 782, 918.5], [100, 10, 1, 0.1])),
    ("C", "fitness"): ((121, 985, 640, 1409), [120, 243.5, 367, 490.5, 614],
                       ([999, 1136, 1273, 1409.5], [100, 10, 1, 0.1])),
    ("A", "density"): ((774, 5, 1290, 428), [772.5, 900.5, 1028, 1155.5, 1283],
                       ([21, 156.5, 292, 428], [1e9, 1e8, 1e7, 1e6])),
    ("B", "density"): ((774, 495, 1290, 918), [773, 901, 1028, 1155.5, 1283],
                       ([514.5, 649, 783.5, 918], [1e9, 1e8, 1e7, 1e6])),
    ("C", "density"): ((774, 985, 1290, 1407), [772.5, 899.5, 1027, 1154, 1281],
                       ([1008, 1141, 1274, 1407], [1e9, 1e8, 1e7, 1e6])),
}
# sample sizes implied by the GLM degrees of freedom in the Results
N_PAPER = {("A", "fitness"): 30, ("B", "fitness"): 28, ("C", "fitness"): 47,
           ("A", "density"): 30, ("B", "density"): 28, ("C", "density"): 53}
FIG4 = {
    "fitness": ((93, 5, 650, 437), ([91, 272, 453, 633], [1e-3, 1e-2, 1e-1, 1.0]),
                ([68, 332], [10, 1])),
    "density": ((771, 5, 1289, 440), ([768.5, 940, 1111.5, 1283], [1e-3, 1e-2, 1e-1, 1.0]),
                ([28, 166, 304, 442], [1e9, 1e8, 1e7, 1e6])),
}


def cal(px, vals):
    """Least-squares log10 axis through all ticks; returns (map, max error in px)."""
    px = np.asarray(px, float)
    lv = np.log10(vals)
    a, b = np.polyfit(px, lv, 1)
    err = np.abs((np.polyval([a, b], px) - lv) / a).max()
    return (lambda p: 10 ** (a * np.asarray(p, float) + b)), err


def images(pdf):
    tmp = Path(tempfile.mkdtemp())
    subprocess.run(["pdfimages", "-f", "8", "-l", "9", "-png", str(pdf), str(tmp / "fig")],
                   check=True)
    return tmp / "fig-000.png", tmp / "fig-001.png"


def fig3(png):
    D = rd.load_darkness(png)
    rows = {}
    for (pair, what), (bb, xt, (yt, yv)) in FIG3.items():
        fx, _ = cal(xt, DEC_X)
        fy, _ = cal(yt, yv)
        cols = rd.columns(rd.find_markers(D, R3, bb), tol=4)
        for cx in cols:
            for cy in rd.fit_column(D, cx, R3, bb[1], bb[3], min_gain=6):
                rows.setdefault(what, []).append(
                    dict(pair=pair, cheater_frac=float(fx(cx)), value=float(fy(cy))))
    return rows


def fig4(png):
    D = rd.load_darkness(png)
    # open circles become discs once their holes are filled
    F = ndi.binary_fill_holes(D > 0.5).astype(float)
    out = {}
    for what, (bb, (xt, xv), (yt, yv)) in FIG4.items():
        fx, _ = cal(xt, xv)
        fy, _ = cal(yt, yv)
        yy, xx = np.mgrid[-6:7, -6:7]
        inside = xx ** 2 + yy ** 2 <= (R4 - 1) ** 2
        probe = (xx ** 2 + yy ** 2 <= 6.5) & (np.abs(xx) >= 2)
        for cx in rd.columns(rd.find_markers(F, R4, bb), tol=4):
            for cy in rd.fit_column(F, cx, R4, bb[1], bb[3], min_gain=6):
                iy, ix = int(round(cy)), int(round(cx))
                # drop fits that are not mostly marker (an error-bar cap meeting a line)
                if F[iy + yy[inside], ix + xx[inside]].mean() < 0.8:
                    continue
                solid = D[iy + yy[probe], ix + xx[probe]].mean()
                val = float(fy(cy))
                if what == "density":
                    # the two durations never overlap in panel B: 24 h > 4e6, 6 h < 4e6
                    hours = 24 if val > 4e6 else 6
                else:
                    hours = 24 if solid >= 0.85 else 6
                out.setdefault(what, []).append(
                    dict(hours=hours, cheater_frac=float(fx(cx)), value=val))
    return out


def main(pdf):
    p3, p4 = images(pdf)
    d3 = fig3(p3)
    d4 = fig4(p4)
    common3 = ("Read from the raster figure (1290x1530 px, 200 ppi) by fitting a union of "
               "discs to each column of filled circles (dev/extract_rossgillespie2007.py); "
               "log axes calibrated on the decade ticks; precision about 2% in the value. "
               "x is the column position, i.e. the treatment's measured initial cheater "
               "proportion. Markers hidden almost exactly behind another are missing: "
               "{found} of the {n} points of strain pair {pair} were recovered.")
    for what, col, fig, desc in [
            ("fitness", "v", "Fig. 3A", "cheater relative fitness v = x2(1-x1)/[x1(1-x2)] "
             "after 24 h, shaken iron-limited CAA"),
            ("density", "density", "Fig. 3B", "final cell density (cells/ml) of the mixed "
             "culture after 24 h, shaken iron-limited CAA")]:
        df = pd.DataFrame(d3[what]).rename(columns={"value": col})
        df["source"] = [
            f"{CITE}, {fig}: {desc}. " + common3.format(
                found=int((df.pair == p).sum()), n=N_PAPER[(p, what)], pair=p)
            for p in df.pair]
        df[col] = df[col].map(lambda v: float(f"{v:.3g}"))
        df["cheater_frac"] = df["cheater_frac"].map(lambda v: float(f"{v:.3g}"))
        name = {"fitness": "fig3a_relative_fitness", "density": "fig3b_productivity"}[what]
        df.sort_values(["pair", "cheater_frac", col]).to_csv(
            ROOT / "data" / f"rossgillespie2007_{name}.csv", index=False)
    common4 = ("Strain pair A, cultures sampled after 6 h (open circles) or 24 h (filled). "
               "Read from the raster figure (1289x541 px, 200 ppi): open circles filled in, "
               "then a union of discs fitted to each column (dev/extract_rossgillespie2007.py); "
               "log axes calibrated on the ticks. Lower precision than Fig. 3: markers are "
               "smaller and overlap error bars, so some are missing or, where open and filled "
               "circles overlap, may be assigned to the wrong duration.")
    for what, col, fig, desc in [
            ("fitness", "v", "Fig. 4A", "cheater relative fitness v"),
            ("density", "density", "Fig. 4B", "final cell density (cells/ml)")]:
        df = pd.DataFrame(d4[what]).rename(columns={"value": col})
        df["source"] = f"{CITE}, {fig}: {desc}. {common4}"
        df[col] = df[col].map(lambda v: float(f"{v:.3g}"))
        df["cheater_frac"] = df["cheater_frac"].map(lambda v: float(f"{v:.3g}"))
        name = {"fitness": "fig4a_relative_fitness", "density": "fig4b_productivity"}[what]
        df.sort_values(["hours", "cheater_frac", col]).to_csv(
            ROOT / "data" / f"rossgillespie2007_{name}.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
