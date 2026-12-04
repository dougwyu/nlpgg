"""Build the MacLean et al. (2010) datasets in data/ from the published PDFs.

MacLean RC, Fuentes-Hernandez A, Greig D, Hurst LD, Gudelj I (2010) A mixture of
"cheats" and "co-operators" can enable maximal group benefit. PLoS Biol 8:e1000486.

    python dev/extract_maclean2010.py MAIN.pdf SI.pdf [OUTDIR]

MAIN.pdf is the article (doi:10.1371/journal.pbio.1000486), SI.pdf is Text S1
(doi:10.1371/journal.pbio.1000486.s001).  Writes three CSV files to OUTDIR
(default data/).  Requires pdfplumber.

* Main Figs. 1 and 2 are raster images (Fig. 1: 1366 x 971 px JPEG; Fig. 2:
  654 x 465 px).  Their values come from pixel rows located by eye on 4-8x
  enlargements, after checking them against the dark-pixel profiles: the two
  error-bar caps of each point (2 px thick; the mean is their midpoint, which
  agrees with the marker centre to within 1 px) and the axis tick marks.  The
  rows are recorded below; this script only applies the calibration.
* SI Figs. 3a, 3b and 4 are vector graphics.  Means are the vertices of the
  dashed line joining the points, error bars the vertical bar segments,
  calibrated against the tick marks (pdfplumber coordinates, page 13 and 14).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from vecfig import linmap  # noqa: E402

CITE = "MacLean et al. 2010 PLoS Biol 8:e1000486"

# ---------------------------------------------------------------- main Fig. 1
# y tick rows: 0.91 at 861.5 px, 1.01 at 36.5 px.  x = 0, 0.2, ..., 1 at
# columns 387, 544, 701, 858, 1015, 1172 (ticks every 156.9 px).
FIG1_CAPS = {  # x: (top cap row, bottom cap row), px
    0.0: (528.5, 616.5), 0.2: (190.5, 270.5), 0.4: (116.5, 186.5),
    0.6: (138.5, 287.5), 0.8: (300.5, 405.0), 1.0: (464.5, 580.0),
}

# ---------------------------------------------------------------- main Fig. 2
# y tick rows: 1.2 at 17 px, 0.8 at 412 px; x = 0.2, 0.4, 0.6, 0.8 at columns
# 185, 297.5, 410, 523.  Asterisks = structured treatment (poorly mixed, low m);
# crosses = mixed treatment (well mixed, high m).  At this resolution the two
# marker shapes are clear for five of the eight points; the other three
# (structured at 0.4 lower, hidden under a model line; structured 0.6; structured
# 0.8) follow by elimination, and the assignment reproduces the equilibria the
# authors report from these data (about 0.46 structured, 0.38 mixed).
FIG2_CAPS = {  # (x, treatment): (top cap row, bottom cap row), px
    (0.2, "mixed"): (104.0, 116.0), (0.2, "structured"): (121.0, 138.5),
    (0.4, "structured"): (192.0, 197.0), (0.4, "mixed"): (216.0, 253.5),
    (0.6, "structured"): (242.0, 263.5), (0.6, "mixed"): (286.0, 297.0),
    (0.8, "structured"): (286.0, 292.0), (0.8, "mixed"): (347.5, 365.5),
}


def fig1():
    y = linmap(861.5, 0.91, 36.5, 1.01)
    src = (f"{CITE}, Fig. 1: final population size after sucrose (2%) is exhausted, "
           "log10(titre) divided by the maximum log10(titre) observed in each set-up; "
           "experiments C and D (agar plates); mean and s.e.m., 9 replicates. Raster "
           "figure (1366x971 px): read from the error-bar caps, axis calibrated on the "
           "tick marks; precision about 0.0002")
    rows = []
    for x, (top, bot) in FIG1_CAPS.items():
        rows.append(dict(x=x, w_mean=round(y((top + bot) / 2), 4),
                         se=round(abs(y(top) - y(bot)) / 2, 4), n_reps=9, source=src))
    return pd.DataFrame(rows)


def fig2():
    y = linmap(412.0, 0.8, 17.0, 1.2)
    src = (f"{CITE}, Fig. 2: relative fitness of producers (ratio of doublings of SUC2 "
           "to suc2 during competition, qPCR), experiment C (2% sucrose agar, 20 "
           "aliquots per plate); 'structured' = each aliquot pure SUC2 or suc2 "
           "(asterisks, poorly mixed, low m), 'mixed' = every aliquot the same mix "
           "(crosses, well mixed, high m); mean and s.e.m., 3 replicates. Raster figure "
           "(654x465 px): read from the error-bar caps; precision about 0.001")
    rows = []
    for (x, trt), (top, bot) in FIG2_CAPS.items():
        rows.append(dict(x=x, treatment=trt, rel_fitness=round(y((top + bot) / 2), 4),
                         se=round(abs(y(top) - y(bot)) / 2, 4), n_reps=3, source=src))
    return pd.DataFrame(rows).sort_values(["treatment", "x"]).reset_index(drop=True)


def _panel(page, xcal, ycal, bbox):
    """Means from the dashed polyline, error bars from vertical segments, in bbox."""
    x0, top, x1, bottom = bbox
    xf, yf = linmap(*xcal), linmap(*ycal)
    line = [c for c in page.curves if c.get("dash") and x0 <= c["x0"] and c["x1"] <= x1
            and top <= c["top"] and c["bottom"] <= bottom]
    assert len(line) == 1, line
    pts = sorted(line[0]["pts"])
    bars = [l for l in page.lines if abs(l["x1"] - l["x0"]) < 0.01
            and (l["bottom"] - l["top"]) > 3 and x0 <= l["x0"] <= x1
            and top <= l["top"] and l["bottom"] <= bottom
            and l.get("linewidth", 0) > 0.5]
    out = []
    for px, py in pts:
        b = [l for l in bars if abs(l["x0"] - px) < 0.05]
        b = max(b, key=lambda l: l["bottom"] - l["top"])
        hi, lo = yf(b["top"]), yf(b["bottom"])
        out.append((round(float(xf(px)), 3) + 0.0, float(yf(py)), float(hi - lo) / 2,
                    float((hi + lo) / 2 - yf(py))))
    return out


def si(si_pdf):
    import pdfplumber
    pdf = pdfplumber.open(si_pdf)
    p13, p14 = pdf.pages[12], pdf.pages[13]
    panels = [
        ("3a", 0.01, "agar patch (experiment E)", p13,
         (208.56, -0.2, 407.16, 1.2), (609.82, 6.8, 498.85, 7.05), (200, 490, 420, 615)),
        ("3b", 0.1, "agar patch (experiment E)", p14,
         (213.99, -0.2, 405.78, 1.2), (227.03, 7.3, 77.88, 7.75), (200, 70, 420, 230)),
        ("4", 2.0, "shaken liquid (experiment F, 3 replicates)", p14,
         (227.76, -0.5, 391.78, 1.5), (501.15, 7.5, 372.1, 7.64), (220, 365, 400, 505)),
    ]
    rows = []
    for fig, sucrose, culture, page, xcal, ycal, bbox in panels:
        src = (f"{CITE}, Text S1 Supplementary Fig. {fig}: final population size, "
               f"{sucrose:g}% sucrose, {culture}; error bars as plotted (type not stated). "
               "Vector-extracted (dashed line vertices and error-bar segments, "
               "calibrated on the tick marks)")
        for x, m, half, off in _panel(page, xcal, ycal, bbox):
            assert abs(off) < 1e-3, (fig, x, off)  # bars are centred on the means
            rows.append(dict(x=x, sucrose_pct=sucrose,
                             culture="liquid" if "liquid" in culture else "agar",
                             log10_titre=round(m, 4), se=round(half, 4), source=src))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main_pdf, si_pdf = sys.argv[1], sys.argv[2]  # main_pdf only documents provenance
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(__file__).parents[1] / "data"
    for name, df in [("maclean2010_fig1_titre.csv", fig1()),
                     ("maclean2010_fig2_relative_fitness.csv", fig2()),
                     ("maclean2010_si_titre.csv", si(si_pdf))]:
        df.to_csv(out / name, index=False)
        print(name)
        print(df.drop(columns="source").to_string(index=False))
