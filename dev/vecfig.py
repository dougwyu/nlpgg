"""Extract markers and error bars from vector (MATLAB-style) PDF figures.

Used to build the datasets in data/ from the published PDFs; see data/README.md.
Requires pdfplumber.
"""
import collections
import numpy as np
import pdfplumber


def objects(pdf_path, page_no):
    pdf = pdfplumber.open(pdf_path)
    return pdf.pages[page_no - 1]


def markers(page, bbox=None, max_size=7.0):
    """Small closed curves (circles/squares) -> list of (color, cx, cy, w)."""
    out = []
    for c in page.curves + page.rects:
        w, h = c["x1"] - c["x0"], c["bottom"] - c["top"]
        if 2 < w < max_size and 2 < h < max_size and abs(w - h) < 1.0:
            cx, cy = (c["x0"] + c["x1"]) / 2, (c["top"] + c["bottom"]) / 2
            if bbox and not (bbox[0] <= cx <= bbox[2] and bbox[1] <= cy <= bbox[3]):
                continue
            col = c.get("stroking_color") or c.get("non_stroking_color")
            out.append((str(col), cx, cy, w))
    return out


def vlines(page, color=None):
    """Vertical line segments: (color, x, ytop, ybottom)."""
    out = []
    for l in page.lines:
        if abs(l["x1"] - l["x0"]) < 0.3 and (l["bottom"] - l["top"]) > 0.5:
            out.append((str(l.get("stroking_color")), (l["x0"] + l["x1"]) / 2, l["top"], l["bottom"]))
    return out


def hlines(page):
    out = []
    for l in page.lines:
        if abs(l["bottom"] - l["top"]) < 0.3 and (l["x1"] - l["x0"]) > 0.5:
            out.append((str(l.get("stroking_color")), l["x0"], l["x1"], (l["top"] + l["bottom"]) / 2))
    return out


def linmap(p1, v1, p2, v2):
    a = (v2 - v1) / (p2 - p1)
    return lambda p: v1 + a * (p - p1)


def logmap(p1, v1, p2, v2):
    f = linmap(p1, np.log10(v1), p2, np.log10(v2))
    return lambda p: 10 ** f(p)
