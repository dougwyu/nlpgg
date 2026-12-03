"""Locate filled circular markers in a raster (bitmap) figure.

Used when a published figure is an embedded image rather than vector graphics
(compare ``dev/vecfig.py``).  Markers are modelled as opaque discs of one radius;
overlapping markers are separated by fitting the union of discs to the image.

Method, for each blob of marker pixels:

1. ``marker_mask``: threshold the image and open it with a disc, which removes
   text, axis lines and regression lines thinner than the markers.
2. ``fit_discs``: add discs one at a time where they explain the most dark pixels,
   refining all centres jointly (sub-pixel) after each addition, and stop when a
   new disc explains fewer than ``min_gain`` pixels.  A marker hidden almost
   exactly behind another one (centres closer than about 1.5 px) cannot be
   recovered: compare the count with the sample size given in the paper.

Requires numpy, scipy and pillow.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.optimize import least_squares


def load_darkness(path, white=235.0, black=40.0):
    """Grey-level image -> darkness in [0, 1] (1 = black)."""
    g = np.asarray(Image.open(path).convert("L"), float)
    return np.clip((white - g) / (white - black), 0.0, 1.0)


def _disc(r):
    k = int(np.ceil(r))
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    return (xx ** 2 + yy ** 2) <= r ** 2


def marker_mask(dark, open_radius=4.0, thresh=0.5):
    """Pixels that belong to markers: dark pixels that survive an opening by a disc."""
    return ndi.binary_opening(dark > thresh, structure=_disc(open_radius))


def render(centres, R, shape, origin=(0, 0)):
    """Union of anti-aliased discs (coverage ramps over 1 px at the edge)."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    yy = yy + origin[0]
    xx = xx + origin[1]
    m = np.zeros(shape)
    for cy, cx in centres:
        d = np.hypot(yy - cy, xx - cx)
        m = np.maximum(m, np.clip(R + 0.5 - d, 0.0, 1.0))
    return m


def fit_discs(dark, region, R, min_gain=12.0, max_discs=40):
    """Fit a union of discs of radius ``R`` to ``dark`` inside boolean ``region``.

    Returns a list of (cy, cx) centres in image coordinates.
    """
    ys, xs = np.where(region)
    y0, y1 = ys.min() - 2, ys.max() + 3
    x0, x1 = xs.min() - 2, xs.max() + 3
    y0, x0 = max(y0, 0), max(x0, 0)
    D = dark[y0:y1, x0:x1]
    W = ndi.binary_dilation(region, iterations=2)[y0:y1, x0:x1].astype(float)
    shape = D.shape
    # candidate centres: where a slightly smaller disc fits inside the blob
    core = ndi.binary_erosion(region[y0:y1, x0:x1], structure=_disc(max(R - 2.5, 1.0)))
    cand = np.argwhere(core) + np.array([y0, x0])
    if cand.size == 0:
        cand = np.argwhere(region[y0:y1, x0:x1]) + np.array([y0, x0])

    def sse(centres):
        return float(((render(centres, R, shape, (y0, x0)) - D) ** 2 * W).sum())

    def refine(centres):
        p0 = np.asarray(centres, float).ravel()

        def resid(p):
            c = p.reshape(-1, 2)
            return ((render(c, R, shape, (y0, x0)) - D) * W).ravel()
        res = least_squares(resid, p0, diff_step=1e-3, x_scale=1.0)
        return [tuple(c) for c in res.x.reshape(-1, 2)]

    centres: list[tuple[float, float]] = []
    cur = sse(centres)
    while len(centres) < max_discs:
        best, best_c = cur, None
        for c in cand:
            s = sse(centres + [tuple(c)])
            if s < best:
                best, best_c = s, tuple(float(v) for v in c)
        if best_c is None or cur - best < min_gain:
            break
        centres = refine(centres + [best_c])
        cur = sse(centres)
    return centres


def find_markers(dark, R, bbox=None, open_radius=4.0, min_gain=12.0):
    """All marker centres (cy, cx) inside ``bbox`` = (x0, y0, x1, y1) in pixels."""
    mask = marker_mask(dark, open_radius)
    if bbox is not None:
        x0, y0, x1, y1 = bbox
        keep = np.zeros_like(mask)
        keep[y0:y1, x0:x1] = True
        mask &= keep
    lab, nlab = ndi.label(mask)
    out = []
    for k in range(1, nlab + 1):
        out += fit_discs(dark, lab == k, R, min_gain=min_gain)
    return sorted(out, key=lambda c: (c[1], c[0]))


def columns(centres, tol=4.0):
    """Group centres whose x lie within ``tol`` px into columns; returns column x's.

    In a scatter plot of replicates at a few treatment levels all markers of one
    treatment share x, so x is better estimated from the whole column.
    """
    xs = sorted(c[1] for c in centres)
    groups: list[list[float]] = []
    for x in xs:
        if groups and x - groups[-1][-1] <= tol:
            groups[-1].append(x)
        else:
            groups.append([x])
    return [float(np.median(g)) for g in groups]


def fit_column(dark, cx, R, y_lo, y_hi, open_radius=4.0, min_gain=6.0, step=0.5,
               max_discs=40):
    """Fit discs of radius ``R`` whose centres all lie on the vertical line x = ``cx``.

    Only the y positions are free, which separates overlapping markers in a stack
    more reliably than ``fit_discs``.  Returns a sorted list of centre y's.
    """
    x0, x1 = int(np.floor(cx - R - 2)), int(np.ceil(cx + R + 3))
    y0, y1 = int(y_lo), int(y_hi)
    D = dark[y0:y1, x0:x1]
    mask = marker_mask(dark, open_radius)[y0:y1, x0:x1]
    W = ndi.binary_dilation(mask, iterations=2).astype(float)
    shape = D.shape
    ys_mask = np.where(mask.any(axis=1))[0]
    if ys_mask.size == 0:
        return []
    cand = np.arange(ys_mask.min() + R - 1, ys_mask.max() - R + 2, step) + y0

    def model(ys):
        return render([(y, cx) for y in ys], R, shape, (y0, x0))

    def sse(ys):
        return float(((model(ys) - D) ** 2 * W).sum())

    def refine(ys):
        res = least_squares(lambda p: ((model(p) - D) * W).ravel(), np.asarray(ys, float),
                            diff_step=1e-3)
        return sorted(map(float, res.x))

    ys: list[float] = []
    cur = sse(ys)
    while len(ys) < max_discs:
        gains = [(cur - sse(ys + [y]), y) for y in cand]
        g, y = max(gains)
        if g < min_gain:
            break
        ys = refine(ys + [y])
        cur = sse(ys)
    return ys


def logaxis(p1, v1, p2, v2):
    """Pixel -> value on a log10 axis through two calibration ticks."""
    a = (np.log10(v2) - np.log10(v1)) / (p2 - p1)
    return lambda p: 10 ** (np.log10(v1) + a * (np.asarray(p, float) - p1))
