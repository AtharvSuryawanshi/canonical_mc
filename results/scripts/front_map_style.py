"""Shared drawing for the 2D trend maps of the front (rate cost x synaptic cost, both log10): every budget point is the
same kind of marker (a circle coloured by its value; no stars, no names: our points and Filippo's are treated alike),
with an interpolated contour between them. Panels are square (box aspect 1).

Contour: thin-plate fit (scipy RBFInterpolator, smoothing on the standardized values, as front_yang.surface) through
the points that count, filling their whole convex hull (MAX_GAP = None; set a distance in log10 to blank out areas
far from any point). Across the gap between Filippo's points and the high-rate points (rate cost above ~10^-1.2:
control, synaptic constraint, B0) the colour is interpolated, not measured. Points that do not count (e.g. too few motifs to tell) are small grey x, outside the fit.

Used by l2l_front_map.py, motif9_front_map.py and front_all.py --maps.

Which front: the environment variable CMC_FRONT, as front_all.py: "l2" (default; the 98 points of the L2 rate-cost
front, results/cache/front_all, figures NAME_front.svg) or "l1" (the 70 points of the 3-seed L1 front,
results/cache/front_all_l1, figures NAME_l1.svg) or "f66" (front66: the 66 points of Filippo's L1 search, 5 seeds each, plus
the unconstrained network, 67 points, results/cache/front_all_f66, figures NAME_f66.svg; same axes as l1). CACHE, RUN (figure suffix), XLIM / YLIM / XTICKS (axes of every map)
and N_POINTS are set from it; basics_front_map, l2l_front_map, silhouette_front_map and motif9_front_map use them.
"""
import os
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import Delaunay, cKDTree

MAX_GAP, SMOOTHING, N_GRID = None, 1.0, 220      # MAX_GAP None: fill the whole hull, no blank gaps between points

FRONT = os.environ.get("CMC_FRONT", "l2")
if FRONT not in ("l2", "l1", "f66"):
    raise ValueError(f"CMC_FRONT must be 'l2', 'l1' or 'f66', not {FRONT!r}")
_REPO = Path(__file__).resolve().parents[2]
CACHE = _REPO / {"l2": "results/cache/front_all", "l1": "results/cache/front_all_l1",
                 "f66": "results/cache/front_all_f66"}[FRONT]
RUN = {"l2": "front", "l1": "l1", "f66": "f66"}[FRONT]                                   # save(fig, name, run=RUN)
XLIM, YLIM = {"l2": ((-3.25, 0.1), (-2.75, -1.2)), "l1": ((-2.05, -0.38), (-2.88, -1.25)),
              "f66": ((-2.05, -0.38), (-2.88, -1.25))}[FRONT]
XTICKS = {"l2": [-3, -2, -1], "l1": [-2, -1.5, -1, -0.5], "f66": [-2, -1.5, -1, -0.5]}[FRONT]
YTICKS = [-2.5, -2.0, -1.5]
N_POINTS = {"l2": 98, "l1": 70, "f66": 67}[FRONT]
N_SEEDS = {"l2": 5, "l1": 3, "f66": 5}[FRONT]                              # networks per budget point


def front_panel(ax, x, y, v, cmap, norm, ok=None, levels=None, s=26, lw=0.35, alpha=0.6, xlim=None, ylim=None):
    """Draw one map panel. x, y: log10 rate / synaptic cost per point; v: value per point (already in the plotted
    scale); ok: points that count (default all finite). Returns the scatter (for a colour bar)."""
    x, y, v = (np.asarray(a, float) for a in (x, y, v))
    ok = np.isfinite(v) if ok is None else (np.asarray(ok, bool) & np.isfinite(v))
    P = np.c_[x[ok], y[ok]]
    if ok.sum() >= 4:
        lo_x, hi_x = xlim or (P[:, 0].min(), P[:, 0].max())
        lo_y, hi_y = ylim or (P[:, 1].min(), P[:, 1].max())
        xx, yy = np.meshgrid(np.linspace(lo_x, hi_x, N_GRID), np.linspace(lo_y, hi_y, N_GRID))
        G = np.c_[xx.ravel(), yy.ravel()]
        mu, sd = v[ok].mean(), v[ok].std() or 1.0
        zz = RBFInterpolator(P, (v[ok] - mu) / sd, kernel="thin_plate_spline", smoothing=SMOOTHING)(G) * sd + mu
        out = Delaunay(P).find_simplex(G) < 0                                   # outside the points' convex hull
        if MAX_GAP is not None:
            out |= cKDTree(P).query(G)[0] > MAX_GAP
        zz[out] = np.nan
        if levels is None:
            levels = np.linspace(norm.vmin, norm.vmax, 15)
        ax.contourf(xx, yy, zz.reshape(xx.shape), levels=levels, cmap=cmap, norm=norm, alpha=alpha, extend="both",
                    zorder=0)
    if (~ok).any() and ok.sum() >= 4:                # the part of all points' hull with no measurable point: grey
        A = np.c_[x[np.isfinite(x)], y[np.isfinite(y)]]
        lo_x, hi_x = xlim or (A[:, 0].min(), A[:, 0].max())
        lo_y, hi_y = ylim or (A[:, 1].min(), A[:, 1].max())
        xx, yy = np.meshgrid(np.linspace(lo_x, hi_x, N_GRID), np.linspace(lo_y, hi_y, N_GRID))
        G = np.c_[xx.ravel(), yy.ravel()]
        grey = (Delaunay(A).find_simplex(G) >= 0) & (Delaunay(P).find_simplex(G) < 0)
        ax.contourf(xx, yy, grey.reshape(xx.shape).astype(float), levels=[0.5, 1.5], colors=["0.88"], zorder=0)
    ax.set_box_aspect(1)                              # top views of the front are square
    ax.scatter(x[~ok], y[~ok], marker="x", s=s * 0.45, color="0.55", linewidths=0.7, zorder=1)
    o = np.argsort(np.abs(v[ok] - (norm.vcenter if hasattr(norm, "vcenter") else 0)))    # strongest drawn on top
    return ax.scatter(x[ok][o], y[ok][o], c=v[ok][o], cmap=cmap, norm=norm, s=s, edgecolors="0.25", linewidths=lw,
                      zorder=2)
