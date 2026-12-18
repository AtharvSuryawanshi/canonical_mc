"""Each computation's own group across the front (deck slide "Each computation's own group across the front"), from the
k50 caches only, no simulation. Generalises k50_memory_front_map.py (left untouched) to every computation.

Per network (<CACHE>/front66/<point>_s<seed>_components.npz, unconstrained: <CACHE>/l1front/control_s*_components.npz):
k50 and separability of each computation. Feasible = min_task_acc >= 0.6. Two maps per computation:
  _size : colour = median k50 over its feasible seeds where the computation is separable (K50_CMAP, log scale shared
          with the memory slide); grey x: no feasible seed separates it (or no feasible seed at all)
  _sep  : colour = number of its feasible seeds (of 5; unconstrained: of 3) where it is separable, discrete 0-5
          (SEP_CMAP, hot); grey x: no feasible seed
Contour behind the points (thin-plate fit as front_map_style.front_panel, alpha 0.55): only inside the hull of the
points with a value, and only where the nearest point has a value (never painted over an x); skipped below MIN_FIELD
points with a value; size row interpolated in log10 k50. Grid on the
slide: row 1 sizes, row 2 seed counts; axis labels only on the outer panels (y: memory column, x: bottom row).

    CMC_FRONT=f66 python results/scripts/figures/k50_comp_front_map.py
        -> assets/k50_comp_{memory,anti,nogo,match}_{size,sep}_f66.svg, k50_comp_{size,sep}cbar_f66.svg
    CMC_FRONT=f66 CMC_THEME=dark python results/scripts/figures/k50_comp_front_map.py   -> the *_dark.svg twins
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from front_map_style import CACHE, FRONT, N_GRID, RUN, SMOOTHING, XLIM, YLIM   # noqa: E402
from scipy.interpolate import RBFInterpolator                                # noqa: E402
from scipy.spatial import Delaunay, cKDTree                                  # noqa: E402
from talk_style import DARK, cost_arrows, save                               # noqa: E402

FEASIBLE = 0.6
MIN_FIELD = 30                                   # fewer points with a value: no contour
AX_IN = 1.95                                     # side of a square panel, inches (shown at native size on the slide)
PANELS = [("memory", "memory"), ("anti", "anti"), ("nogo", "no-go"), ("match", "match")]
REST = [("decision", "decision"), ("context", "context"), ("modality", "modality"), ("integrate", "integration")]

# shared with k50_memory_front_map.py: group size (log, teal -> navy) and separable-seed count (discrete 0-5, hot)
K50_NORM, K50_TICKS = LogNorm(3, 50), [3, 5, 10, 20, 50]
K50_CMAP = ListedColormap(plt.get_cmap("YlGnBu")(np.linspace(0.28, 0.85, 256)), name="k50_ylgnbu")
_HOT = plt.get_cmap("hot_r")(np.array([0.22, 0.36, 0.5, 0.63, 0.76]))             # yellow -> dark red, no white
SEP_CMAP = ListedColormap([(0.36, 0.36, 0.37, 1.0) if DARK else (0.82, 0.82, 0.82, 1.0), *_HOT], name="sep_hot")
SEP_NORM = BoundaryNorm(np.arange(-0.5, 6), 6)


def networks():
    rows = []
    files = sorted((CACHE / "front66").glob("*_components.npz")) + sorted((CACHE / "l1front").glob("control_s*_components.npz"))
    for f in files:
        d = np.load(f, allow_pickle=True)
        point, seed = f.name.split("_components")[0].rsplit("_s", 1)
        for ci, c in enumerate(d["comps"]):
            rows.append(dict(point=point, seed=int(seed), comp=str(c), k50=float(d["k50"][ci]),
                             sep=bool(d["separable"][ci]), acc=float(d["min_task_acc"])))
    n = pd.DataFrame(rows)
    n["feas"] = n.acc >= FEASIBLE
    return n


def points(n, comp):
    f = n[n.feas & (n.comp == comp)]
    s = f[f.sep]
    p = pd.DataFrame({"n_feas": f.groupby("point").size(), "frac_sep": f.groupby("point").sep.mean(),
                      "n_sep": f.groupby("point").sep.sum(),
                      "med_k50": s.groupby("point").k50.median()})
    m = pd.read_csv(CACHE / "metrics_points.csv").set_index("point")
    return m[["metabolic_cost", "wiring_cost"]].join(p)


def field(ax, x, y, v, ok, cmap, norm, levels, log=False):
    """Filled contour of v (points ok) inside their hull, blank where the nearest point of all has no value."""
    if ok.sum() < MIN_FIELD:
        return
    P = np.c_[x[ok], y[ok]]
    w = np.log10(v[ok]) if log else v[ok]
    xx, yy = np.meshgrid(np.linspace(*XLIM, N_GRID), np.linspace(*YLIM, N_GRID))
    G = np.c_[xx.ravel(), yy.ravel()]
    mu, sd = w.mean(), w.std() or 1.0
    zz = RBFInterpolator(P, (w - mu) / sd, kernel="thin_plate_spline", smoothing=SMOOTHING)(G) * sd + mu
    out = Delaunay(P).find_simplex(G) < 0
    out |= ~ok[cKDTree(np.c_[x, y]).query(G)[1]]
    zz[out] = np.nan
    zz = zz.reshape(xx.shape)
    ax.contourf(xx, yy, 10 ** zz if log else zz, levels=levels, cmap=cmap, norm=norm, alpha=0.55, extend="both", zorder=0)


def panel(p, kind, title=None, xlab=False, ylab=False):
    """One small map: kind 'size' (median k50) or 'sep' (number of separable feasible seeds)."""
    x, y = np.log10(p.metabolic_cost).values, np.log10(p.wiring_cost).values
    col, cmap, norm = ("med_k50", K50_CMAP, K50_NORM) if kind == "size" else ("n_sep", SEP_CMAP, SEP_NORM)
    v = p[col].values.astype(float)
    ok = np.isfinite(v)
    fig = plt.figure(figsize=(AX_IN, AX_IN))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_box_aspect(1)
    if kind == "size":
        field(ax, x, y, v, ok, cmap, norm, np.geomspace(norm.vmin, norm.vmax, 15), log=True)
    else:
        field(ax, x, y, v, ok, cmap, norm, np.arange(-0.5, 6))
    ax.scatter(x[~ok], y[~ok], marker="x", s=18, color="0.6", linewidths=0.9, zorder=1)
    ax.scatter(x[ok], y[ok], c=v[ok], cmap=cmap, norm=norm, s=34, edgecolors="0.25", linewidths=0.45, zorder=2)
    ax.set_xlim(*XLIM); ax.set_ylim(*YLIM)
    if title:
        ax.set_title(title, fontsize=15, pad=5)
    cost_arrows(ax, scale=0.95, short=True, x=xlab, y=ylab)
    return fig


def cbar(kind):
    fig = plt.figure(figsize=(1.25, AX_IN))
    cax = fig.add_axes([0.06, 0.06 if kind == "sep" else 0.3, 0.12, 0.88 if kind == "sep" else 0.64])
    if kind == "size":
        sm = plt.cm.ScalarMappable(norm=K50_NORM, cmap=K50_CMAP)
        cb = fig.colorbar(sm, cax=cax, ticks=K50_TICKS)
        cb.ax.set_yticklabels([f"{t:g}" for t in K50_TICKS]); cb.set_label("neurons", fontsize=13)
        ax = fig.add_axes([0.0, 0.0, 1.0, 0.16]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.scatter([0.12], [0.5], marker="x", s=18, color="0.6", linewidths=0.9)
        ax.text(0.28, 0.5, "none", va="center", fontsize=12, color="0.3")
    else:
        sm = plt.cm.ScalarMappable(norm=SEP_NORM, cmap=SEP_CMAP)
        cb = fig.colorbar(sm, cax=cax, ticks=range(6))
        cb.ax.set_yticklabels([str(t) for t in range(6)]); cb.set_label("seeds separable (of 5)", fontsize=13)
    cb.ax.minorticks_off(); cb.ax.tick_params(labelsize=12, length=0); cb.outline.set_visible(False)
    return fig


def main():
    if FRONT != "f66":
        raise SystemExit("k50 caches exist for CMC_FRONT=f66 only")
    n = networks()
    b = n[(n.point != "control") & n.feas]
    print(f"feasible budgeted networks: {b.groupby('comp').size().iloc[0]}")
    for c in sorted(n.comp.unique()):
        bc = b[b.comp == c]
        p = points(n, c)
        q = p.drop(index="control", errors="ignore")
        nsep = int(bc.sep.sum())
        med = bc[bc.sep].k50.median() if nsep else float("nan")
        ctrl = n[(n.point == "control") & (n.comp == c)]
        print(f"{c:12s} sep {nsep:3d}/{len(bc)} networks, points with >=1 sep seed {int(q.med_k50.notna().sum()):2d}/"
              f"{int((q.n_feas > 0).sum())}, median k50 {med:.0f}, mean frac_sep at those points "
              f"{q.frac_sep[q.med_k50.notna()].mean():.2f}; unconstrained sep {int(ctrl.sep.sum())}/3")
    for i, (c, t) in enumerate(PANELS):
        p = points(n, c)
        save(panel(p, "size", title=t, ylab=i == 0), f"k50_comp_{c}_size", run=RUN)
        save(panel(p, "sep", xlab=True, ylab=i == 0), f"k50_comp_{c}_sep", run=RUN)
    save(cbar("size"), "k50_comp_sizecbar", run=RUN)
    save(cbar("sep"), "k50_comp_sepcbar", run=RUN)


if __name__ == "__main__":
    main()
