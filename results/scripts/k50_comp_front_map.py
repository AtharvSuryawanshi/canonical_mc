"""Each computation's own group across the front (deck slide "Each computation's own group across the front"), from the
k50 caches only, no simulation. Generalises k50_memory_front_map.py (left untouched) to every computation.

Per network (<CACHE>/front66/<point>_s<seed>_components.npz, unconstrained: <CACHE>/l1front/control_s*_components.npz):
k50 and separability of each computation. Feasible = min_task_acc >= 0.6. Per front point and computation:
  colour : median k50 over its feasible seeds where the computation is separable (shared log scale for all panels)
  size   : fraction of its feasible seeds where it is separable
  grey x : no feasible seed separates it (or no feasible seed at all)
No contour: for the sparse computations an interpolated surface would paint over the non-separable points.

    CMC_FRONT=f66 python results/scripts/k50_comp_front_map.py   -> assets/k50_comp_{memory,anti,nogo,match,rest,cbar}_f66.svg
    CMC_FRONT=f66 CMC_THEME=dark python results/scripts/k50_comp_front_map.py   -> the *_dark.svg twins
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from front_map_style import CACHE, FRONT, RUN, XLIM, YLIM                   # noqa: E402
from talk_style import cost_arrows, save                                     # noqa: E402

FEASIBLE = 0.6
FIGSIZE = (3.3, 3.3)
NORM, CMAP, TICKS = LogNorm(3, 50), "viridis", [3, 5, 10, 20, 50]
PANELS = [("memory", "memory"), ("anti", "anti"), ("nogo", "no-go"), ("match", "match")]
REST = [("decision", "decision"), ("context", "context"), ("modality", "modality"), ("integrate", "integration")]


def size(frac):
    return 10 + 50 * np.asarray(frac, float)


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
                      "med_k50": s.groupby("point").k50.median()})
    m = pd.read_csv(CACHE / "metrics_points.csv").set_index("point")
    return m[["metabolic_cost", "wiring_cost"]].join(p)


def panel(p, title):
    x, y = np.log10(p.metabolic_cost).values, np.log10(p.wiring_cost).values
    ok = p.med_k50.notna().values
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.set_box_aspect(1)
    ax.scatter(x[~ok], y[~ok], marker="x", s=16, color="0.6", linewidths=0.8, zorder=1)
    ax.scatter(x[ok], y[ok], c=p.med_k50.values[ok], cmap=CMAP, norm=NORM, s=size(p.frac_sep.values[ok]),
               edgecolors="0.25", linewidths=0.4, zorder=2)
    ax.set_xlim(*XLIM); ax.set_ylim(*YLIM)
    ax.set_title(title, fontsize=17, pad=6)
    cost_arrows(ax, scale=1.25, short=True)
    return fig


def cbar():
    fig = plt.figure(figsize=(2.0, 3.3))
    cax = fig.add_axes([0.08, 0.44, 0.1, 0.44])
    sm = plt.cm.ScalarMappable(norm=NORM, cmap=CMAP)
    cb = fig.colorbar(sm, cax=cax, ticks=TICKS)
    cb.ax.set_yticklabels([f"{t:g}" for t in TICKS]); cb.ax.minorticks_off()
    cb.set_label("neurons", fontsize=15); cb.ax.tick_params(labelsize=14)
    cb.outline.set_visible(False)
    ax = fig.add_axes([0.0, 0.0, 1.0, 0.34]); ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    for yy, fr, lab in [(0.82, 1.0, "5 of 5 seeds"), (0.55, 0.2, "1 of 5")]:
        ax.scatter([0.1], [yy], s=size(fr), color="0.5", edgecolors="0.25", linewidths=0.4)
        ax.text(0.22, yy, lab, va="center", fontsize=14, color="0.3")
    ax.scatter([0.1], [0.28], marker="x", s=16, color="0.6", linewidths=0.8)
    ax.text(0.22, 0.28, "none", va="center", fontsize=14, color="0.3")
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
    for c, t in PANELS:
        save(panel(points(n, c), t), f"k50_comp_{c}", run=RUN)
    save(cbar(), "k50_comp_cbar", run=RUN)


if __name__ == "__main__":
    main()
