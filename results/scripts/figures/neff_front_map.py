"""Groups at a fixed number of neurons across the front (slide "Clustering based on task variance across the front" and
its appendix slide). Data: results/cache/front_all_f66/sil_fixed_n/neff_fixed_n.csv (neff_fixed_n.py: per network, 10
random subsets of 40 active E / 15 active I, k-means with k by the silhouette peak; sK = silhouette at that k, neff =
exp(entropy of the group sizes), crisp = sK x neff, means over the subsets). Point = mean over its seeds (5; unconstrained
3); grey x: no seed of the point has enough active neurons.

    CMC_FRONT=f66 python neff_front_map.py      (from results/scripts/figures)
      -> presentation/html/assets/neff_f66.svg        1 x 2 (E, I) effective number of groups, one colour bar each
         presentation/html/assets/neff_grid_f66.svg   2 x 3: rows E, I; columns sK, neff, crisp
    CMC_THEME=dark: the _dark twins.
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import os

os.environ.setdefault("CMC_FRONT", "f66")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

from front_map_style import CACHE, RUN, XLIM, YLIM, front_panel
from talk_style import E_COL, I_COL, cost_arrows, save

COLS = ("sK", "neff", "crisp")
LAB = {"sK": "silhouette at best k", "neff": "effective number of clusters", "crisp": "silhouette × number of clusters"}


def table():
    d = pd.read_csv(CACHE / "sil_fixed_n/neff_fixed_n.csv")
    cols = [f"{c}_{pop}" for c in COLS for pop in "EI"]
    p = pd.read_csv(CACHE / "metrics_points.csv")[["run", "point", "metabolic_cost", "wiring_cost"]]
    q = d.groupby(["run", "point"])[cols].mean().reset_index().merge(p, on=["run", "point"], validate="1:1")
    q["x"], q["y"] = np.log10(q.metabolic_cost), np.log10(q.wiring_cost)
    return q


def panel(fig, ax, q, col, label=True, s=24):
    v = q[col]
    ok = v.notna().to_numpy()
    norm = Normalize(*np.nanpercentile(v, [2, 98]))
    sc = front_panel(ax, q.x, q.y, v.fillna(norm.vmin), "viridis", norm, ok=ok, s=s, xlim=XLIM, ylim=YLIM,
                     levels=np.linspace(norm.vmin, norm.vmax, 15))
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    if label:
        cb.set_label(LAB[col.rsplit("_", 1)[0]], fontsize=8)
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_visible(False)
    return cb


def main():
    q = table()
    # ---- 1 x 2: effective number of groups, E and I, separate colour bars (slide 30)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.2), gridspec_kw=dict(wspace=0.32))
    for c, (ax, pop) in enumerate(zip(axes, "EI")):
        panel(fig, ax, q, f"neff_{pop}")
        t = ax.set_title(f"{pop} neurons", fontsize=9, pad=3)
        t.set_color(E_COL if pop == "E" else I_COL)
    for c, ax in enumerate(axes):
        cost_arrows(ax, scale=0.6, y=c == 0, short=True)
    save(fig, "neff", run=RUN)

    # ---- 2 x 3: rows E, I; columns silhouette at best k, effective number, crisp (appendix)
    fig, axes = plt.subplots(2, 3, figsize=(9.2, 5.6), gridspec_kw=dict(wspace=0.3, hspace=0.24))
    for r, pop in enumerate("EI"):
        for c, col in enumerate(COLS):
            panel(fig, axes[r, c], q, f"{col}_{pop}", label=False, s=22)     # column title = label
            if r == 0:
                axes[r, c].set_title(LAB[col], fontsize=10, pad=4)
    for r, pop in enumerate("EI"):
        for c in range(3):
            cost_arrows(axes[r, c], scale=0.6, y=c == 0, short=True)
        bb = axes[r, 0].get_position()
        fig.text(bb.x0 - 0.075, (bb.y0 + bb.y1) / 2, pop, fontsize=14, fontweight="bold", ha="center", va="center",
                 color=E_COL if pop == "E" else I_COL)
    save(fig, "neff_grid", run=RUN)


if __name__ == "__main__":
    main()
