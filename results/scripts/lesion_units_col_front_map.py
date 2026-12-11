"""Lesion damage by the number of shared functional units, compared within each tested task, across the front (slide
"Lesions across the front: more shared units, more damage"). Two group types, both mean-clamped: E groups of 10 (5% of
204, "E10") and I groups of 2 (4% of 52, "I2"); top row E, bottom row I, one colour scale.

From the cached matrices of front_all.py part lesion (results/cache/front_all[_l1]/<run>/<point>_s<seed>_lesion.json),
no simulation. Per network:
  B[a, t] = loss on task t with task a's top 10 clamped - mean loss on t with the 20 random groups of 10   (% points)
  s[a, t] = number of functional units tasks a and t share (lesion_components.COMPONENTS), capped at 3
  b_k     = for every tested task t (column) that has groups sharing k units with it: mean of B[a, t] over those
            groups a != t; then the mean over those columns. Comparing within a column cancels how fragile task t is
            (every group in a column is tested on the same task).
  p_k     = the same with B replaced by the within-column rank of the loss among the 19 other groups (0 = least
            harmful, 1 = most harmful): scale-free.
Pairs (of 380): 0 units 156, 1 unit 154, 2 units 48, 3+ units 22 (in 10 columns).
Writes <CACHE>/lesion_units_col.csv (one row per network; b0..b3 / p0..p3 = E10, b0_I..b3_I / p0_I..p3_I = I2) and
2 x 4 front maps (b_0 .. b_3, E row and I row, one colour scale, mean over each point's networks). In the I row,
points with fewer than MIN_ACTIVE_I active I neurons (mean over seeds, metrics_points.csv n_active_I) are grey x and
left out of the contour: the 20 random groups of 2 are drawn from the active I, so with few of them the random groups
repeat the top 2 and the damage goes to 0 by construction.

    CMC_FRONT=l1 python lesion_units_col_front_map.py   (from results/scripts) -> presentation/html/assets/lesion_unitscol_l1.svg
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import rankdata, spearmanr

from front_map_style import CACHE, RUN, XLIM, XTICKS, YLIM, YTICKS, front_panel
from lesion_components import COMPONENTS, shared
from lesion_taskgroups import FAMILY
from talk_style import save

SIZES = {"E10": "", "I2": "_I"}           # lesion type -> CSV column suffix
ROWS = (("E10", "", "E: top 10 of 204"), ("I2", "_I", "I: top 2 of 52"))
MIN_ACTIVE_I = 20
NAMES = ("no shared unit", "1 shared unit", "2 shared units", "3 or more")


def per_network():
    tasks = [t for ts in FAMILY.values() for t in ts]
    n = len(tasks)
    S, _ = shared(tasks, COMPONENTS)
    Sc, off = np.minimum(S, 3), ~np.eye(n, dtype=bool)
    rows = []
    for f in sorted(CACHE.glob("*/*_lesion.json")):
        d = json.loads(f.read_text())
        r = dict(run=f.parent.name, point=f.name.split("_s")[0], seed=int(f.name.split("_s")[1].split("_")[0]))
        for size, suf in SIZES.items():
            D = np.clip(-np.array(d[f"les_{size}_D"]), 0, None)
            R = np.clip(-np.array(d[f"les_{size}_R"]), 0, None)
            B = 100 * (D - R.mean(0)[None, :])
            P = np.full((n, n), np.nan)
            for t in range(n):
                a = [i for i in range(n) if i != t]
                P[a, t] = (rankdata(D[a, t]) - 1) / (len(a) - 1)
            for k in range(4):
                cols = [t for t in range(n) if ((Sc[:, t] == k) & off[:, t]).any()]
                r[f"b{k}{suf}"] = float(np.mean([B[(Sc[:, t] == k) & off[:, t], t].mean() for t in cols]))
                r[f"p{k}{suf}"] = float(np.mean([P[(Sc[:, t] == k) & off[:, t], t].mean() for t in cols]))
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(CACHE / "lesion_units_col.csv", index=False)
    print("->", CACHE / "lesion_units_col.csv", len(out), "networks")
    return out


def main():
    d = per_network()
    p = pd.read_csv(CACHE / "metrics_points.csv")[["run", "point", "metabolic_cost", "wiring_cost", "n_active_I"]]
    q = d.groupby(["run", "point"]).mean(numeric_only=True).reset_index().merge(p, on=["run", "point"])
    q["x"], q["y"] = np.log10(q.metabolic_cost), np.log10(q.wiring_cost)
    ctrl = q.point == "control"
    f, fn = q[~ctrl], d[d.point != "control"]
    okI = (f.n_active_I >= MIN_ACTIVE_I).to_numpy()
    norm = TwoSlopeNorm(vmin=-6, vcenter=0, vmax=18)            # white = as harmful as random groups
    fig, axes = plt.subplots(2, 4, figsize=(12.6, 6.3), gridspec_kw=dict(wspace=0.12, hspace=0.3))
    for row, (size, suf, label) in enumerate(ROWS):
        ok = None if suf == "" else okI
        for k, ax in enumerate(axes[row]):
            col = f"b{k}{suf}"
            v = f[col] if ok is None else f[col][ok]
            sc = front_panel(ax, f.x, f.y, f[col], "RdBu_r", norm, ok=ok, s=26, xlim=XLIM, ylim=YLIM,
                             levels=np.linspace(-6, 18, 25))
            ax.set_xlim(*XLIM)
            ax.set_ylim(*YLIM)
            ax.set_xticks(XTICKS)
            ax.set_yticks(YTICKS)
            ax.tick_params(labelsize=8)
            head = f"{NAMES[k]}\n" if row == 0 else ""
            ax.set_title(f"{head}median {v.median():.1f} · control {q.loc[ctrl, col].mean():.1f}", fontsize=10, pad=5)
            if row == 1:
                ax.set_xlabel("rate cost (log$_{10}$)", fontsize=9)
            else:
                ax.set_xticklabels([])
            if k == 0:
                ax.set_ylabel(f"{label}\n\nsynaptic cost (log$_{{10}}$)", fontsize=9)
            else:
                ax.set_yticklabels([])
    cb = fig.colorbar(sc, ax=axes, fraction=0.012, pad=0.015, ticks=[-5, 0, 5, 10, 15])
    cb.set_label("specific loss (% points)", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    cb.outline.set_visible(False)
    for size, suf, _ in ROWS:
        g = f if suf == "" else f[okI]
        print(f"--- {size}" + ("" if suf == "" else f" ({okI.sum()} of {len(f)} points with >= {MIN_ACTIVE_I} active I)"))
        for k in range(4):
            c = f"b{k}{suf}"
            print(f"b{k}: control {q.loc[ctrl, c].mean():.1f}, front points {g[c].min():.1f}-{g[c].max():.1f}, "
                  f"median {g[c].median():.1f}; Spearman log rate {spearmanr(g[c], g.x)[0]:+.2f}, "
                  f"log syn {spearmanr(g[c], g.y)[0]:+.2f}")
        print(f"front networks with b3 > b0: {100 * (fn[f'b3{suf}'] > fn[f'b0{suf}']).mean():.0f}%, "
              f"b1 > b0: {100 * (fn[f'b1{suf}'] > fn[f'b0{suf}']).mean():.0f}%; front points with b0 < b1 < b2: "
              f"{100 * ((g[f'b0{suf}'] < g[f'b1{suf}']) & (g[f'b1{suf}'] < g[f'b2{suf}'])).mean():.0f}%")
    save(fig, "lesion_unitscol", run=RUN)


if __name__ == "__main__":
    main()
