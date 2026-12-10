"""Lesion damage by the number of shared functional units, compared within each tested task, across the front (slide
"Lesions across the front: more shared units, more damage"). E groups of 10 (5% of 204), mean-clamped.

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
Writes <CACHE>/lesion_units_col.csv (one row per network) and four front maps (b_0 .. b_3, one colour scale, mean
over each point's networks).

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

SIZE = "E10"
NAMES = ("no shared unit", "1 shared unit", "2 shared units", "3 or more")


def per_network():
    tasks = [t for ts in FAMILY.values() for t in ts]
    n = len(tasks)
    S, _ = shared(tasks, COMPONENTS)
    Sc, off = np.minimum(S, 3), ~np.eye(n, dtype=bool)
    rows = []
    for f in sorted(CACHE.glob("*/*_lesion.json")):
        d = json.loads(f.read_text())
        D = np.clip(-np.array(d[f"les_{SIZE}_D"]), 0, None)
        R = np.clip(-np.array(d[f"les_{SIZE}_R"]), 0, None)
        B = 100 * (D - R.mean(0)[None, :])
        P = np.full((n, n), np.nan)
        for t in range(n):
            a = [i for i in range(n) if i != t]
            P[a, t] = (rankdata(D[a, t]) - 1) / (len(a) - 1)
        r = dict(run=f.parent.name, point=f.name.split("_s")[0], seed=int(f.name.split("_s")[1].split("_")[0]))
        for k in range(4):
            cols = [t for t in range(n) if ((Sc[:, t] == k) & off[:, t]).any()]
            r[f"b{k}"] = float(np.mean([B[(Sc[:, t] == k) & off[:, t], t].mean() for t in cols]))
            r[f"p{k}"] = float(np.mean([P[(Sc[:, t] == k) & off[:, t], t].mean() for t in cols]))
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(CACHE / "lesion_units_col.csv", index=False)
    print("->", CACHE / "lesion_units_col.csv", len(out), "networks")
    return out


def main():
    d = per_network()
    p = pd.read_csv(CACHE / "metrics_points.csv")[["run", "point", "metabolic_cost", "wiring_cost"]]
    q = d.groupby(["run", "point"]).mean(numeric_only=True).reset_index().merge(p, on=["run", "point"])
    q["x"], q["y"] = np.log10(q.metabolic_cost), np.log10(q.wiring_cost)
    ctrl = q.point == "control"
    f, fn = q[~ctrl], d[d.point != "control"]
    norm = TwoSlopeNorm(vmin=-6, vcenter=0, vmax=18)            # white = as harmful as random groups
    fig, axes = plt.subplots(1, 4, figsize=(12.6, 3.5), gridspec_kw=dict(wspace=0.12))
    for k, ax in enumerate(axes):
        sc = front_panel(ax, f.x, f.y, f[f"b{k}"], "RdBu_r", norm, s=26, xlim=XLIM, ylim=YLIM,
                         levels=np.linspace(-6, 18, 25))
        ax.set_xlim(*XLIM)
        ax.set_ylim(*YLIM)
        ax.set_xticks(XTICKS)
        ax.set_yticks(YTICKS)
        ax.tick_params(labelsize=8)
        ax.set_title(f"{NAMES[k]}\nmedian {f[f'b{k}'].median():.1f} · control {q.loc[ctrl, f'b{k}'].mean():.1f}",
                     fontsize=10, pad=5)
        ax.set_xlabel("rate cost (log$_{10}$)", fontsize=9)
        if k == 0:
            ax.set_ylabel("synaptic cost (log$_{10}$)", fontsize=9)
        else:
            ax.set_yticklabels([])
    cb = fig.colorbar(sc, ax=axes, fraction=0.012, pad=0.015, ticks=[-5, 0, 5, 10, 15])
    cb.set_label("specific loss (% points)", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    cb.outline.set_visible(False)
    for k in range(4):
        print(f"b{k}: control {q.loc[ctrl, f'b{k}'].mean():.1f}, front points {f[f'b{k}'].min():.1f}-{f[f'b{k}'].max():.1f}, "
              f"median {f[f'b{k}'].median():.1f}; Spearman log rate {spearmanr(f[f'b{k}'], f.x)[0]:+.2f}, "
              f"log syn {spearmanr(f[f'b{k}'], f.y)[0]:+.2f}")
    print(f"front networks with b3 > b0: {100 * (fn.b3 > fn.b0).mean():.0f}%, p3 > p0: {100 * (fn.p3 > fn.p0).mean():.0f}%, "
          f"b1 > b0: {100 * (fn.b1 > fn.b0).mean():.0f}%; front points with b0 < b1 < b2: "
          f"{100 * ((f.b0 < f.b1) & (f.b1 < f.b2)).mean():.0f}%")
    save(fig, "lesion_unitscol", run=RUN)


if __name__ == "__main__":
    main()
