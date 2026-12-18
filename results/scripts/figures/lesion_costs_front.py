"""What each budget does to the lesion damage (slide "Lesions: what each budget does"), E groups of 10 (5% of 204),
mean-clamped. From the cached matrices of front_all.py part lesion (no simulation). Per network, mean over the 20 tasks:
  specific  loss on task t with t's own top 10 clamped - mean loss on t with the 20 random groups of 10 (B[t, t])
  random    loss on task t with a random group of 10 clamped, mean over the 20 random groups (no subtraction)
Both series in both panels: left against the rate cost, right against the synaptic cost (same y scale). Specific
follows the rate budget, random follows the synaptic budget.
Printed only: none = specific loss on tasks sharing no functional unit with the clamped task; on_share = share of the
positive spill-over on tasks sharing >= 1 unit (its synaptic trend comes from clipping; not used).
Dot = one front point (control excluded), mean over its networks; line = least-squares fit of the series on the log
cost, with Pearson r and its p (69 front points) in the series colour.

    CMC_FRONT=l1 python lesion_costs_front.py   (from results/scripts/figures) -> presentation/html/assets/lesion_costs_l1.svg
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import linregress, spearmanr

from front_map_style import CACHE, RUN, XLIM, XTICKS, YLIM, YTICKS
from lesion_components import COMPONENTS, shared
from lesion_taskgroups import FAMILY
from talk_style import save

SIZE = "E10"
SERIES = (("own", "specific: own top 10 − random 10", "#e8890c"),   # --les
          ("random", "random: any 10 neurons", "#4a4a4a"))           # --control


def per_network():
    tasks = [t for ts in FAMILY.values() for t in ts]
    n = len(tasks)
    S, _ = shared(tasks, COMPONENTS)
    off = ~np.eye(n, dtype=bool)
    rows = []
    for f in sorted(CACHE.glob("*/*_lesion.json")):
        d = json.loads(f.read_text())
        D = np.clip(-np.array(d[f"les_{SIZE}_D"]), 0, None)
        R = np.clip(-np.array(d[f"les_{SIZE}_R"]), 0, None)
        B = 100 * (D - R.mean(0)[None, :])
        Bp = np.clip(B, 0, None) * off
        rows.append(dict(run=f.parent.name, point=f.name.split("_s")[0], own=float(np.mean(np.diag(B))),
                         on_share=float(100 * (Bp * (S > 0)).sum() / Bp.sum()),
                         none=float(B[off & (S == 0)].mean()), random=float(100 * R.mean())))
    even = 100 * ((S > 0) & off).sum() / off.sum()
    return pd.DataFrame(rows), even


def panel(ax, f, c, xcol, xlim, xticks, xlabel, ymax):
    for k, label, col in SERIES:
        ax.scatter(f[xcol], f[k], color=col, s=30, edgecolors="none", alpha=0.85, zorder=2, label=label)
        fit = linregress(f[xcol], f[k])
        xs = np.array([f[xcol].min(), f[xcol].max()])
        ax.plot(xs, fit.intercept + fit.slope * xs, color=col, lw=1.8, zorder=3)
        pv = "p < 0.001" if fit.pvalue < 0.001 else f"p = {fit.pvalue:.2f}"
        ax.text(0.98, 0.97 - 0.075 * [kk for kk, *_ in SERIES].index(k), f"r = {fit.rvalue:+.2f}, {pv}",
                transform=ax.transAxes, ha="right", va="top", fontsize=9.5, color=col)
    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.set_ylim(0, ymax)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.tick_params(labelsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def main():
    d, even = per_network()
    p = pd.read_csv(CACHE / "metrics_points.csv")[["run", "point", "metabolic_cost", "wiring_cost"]]
    q = d.groupby(["run", "point"]).mean(numeric_only=True).reset_index().merge(p, on=["run", "point"])
    q["x"], q["y"] = np.log10(q.metabolic_cost), np.log10(q.wiring_cost)
    ctrl = q.point == "control"
    f = q[~ctrl]
    c = q[ctrl].mean(numeric_only=True)
    ymax = 1.05 * max(f.own.max(), f.random.max())
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.4, 3.9), gridspec_kw=dict(wspace=0.22))
    panel(a1, f, c, "x", XLIM, XTICKS, "rate cost (log$_{10}$)", ymax)
    panel(a2, f, c, "y", YLIM, YTICKS, "synaptic cost (log$_{10}$)", ymax)
    a1.set_ylabel("loss (% points)", fontsize=10)
    a1.set_title("rate budget: a task's own neurons matter more", fontsize=11, pad=8)
    a2.set_title("synaptic budget: any neurons matter more", fontsize=11, pad=8)
    fig.legend(*a1.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2, fontsize=9.5,
               frameon=False, handletextpad=0.3, columnspacing=2)
    for ax, xcol in ((a1, "x"), (a2, "y")):
        for k, *_ in SERIES:
            fit = linregress(f[xcol], f[k])
            print(f"fit {k} vs {xcol}: r {fit.rvalue:+.3f}, p {fit.pvalue:.1e}, slope {fit.slope:.1f} points per log10")
    for k, xs, other in (("own", "x", "y"), ("own", "y", "x"), ("random", "y", "x"), ("random", "x", "y"),
                         ("none", "y", "x"), ("on_share", "y", "x")):
        half = f[other] <= f[other].median()
        print(f"{k} vs {xs}: control {c[k]:.1f}; front median {f[k].median():.1f} ({f[k].min():.1f}-{f[k].max():.1f}); "
              f"Spearman log rate {spearmanr(f[k], f.x)[0]:+.2f}, log syn {spearmanr(f[k], f.y)[0]:+.2f}; within halves of "
              f"the other cost: {spearmanr(f[half][k], f[half][xs])[0]:+.2f}, {spearmanr(f[~half][k], f[~half][xs])[0]:+.2f}")
        for name, h in (("lower half of the other cost", f[half]), ("upper half", f[~half])):
            lo, hi = h[h[xs] <= h[xs].quantile(1 / 3)][k].median(), h[h[xs] >= h[xs].quantile(2 / 3)][k].median()
            print(f"   {name}: lowest third of {xs} {lo:.1f}, highest third {hi:.1f}")
    print(f"even spread {even:.1f}%")
    save(fig, "lesion_costs", run=RUN)


if __name__ == "__main__":
    main()
