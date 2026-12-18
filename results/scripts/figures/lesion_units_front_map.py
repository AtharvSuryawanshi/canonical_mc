"""Lesions scored by shared functional units across the front (slide "Lesions across the front: does the damage follow
the shared units?"), E groups of 10 (5% of 204), mean-clamped.

From results/cache/front_all[_l1]/lesion_components.csv (lesion_components.py): per network, excess damage
x[a, t] = loss on task t with task a's top-10 clamped - loss on t with a random group of 10, and s[a, t] = number of
units tasks a and t share (lesion_components.COMPONENTS). Panels, one dot per front point (mean over its networks):
  1  AUC: P(x on a task sharing >= 1 unit with a > x on a task sharing none); 0.5 = no relation
  2  mean x on the tasks sharing >= 1 unit           (% points)
  3  mean x on the tasks sharing none (off-target)    (% points, same scale as 2)
  4  mean x against the number of shared units: control, and the front points in thirds of synaptic cost

    CMC_FRONT=l1 python lesion_units_front_map.py   (from results/scripts/figures) -> presentation/html/assets/lesion_units_l1.svg
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from scipy.stats import spearmanr

from front_map_style import CACHE, RUN, XLIM, XTICKS, YLIM, YTICKS, front_panel
from talk_style import save

SIZE = "E10"
MAPS = ((f"{SIZE}_auc", "damage on unit-sharing tasks\n> on the others (AUC)", (0.5, 0.8), "AUC", 1),
        (f"{SIZE}_on", "loss on tasks sharing\na unit (beyond random)", (0, 20), "% points", 100),
        (f"{SIZE}_off", "loss on tasks sharing\nno unit (beyond random)", (0, 20), "% points", 100))


def main():
    d = pd.read_csv(CACHE / "lesion_components.csv")
    p = pd.read_csv(CACHE / "metrics_points.csv")[["run", "point", "metabolic_cost", "wiring_cost"]]
    q = d.groupby(["run", "point"]).mean(numeric_only=True).reset_index().merge(p, on=["run", "point"])
    q["x"], q["y"] = np.log10(q.metabolic_cost), np.log10(q.wiring_cost)
    ctrl = q.point == "control"
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.2), gridspec_kw=dict(wspace=0.55, width_ratios=[1, 1, 1, 0.9]))
    for ax, (col, title, lim, unit, scale) in zip(axes, MAPS):
        norm = Normalize(*lim)
        v = q[col] * scale
        sc = front_panel(ax, q.x, q.y, v, "viridis", norm, s=24, xlim=XLIM, ylim=YLIM,
                         levels=np.linspace(norm.vmin, norm.vmax, 16))
        ax.set_xlim(*XLIM)
        ax.set_ylim(*YLIM)
        ax.set_xticks(XTICKS)
        ax.set_yticks(YTICKS)
        ax.tick_params(labelsize=7)
        ax.set_title(title, fontsize=9, pad=3)
        ax.set_xlabel("rate cost (log$_{10}$)", fontsize=8)
        ax.set_ylabel("synaptic cost (log$_{10}$)", fontsize=8)
        cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label(unit, fontsize=8)
        cb.ax.tick_params(labelsize=7)
        cb.outline.set_visible(False)
        f = ~ctrl
        print(f"{col}: control {v[ctrl].mean():.3f}, front {v[f].min():.3f}-{v[f].max():.3f}, median {v[f].median():.3f}; "
              f"Spearman log rate {spearmanr(v[f], q.x[f])[0]:+.2f}, log syn {spearmanr(v[f], q.y[f])[0]:+.2f}")
    ax = axes[3]
    ks, cols = [0, 1, 2, 3], ["off", "on1", "on2", "on3"]
    f = q[~ctrl]
    thirds = pd.qcut(f.y, 3, labels=["fewest synapses", "middle", "most synapses"])
    shades = {"fewest synapses": 0.15, "middle": 0.45, "most synapses": 0.75}
    for name, g in f.groupby(thirds, observed=True):
        m = [100 * g[f"{SIZE}_{c}"].mean() for c in cols]
        ax.plot(ks, m, "-o", ms=4, lw=1.6, color=plt.cm.viridis(shades[name]), label=f"front, {name}")
    ax.plot(ks, [100 * q.loc[ctrl, f"{SIZE}_{c}"].mean() for c in cols], "--o", ms=4, lw=1.4, color="0.45",
            label="control")
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_xticks(ks)
    ax.set_xticklabels(["0", "1", "2", "3+"])
    ax.set_xlabel("units shared with the lesioned task", fontsize=8)
    ax.set_ylabel("loss beyond random (% points)", fontsize=8)
    ax.set_title("more shared units,\nmore damage", fontsize=9, pad=3)
    ax.tick_params(labelsize=7)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    save(fig, "lesion_units", run=RUN)


if __name__ == "__main__":
    main()
