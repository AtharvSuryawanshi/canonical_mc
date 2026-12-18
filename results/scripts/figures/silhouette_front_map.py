"""Group structure across the front (slide 23): how distinct are groups of neurons with similar task profiles?

Per network and population (E, I): k-means on the max-normalised task-variance profiles of the active neurons, k = 3-20
(front_all.py part tv, fig_tv_ei_fanin.cluster_pop; curves stored as sil_curve_<pop> in the per-network tv caches),
silhouette averaged over k = 3-20 (no k chosen: the chosen k varies by ~3 between seeds of a point, more than between
points, and the curves are flat). Point = mean over its 5 networks. I networks with fewer than 21 active I neurons
use k up to n - 1.

    python silhouette_front_map.py     (from results/scripts/figures) -> presentation/html/assets/silhouette_front.svg

CMC_FRONT=l1 (front_map_style): the L1 front, cache results/cache/front_all_l1, figures NAME_l1.svg instead of NAME_front.svg.
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

from front_map_style import CACHE, FRONT, N_POINTS, RUN, XLIM, XTICKS, YLIM, YTICKS, front_panel
from talk_style import REPO, cost_arrows, save

KS = range(3, 21)


def table():
    rows = []
    for f in sorted(CACHE.glob("*/*_tv.json")):
        d = json.loads(Path(f).read_text())
        r = dict(run=d["run"], point=d["point"], seed=d["seed"])
        for pop in "EI":
            c = {int(k): v for k, v in d[f"sil_curve_{pop}"].items()}
            r[f"sil_mean_{pop}"] = float(np.mean([c[k] for k in KS if k in c]))
        rows.append(r)
    n = pd.DataFrame(rows)
    pts = n.groupby(["run", "point"])[["sil_mean_E", "sil_mean_I"]].mean()
    p = pd.read_csv(CACHE / "metrics_points.csv").set_index(["run", "point"])
    return n, pts.join(p[["metabolic_cost", "wiring_cost"]]).reset_index()


def main():
    from scipy.stats import spearmanr
    n, p = table()
    x, y = np.log10(p.metabolic_cost), np.log10(p.wiring_cost)
    norm = Normalize(*np.nanpercentile(np.r_[p.sil_mean_E, p.sil_mean_I], [2, 98]))
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.2), sharey=True, gridspec_kw=dict(wspace=0.12))
    for c, (ax, pop) in enumerate(zip(axes, "EI")):
        sc = front_panel(ax, x, y, p[f"sil_mean_{pop}"], "viridis", norm, s=24, xlim=XLIM, ylim=YLIM,
                         levels=np.linspace(norm.vmin, norm.vmax, 15))
        ax.set_xlim(*XLIM)
        ax.set_ylim(*YLIM)
        ax.set_title(f"{pop} neurons", fontsize=9, pad=3)
        cost_arrows(ax, scale=0.6, y=c == 0, short=True)
        v, g = p[f"sil_mean_{pop}"], n.groupby(["run", "point"])[f"sil_mean_{pop}"]
        print(f"{pop}: networks {n[f'sil_mean_{pop}'].min():.2f}-{n[f'sil_mean_{pop}'].max():.2f}, points "
              f"{v.min():.2f}-{v.max():.2f}; sd within points {g.std().median():.3f}, between {g.mean().std():.3f}; "
              f"Spearman log rate {spearmanr(v, x)[0]:+.2f}, log syn {spearmanr(v, y)[0]:+.2f}")
    cb = fig.colorbar(sc, ax=axes.tolist(), fraction=0.03, pad=0.02)
    cb.set_label("silhouette, mean over k = 3–20", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_visible(False)
    save(fig, "silhouette", run=RUN)


if __name__ == "__main__":
    main()
