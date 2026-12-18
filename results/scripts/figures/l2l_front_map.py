"""Like-to-like across the front (slide 17): the front from above (log rate cost x log synaptic cost), every budget point
coloured by its like-to-like AUC (mean over its 5 networks), one panel per connection type; every point a circle,
our points and Filippo's alike, with an interpolated contour between them (front_map_style.front_panel).

Points: results/cache/front_all[_l1]/metrics_points.csv (front_all.py --aggregate: Filippo's 90 front points, our front4
points and A3/B0/C0, 5 seeds each; costs = mean reached costs). AUC = P(r_conn > r_unconn) on normalized task-variance
profiles, connected = |W|/c > 0.01 (as like2like_task).

Second figure (slide 21): the same with connected = the top 1% strongest synapses of each type (part l2ltop).

    python l2l_front_map.py            (from results/scripts/figures) -> presentation/html/assets/l2l_front_map_front.svg,
                                          l2l_top1_front_map_front.svg

CMC_FRONT=l1 (front_map_style): the L1 front, cache results/cache/front_all_l1, figures NAME_l1.svg instead of NAME_front.svg.

    CMC_FRONT=f66 python l2l_front_map.py --panels
                                          one small map per connection type, styled as triads_front_map.py's panels
                                          (main slide "Like-to-like connectivity across the front" since 2026-12-16;
                                          headers in HTML): l2l_front_<type>[_y]_f66 (_y: with the C_syn arrow) and
                                          the shared colour bar l2l_front_cbar_f66; reads the cache only.
                                          CMC_THEME=dark for the _dark twins
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from front_map_style import CACHE, FRONT, N_POINTS, RUN, XLIM, XTICKS, YLIM, YTICKS, front_panel
from talk_style import REPO, cost_arrows, save

TYPES = [("EE", "E", "E"), ("EI", "E", "I"), ("IE", "I", "E"), ("II", "I", "I")]
NORM = TwoSlopeNorm(vmin=0.4, vcenter=0.5, vmax=0.85)     # 0.5 = no relation; purple like-to-like, orange unlike
MIN_NETS = {"l2": 3, "l1": 2, "f66": 3}[FRONT]           # top-x% maps: valid networks a point needs (majority of 5 / 3)


def main(tag=None):
    """tag None: connected = |W|/c > 0.01 (auc_<type>). tag "1" (or "0p5", "2", "5"): connected = the top x% strongest
    synapses of each type (front_all.py part l2ltop, auctop_<tag>_<type>); a point is shown if at least MIN_NETS of its
    5 networks are valid (they keep >= x% of that type and x% is >= 20 synapses), else grey x."""
    p = pd.read_csv(CACHE / "metrics_points.csv").copy()
    p["x"], p["y"] = np.log10(p.metabolic_cost), np.log10(p.wiring_cost)
    fig, axes = plt.subplots(1, 4, figsize=(11.2, 3.15), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, (t, a, b) in zip(axes, TYPES):
        col = f"auc_{t}" if tag is None else f"auctop_{tag}_{t}"
        ok = None if tag is None else (p[f"{col}_n"] >= MIN_NETS).values
        sc = front_panel(ax, p.x, p.y, p[col], "PuOr", NORM, ok=ok, s=30, xlim=XLIM, ylim=YLIM,
                         levels=np.linspace(0.4, 0.85, 19))
        ax.set_xlim(*XLIM)
        ax.set_ylim(*YLIM)
        ax.set_title(f"{a} → {b}", fontsize=11, pad=4)
        cost_arrows(ax, scale=0.7, y=ax is axes[0], short=True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        v = p[col] if ok is None else p[col][ok]
        print(col, "points", len(v), "range", round(v.min(), 3), round(v.max(), 3))
    cb = fig.colorbar(sc, ax=axes, fraction=0.025, pad=0.015, aspect=22, ticks=[0.4, 0.5, 0.6, 0.7, 0.8])
    cb.set_label("like-to-like AUC", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    cb.outline.set_visible(False)
    save(fig, "l2l_front_map" if tag is None else f"l2l_top{tag}_front_map", run=RUN)


def panels():
    """One small map per connection type (main slide since 2026-12-16), same size and style as triads_front_map.py's
    panels so the slide reuses the .trimap CSS; E->E also with the C_syn arrow (_y, first panel of the row)."""
    from matplotlib.cm import ScalarMappable
    from triads_front_map import PANEL
    p = pd.read_csv(CACHE / "metrics_points.csv").copy()
    p["x"], p["y"] = np.log10(p.metabolic_cost), np.log10(p.wiring_cost)
    for i, (t, a, b) in enumerate(TYPES):
        for ylab in ((False, True) if i == 0 else (False,)):
            fig = plt.figure(figsize=(PANEL + 0.9, PANEL + 0.7))
            ax = fig.add_axes([0.6 / (PANEL + 0.9), 0.55 / (PANEL + 0.7), PANEL / (PANEL + 0.9), PANEL / (PANEL + 0.7)])
            front_panel(ax, p.x, p.y, p[f"auc_{t}"], "PuOr", NORM, s=30, xlim=XLIM, ylim=YLIM,
                        levels=np.linspace(0.4, 0.85, 19))
            ax.set_xlim(*XLIM)
            ax.set_ylim(*YLIM)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            cost_arrows(ax, scale=0.85, y=ylab, short=True)
            save(fig, f"l2l_front_{t}{'_y' if ylab else ''}", run=RUN)
    fig = plt.figure(figsize=(0.95, PANEL + 0.7))                   # shared colour bar, as triads_front_cbar
    cax = fig.add_axes([0.1, 0.55 / (PANEL + 0.7), 0.14, PANEL / (PANEL + 0.7)])
    cb = fig.colorbar(ScalarMappable(norm=NORM, cmap="PuOr"), cax=cax, ticks=[0.4, 0.5, 0.6, 0.7, 0.8])
    cb.ax.set_yticklabels(["0.4", "0.5 = no relation", "0.6", "0.7", "0.8"], fontsize=11)
    cb.outline.set_visible(False)
    save(fig, "l2l_front_cbar", run=RUN)


if __name__ == "__main__":
    if "--panels" in sys.argv:
        panels()
    else:
        main()
        main("1")
