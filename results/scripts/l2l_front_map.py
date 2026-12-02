"""Like-to-like across the front (slide 17): the front from above (log rate cost x log synaptic cost), every budget point
coloured by its like-to-like AUC (mean over its 5 networks), one panel per connection type.

Points: results/cache/front_all/metrics_points.csv (front_all.py --aggregate: Filippo's 90 front points, our front4
points and A3/B0/C0, 5 seeds each; costs = mean reached costs). AUC = P(r_conn > r_unconn) on normalized task-variance
profiles, connected = |W|/c > 0.01 (as like2like_task). Grey: the 861 networks of the 5 pooled searches (front_yang).

    python l2l_front_map.py            (from results/scripts) -> presentation/figs/talk/l2l_front_map_front.pdf
"""
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from fig_tv_ei_fanin import COLORS
from front_yang import POINTS, SHORT, load_front
from talk_style import REPO, save

TYPES = [("EE", "E", "E"), ("EI", "E", "I"), ("IE", "I", "E"), ("II", "I", "I")]
NORM = TwoSlopeNorm(vmin=0.4, vcenter=0.5, vmax=0.85)     # 0.5 = no relation; purple like-to-like, orange unlike


def main():
    p = pd.read_csv(REPO / "results/cache/front_all/metrics_points.csv").copy()
    p["x"], p["y"] = np.log10(p.metabolic_cost), np.log10(p.wiring_cost)
    is_named = (p.run == "front4") & p.point.isin(POINTS)
    named, rest = p[is_named].set_index("point"), p[~is_named]
    s = load_front()
    fig, axes = plt.subplots(1, 4, figsize=(11.2, 3.15), sharex=True, sharey=True,
                             gridspec_kw=dict(wspace=0.08))
    for ax, (t, a, b) in zip(axes, TYPES):
        col = f"auc_{t}"
        ax.scatter(s.x, s.y, s=2, color="0.82", edgecolors="none", zorder=0, rasterized=True)
        o = rest.sort_values(col)
        sc = ax.scatter(o.x, o.y, c=o[col], cmap="PuOr", norm=NORM, s=34, edgecolors="0.25", linewidths=0.4,
                        zorder=2)
        for n in POINTS:
            r = named.loc[n]
            ax.scatter(r.x, r.y, c=[r[col]], cmap="PuOr", norm=NORM, s=230, marker="*", edgecolors="black",
                       linewidths=0.9, zorder=4)
            if ax is axes[0]:
                dx, ha = (0.12, "left") if r.x < -0.8 else (-0.12, "right")
                ax.text(r.x + dx, r.y - 0.08, SHORT[n], ha=ha, va="center", fontsize=8, color=COLORS[n], zorder=5,
                        path_effects=[pe.withStroke(linewidth=3, foreground="white")])
        ax.set_title(f"{a} → {b}", fontsize=11, pad=4)
        ax.set_xticks([-3, -2, -1])
        ax.set_yticks([-2.5, -2.0, -1.5])
        ax.set_xlabel("rate cost (log$_{10}$)", fontsize=9)
        ax.tick_params(labelsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("synaptic cost (log$_{10}$)", fontsize=9)
    cb = fig.colorbar(sc, ax=axes, fraction=0.025, pad=0.015, aspect=22, ticks=[0.4, 0.5, 0.6, 0.7, 0.8])
    cb.set_label("like-to-like AUC", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    cb.outline.set_visible(False)
    save(fig, "l2l_front_map", run="front")
    for t, *_ in TYPES:
        print(t, "named:", {n: round(named.loc[n, f"auc_{t}"], 3) for n in POINTS},
              "range", round(p[f"auc_{t}"].min(), 3), round(p[f"auc_{t}"].max(), 3))


if __name__ == "__main__":
    main()
