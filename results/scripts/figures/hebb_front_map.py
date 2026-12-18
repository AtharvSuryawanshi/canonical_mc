"""Fire together, wire together across the front (slide "Fire together, wire together: all four connection types"): the
front from above (log rate cost x log synaptic cost), every budget point coloured by its activity-correlation AUC (mean
over its networks), one panel per connection type in a 2 x 2 grid, with an interpolated contour between the points
(front_map_style.front_panel).

Points: results/cache/front_all[_l1]/metrics_points.csv (front_all.py --aggregate, part hebb). AUC = P(r_conn > r_unconn),
r = the correlation of two neurons' rates within a task (sig_within: noise-free, over trials x time, mean over tasks),
connected = |W|/c > 0.01 (as part l2l). Diverging colour centred at 0.5 (no relation; the background colour, also in
dark mode): purple = connected pairs fire together, orange = they fire in opposition. Same scale as the hover map of
slide 26 (l2l_front_anim.js).

    CMC_FRONT=l1 python hebb_front_map.py             (from results/scripts/figures) -> presentation/html/assets/hebb_front_map_l1.svg
    CMC_FRONT=l1 CMC_THEME=dark python hebb_front_map.py                     -> hebb_front_map_l1_dark.svg
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from front_map_style import CACHE, RUN, XLIM, XTICKS, YLIM, YTICKS, front_panel
from talk_style import cost_arrows, save

TYPES = [("EE", "E", "E"), ("EI", "E", "I"), ("IE", "I", "E"), ("II", "I", "I")]
NORM = TwoSlopeNorm(vmin=0.0, vcenter=0.5, vmax=1.0)     # 0.5 = no relation; purple fire together, orange in opposition


def main():
    p = pd.read_csv(CACHE / "metrics_points.csv").copy()
    p["x"], p["y"] = np.log10(p.metabolic_cost), np.log10(p.wiring_cost)
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 5.6), sharex=True, sharey=True,
                             gridspec_kw=dict(wspace=0.06, hspace=0.2))
    for k, (ax, (t, a, b)) in enumerate(zip(axes.flat, TYPES)):
        col = f"auc_sig_within_{t}"
        sc = front_panel(ax, p.x, p.y, p[col], "PuOr", NORM, s=30, xlim=XLIM, ylim=YLIM, levels=np.linspace(0, 1, 21))
        ax.set_xlim(*XLIM)
        ax.set_ylim(*YLIM)
        ax.set_title(f"{a} → {b}", fontsize=11, pad=4)
        cost_arrows(ax, scale=0.7, x=k >= 2, y=k % 2 == 0, short=True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        v = p[col]
        print(col, "points", int(v.notna().sum()), "range", round(v.min(), 3), round(v.max(), 3))
    cb = fig.colorbar(sc, ax=axes, fraction=0.035, pad=0.03, aspect=28, ticks=[0, 0.25, 0.5, 0.75, 1])
    cb.set_label("activity-correlation AUC", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    cb.outline.set_visible(False)
    save(fig, "hebb_front_map", run=RUN)


if __name__ == "__main__":
    main()
