"""Lesion family specificity across the front (slide 27): E groups of 10 (5% of 204), I groups of 2 (4% of 52).

Per network (front_all.py part lesion, lesion_taskgroups.family_scores, mean-clamp): mean accuracy loss on the other
tasks of the group's family / mean loss on the other families, averaged over the 20 task groups. 1 = the loss spreads
evenly. Point = mean over its networks (metrics_points.csv; 5 on the L2 front, 3 on the L1 front). Log colour scale, one per panel (I is much
weaker than E).

    python lesion_front_map.py     (from results/scripts/figures) -> presentation/html/assets/lesion_fam_front.svg
    CMC_FRONT=l1 python lesion_front_map.py                -> ..._l1.svg (results/cache/front_all_l1/)
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

from front_map_style import CACHE, RUN, XLIM, XTICKS, YLIM, YTICKS, front_panel
from talk_style import save

# column, title, colour range (x, log scale), colour-bar ticks
COLS = (("les_E10_fam", "E, groups of 10 (5% of E)", (1, 5), (1, 1.5, 2, 3, 4, 5)),
        ("les_I2_fam", "I, groups of 2 (4% of I)", (1, 2.4), (1, 1.25, 1.5, 2)))


def main():
    from scipy.stats import spearmanr
    p = pd.read_csv(CACHE / "metrics_points.csv")
    x, y = np.log10(p.metabolic_cost), np.log10(p.wiring_cost)
    fig, axes = plt.subplots(1, len(COLS), figsize=(7.4, 3.2), gridspec_kw=dict(wspace=0.5))
    for ax, (col, title, lim, ticks) in zip(axes, COLS):
        norm = Normalize(*np.log10(lim))
        v = np.log10(p[col])
        sc = front_panel(ax, x, y, v, "viridis", norm, s=24, xlim=XLIM, ylim=YLIM,
                         levels=np.linspace(norm.vmin, norm.vmax, 15))
        ax.set_xlim(*XLIM)
        ax.set_ylim(*YLIM)
        ax.set_xticks(XTICKS)
        ax.set_yticks(YTICKS)
        ax.tick_params(labelsize=7)
        ax.set_title(title, fontsize=9, pad=3)
        ax.set_xlabel("rate cost (log$_{10}$)", fontsize=8)
        ax.set_ylabel("synaptic cost (log$_{10}$)", fontsize=8)
        ax.tick_params(labelleft=True)
        cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
        cb.set_ticks(np.log10(ticks))
        cb.set_ticklabels([f"{t:g}×" for t in ticks])
        cb.set_label("family specificity", fontsize=8)
        cb.ax.tick_params(labelsize=7)
        cb.outline.set_visible(False)
        print(f"{col}: points {p[col].min():.2f}-{p[col].max():.2f}, median {p[col].median():.2f}; "
              f"Spearman log rate {spearmanr(p[col], x)[0]:+.2f}, log syn {spearmanr(p[col], y)[0]:+.2f}")
    save(fig, "lesion_fam", run=RUN)


if __name__ == "__main__":
    main()
