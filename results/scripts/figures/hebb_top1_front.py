"""Is the fire-together / wire-together rule stricter under a synaptic constraint only because just the strongest
synapses survive (appendix slide "Fire together, wire together: only the strong synapses?")? Per connection type (2 x 2),
one point per budget point of the front (mean over its networks): x = share of the type's pairs that are connected
(|W|/c > 0.01), y = the activity-correlation AUC (front_all.py part hebb, sig_within) of

  filled: all connected pairs                                          (auc_sig_within_<q>)
  open:   only the strongest 1% of the type's pairs, same network      (auctop_sig_within_1_<q>; NaN where the network
          keeps fewer than 1% of the pairs or 1% is fewer than 20 synapses, as l2ltop)

If the rule were only selection (the strong synapses were always the correlated ones), the open points would sit at the
sparse networks' level at every x; where they fall with x, the constraint changes which pairs the strong synapses join.

    CMC_FRONT=l1 python hebb_top1_front.py            (from results/scripts/figures) -> presentation/html/assets/hebb_top1_l1.svg
    CMC_FRONT=l1 CMC_THEME=dark python hebb_top1_front.py                    -> hebb_top1_l1_dark.svg
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from front_map_style import CACHE, RUN
from talk_style import save

TYPES = [("EE", "E", "E"), ("EI", "E", "I"), ("IE", "I", "E"), ("II", "I", "I")]
ALL_COL, TOP_COL = "#444444", "#e8890c"                      # dark partners in talk_style.PARTNER


def main():
    p = pd.read_csv(CACHE / "metrics_points.csv")
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 5.6), sharex=True, sharey=True,
                             gridspec_kw=dict(wspace=0.08, hspace=0.22))
    for k, (ax, (t, a, b)) in enumerate(zip(axes.flat, TYPES)):
        f = (p[f"hebb_n_conn_{t}"] / p[f"hebb_n_pairs_{t}"]).values
        ok = f > 0
        x = 100 * f
        v_all, v_top = p[f"auc_sig_within_{t}"].values, p[f"auctop_sig_within_1_{t}"].values
        ctl = (p.point == "control").values
        ax.axhline(0.5, color="0.55", lw=0.9, ls="--", zorder=0)
        ax.scatter(x[ok], v_all[ok], s=20, color=ALL_COL, edgecolors="none", zorder=2, label="all connected pairs")
        m = ok & np.isfinite(v_top)
        ax.scatter(x[m], v_top[m], s=24, facecolors="none", edgecolors=TOP_COL, linewidths=1.1, zorder=3,
                   label="strongest 1% only")
        ax.scatter(np.repeat(x[ctl], 2), [v_all[ctl][0], v_top[ctl][0]], s=110, facecolors="none", edgecolors="0.1",
                   linewidths=1.0, zorder=4, label="control (no constraint)")
        ax.set_xscale("log")
        ax.set_xlim(0.5, 100)
        ax.set_xticks([1, 3, 10, 30, 100], ["1%", "3%", "10%", "30%", "100%"])
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_title(f"{a} → {b}", fontsize=11, pad=4)
        ax.tick_params(labelsize=8)
        if k % 2 == 0:
            ax.set_ylabel("AUC: connected vs\nunconnected pairs", fontsize=9)
        if k >= 2:
            ax.set_xlabel("pairs connected (share of the type)", fontsize=9)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        print(f"{t}: control all {v_all[ctl][0]:.2f} top1 {v_top[ctl][0]:.2f}; points < 2% connected: all "
              f"{np.round(np.sort(v_all[ok & (x < 2)]), 2)}")
    axes[0, 0].legend(loc="lower left", fontsize=8, frameon=False, handletextpad=0.3)
    save(fig, "hebb_top1", run=RUN)


if __name__ == "__main__":
    main()
