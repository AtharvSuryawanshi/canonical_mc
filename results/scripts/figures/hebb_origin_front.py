"""Where does the fire-together / wire-together match come from (appendix slide "Fire together, wire together: not
shared input, not there at the start")? Per connection type (2 x 2), the AUC of connected vs unconnected pairs for three
pairwise scores, one dot per budget point of the front (mean over its networks), bar = median:

  input weights similar?    cosine of the two neurons' (trained) W_in columns        (front_all.py part hebb: auc_win_<q>)
  correlated before training?  within-task rate correlation of the untrained network of the same seed, same trials
                                                                                        (auc_init_sig_within_<q>)
  correlated after training?   the same in the trained network (slide 26)              (auc_sig_within_<q>)

Connected = the trained |W|/c > 0.01 in all three. AUC = P(score of a connected pair > of an unconnected pair); 0.5 = no
relation. Colour: PuOr centred at 0.5, as hebb_front_map.py.

    CMC_FRONT=l1 python hebb_origin_front.py            (from results/scripts/figures) -> presentation/html/assets/hebb_origin_l1.svg
    CMC_FRONT=l1 CMC_THEME=dark python hebb_origin_front.py                    -> hebb_origin_l1_dark.svg
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from front_map_style import CACHE, RUN
from talk_style import save

TYPES = [("EE", "E", "E"), ("EI", "E", "I"), ("IE", "I", "E"), ("II", "I", "I")]
SCORES = [("auc_win", "input weights\nsimilar?"), ("auc_init_sig_within", "correlated\nbefore training?"),
          ("auc_sig_within", "correlated\nafter training?")]
NORM = TwoSlopeNorm(vmin=0.0, vcenter=0.5, vmax=1.0)


def main():
    p = pd.read_csv(CACHE / "metrics_points.csv")
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.6), sharex=True, sharey=True,
                             gridspec_kw=dict(wspace=0.08, hspace=0.22))
    for k, (ax, (t, a, b)) in enumerate(zip(axes.flat, TYPES)):
        ax.axhline(0.5, color="0.55", lw=0.9, ls="--", zorder=0)
        for j, (c, _) in enumerate(SCORES):
            v = p[f"{c}_{t}"].values
            v = v[np.isfinite(v)]
            x = j + rng.uniform(-0.2, 0.2, len(v))
            ax.scatter(x, v, c=v, cmap="PuOr", norm=NORM, s=18, edgecolors="0.25", linewidths=0.35, zorder=2)
            ax.plot([j - 0.3, j + 0.3], [np.median(v)] * 2, color="0.15", lw=1.8, zorder=3)
            print(f"{t} {c:20s} n={len(v)} median {np.median(v):.2f} range {v.min():.2f}-{v.max():.2f}")
        ax.set_title(f"{a} → {b}", fontsize=11, pad=4)
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_xticks(range(len(SCORES)), [lab for _, lab in SCORES], fontsize=9)
        ax.tick_params(labelsize=8)
        if k % 2 == 0:
            ax.set_ylabel("AUC: connected vs\nunconnected pairs", fontsize=9)
        if k == 1:
            ax.text(2.48, 0.515, "no relation", ha="right", va="bottom", fontsize=8, color="0.4")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    sc = ax.collections[-1]
    cb = fig.colorbar(sc, ax=axes, fraction=0.03, pad=0.02, aspect=30, ticks=[0, 0.25, 0.5, 0.75, 1])
    cb.set_label("AUC (= height; 0.5 = no relation)", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    cb.outline.set_visible(False)
    save(fig, "hebb_origin", run=RUN)


if __name__ == "__main__":
    main()
