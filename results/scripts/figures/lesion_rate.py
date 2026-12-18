"""What a rate budget does to lesions, at fixed synaptic cost (slide after "Lesions: a synaptic budget shares neurons
across task families"). E groups of 10, mean-clamped; damage = max(0, -accuracy change), in % points (lesion_wmatch.load:
front_all.py parts lesion and lesionw, point = mean over its networks; CMC_FRONT as there).

The front points (98 L2, 70 L1) are split into three slices of synaptic cost (tertiles of log synaptic cost: dense, middle, sparse),
and each slice into its lower-rate and higher-rate half (median of log rate cost within the slice).
Left: task-picked minus weight-matched damage, on the other tasks of the picked task's family (own family) and on the
other families. Right: the control groups themselves, random (all tested tasks) and weight-matched (other families).

    python lesion_rate.py     (from results/scripts/figures) -> presentation/html/assets/lesion_rate_front.svg
    CMC_THEME=dark python lesion_rate.py               -> ..._dark.svg
    CMC_FRONT=l1 python lesion_rate.py                 -> ..._l1.svg
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from front_map_style import RUN
from lesion_wmatch import load
from talk_style import E_COL, save

SLICES = ("dense", "middle", "sparse")
LIGHT = 0.4                                                  # alpha of the higher-rate bars


def split(p):
    p = p.copy()
    p["slice"] = pd.qcut(p.y, 3, labels=SLICES[::-1]).astype(str)   # lowest synaptic cost = sparse
    p["low_rate"] = p.groupby("slice").x.transform(lambda v: v <= v.median())
    return p


def bars(ax, p, cols, title, ylabel):
    """cols: [(column, colour, label)]; per slice, for each column a low-rate (solid) and a high-rate (light) bar."""
    rng = np.random.default_rng(0)
    nb = 2 * len(cols)
    bw = 0.8 / nb
    for g, s in enumerate(SLICES):
        d = p[p.slice == s]
        for k, (col, c, _) in enumerate(cols):
            for j, low in enumerate((True, False)):
                v = d[d.low_rate == low][col]
                xc = g - 0.4 + bw * (2 * k + j + 0.5)
                ax.bar(xc, v.mean(), bw * 0.9, color=c, alpha=1 if low else LIGHT, zorder=1)
                ax.scatter(xc + rng.uniform(-bw / 4, bw / 4, len(v)), v, s=4, color="#1d1d1f", alpha=0.4, lw=0, zorder=2)
    ax.set_xticks(range(len(SLICES)))
    ax.set_xticklabels([f"{s}\n({(p.slice == s).sum()} points)" for s in SLICES], fontsize=7.5)
    ax.set_xlabel("synapses", fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.set_title(title, fontsize=9, pad=3)
    ax.tick_params(labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    handles = [Patch(color=c, label=lab) for _, c, lab in cols]
    handles += [Patch(color="#6e6e73", label="lower rate"), Patch(color="#6e6e73", alpha=LIGHT, label="higher rate")]
    ax.legend(handles=handles, fontsize=7, frameon=False, loc="upper left", handlelength=1.1)


def main():
    p = split(load())
    for s in SLICES:
        d = p[p.slice == s]
        lo, hi = d[d.low_rate], d[~d.low_rate]
        f = lambda c: f"{lo[c].mean():5.1f} vs {hi[c].mean():5.1f}"
        print(f"{s:6s} (low / high rate, log rate {lo.x.mean():+.2f} / {hi.x.mean():+.2f}): own family excess {f('in_excess')}"
              f" | other families excess {f('excess')} | random {f('random')} | weight-matched {f('matched')}")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.1), gridspec_kw=dict(wspace=0.32))
    bars(a, p, [("in_excess", E_COL, "own family"), ("excess", "#6e6e73", "other families")],
         "task-picked minus weight-matched", "extra damage (% points)")
    bars(b, p, [("random", "#b0b0b0", "random"), ("matched", "#6e6e73", "weight-matched")],
         "control groups alone", "damage (% points)")
    save(fig, "lesion_rate", run=RUN)


if __name__ == "__main__":
    main()
