"""The 9 typed motifs across the front (slides 26-28: 2 neurons; 3 neurons with inhibition; 3 E neurons): the front from
above (log rate cost x log synaptic cost), every budget point a circle coloured by observed / shuffled for one motif
(our points and Filippo's alike), with an interpolated contour (front_map_style.front_panel), counted (top row) and
weighted (bottom row); the motif under its column.

Data: results/cache/front_all/metrics.csv, part motifs9 (front_all.py; motif_typed.counts / .shuffle, 100 shuffles):
98 budget points x 5 networks. Point colour = mean over its networks of log10(observed / shuffled), the ratio clipped
to [0.1, 10] first (a network with none of a motif has ratio 0). A point is open (too few to tell) when both the
observed and the shuffled-expected number of the motif, counted, are below MIN_N (means over its networks); the weighted
panel uses the same flag. Such points are grey x and left out of the contour.

    python motif9_front_map.py            (from results/scripts) -> presentation/figs/talk/motif9_front_map_{2n,3n_inh,3n_e}_front.pdf
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

from motif_typed import EXTRA, MOTIFS, draw_motif
from front_map_style import front_panel
from talk_style import REPO, save

KEYS = ["ee_recip", "ei_recip", "ii_recip", "ffi", "lateral", "disinh", "shared_inh", "e_fftri", "e_clust"]
NAMES = {**{k: v[0] for k, v in MOTIFS.items()}, **{k: v[0] for k, v in EXTRA.items()}}
MIN_N, CLIP = 5.0, (0.1, 10.0)
NORM = Normalize(-1, 1)                                     # log10 ratio: 0.1x .. 10x, white = chance


def points():
    d = pd.read_csv(REPO / "results/cache/front_all/metrics.csv")
    rows = {}
    for kind in ("count", "weighted"):
        for k in KEYS:
            rows[f"{kind}_{k}"] = np.log10(d[f"m9_{kind}_{k}"].clip(*CLIP))
    for k in KEYS:
        rows[f"n_{k}"] = np.maximum(d[f"m9_count_{k}_null"], d[f"m9_count_{k}_obs"])
    x = pd.DataFrame(dict(run=d.run, point=d.point, rate=d.metabolic_cost, syn=d.wiring_cost, **rows))
    p = x.groupby(["run", "point"]).mean(numeric_only=True).reset_index()
    p["x"], p["y"] = np.log10(p.rate), np.log10(p.syn)
    return p


GROUPS = {"2n": ["ee_recip", "ei_recip", "ii_recip"],                       # slide: 2 neurons
          "3n_inh": ["ffi", "lateral", "disinh", "shared_inh"],              # slide: 3 neurons, with inhibition
          "3n_e": ["e_fftri", "e_clust"]}                                    # slide: 3 E neurons
XLIM, YLIM = (-3.35, 0.1), (-2.8, -1.2)


def figure(p, keys, name):
    fig = plt.figure(figsize=(2.15 * len(keys) + 1.0, 5.4))
    gs = fig.add_gridspec(3, len(keys), height_ratios=[1, 1, 0.42], hspace=0.16, wspace=0.08,
                          left=0.75 / (2.15 * len(keys) + 1.0) + 0.02, right=1 - 0.75 / (2.15 * len(keys) + 1.0),
                          bottom=0.07, top=0.97)
    for c, k in enumerate(keys):
        ok = p[f"n_{k}"] >= MIN_N
        for r, kind in enumerate(("count", "weighted")):
            ax = fig.add_subplot(gs[r, c])
            sc = front_panel(ax, p.x, p.y, p[f"{kind}_{k}"], "PuOr", NORM, ok=ok, s=22, xlim=XLIM, ylim=YLIM,
                             levels=np.linspace(-1, 1, 21))
            ax.set_xlim(*XLIM)
            ax.set_ylim(*YLIM)
            ax.set_xticks([-3, -2, -1])
            ax.set_yticks([-2.5, -2.0, -1.5])
            ax.tick_params(labelsize=8, length=2, pad=1)
            if c:
                ax.set_yticklabels([])
            if r == 0:
                ax.set_xticklabels([])
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if c == 0:
                row = "counted" if kind == "count" else "weighted"
                ax.set_ylabel(row + "\nsynaptic cost (log$_{10}$)", fontsize=9)
            if r == 1:
                ax.set_xlabel("rate cost (log$_{10}$)", fontsize=9, labelpad=1)
        sub = fig.add_subplot(gs[2, c])
        draw_motif(sub, k, r=0.17, lw=1.1, font=7, head=1.0)
        sub.text(0.5, -0.3, NAMES[k], ha="center", va="top", fontsize=9.5, linespacing=1.05)
    right = 1 - 0.75 / (2.15 * len(keys) + 1.0)
    cax = fig.add_axes([right + 0.012, 0.45, 0.012, 0.47])
    cb = fig.colorbar(sc, cax=cax, ticks=[-1, -0.5, 0, 0.5, 1])
    cb.ax.set_yticklabels(["0.1×", "0.3×", "1×", "3×", "10×"], fontsize=8)
    cb.set_label("observed / shuffled", fontsize=9)
    cb.outline.set_visible(False)
    save(fig, f"motif9_front_map_{name}", run="front")


def main():
    p = points()
    for name, keys in GROUPS.items():
        figure(p, keys, name)
    for k in KEYS:
        ok = p[f"n_{k}"] >= MIN_N
        print(f"{k:11s} points with >= {MIN_N:.0f} observed or expected: {ok.sum():2d}/98")


if __name__ == "__main__":
    main()
