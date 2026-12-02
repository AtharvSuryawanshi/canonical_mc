"""The 9 typed motifs across the front (slide 26): the front from above (log rate cost x log synaptic cost), every budget
point coloured by observed / shuffled for one motif, counted (top row) and weighted (bottom row); the motif under its
column.

Data: results/cache/front_all/metrics.csv, part motifs9 (front_all.py; motif_typed.counts / .shuffle, 100 shuffles):
98 budget points x 5 networks. Point colour = mean over its networks of log10(observed / shuffled), the ratio clipped
to [0.1, 10] first (a network with none of a motif has ratio 0). A point is open (too few to tell) when both the
observed and the shuffled-expected number of the motif, counted, are below MIN_N (means over its networks); the weighted
panel uses the same flag. Stars: the four points.

    python motif9_front_map.py            (from results/scripts) -> presentation/figs/talk/motif9_front_map_front.pdf
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

from front_yang import POINTS
from motif_typed import EXTRA, MOTIFS, draw_motif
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


def main():
    p = points()
    named = (p.run == "front4") & p.point.isin(POINTS)
    fig = plt.figure(figsize=(12.6, 4.9))
    gs = fig.add_gridspec(3, len(KEYS), height_ratios=[1, 1, 0.62], hspace=0.12, wspace=0.08,
                          left=0.055, right=0.93, bottom=0.02, top=0.97)
    for c, k in enumerate(KEYS):
        ok = p[f"n_{k}"] >= MIN_N
        for r, kind in enumerate(("count", "weighted")):
            ax = fig.add_subplot(gs[r, c])
            v = p[f"{kind}_{k}"]
            q = ~named & ok
            sc = ax.scatter(p.x[q], p.y[q], c=v[q], cmap="PuOr", norm=NORM, s=13, edgecolors="0.3", linewidths=0.25)
            q = ~named & ~ok
            ax.scatter(p.x[q], p.y[q], s=13, facecolors="none", edgecolors="0.6", linewidths=0.5)
            for _, s in p[named].iterrows():
                fc = plt.get_cmap("PuOr")(NORM(s[f"{kind}_{k}"])) if s[f"n_{k}"] >= MIN_N else "white"
                ax.scatter(s.x, s.y, s=95, marker="*", color=fc, edgecolors="black", linewidths=0.7, zorder=4)
            ax.set_xlim(-3.45, 0.15)
            ax.set_ylim(-2.9, -1.2)
            ax.set_xticks([-3, -2, -1])
            ax.set_yticks([-2.5, -1.5])
            ax.tick_params(labelsize=7, length=2, pad=1)
            if c:
                ax.set_yticklabels([])
            if r == 0:
                ax.set_xticklabels([])
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if c == 0:
                ax.set_ylabel(f"{'counted' if kind == 'count' else 'weighted'}\nsynaptic cost (log$_{{10}}$)",
                              fontsize=8)
            if r == 1 and c == 0:
                ax.set_xlabel("rate cost (log$_{10}$)", fontsize=8, labelpad=1)
        sub = fig.add_subplot(gs[2, c])
        draw_motif(sub, k, r=0.19, lw=1.0, font=6, head=0.95)
        sub.text(0.5, -0.3, NAMES[k], ha="center", va="top", fontsize=7.6, linespacing=1.05)
    cax = fig.add_axes([0.945, 0.42, 0.009, 0.5])
    cb = fig.colorbar(sc, cax=cax, ticks=[-1, -0.5, 0, 0.5, 1])
    cb.ax.set_yticklabels(["0.1×", "0.3×", "1×", "3×", "10×"], fontsize=7)
    cb.set_label("observed / shuffled", fontsize=8)
    cb.outline.set_visible(False)
    save(fig, "motif9_front_map", run="front")
    for k in KEYS:
        ok = p[f"n_{k}"] >= MIN_N
        print(f"{k:11s} points with >= {MIN_N:.0f} observed or expected: {ok.sum():2d}/98; named:",
              {n: round(10 ** p.loc[(p.run == 'front4') & (p.point == n), f'count_{k}'].iloc[0], 2) for n in POINTS})


if __name__ == "__main__":
    main()
