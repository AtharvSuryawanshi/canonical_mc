"""The 9 typed motifs across the front (slides 26-28: 2 neurons; 3 neurons with inhibition; 3 E neurons): the front from
above (log rate cost x log synaptic cost), every budget point a circle coloured by observed / shuffled for one motif
(our points and Filippo's alike), with an interpolated contour (front_map_style.front_panel), counted (top row) and
weighted (bottom row); the motif under its column.

Data: results/cache/front_all[_l1]/metrics.csv, part motifs9 (front_all.py; motif_typed.counts / .shuffle, 100 shuffles):
98 budget points x 5 networks. Point colour = mean over its networks of log10(observed / shuffled), the ratio clipped
to [0.1, 10] first (a network with none of a motif has ratio 0). A point is open (too few to tell) when both the
observed and the shuffled-expected number of the motif, counted, are below MIN_N (means over its networks); the weighted
panel uses the same flag. Such points are grey x and left out of the contour.

    python motif9_front_map.py            (from results/scripts/figures) -> presentation/figs/talk/motif9_front_map_{2n,3n_inh,3n_e}_front.pdf

CMC_FRONT=l1 (front_map_style): the L1 front, cache results/cache/front_all_l1, figures NAME_l1.svg instead of NAME_front.svg.

    python motif9_front_map.py --degree   the degree-preserving null instead (part motifs9d: Maslov-Sneppen swaps per
                                          E/I block, every neuron keeps its in- and out-degree per block), figures
                                          motif9d_front_map_{2n,3n_inh,3n_e}; also E cycle and inhibition onto the sender
    python motif9_front_map.py --degree --weighted
                                          weighted row only, large: motif9d_front_map_{2n,3n_inh,3n_e}_w (main slides
                                          since 2026-12-11), plus motif9d_front_map_all (every motif, counted and
                                          weighted, appendix)
    CMC_FRONT=f66 python motif9_front_map.py --degree --panels
                                          one small weighted map per 2-neuron / inhibitory motif, styled as
                                          triads_front_map.py: motif9d_front_w_<key>[_y]_f66 (main slide "pairs and
                                          inhibition" since 2026-12-16); CMC_THEME=dark for the _dark twins
    With --degree and results/cache/front_all_l1/triads_dense.csv (triads_dense.py), the 3n_e figures also show the
    dense E triads 210 (5 synapses) and 300 (fully connected), same null, same MIN_N rule.
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

from motif_typed import EXTRA, MOTIFS, TRI, draw_motif
from front_map_style import CACHE, FRONT, N_POINTS, RUN, XLIM, XTICKS, YLIM, YTICKS, front_panel
from talk_style import REPO, cost_arrows, save

# dense E triads (triads_dense.py: E-E triad census against the same degree-preserving null as motifs9d), with --degree
# when CACHE/triads_dense.csv exists: MAN class 210 (5 synapses) and 300 (fully connected); drawn by draw_motif
DENSE = {"e_dense5": "210", "e_full": "300"}
_E3 = {"E1": ("E", *TRI["a"]), "E2": ("E", *TRI["b"]), "E3": ("E", *TRI["c"])}
EXTRA.update({
    "e_dense5": ("E triad,\n5 synapses", _E3,
                 [("E1", "E2", 1), ("E2", "E1", 1), ("E1", "E3", 1), ("E3", "E1", 1), ("E2", "E3", 0)]),
    "e_full": ("fully connected\nE triad", _E3,
               [("E1", "E2", 1), ("E2", "E1", 1), ("E1", "E3", 1), ("E3", "E1", 1), ("E2", "E3", 1), ("E3", "E2", 1)]),
})

DEGREE = "--degree" in sys.argv                            # null of part motifs9d instead of motifs9
PRE = "m9d" if DEGREE else "m9"
KEYS = ["ee_recip", "ei_recip", "ii_recip", "ffi", "lateral", "disinh", "shared_inh", "e_fftri", "e_clust"]
if DEGREE:
    KEYS += ["loop_inh", "e_cycle"]
NAMES = {**{k: v[0] for k, v in MOTIFS.items()}, **{k: v[0] for k, v in EXTRA.items()}}
MIN_N, CLIP = 5.0, (0.1, 10.0)
NORM = Normalize(-1, 1)                                     # log10 ratio: 0.1x .. 10x, white = chance


def points():
    d = pd.read_csv(CACHE / "metrics.csv")
    rows = {}
    for kind in ("count", "weighted"):
        for k in KEYS:
            rows[f"{kind}_{k}"] = np.log10(d[f"{PRE}_{kind}_{k}"].clip(*CLIP))
    for k in KEYS:
        rows[f"n_{k}"] = np.maximum(d[f"{PRE}_count_{k}_null"], d[f"{PRE}_count_{k}_obs"])
    if DENSE_ON:                                            # one row per network, same (point, seed) as metrics.csv
        t = d[["run", "point", "seed"]].merge(pd.read_csv(CACHE / "triads_dense.csv"), on=["run", "point", "seed"],
                                              how="left")
        for k, c in DENSE.items():
            obs, null = t[f"count_{c}_obs"], t[f"count_{c}_null"]
            for kind in ("count", "weighted"):          # null 0: 10x if observed, else none (0.1x), as in motifs9d
                o, n = t[f"{kind}_{c}_obs"], t[f"{kind}_{c}_null"]
                r = (o / n.where(n > 0)).fillna(pd.Series(np.where(o > 0, 10.0, 0.1), index=t.index))
                rows[f"{kind}_{k}"] = np.log10(r.clip(*CLIP)).to_numpy()
            rows[f"n_{k}"] = np.maximum(obs, null).to_numpy()
    x = pd.DataFrame(dict(run=d.run, point=d.point, rate=d.metabolic_cost, syn=d.wiring_cost, **rows))
    p = x.groupby(["run", "point"]).mean(numeric_only=True).reset_index()
    p["x"], p["y"] = np.log10(p.rate), np.log10(p.syn)
    return p


GROUPS = {"2n": ["ee_recip", "ei_recip", "ii_recip"],                       # slide: 2 neurons
          "3n_inh": ["ffi", "lateral", "disinh", "shared_inh"],              # slide: 3 neurons, with inhibition
          "3n_e": ["e_fftri", "e_clust"]}                                    # slide: 3 E neurons
if DEGREE:
    GROUPS = {"2n": GROUPS["2n"], "3n_inh": ["ffi", "loop_inh", "lateral", "disinh", "shared_inh"],
              "3n_e": ["e_fftri", "e_cycle", "e_clust"]}
DENSE_ON = DEGREE and (CACHE / "triads_dense.csv").exists()
if DENSE_ON:
    GROUPS["3n_e"] += list(DENSE)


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
            ax.set_xticks(XTICKS)
            ax.set_yticks(YTICKS)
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
    cb.set_label("observed / degree-preserving null" if DEGREE else "observed / shuffled", fontsize=9)
    cb.outline.set_visible(False)
    save(fig, f"{'motif9d' if DEGREE else 'motif9'}_front_map_{name}", run=RUN)


def _axes_style(ax, first_col, xlabels, fs_tick):
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_xticks(XTICKS)
    ax.set_yticks(YTICKS)
    ax.tick_params(labelsize=fs_tick, length=2.5, pad=1.5)
    if not first_col:
        ax.set_yticklabels([])
    if not xlabels:
        ax.set_xticklabels([])
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def weighted_figure(p, keys, name):
    """Weighted row only, large (main slides 26-28 since 2026-12-11): NAME_w."""
    W = 2.75 * len(keys) + 1.4
    fig = plt.figure(figsize=(W, 4.3))
    gs = fig.add_gridspec(2, len(keys), height_ratios=[1, 0.45], hspace=0.22, wspace=0.22,
                          left=1.0 / W + 0.02, right=1 - 1.0 / W, bottom=0.04, top=0.97)
    for c, k in enumerate(keys):
        ok = p[f"n_{k}"] >= MIN_N
        ax = fig.add_subplot(gs[0, c])
        sc = front_panel(ax, p.x, p.y, p[f"weighted_{k}"], "PuOr", NORM, ok=ok, s=40, xlim=XLIM, ylim=YLIM,
                         levels=np.linspace(-1, 1, 21))
        _axes_style(ax, c == 0, True, 11)
        cost_arrows(ax, scale=0.85, y=c == 0, short=True)
        sub = fig.add_subplot(gs[1, c])
        draw_motif(sub, k, r=0.17, lw=1.4, font=9, head=1.3)
        sub.text(0.5, -0.3, NAMES[k], ha="center", va="top", fontsize=13, linespacing=1.05)
    cax = fig.add_axes([1 - 1.0 / W + 0.014, 0.42, 0.014, 0.55])
    cb = fig.colorbar(sc, cax=cax, ticks=[-1, -0.5, 0, 0.5, 1])
    cb.ax.set_yticklabels(["0.1×", "0.3×", "1×", "3×", "10×"], fontsize=11)
    cb.set_label("observed / chance\n(weighted)", fontsize=12)
    cb.outline.set_visible(False)
    save(fig, f"{'motif9d' if DEGREE else 'motif9'}_front_map_{name}_w", run=RUN)


def all_figure(p):
    """Every motif, counted and weighted, in one figure (appendix): two blocks of up to 6 columns."""
    blocks = [GROUPS["2n"] + GROUPS["3n_e"][:3], GROUPS["3n_inh"] + GROUPS["3n_e"][3:]]
    ncol = max(len(b) for b in blocks)
    W = 1.85 * ncol + 1.3
    fig = plt.figure(figsize=(W, 9.6))
    gs = fig.add_gridspec(6, ncol, height_ratios=[1, 1, 0.42, 1, 1, 0.42], hspace=0.2, wspace=0.2,
                          left=0.95 / W + 0.02, right=1 - 0.95 / W, bottom=0.03, top=0.99)
    for bi, keys in enumerate(blocks):
        r0 = 3 * bi
        for c, k in enumerate(keys):
            ok = p[f"n_{k}"] >= MIN_N
            for r, kind in enumerate(("count", "weighted")):
                ax = fig.add_subplot(gs[r0 + r, c])
                sc = front_panel(ax, p.x, p.y, p[f"{kind}_{k}"], "PuOr", NORM, ok=ok, s=16, xlim=XLIM, ylim=YLIM,
                                 levels=np.linspace(-1, 1, 21))
                _axes_style(ax, c == 0, r == 1, 8)
                if c == 0:
                    ax.set_ylabel(("counted" if kind == "count" else "weighted") + "\nsynaptic cost (log$_{10}$)",
                                  fontsize=9)
                if r == 1:
                    ax.set_xlabel("rate cost (log$_{10}$)", fontsize=9, labelpad=1)
            sub = fig.add_subplot(gs[r0 + 2, c])
            draw_motif(sub, k, r=0.17, lw=1.1, font=7, head=1.0)
            sub.text(0.5, -0.3, NAMES[k], ha="center", va="top", fontsize=9.5, linespacing=1.05)
    cax = fig.add_axes([1 - 0.95 / W + 0.012, 0.6, 0.012, 0.36])
    cb = fig.colorbar(sc, cax=cax, ticks=[-1, -0.5, 0, 0.5, 1])
    cb.ax.set_yticklabels(["0.1×", "0.3×", "1×", "3×", "10×"], fontsize=8)
    cb.set_label("observed / degree-preserving null" if DEGREE else "observed / shuffled", fontsize=9)
    cb.outline.set_visible(False)
    save(fig, f"{'motif9d' if DEGREE else 'motif9'}_front_map_all", run=RUN)


PANEL_ROWS = (("ee_recip", "ii_recip", "ei_recip"),                            # slide row 1: 2 neurons
              ("lateral", "ffi", "disinh", "loop_inh", "shared_inh"))         # slide row 2: 3 neurons, with inhibition


def panels(p):
    """One small weighted map per motif, same size and style as triads_front_map.py's panels (main slide "Motifs across
    the front: pairs and inhibition" since 2026-12-16; glyph headers in HTML from motif_glyphs.js, shared colour bar
    assets/triads_front_cbar_<run>.svg): motif9d_front_w_<key>[_y]; _y: the C_syn arrow (first panel of a row)."""
    from triads_front_map import PANEL
    for row in PANEL_ROWS:
        for i, k in enumerate(row):
            for ylab in ((False, True) if i == 0 else (False,)):
                fig = plt.figure(figsize=(PANEL + 0.9, PANEL + 0.7))
                ax = fig.add_axes([0.6 / (PANEL + 0.9), 0.55 / (PANEL + 0.7), PANEL / (PANEL + 0.9),
                                   PANEL / (PANEL + 0.7)])
                front_panel(ax, p.x, p.y, p[f"weighted_{k}"], "PuOr", NORM, ok=p[f"n_{k}"] >= MIN_N, s=30,
                            xlim=XLIM, ylim=YLIM, levels=np.linspace(-1, 1, 21))
                ax.set_xlim(*XLIM)
                ax.set_ylim(*YLIM)
                for sp in ("top", "right"):
                    ax.spines[sp].set_visible(False)
                cost_arrows(ax, scale=0.85, y=ylab, short=True)
                save(fig, f"motif9d_front_w_{k}{'_y' if ylab else ''}", run=RUN)


def main():
    p = points()
    if "--panels" in sys.argv:                              # with --degree: per-motif panels (main slide)
        panels(p)
        return
    if "--weighted" in sys.argv:                            # weighted-only variants (main slides) + the all-motif figure
        for name, keys in GROUPS.items():
            weighted_figure(p, keys, name)
        all_figure(p)
        return
    for name, keys in GROUPS.items():
        figure(p, keys, name)
    for k in KEYS + (list(DENSE) if DENSE_ON else []):
        ok = p[f"n_{k}"] >= MIN_N
        print(f"{k:11s} points with >= {MIN_N:.0f} observed or expected: {ok.sum():2d}/{N_POINTS}")


if __name__ == "__main__":
    main()
