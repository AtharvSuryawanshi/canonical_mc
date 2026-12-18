"""Dense E-triad census across the front (main slide "Motifs across the front: 3 E neurons", appendix: counted): one
map per MAN triad class, the front from above (log rate cost x log synaptic cost), every budget point a circle coloured by
observed / degree-preserving null, with the interpolated background of front_map_style.front_panel; same colours, clip and
"too few to tell" rule as motif9_front_map.py.

Data: <front_all CACHE>/triads_dense.csv (triads_dense.py: E-E triad census of every network against the degree-preserving
null of part motifs9d, 100 samples), costs from metrics.csv; nothing is recomputed. Per network: ratio = obs / null mean
(null 0: 10x if observed, else 0.1x), clipped to [0.1, 10], log10; per budget point: mean over its networks (geometric
mean). A point is "too few to tell" (grey x, out of the fit) when both the observed and the expected number of triads of the
class, counted, are below MIN_N (means over the point's networks); the weighted maps use the same flag.

One small SVG per class (the slide lays them out in HTML with the motif_glyphs.js glyphs as headers), plus the colour bar:
    CMC_FRONT=f66 python triads_front_map.py                  -> assets/triads_front_{w,c}_<class>[_y]_f66.svg,
                                                                 assets/triads_front_cbar_f66.svg (+ prints the numbers)
    CMC_FRONT=f66 CMC_THEME=dark python triads_front_map.py   -> the _dark twins
_y: the variant with the synaptic-cost arrow (first panel of a row); w: weighted (main slide), c: counted (appendix).
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from scipy.stats import spearmanr

from front_map_style import CACHE, RUN, XLIM, YLIM, front_panel
from talk_style import cost_arrows, save

CLASSES = ("030T", "030C", "111D", "111U", "201", "120D", "120U", "120C", "210", "300")   # as motif_glyphs.js
ROW_START = ("030T", "201")                       # first panel of each slide row: gets the C_syn arrow
MIN_N, CLIP = 5.0, (0.1, 10.0)
NORM = Normalize(-1, 1)                           # log10 ratio: 0.1x .. 10x, white = chance
PANEL = 2.0                                       # axes side, inches


def points():
    t = pd.read_csv(CACHE / "triads_dense.csv")
    m = pd.read_csv(CACHE / "metrics.csv")[["run", "point", "seed", "metabolic_cost", "wiring_cost"]]
    d = m.merge(t, on=["run", "point", "seed"], how="inner")
    cols = {}
    for kind in ("weighted", "count"):
        for c in CLASSES:
            o, n = d[f"{kind}_{c}_obs"], d[f"{kind}_{c}_null"]
            r = (o / n.where(n > 0)).fillna(pd.Series(np.where(o > 0, 10.0, 0.1), index=d.index))
            cols[f"{kind}_{c}"] = np.log10(r.clip(*CLIP))
    for c in CLASSES:
        cols[f"n_{c}"] = np.maximum(d[f"count_{c}_obs"], d[f"count_{c}_null"])
    x = pd.concat([d[["run", "point", "metabolic_cost", "wiring_cost"]], pd.DataFrame(cols)], axis=1)
    g = x.groupby(["run", "point"])
    p = g.mean(numeric_only=True).reset_index()
    sd = g.std(numeric_only=True).reset_index()
    p["x"], p["y"] = np.log10(p.metabolic_cost), np.log10(p.wiring_cost)
    return p, sd, d


def panel(p, kind, c, ylab):
    fig = plt.figure(figsize=(PANEL + 0.9, PANEL + 0.7))
    ax = fig.add_axes([0.6 / (PANEL + 0.9), 0.55 / (PANEL + 0.7), PANEL / (PANEL + 0.9), PANEL / (PANEL + 0.7)])
    ok = p[f"n_{c}"] >= MIN_N
    front_panel(ax, p.x, p.y, p[f"{kind}_{c}"], "PuOr", NORM, ok=ok, s=30, xlim=XLIM, ylim=YLIM,
                levels=np.linspace(-1, 1, 21))
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    cost_arrows(ax, scale=0.85, y=ylab, short=True)
    save(fig, f"triads_front_{kind[0]}_{c}{'_y' if ylab else ''}", run=RUN)


def colorbar():
    fig = plt.figure(figsize=(0.95, PANEL + 0.7))
    cax = fig.add_axes([0.1, 0.55 / (PANEL + 0.7), 0.14, PANEL / (PANEL + 0.7)])
    cb = fig.colorbar(ScalarMappable(norm=NORM, cmap="PuOr"), cax=cax, ticks=[-1, -0.5, 0, 0.5, 1])
    cb.ax.set_yticklabels(["0.1×", "0.3×", "1×", "3×", "10×"], fontsize=11)
    cb.set_label("observed / chance", fontsize=12)
    cb.outline.set_visible(False)
    save(fig, "triads_front_cbar", run=RUN)


def report(p, sd):
    """The numbers for the notes: per class over the front points that count."""
    warnings.simplefilter("ignore")
    fr, un = p.run != "l1front", p.run == "l1front"
    sdf = sd[fr.to_numpy()]
    for kind in ("weighted", "count"):
        print(f"--- {kind}: point = geometric mean over seeds; median [10-90%] over the points that count; Spearman with "
              f"log C_rate / log C_syn; seed SD of log10 ratio (median over points); unconstrained")
        for c in CLASSES:
            ok = fr & (p[f"n_{c}"] >= MIN_N)
            v = p.loc[ok, f"{kind}_{c}"]
            lo = p.loc[ok, "y"] < p.loc[ok, "y"].median()
            print(f"{c:5s} {ok.sum():2d}/{fr.sum()} pts  med {10 ** v.median():5.2f} [{10 ** v.quantile(.1):5.2f}-"
                  f"{10 ** v.quantile(.9):5.2f}]  sparser half {10 ** v[lo].median():5.2f} denser half "
                  f"{10 ** v[~lo].median():5.2f}  rho rate {spearmanr(p.x[ok], v)[0]:+.2f} syn {spearmanr(p.y[ok], v)[0]:+.2f}"
                  f"  at 10x {(v > 0.999).sum():2d}  seed SD x{10 ** sdf.loc[ok[fr].to_numpy(), f'{kind}_{c}'].median():.2f}"
                  f"  unconstrained {10 ** p.loc[un, f'{kind}_{c}'].iloc[0]:.2f}")


def main():
    p, sd, _ = points()
    for kind in ("weighted", "count"):
        for c in CLASSES:
            panel(p, kind, c, ylab=False)
            if c in ROW_START:
                panel(p, kind, c, ylab=True)
    colorbar()
    report(p, sd)


if __name__ == "__main__":
    main()
