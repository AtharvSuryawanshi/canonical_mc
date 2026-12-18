"""Do computational groups overlap in neurons, and how does that change across the front? (deck slide "Do computational
groups overlap in neurons?"), from the k50 caches only, no simulation.

Per feasible network (min_task_acc >= 0.6; <CACHE>/front66/<point>_s<seed>_components.npz, unconstrained:
<CACHE>/l1front/control_s*_components.npz) and per pair of computations that are both separable in it:
shared = |A & B| of their smallest groups (`members`), expected = k_a * k_b / L (L = active neurons: two random groups of
those sizes; corrects for bigger groups on one side of the front). Per front point, pooled over its feasible seeds where
both are separable: ratio = (sum shared + 0.5) / (sum expected + 0.5). One small map per pair (colour = ratio, the
diverging log map of k50_overlap_matrix.py, 1/4x - 4x, clipped; grey x: the pair is never jointly separable at that
point), faint contour field behind the points as in k50_comp_front_map.py (log10 ratio, only inside the hull of the
points with a value, never over an x, skipped below MIN_FIELD points). Prints per pair the partial Spearman of the
per-point ratio with each budget (holding the other fixed) and the pooled ratio by thirds of each budget (for the notes).

    CMC_FRONT=f66 python results/scripts/figures/k50_overlap_front_map.py
        -> assets/k50_ovl_<a>_<b>_f66.svg (6 pairs), k50_ovl_cbar_f66.svg
    CMC_FRONT=f66 CMC_THEME=dark python results/scripts/figures/k50_overlap_front_map.py   -> the *_dark.svg twins
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import itertools
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from front_map_style import CACHE, FRONT, RUN, XLIM, YLIM         # noqa: E402
from k50_comp_front_map import AX_IN, field                        # noqa: E402
from k50_overlap_matrix import CMAP, NORM                          # noqa: E402
from talk_style import cost_arrows, save                           # noqa: E402

FEASIBLE = 0.6
COMPS = [("memory", "memory"), ("anti", "anti"), ("nogo", "no-go"), ("match", "match")]
PAIRS = list(itertools.combinations([c for c, _ in COMPS], 2))     # memory pairs first: row 1 of the slide
NAME = dict(COMPS)
PRIOR = 0.5                                                        # added to shared and expected per point


def load():
    """pair -> point -> [sum shared, sum expected, n networks]"""
    files = sorted((CACHE / "front66").glob("*_components.npz")) + sorted((CACHE / "l1front").glob("control_s*_components.npz"))
    acc = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0, 0]))
    for f in files:
        d = np.load(f, allow_pickle=True)
        if float(d["min_task_acc"]) < FEASIBLE:
            continue
        point = f.name.split("_components")[0].rsplit("_s", 1)[0]
        comps, sep, mem, L = [str(c) for c in d["comps"]], d["separable"], d["members"], len(d["units"])
        sets = {c: set(mem[i][mem[i] >= 0].tolist()) for i, c in enumerate(comps) if sep[i]}
        for a, b in PAIRS:
            if a in sets and b in sets:
                r = acc[(a, b)][point]
                r[0] += len(sets[a] & sets[b]); r[1] += len(sets[a]) * len(sets[b]) / L; r[2] += 1
    return acc


def table(acc, pair):
    m = pd.read_csv(CACHE / "metrics_points.csv").set_index("point")[["metabolic_cost", "wiring_cost"]]
    a = pd.DataFrame.from_dict(acc[pair], orient="index", columns=["shared", "expected", "n"])
    p = m.join(a)
    p["ratio"] = (p.shared + PRIOR) / (p.expected + PRIOR)
    return p


def panel(p, title, xlab=False, ylab=False):
    x, y = np.log10(p.metabolic_cost).values, np.log10(p.wiring_cost).values
    v = p.ratio.values.astype(float)
    ok = np.isfinite(v)
    vc = np.clip(v, NORM.vmin, NORM.vmax)
    fig = plt.figure(figsize=(AX_IN, AX_IN))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_box_aspect(1)
    field(ax, x, y, vc, ok, CMAP, NORM, np.geomspace(NORM.vmin, NORM.vmax, 15), log=True)
    ax.scatter(x[~ok], y[~ok], marker="x", s=18, color="0.6", linewidths=0.9, zorder=1)
    o = np.argsort(np.abs(np.log(vc[ok])))                         # strongest drawn on top
    ax.scatter(x[ok][o], y[ok][o], c=vc[ok][o], cmap=CMAP, norm=NORM, s=34, edgecolors="0.25", linewidths=0.45, zorder=2)
    ax.set_xlim(*XLIM); ax.set_ylim(*YLIM)
    ax.set_title(title, fontsize=15, pad=5)
    cost_arrows(ax, scale=0.95, short=True, x=xlab, y=ylab)
    return fig


BAR_IN = 4.25                                                      # bar length: top of row-1 maps to bottom of row-2 maps


def cbar():
    """One tall bar for both rows of the slide: ends and 1x labelled in words, 'never both' key below."""
    W, H, bw, x0, y0 = 2.3, BAR_IN + 0.75, 0.15, 0.55, 0.6         # inches
    fig = plt.figure(figsize=(W, H))
    cax = fig.add_axes([x0 / W, y0 / H, bw / W, BAR_IN / H])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP), cax=cax, ticks=[1 / 4, 1 / 2, 1, 2, 4])
    cb.ax.set_yticklabels(["¼×", "½×", "1×", "2×", "4×"]); cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=12, length=0); cb.outline.set_visible(False)
    cb.ax.yaxis.set_label_position("left")
    cb.set_label("shared neurons vs chance", fontsize=13, labelpad=6)
    tx = cb.ax.get_yaxis_transform()
    for v, lab in [(4, "more\noverlap"), (1, "chance"), (1 / 4, "less\noverlap")]:
        cb.ax.text(4.3, v, lab, transform=tx, va="center", ha="left", fontsize=12, color="0.3", linespacing=1.0)
    ax = fig.add_axes([0.0, 0.0, 1.0, 0.35 / H]); ax.axis("off"); ax.set_xlim(0, W); ax.set_ylim(0, 1)
    ax.scatter([x0 + bw / 2], [0.5], marker="x", s=18, color="0.6", linewidths=0.9)
    ax.text(x0 + bw + 0.12, 0.5, "never both", va="center", fontsize=12, color="0.3")
    return fig


def partial(x, y, z):
    """Spearman of x and y holding z fixed (rank residuals)."""
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
    ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    return pearsonr(ex, ey)


def report(p, pair):
    q = p.dropna(subset=["ratio"]).drop(index="control", errors="ignore")
    lr, lc = np.log10(q.metabolic_cost.values), np.log10(q.wiring_cost.values)
    a, b = partial(lr, q.ratio.values, lc), partial(lc, q.ratio.values, lr)

    def thirds(x):
        t = np.quantile(x, [1 / 3, 2 / 3])
        return "/".join(f"{q.shared[m].sum() / q.expected[m].sum():.2f}"
                        for m in (x <= t[0], (x > t[0]) & (x <= t[1]), x > t[1]))
    c = p.loc["control"] if "control" in p.index and np.isfinite(p.ratio.get("control", np.nan)) else None
    print(f"{NAME[pair[0]]:>6}-{NAME[pair[1]]:<6} points {len(q):2d} (+unconstrained: {'yes' if c is not None else 'no'}), "
          f"nets {int(p.n.sum())}, pooled {p.shared.sum() / p.expected.sum():.2f}x | partial rho rate {a[0]:+.2f} "
          f"(p {a[1]:.3f}), syn {b[0]:+.2f} (p {b[1]:.3f}) | by rate third tight/mid/loose {thirds(lr)}, "
          f"by syn third {thirds(lc)} | per-point ratio median {q.ratio.median():.2f}, "
          f"below 1: {int((q.ratio < 1).sum())}/{len(q)}")


def main():
    if FRONT != "f66":
        raise SystemExit("k50 caches exist for CMC_FRONT=f66 only")
    acc = load()
    for i, pair in enumerate(PAIRS):
        p = table(acc, pair)
        report(p, pair)
        title = f"{NAME[pair[0]]} – {NAME[pair[1]]}"
        save(panel(p, title, xlab=i >= 3, ylab=i % 3 == 0), f"k50_ovl_{pair[0]}_{pair[1]}", run=RUN)
    save(cbar(), "k50_ovl_cbar", run=RUN)


if __name__ == "__main__":
    main()
