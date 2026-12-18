"""Memory groups across the front (deck slide "Memory groups across the front"), from the k50 caches only, no simulation.

Per network: memory k50 from <CACHE>/front66/<point>_s<seed>_components.npz (lesion_components_k50.py; the unconstrained
network from <CACHE>/l1front/control_s<seed>_components.npz). Feasible = min_task_acc >= 0.6. Per front point:
  median k50  : median of k50 over its feasible seeds where memory is separable
  separable   : number of its feasible seeds (of 5; unconstrained: of 3) where memory is separable, discrete 0-5 bar
grey x: no feasible seed (and, median panel, no separable feasible seed). Colours shared with k50_comp_front_map.py
(K50_CMAP / K50_NORM for group size, SEP_CMAP / SEP_NORM for the seed count). Axes: log10 rate / synaptic cost of the
point (metrics_points.csv), as every front map. Third figure: 5-seed mean of log10 k50 (separable feasible seeds) vs
log10 rate budget, budgeted points with > MIN_ACTIVE active neurons (mean over those seeds); Spearman rho printed and
shown. Below MIN_ACTIVE (the tiny synaptic budgets) the number of active neurons limits the group size and confounds
the rate trend.

    CMC_FRONT=f66 python results/scripts/figures/k50_memory_front_map.py          -> assets/k50_mem_{k50,sep,rate}_f66.svg
    CMC_FRONT=f66 CMC_THEME=dark python results/scripts/figures/k50_memory_front_map.py   -> the *_dark.svg twins
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from front_map_style import CACHE, FRONT, RUN, XLIM, YLIM, front_panel       # noqa: E402
from talk_style import cost_arrows, save                                     # noqa: E402
from k50_comp_front_map import K50_CMAP, K50_NORM, K50_TICKS, SEP_CMAP, SEP_NORM   # noqa: E402

FEASIBLE, MIN_ACTIVE = 0.6, 180
FIGSIZE = (3.5, 3.3)


def networks():
    rows = []
    files = sorted((CACHE / "front66").glob("*_components.npz")) + sorted((CACHE / "l1front").glob("control_s*_components.npz"))
    for f in files:
        d = np.load(f, allow_pickle=True)
        point, seed = f.name.split("_components")[0].rsplit("_s", 1)
        ci = list(d["comps"]).index("memory")
        rows.append(dict(point=point, seed=int(seed), k50=float(d["k50"][ci]), sep=bool(d["separable"][ci]),
                         acc=float(d["min_task_acc"]), rate_b=float(d["rate_budget"]), n_act=len(d["units"])))
    n = pd.DataFrame(rows)
    n["feas"] = n.acc >= FEASIBLE
    return n


def points(n):
    f = n[n.feas]
    s = f[f.sep]
    p = pd.DataFrame({"n_feas": f.groupby("point").size(), "frac_sep": f.groupby("point").sep.mean(), "n_sep": f.groupby("point").sep.sum(),
                      "med_k50": s.groupby("point").k50.median(), "lk": s.groupby("point").k50.agg(lambda v: np.log10(v).mean()),
                      "n_act": s.groupby("point").n_act.mean()})
    m = pd.read_csv(CACHE / "metrics_points.csv").set_index("point")
    p = m[["rate_budget", "metabolic_cost", "wiring_cost"]].join(p)
    return p


def map_fig(p, col, cmap, norm, title, cb_label, ticks, fmt, levels=None):
    x, y = np.log10(p.metabolic_cost), np.log10(p.wiring_cost)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    sc = front_panel(ax, x, y, p[col], cmap, norm, s=34, xlim=XLIM, ylim=YLIM,
                     levels=levels if levels is not None else
                     np.geomspace(norm.vmin, norm.vmax, 15) if isinstance(norm, LogNorm) else None)
    ax.set_xlim(*XLIM); ax.set_ylim(*YLIM)
    ax.set_title(title, fontsize=13, pad=6)
    cost_arrows(ax, scale=0.85, short=True)
    cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.04, ticks=ticks)
    cb.ax.set_yticklabels([fmt(t) for t in ticks])
    cb.ax.minorticks_off()
    cb.set_label(cb_label, fontsize=11)
    cb.ax.tick_params(labelsize=10)
    cb.outline.set_visible(False)
    return fig


def main():
    if FRONT != "f66":
        raise SystemExit("k50 caches exist for CMC_FRONT=f66 only")
    n = networks()
    p = points(n)
    b = n[(n.point != "control") & n.feas]
    print(f"networks {len(n)}; feasible budgeted {len(b)}, memory separable {b.sep.sum()} ({b.sep.mean():.2f}); "
          f"k50 {b[b.sep].k50.min():.0f}-{b[b.sep].k50.max():.0f}, median {b[b.sep].k50.median():.0f}")
    print("no feasible seed:", list(p.index[p.n_feas.isna()]), "| feasible, never separable:",
          list(p.index[(p.n_feas > 0) & p.med_k50.isna()]))

    f1 = map_fig(p, "med_k50", K50_CMAP, K50_NORM, "memory group size", "neurons (median over seeds)",
                 K50_TICKS, lambda t: f"{t:g}")
    save(f1, "k50_mem_k50", run=RUN)
    f2 = map_fig(p, "n_sep", SEP_CMAP, SEP_NORM, "memory separable", "seeds (of 5)",
                 list(range(6)), lambda t: f"{t:g}", levels=np.arange(-0.5, 6))
    save(f2, "k50_mem_sep", run=RUN)

    q = p[(p.index != "control") & (p.n_act > MIN_ACTIVE) & p.lk.notna()]
    allp = p[(p.index != "control") & p.lk.notna()]
    r, pv = spearmanr(q.lk, np.log10(q.rate_budget))
    r_all = spearmanr(allp.lk, np.log10(allp.rate_budget))[0]
    r_act = spearmanr(allp.lk, allp.n_act)[0]
    print(f"rate trend: all {len(allp)} points rho {r_all:+.2f}; > {MIN_ACTIVE} active: {len(q)} points rho {r:+.2f} "
          f"(p {pv:.1g}), mean k50 {10 ** q.lk.min():.0f}-{10 ** q.lk.max():.0f}; rho with active neurons {r_act:+.2f}")
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.scatter(np.log10(q.rate_budget), q.lk, s=34, color="0.3", edgecolors="none", alpha=0.85, zorder=2)
    xx = np.log10(q.rate_budget)
    a, c = np.polyfit(xx, q.lk, 1)
    xs = np.array([xx.min(), xx.max()])
    ax.plot(xs, c + a * xs, color="0.55", lw=1.2, ls="--", zorder=1)
    ax.set_box_aspect(1)
    ax.set_title("group size vs rate budget", fontsize=13, pad=6)
    ax.text(0.04, 0.96, rf"$\rho = {r:+.2f}$", transform=ax.transAxes, ha="left", va="top", fontsize=13)
    ax.text(0.96, 0.04, f"{len(q)} points,\n> {MIN_ACTIVE} active neurons", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=10, color="0.4")
    ax.set_xlim(xx.min() - 0.08, xx.max() + 0.08)
    cost_arrows(ax, xlab="rate budget", scale=0.85, y=False)
    yt = [5, 10, 20, 40]
    ax.set_ylim(np.log10(4.2), np.log10(52))
    ax.set_yticks(np.log10(yt)); ax.set_yticklabels([str(t) for t in yt]); ax.tick_params(axis="y", labelsize=10)
    ax.set_ylabel("group size, mean of seeds", fontsize=11)
    save(fig, "k50_mem_rate", run=RUN)


if __name__ == "__main__":
    main()
