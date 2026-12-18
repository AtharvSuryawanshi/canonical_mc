"""Top view of the L1-rate-cost front (rate cost = mean rate instead of mean squared rate), next to the L2 front.

L1: the three NSGA-III searches `runs/moo/dale_all_nsga3_budget_p24g4_fanin_150k_yang_l1_ms{1,2,3}` (LRZ, pop 24 x 4
generations each, training seed 0, metrics only), pooled. L2: the five searches of slide 12 (`front_yang.SEARCHES`).
Same style as slide 13 (`front_yang.top`): worst-task accuracy fitted over every network (thin-plate, smoothing 1.0)
filling the box, thick line = 0.6 (feasibility edge), thin lines 0.9 / 0.95, crosses = networks that fail a task
(coloured by worst-task accuracy), dots = feasible networks, rings = pooled Pareto front (feasible networks only).
The two rate axes are different quantities (L1: mean rate; L2: mean squared rate), so x values are not comparable
between the panels; the synaptic axes are the same quantity.

    python fig_front_l1.py     (from results/scripts/figures) -> presentation/html/assets/front_l1_vs_l2.svg (slide "The front
                               from above"); CMC_THEME=dark: the _dark twin

`python fig_front_l1.py single` -> assets/front_l1_top.svg (slide "The front from above", L1 only, since 2026-12-11).
Since 2026-12-15 `single` shows Filippo's L1 search (`L1_FIL`: one NSGA-III search, pop 48 x 6 generations, 288
networks, lab cluster, training seed 0, metrics only; its 66 front points retrained with 5 seeds are
`runs/moo_zoom/dale_all_front66_ratel1_fanin_150k_yang_seeds0to4`). `main` and `zoom` still use the 3 LRZ searches.

`python fig_front_l1.py zoom` -> assets/front_l1_seeds.svg (slide "The L1 front, 3 seeds per point"): the 69 pooled-front points retrained with 3 seeds
(`runs/moo_zoom/dale_all_l1front_fanin_150k_yang_3seed`, batched, like the searches), each at its 3-seed mean cost,
on the search fit (left panel: colour = 3-seed mean worst-task accuracy, marker = feasible seeds; right: seed std).

`python fig_front_l1.py front66` -> assets/front66_top.svg: Filippo's 66 front points x 5 seeds at 5-seed mean cost, coloured by
the number of seeds (0-5) that do every task, on the 0.6 contour of his search fit; same axes and size as `single`.
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cmc.front import FEASIBLE_MIN_TASK_ACC, pareto_mask
from front_yang import load_front, surface
from talk_style import REPO, cost_arrows, save

L1_ZOOM = REPO / "runs/moo_zoom/dale_all_l1front_fanin_150k_yang_3seed"
L1_RUNS = sorted(glob.glob(str(REPO / "runs/moo/dale_all_nsga3_budget_p24g4_fanin_150k_yang_l1_ms*")))
L1_FIL = REPO / "runs/moo/dale_all_nsga3_budget_p48g6_150k_fanin_yang_ratel1"


def load_l1(which="lrz"):
    """which = "lrz": the 3 LRZ searches pooled (pop 24 x 4 each); "fil": Filippo's search (pop 48 x 6)."""
    runs = [str(L1_FIL)] if which == "fil" else L1_RUNS
    d = pd.concat([pd.read_csv(f"{r}/runs.csv").assign(run=r[-3:]) for r in runs], ignore_index=True)
    d["x"], d["y"], d["z"] = np.log10(d.metabolic_cost), np.log10(d.wiring_cost), d.min_task_acc
    d["feasible"] = d.z >= FEASIBLE_MIN_TASK_ACC
    d["pareto"] = False
    d.loc[d.feasible, "pareto"] = pareto_mask(d.loc[d.feasible, ["z", "x", "y"]].to_numpy(),
                                              maximize=(True, False, False))
    return d


def panel(ax, d, title, xlabel):
    xl, yl = (d.x.min() - 0.1, d.x.max() + 0.1), (d.y.min() - 0.1, d.y.max() + 0.1)   # same margin on every side
    xx, yy, zz = surface(d, box=(xl, yl))
    ax.set_box_aspect(1)
    cf = ax.contourf(xx, yy, zz, levels=np.arange(0.0, 1.0001, 0.05), cmap="RdYlGn", vmin=0, vmax=1, zorder=0)
    ax.contour(xx, yy, zz, levels=[0.9, 0.95], colors="0.2", linewidths=0.6, zorder=1)
    ax.contour(xx, yy, zz, levels=[FEASIBLE_MIN_TASK_ACC], colors="0.05", linewidths=1.8, zorder=1)
    inf, rest, par = d[~d.feasible], d[d.feasible & ~d.pareto], d[d.pareto]
    ax.scatter(inf.x, inf.y, marker="x", s=16, color="0.1", linewidths=1.9, zorder=2)
    ax.scatter(inf.x, inf.y, marker="x", s=14, c=inf.z, cmap="RdYlGn", vmin=0, vmax=1, linewidths=0.9, zorder=2)
    ax.scatter(rest.x, rest.y, s=3, color="0.15", edgecolors="none", alpha=0.28, zorder=2)
    ax.scatter(par.x, par.y, s=10, facecolors="none", edgecolors="0.1", linewidths=0.5, alpha=0.75, zorder=3)
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    ax.set_xticks([t for t in (-3.0, -2.5, -2.0, -1.5, -1.0, -0.5) if xl[0] <= t <= xl[1]])
    ax.set_yticks([-2.5, -2.0, -1.5])
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel("synaptic cost (log$_{10}$)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.set_title(f"{title}: {len(d)} networks\n{int(d.feasible.sum())} feasible, {int(d.pareto.sum())} on the front",
                 fontsize=9)
    return cf


def main():
    l1, l2 = load_l1(), load_front()
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6), gridspec_kw=dict(wspace=0.35))
    panel(axes[0], l1, "L1 rate cost", "rate cost: mean rate (log$_{10}$)")
    cf = panel(axes[1], l2, "L2 rate cost", "rate cost: mean squared rate (log$_{10}$)")
    h = [plt.Line2D([], [], marker="x", ls="", color=plt.get_cmap("RdYlGn")(0.25), ms=4, mew=0.9),
         plt.Line2D([], [], marker="o", ls="", color="0.15", alpha=0.4, ms=2.5),
         plt.Line2D([], [], marker="o", ls="", mfc="none", mec="0.1", ms=4, mew=0.6),
         plt.Line2D([], [], color="0.05", lw=1.8)]
    fig.legend(h, ["fails a task", "network", "on the front", "worst-task accuracy 0.6"], loc="upper center", ncol=4,
               fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 1.04))
    cb = fig.colorbar(cf, ax=axes, ticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0], fraction=0.025, pad=0.02)
    cb.set_label("worst-task accuracy", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    cb.outline.set_visible(False)
    save(fig, "front_l1_vs_l2")


def single():
    """L1 front only, one large panel -> assets/front_l1_top.svg (slide "The front from above"): Filippo's search."""
    l1 = load_l1("fil")
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    cf = panel(ax, l1, "L1 rate cost", "rate cost: mean rate (log$_{10}$)")
    ax.set_title(f"{len(l1)} networks: {int(l1.feasible.sum())} feasible, {int(l1.pareto.sum())} on the front",
                 fontsize=14)
    cost_arrows(ax)
    h = [plt.Line2D([], [], marker="x", ls="", color=plt.get_cmap("RdYlGn")(0.25), ms=5, mew=1.0),
         plt.Line2D([], [], marker="o", ls="", color="0.15", alpha=0.4, ms=3),
         plt.Line2D([], [], marker="o", ls="", mfc="none", mec="0.1", ms=5, mew=0.7),
         plt.Line2D([], [], color="0.05", lw=1.8)]
    fig.legend(h, ["fails a task", "network", "on the front", "worst-task accuracy 0.6"], loc="upper center", ncol=2,
               fontsize=11, frameon=False, bbox_to_anchor=(0.5, 1.10))
    cb = fig.colorbar(cf, ax=ax, ticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0], fraction=0.046, pad=0.03)
    cb.set_label("worst-task accuracy", fontsize=13)
    cb.ax.tick_params(labelsize=12)
    cb.outline.set_visible(False)
    save(fig, "front_l1_top")


def zoom():
    z = pd.read_csv(L1_ZOOM / "runs.csv")
    z = z[z.point != "control"]
    z["x"], z["y"], z["ok"] = np.log10(z.metabolic_cost), np.log10(z.wiring_cost), z.min_task_acc >= FEASIBLE_MIN_TASK_ACC
    g = z.groupby("point").agg(x=("x", "mean"), y=("y", "mean"), acc=("min_task_acc", "mean"),
                               sd=("min_task_acc", "std"), nok=("ok", "sum"), n=("ok", "size"))
    s = load_l1()
    xx, yy, zz = surface(s, box=((s.x.min() - 0.2, s.x.max() + 0.2), (s.y.min() - 0.1, s.y.max() + 0.12)))
    xl, yl = (g.x.min() - 0.3, g.x.max() + 0.15), (g.y.min() - 0.12, g.y.max() + 0.1)
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.9), gridspec_kw=dict(wspace=0.45))
    mk = {3: ("o", "3/3 seeds feasible"), 2: ("s", "2/3"), 1: ("^", "1/3"), 0: ("X", "0/3")}
    for ax in axes:
        ax.set_box_aspect(1)
        ax.contour(xx, yy, zz, levels=[FEASIBLE_MIN_TASK_ACC], colors="0.05", linewidths=1.6, zorder=1)
        ax.set_xlim(*xl)
        ax.set_ylim(*yl)
        ax.set_xlabel("rate cost: mean rate (log$_{10}$)", fontsize=9)
        ax.set_ylabel("synaptic cost (log$_{10}$)", fontsize=9)
        ax.tick_params(labelsize=8)
    a, b = axes
    a.contourf(xx, yy, zz, levels=np.arange(0.0, 1.0001, 0.05), cmap="RdYlGn", vmin=0, vmax=1, alpha=0.35, zorder=0)
    for k, (m, lab) in mk.items():
        q = g[g.nok == k]
        if len(q):
            sc = a.scatter(q.x, q.y, marker=m, s=34, c=q.acc, cmap="RdYlGn", vmin=0, vmax=1, edgecolors="0.1",
                           linewidths=0.7, zorder=3, label=f"{lab} ({len(q)})")
    leg = fig.legend(fontsize=7.5, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.99),
                     handletextpad=0.2)
    for h in leg.legend_handles:
        h.set_facecolor("0.85")
    cb = fig.colorbar(sc, ax=a, ticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0], fraction=0.046, pad=0.03)
    cb.set_label("worst-task accuracy, 3-seed mean", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_visible(False)
    a.set_title(f"L1 front, {len(g)} points x 3 seeds\n{int(z.ok.sum())}/{len(z)} networks feasible", fontsize=9)
    sb = b.scatter(g.x, g.y, s=34, c=g.sd, cmap="magma_r", vmin=0, vmax=0.2, edgecolors="0.1", linewidths=0.7,
                   zorder=3)
    cb = fig.colorbar(sb, ax=b, fraction=0.046, pad=0.03, extend="max")
    cb.set_label("seed std of worst-task accuracy", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_visible(False)
    b.set_title(f"seed spread (median {g.sd.median():.3f})", fontsize=9)
    save(fig, "front_l1_seeds")


def front66():
    """66 front points of Filippo's search x 5 seeds -> assets/front66_top.svg; same axes and size as single().
    Colour = number of seeds (0-5) that do every task; thick line = 0.6 contour of the search fit."""
    from matplotlib.colors import BoundaryNorm, ListedColormap
    z = pd.read_csv(REPO / "runs/moo_zoom/dale_all_front66_ratel1_fanin_150k_yang_seeds0to4/runs.csv")
    z = z[z.point != "control"]
    z["x"], z["y"], z["ok"] = np.log10(z.metabolic_cost), np.log10(z.wiring_cost), z.min_task_acc >= FEASIBLE_MIN_TASK_ACC
    g = z.groupby("point").agg(x=("x", "mean"), y=("y", "mean"), acc=("min_task_acc", "mean"), nok=("ok", "sum"))
    s = load_l1("fil")
    xl, yl = (s.x.min() - 0.1, s.x.max() + 0.1), (s.y.min() - 0.1, s.y.max() + 0.1)
    xx, yy, zz = surface(s, box=(xl, yl))
    print(f"{len(g)} points, {len(z)} networks, {int(z.ok.sum())} do every task; nok counts:",
          g.nok.value_counts().sort_index(ascending=False).to_dict())
    cmap = ListedColormap(plt.get_cmap("RdYlGn")(np.linspace(0.0, 1.0, 6)))   # 0/5 red ... 5/5 green
    norm = BoundaryNorm(np.arange(-0.5, 6.0, 1.0), cmap.N)
    # stage 1: axes + 0.6 line + colour bar; 2: points in ink grey; 3: points coloured. Same layout -> overlay exactly
    for stage, name in ((1, "front66_top_s1"), (2, "front66_top_s2"), (3, "front66_top")):
        fig, ax = plt.subplots(figsize=(5.6, 4.6))
        ax.set_box_aspect(1)
        ax.contour(xx, yy, zz, levels=[FEASIBLE_MIN_TASK_ACC], colors="0.05", linewidths=1.8, zorder=1)
        if stage == 2:
            ax.scatter(g.x, g.y, marker="o", s=46, color="0.1", edgecolors="0.1", linewidths=0.8, zorder=3)
        elif stage == 3:
            ax.scatter(g.x, g.y, marker="o", s=46, c=g.nok, cmap=cmap, norm=norm, edgecolors="0.1", linewidths=0.8,
                       zorder=3)
        ax.set_xlim(*xl)
        ax.set_ylim(*yl)
        cost_arrows(ax)
        ax.set_title(f"{len(g)} front points \u00d7 5 seeds", fontsize=14)
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, ticks=range(6), fraction=0.046,
                          pad=0.03)
        cb.ax.set_yticklabels([f"{k}/5" for k in range(6)])
        cb.set_label("seeds that do every task", fontsize=13)
        cb.ax.tick_params(labelsize=12)
        cb.outline.set_visible(False)
        save(fig, name)


if __name__ == "__main__":
    import sys
    {"zoom": zoom, "single": single, "front66": front66}.get((sys.argv[1:] or [""])[0], main)()
