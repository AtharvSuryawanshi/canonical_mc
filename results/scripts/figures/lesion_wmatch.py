"""Is the cross-family lesion damage under a synaptic budget sharing, or just sparse wiring? (slide after "Lesion matrices
across the front"). E groups of 10, mean-clamped; damage = max(0, -accuracy change), in % points.

Three lesions per task (front_all.py parts lesion and lesionw):
  task-picked     top 10 E by task variance on the task (les_E10_D)
  random          20 groups of 10 random active E (les_E10_R), not tied to a task
  weight-matched  per task, 10 active E with the same outgoing synaptic weight as the task-picked ones, not picked by task
                  (lesw_E10_W)
Damage to other families: task-picked and weight-matched, the tested tasks outside the picked task's family, mean over
the 20 tasks; random, all tested tasks. Point = mean over its networks (5 on the L2 front, 3 on the L1 front).
Left: the 15 points with the highest and the 15 with the lowest synaptic cost. Right: task-picked minus weight-matched
damage to other families over the front.

    python lesion_wmatch.py     (from results/scripts/figures) -> presentation/html/assets/lesion_wmatch_front.svg
    CMC_THEME=dark python lesion_wmatch.py                 -> ..._dark.svg
    CMC_FRONT=l1 python lesion_wmatch.py                   -> ..._l1.svg (results/cache/front_all_l1/)
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from scipy.stats import spearmanr

from front_map_style import CACHE, FRONT, RUN, XLIM, XTICKS, YLIM, YTICKS, front_panel
from lesion_taskgroups import FAMILY
from talk_style import E_COL, save

N_END = 15                                                  # points at each end of the synaptic-cost axis
FAM = np.array([f for f, ts in FAMILY.items() for _ in ts])  # the caches' task order (lesion_taskgroups.FAMILY)
COLS = (("task-picked", E_COL), ("random", "#b0b0b0"), ("weight-matched", "#6e6e73"))


def other_family(M):
    """Mean damage on the tasks outside row a's family, mean over rows (M: picked-on task x tested task)."""
    return np.mean([M[a][FAM != FAM[a]].mean() for a in range(len(FAM))])


def same_family(M):
    """Mean damage on the other tasks of row a's family (row a's own task excluded), mean over rows."""
    n = np.arange(len(FAM))
    return np.mean([M[a][(FAM == FAM[a]) & (n != a)].mean() for a in n])


def load():
    """Per front point (mean over its networks), % points: damage to other families of the task-picked (`picked`),
    random (`random`, all tested tasks) and weight-matched (`matched`) groups; the same for the other tasks of the
    picked task's family (`in_picked`, `in_matched`); `excess` = picked - matched, `in_excess` = in_picked - in_matched;
    x, y = log10 rate and synaptic cost."""
    p = pd.read_csv(CACHE / "metrics_points.csv")[["run", "point", "metabolic_cost", "wiring_cost"]].copy()
    rows = []
    for r in p.itertuples():
        v = []
        for f in sorted((CACHE / r.run).glob(f"{r.point}_s*_lesionw.json")):
            dl = json.loads(f.with_name(f.name.replace("_lesionw", "_lesion")).read_text())
            dw = json.loads(f.read_text())
            T = np.clip(-np.array(dl["les_E10_D"]), 0, None)
            R = np.clip(-np.array(dl["les_E10_R"]), 0, None)
            W = np.clip(-np.array(dw["lesw_E10_W"]), 0, None)
            v.append((other_family(T), R.mean(), other_family(W), same_family(T), same_family(W)))
        rows.append(100 * np.mean(v, 0))
    p[["picked", "random", "matched", "in_picked", "in_matched"]] = np.array(rows)
    p["excess"], p["in_excess"] = p.picked - p.matched, p.in_picked - p.in_matched
    p["x"], p["y"] = np.log10(p.metabolic_cost), np.log10(p.wiring_cost)
    return p


def main():
    p = load()
    q = p.sort_values("wiring_cost")
    ends = (("dense synapses", q.tail(N_END)), ("sparse synapses", q.head(N_END)))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.1), gridspec_kw=dict(width_ratios=(1.05, 1), wspace=0.42))

    # ---- left: damage to other families, three lesions, at the two ends of the synaptic-cost axis
    rng = np.random.default_rng(0)
    bw = 0.26
    for g, (name, d) in enumerate(ends):
        for k, (col, (lab, c)) in enumerate(zip(("picked", "random", "matched"), COLS)):
            xc = g + (k - 1) * bw
            a.bar(xc, d[col].mean(), bw * 0.9, color=c, label=lab if g == 0 else None, zorder=1)
            a.scatter(xc + rng.uniform(-0.07, 0.07, len(d)), d[col], s=5, color="#1d1d1f", alpha=0.45, lw=0, zorder=2)
        top = d[["picked", "matched"]].mean()
        a.annotate("", xy=(g - bw, top.matched), xytext=(g - bw, top.picked),
                   arrowprops=dict(arrowstyle="<->", color="#1d1d1f", lw=0.8, shrinkA=0, shrinkB=0))
        a.text(g - bw - 0.17, (top.picked + top.matched) / 2, f"+{top.picked - top.matched:.1f}", ha="right",
               va="center", fontsize=8, color="#1d1d1f")
        print(f"{name}: picked {top.picked:.1f}, random {d.random.mean():.1f}, matched {top.matched:.1f} % points")
    a.set_xticks([0, 1])
    a.set_xticklabels([f"dense synapses\n({N_END} points, highest\nsynaptic cost)",
                       f"sparse synapses\n({N_END} points, lowest\nsynaptic cost)"], fontsize=7.5)
    a.set_xlim(-0.75, 1.5)
    a.set_ylabel("damage to other families\n(accuracy loss, % points)", fontsize=8)
    a.tick_params(labelsize=7)
    a.spines[["top", "right"]].set_visible(False)
    a.legend(fontsize=7.5, frameon=False, loc="upper left", handlelength=1.2)
    a.set_title("which 10 E neurons are clamped", fontsize=9, pad=3)

    # ---- right: task-picked minus weight-matched, over the front
    vmax = {"l2": 10, "l1": 15}[FRONT]                     # L1 excess reaches 14.8
    norm = Normalize(0, vmax)
    sc = front_panel(b, p.x, p.y, p.excess, "Reds", norm, s=22, xlim=XLIM, ylim=YLIM,
                     levels=np.linspace(0, vmax, 11))
    b.set_xlim(*XLIM)
    b.set_ylim(*YLIM)
    b.set_xticks(XTICKS)
    b.set_yticks(YTICKS)
    b.tick_params(labelsize=7)
    b.set_xlabel("rate cost (log$_{10}$)", fontsize=8)
    b.set_ylabel("synaptic cost (log$_{10}$)", fontsize=8)
    b.set_title("task-picked minus weight-matched", fontsize=9, pad=3)
    cb = fig.colorbar(sc, ax=b, fraction=0.046, pad=0.03)
    cb.set_label("extra damage to other families\n(% points)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_visible(False)
    print(f"excess: median {p.excess.median():.1f}, range {p.excess.min():.1f}-{p.excess.max():.1f}, > 0 at "
          f"{(p.excess > 0).sum()}/{len(p)}; Spearman log syn {spearmanr(p.excess, p.y)[0]:+.2f}, "
          f"log rate {spearmanr(p.excess, p.x)[0]:+.2f}")
    save(fig, "lesion_wmatch", run=RUN)


if __name__ == "__main__":
    main()
