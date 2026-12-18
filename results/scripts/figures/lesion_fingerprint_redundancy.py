"""A wiring budget removes redundancy (slide "A wiring budget removes redundancy: single neurons become necessary").

From the fingerprint files of lesion_fingerprint.py (<CACHE>/<run>/<point>_s<seed>_fingerprint.npz), no simulation.
Every active neuron was mean-clamped ALONE (rate held at the trial-mean time course) on paired noise-free trials
(10 eval seeds x 64 trials per task). Damage of neuron j on task t, in % points, positive part (as in
lesion_fingerprint_front_map.py):
    d[j, t] = max(0, acc0.mean over eval seeds [t] - acc[j, t])
A neuron's damage = sum over the 20 tasks. Per network: median over its active E (I) neurons, and the sum over them
("summed damage"). Per front point: mean over its seeds (3; front66: 5, the unconstrained network 3).

Left: the fingerprints themselves (tasks x active neurons, sorted by damage), control and f10 (both budgets tight),
seed 0, one colour scale, one column per neuron in both networks (so width = number of active neurons).
Right top: per-neuron damage vs synaptic cost, E and I (I hollow where a point has < MIN_ACTIVE active I).
Right bottom: share of the summed single-neuron damage carried by I.

    CMC_FRONT=l1 python lesion_fingerprint_redundancy.py   (from results/scripts/figures) -> presentation/html/assets/lesion_fp_redundancy.svg
    CMC_FRONT=f66 python lesion_fingerprint_redundancy.py  -> lesion_fp_redundancy_f66.svg (example g4_06 instead of f10)
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.stats import spearmanr

from front_map_style import CACHE, FRONT
from talk_style import E_COL, I_COL, save
from cmc.task import rule_name

CLIP = 10.0                       # % points, top of the heatmap colour scale
MIN_ACTIVE = 5
# example networks, seed 0: (run, point, label). front66 (CMC_FRONT=f66, since 2026-12-16): g4_06, the point closest to
# f10 in both budgets (rate 0.024 vs 0.016, synaptic 0.0028 vs 0.0028; seed 0 does every task, 97 active neurons)
TIGHT = {"l1": ("l1front", "f10"), "f66": ("front66", "g4_06")}[FRONT]
EXAMPLES = (("l1front", "control", "control"), (*TIGHT, f"both budgets tight ({TIGHT[1]})"))


def load(f):
    d = np.load(f, allow_pickle=True)
    D = (100 * (d["acc0"].mean(1)[None] - d["acc"])).clip(0)
    isE = d["units"] < int(d["n_e"])
    return D, isE, [str(t) for t in d["tasks"]]


def per_network():
    rows = []
    for f in sorted(CACHE.glob("*/*_fingerprint.npz")):
        D, isE, _ = load(f)
        s = D.sum(1)
        r = dict(run=f.parent.name, point=f.name.split("_s")[0], seed=int(f.name.split("_s")[1].split("_")[0]))
        for pop, m in (("E", isE), ("I", ~isE)):
            r[f"n_{pop}"] = int(m.sum())
            r[f"med_{pop}"] = float(np.median(s[m])) if m.any() else np.nan
            r[f"sum_{pop}"] = float(s[m].sum())
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    d = per_network()
    p = pd.read_csv(CACHE / "metrics_points.csv")[["run", "point", "metabolic_cost", "wiring_cost"]]
    q = d.groupby(["run", "point"]).mean(numeric_only=True).reset_index().merge(p, on=["run", "point"])
    q["x"], q["y"] = np.log10(q.metabolic_cost), np.log10(q.wiring_cost)
    q["shareI"] = q.sum_I / (q.sum_E + q.sum_I)
    ctrl = q.point == "control"
    f = q[~ctrl]
    c = q[ctrl].iloc[0]

    fig = plt.figure(figsize=(13.5, 5.0))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.75, 1], height_ratios=[1.6, 1], wspace=0.22, hspace=0.42)

    # ---- left: fingerprints, tasks x neurons, one column per neuron in both networks
    nets = []
    for run, pt, _ in EXAMPLES:
        D, isE, tasks = load(CACHE / run / f"{pt}_s0_fingerprint.npz")
        blocks = []
        for m in (isE, ~isE):
            B = D[m]
            blocks.append(B[np.argsort(-B.sum(1), kind="stable")].T)
        nets.append((blocks, tasks))
    width = max(sum(b.shape[1] for b in bl) for bl, _ in nets)
    sub = gs[:, 0].subgridspec(2, 1, hspace=0.32)
    for k, ((blocks, tasks), (_, pt, label)) in enumerate(zip(nets, EXAMPLES)):
        ax = fig.add_subplot(sub[k])
        gap = 3
        x0 = 0
        for B, col, pop in zip(blocks, (E_COL, I_COL), ("E", "I")):
            n = B.shape[1]
            im = ax.imshow(B, cmap="Purples", vmin=0, vmax=CLIP, aspect="auto", interpolation="nearest",
                           extent=(x0 - 0.5, x0 + n - 0.5, len(tasks) - 0.5, -0.5))
            ax.plot([x0 - 0.5, x0 + n - 0.5], [-1.3, -1.3], color=col, lw=3, solid_capstyle="butt", clip_on=False)
            ax.text(x0 + n / 2 - 0.5, -2.2, f"{n} {pop}", color=col, ha="center", va="bottom", fontsize=9,
                    fontweight="bold")
            x0 += n + gap
        ax.set_xlim(-0.5, width + gap - 0.5)
        ax.set_ylim(len(tasks) - 0.5, -0.5)
        ax.set_yticks(range(len(tasks)))
        ax.set_yticklabels([rule_name.get(t, t) for t in tasks], fontsize=7)
        ax.set_xticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(label, fontsize=10, loc="left", pad=24)
        if k == 1:
            ax.set_xlabel("active neurons, sorted by damage (one column each)", fontsize=8.5, loc="left")
    cax = ax.inset_axes([0.62, 0.05, 0.022, 0.9])
    cb = fig.colorbar(im, cax=cax, orientation="vertical", ticks=[0, 5, 10])
    cb.set_ticklabels(["0", "5", "≥ 10"])
    cb.set_label("accuracy lost\non the task\n(% points)", fontsize=8.5, rotation=0, ha="left", va="center")
    cb.ax.tick_params(labelsize=8)
    cb.outline.set_visible(False)

    # ---- right top: per-neuron damage vs synaptic cost
    ax = fig.add_subplot(gs[0, 1])
    okI = (f.n_I >= MIN_ACTIVE).to_numpy()
    ax.scatter(f.y, f.med_E, s=22, color=E_COL, alpha=0.85, lw=0, label="E")
    ax.scatter(f.y[okI], f.med_I[okI], s=22, color=I_COL, alpha=0.85, lw=0, label="I")
    ax.scatter(f.y[~okI], f.med_I[~okI], s=22, facecolor="none", edgecolor=I_COL, lw=0.9)
    for pop, col in (("E", E_COL), ("I", I_COL)):
        ax.scatter([c.y], [c[f"med_{pop}"]], marker="D", s=46, color=col, edgecolor="black", lw=0.8, zorder=5)
    ax.set_yscale("log")
    ax.set_ylabel("damage per neuron\n(median, % points over 20 tasks)", fontsize=8.5)
    ax.tick_params(labelsize=8)
    ax.set_xticklabels([])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    rw, rr = spearmanr(f.med_E, f.y)[0], spearmanr(f.med_E, f.x)[0]
    ax.text(0.0, 1.16, f"E: ρ synaptic {rw:+.2f}, ρ rate {rr:+.2f}", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=9, color=E_COL)
    rwI, rrI = spearmanr(f.med_I[okI], f.y[okI])[0], spearmanr(f.med_I[okI], f.x[okI])[0]
    ax.text(0.0, 1.03, f"I: ρ synaptic {rwI:+.2f}, ρ rate {rrI:+.2f}", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=9, color=I_COL)
    ax.text(0.98, 0.03, "◆ control", transform=ax.transAxes, fontsize=8.5, va="bottom", ha="right")
    ax.invert_xaxis()
    xl = ax.get_xlim()

    # ---- right bottom: share of summed damage carried by I
    ax2 = fig.add_subplot(gs[1, 1])
    ax2.scatter(f.y, 100 * f.shareI, s=18, color=I_COL, alpha=0.85, lw=0)
    ax2.scatter([c.y], [100 * c.shareI], marker="D", s=40, color=I_COL, edgecolor="black", lw=0.8, zorder=5)
    ax2.axhline(50, color="0.6", lw=0.8, ls="--", zorder=0)
    ax2.set_ylim(0, 100)
    ax2.set_yticks([0, 50, 100])
    ax2.set_xlim(xl)
    ax2.set_ylabel("I share of summed\ndamage (%)", fontsize=8.5)
    ax2.set_xlabel("synaptic cost (log$_{10}$)  →  fewer synapses", fontsize=8.5)
    ax2.tick_params(labelsize=8)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)

    # ---- text summary
    f3 = f.assign(t=pd.qcut(f.y, 3, labels=["tight", "mid", "loose"]))
    print(f3.groupby("t", observed=True)[["n_E", "med_E", "sum_E", "n_I", "med_I", "sum_I", "shareI"]].median().round(2))
    print(f"control: n_E {c.n_E:.0f} med_E {c.med_E:.2f} sum_E {c.sum_E:.0f} | n_I {c.n_I:.0f} med_I {c.med_I:.2f} "
          f"sum_I {c.sum_I:.0f} | share I {100 * c.shareI:.0f}%")
    for col in ("med_E", "sum_E", "med_I", "sum_I", "shareI", "n_E"):
        print(f"{col:7s} Spearman log syn {spearmanr(f[col], f.y)[0]:+.2f}, log rate {spearmanr(f[col], f.x)[0]:+.2f}")
    print(f"I hollow (< {MIN_ACTIVE} active I): {(~okI).sum()} points")
    s10 = q[q.point == TIGHT[1]].iloc[0]
    print(f"{TIGHT[1]}: n_E {s10.n_E:.0f} med_E {s10.med_E:.2f} n_I {s10.n_I:.0f} med_I {s10.med_I:.2f} share I {100 * s10.shareI:.0f}%")
    save(fig, "lesion_fp_redundancy", run="f66" if FRONT == "f66" else None)


if __name__ == "__main__":
    main()
