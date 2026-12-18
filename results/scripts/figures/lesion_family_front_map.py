"""Lesion damage by task family across the front (main slide "Lesion damage is largest within the family, but leaks",
2026-12-16; replaces the shared-unit slide, lesion_units_col_front_map.py). Absolute loss only, no simulation: reads the
cached lesion matrices of front_all.py part lesion (<CACHE>/<run>/<point>_s<seed>_lesion.json).

Two group types, both mean-clamped (rate held at its trial-mean time course): E groups of 10 (top 10 of 204 E by task
variance on the clamped task, "E10") and I groups of 2 (top 2 of 52 I, "I2"). Per network, with D[a, t] =
max(0, -accuracy change) on tested task t when task a's group is clamped, in % points, and the Yang et al. (2019)
families (lesion_taskgroups.FAMILY: Go, Anti, DM, Dly DM, Matching):
  same   = mean over clamped tasks a of the mean of D[a, t] over the other tasks t of a's family (t != a)
  other  = mean over a of the mean of D[a, t] over the tasks t of the other four families
  rand   = mean loss with the 20 random groups of the same size and population (random active neurons), all tasks
Point = mean over its networks (5 seeds; unconstrained 3). In the I row's random-group map, points with fewer than
MIN_ACTIVE_I active I (metrics_points.csv n_active_I) are grey x: the random groups of 2 then repeat the top 2.

    CMC_FRONT=f66 python lesion_family_front_map.py      (from results/scripts/figures)
        -> presentation/html/assets/lesion_fam_<E|I>_<same|other|rand>[_y]_f66.svg (_y: with the C_syn arrow, first
           panel of each row) and lesion_fam_cbar_f66.svg; styled as triads_front_map.py's panels (.trimap CSS).
           CMC_THEME=dark for the _dark twins. Prints the numbers used on the slide and in its notes.

Specific mode (2026-12-16, the main slide since then; the absolute maps above stay on disk):
    CMC_FRONT=f66 python lesion_family_front_map.py --specific
        -> lesion_spec_<E|I>_<same|other>[_y]_f66.svg and lesion_spec_cbar_<E|I>_f66.svg (2 x 2: E / I groups x rest of
           the family / other families). Specific loss S[a, t] = D[a, t] - mean over the 20 random groups g of
           R[g, t] (R = max(0, -change) with random group g clamped, % points): the top group's loss on tested task t
           above what a random group of the same size and population costs on t. same / other as above, on S. I row:
           points with fewer than MIN_ACTIVE_I_SPEC active I (5-seed mean) are drawn hollow (ring): their random pairs
           (drawn from 3-9 active I) often include the top neurons, so S is a lower bound there. Values clipped to
           [0, SPEC_NORMS.vmax] (one I point, g0_41, has other = -0.4: no specific loss).

Difference mode (2026-12-16, main slide since then; the 2 x 2 specific maps moved to the appendix):
    CMC_FRONT=f66 python lesion_family_front_map.py --diff
        -> lesion_diff_<E|I>_y_f66.svg and lesion_diff_cbar_<E|I>_f66.svg (1 x 2: E / I groups). Per network
           diff = ssame - sother (specific loss on the rest of the family minus on the other families, % points);
           point = mean over its networks. Hollow I points as in --specific. Clipped at 0 (I: g4_06, -0.17); no point above
           DIFF_NORMS.vmax (E max 11.9, I 5.6).
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import sys
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy.stats import spearmanr

from front_map_style import CACHE, RUN, XLIM, YLIM, front_panel
from lesion_taskgroups import FAMILY
from talk_style import cost_arrows, save
from triads_front_map import PANEL

SIZES = ("E10", "I2")
KINDS = ("same", "other", "rand")
MIN_ACTIVE_I = 20
NORMS = {"E10": Normalize(0, 30), "I2": Normalize(0, 15)}   # % points; white = no loss; I row has its own scale
TICKS = {"E10": [0, 10, 20, 30], "I2": [0, 5, 10, 15]}
SPEC_NORMS = {"E10": Normalize(0, 20), "I2": Normalize(0, 10)}     # specific loss, % points; clipped at the top
SPEC_TICKS = {"E10": [0, 5, 10, 15, 20], "I2": [0, 2.5, 5, 7.5, 10]}
MIN_ACTIVE_I_SPEC = 10
DIFF_NORMS = {"E10": Normalize(0, 12), "I2": Normalize(0, 6)}      # rest of the family - other families, % points
DIFF_TICKS = {"E10": [0, 3, 6, 9, 12], "I2": [0, 2, 4, 6]}
# white -> the deck's --loss red, as the matrices of lesion_anim.js / lesion_front_anim.js (dark twin: background -> red)
CMAP = LinearSegmentedColormap.from_list("loss", ["#ffffff", "#C62828"])


def per_network():
    fam = np.array([i for i, ts in enumerate(FAMILY.values()) for _ in ts])
    n = len(fam)
    idx = np.arange(n)
    rows = []
    for f in sorted(CACHE.glob("*/*_lesion.json")):
        d = json.loads(f.read_text())
        r = dict(run=f.parent.name, point=f.name.split("_s")[0], seed=int(f.name.split("_s")[1].split("_")[0]))
        for size in SIZES:
            D = 100 * np.clip(-np.array(d[f"les_{size}_D"]), 0, None)
            R = 100 * np.clip(-np.array(d[f"les_{size}_R"]), 0, None)
            r[f"{size}_own"] = float(np.diag(D).mean())
            r[f"{size}_same"] = float(np.mean([D[a][(fam == fam[a]) & (idx != a)].mean() for a in idx]))
            r[f"{size}_other"] = float(np.mean([D[a][fam != fam[a]].mean() for a in idx]))
            r[f"{size}_rand"] = float(R.mean())
            S = D - R.mean(0)[None, :]                     # specific: minus the random groups' loss on each tested task
            r[f"{size}_sown"] = float(np.diag(S).mean())
            r[f"{size}_ssame"] = float(np.mean([S[a][(fam == fam[a]) & (idx != a)].mean() for a in idx]))
            r[f"{size}_sother"] = float(np.mean([S[a][fam != fam[a]].mean() for a in idx]))
            r[f"{size}_diff"] = r[f"{size}_ssame"] - r[f"{size}_sother"]
            r[f"{size}_absdiff"] = r[f"{size}_same"] - r[f"{size}_other"]
            # share of the off-diagonal damage that lands outside the clamped task's family
            r[f"{size}_out"] = float(np.mean([D[a][fam != fam[a]].sum() / max(D[a][idx != a].sum(), 1e-12) for a in idx]))
        rows.append(r)
    return pd.DataFrame(rows)


def points(d):
    p = pd.read_csv(CACHE / "metrics_points.csv")[["run", "point", "metabolic_cost", "wiring_cost", "n_active_I"]]
    q = d.groupby(["run", "point"]).mean(numeric_only=True).reset_index().merge(p, on=["run", "point"])
    q["x"], q["y"] = np.log10(q.metabolic_cost), np.log10(q.wiring_cost)
    return q


def panel(q, size, kind, ylab):
    fig = plt.figure(figsize=(PANEL + 0.9, PANEL + 0.7))
    ax = fig.add_axes([0.6 / (PANEL + 0.9), 0.55 / (PANEL + 0.7), PANEL / (PANEL + 0.9), PANEL / (PANEL + 0.7)])
    ok = (q.n_active_I >= MIN_ACTIVE_I).to_numpy() if (size == "I2" and kind == "rand") else None
    norm = NORMS[size]
    front_panel(ax, q.x, q.y, q[f"{size}_{kind}"].clip(upper=norm.vmax), CMAP, norm, ok=ok, s=30, xlim=XLIM, ylim=YLIM,
                levels=np.linspace(norm.vmin, norm.vmax, 16))
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    cost_arrows(ax, scale=0.85, y=ylab, short=True)
    save(fig, f"lesion_fam_{size[0]}_{kind}{'_y' if ylab else ''}", run=RUN)


def colorbar(size):
    fig = plt.figure(figsize=(0.95, PANEL + 0.7))
    cax = fig.add_axes([0.1, 0.55 / (PANEL + 0.7), 0.14, PANEL / (PANEL + 0.7)])
    t = TICKS[size]
    cb = fig.colorbar(ScalarMappable(norm=NORMS[size], cmap=CMAP), cax=cax, ticks=t)
    cb.ax.set_yticklabels(["0"] + [f"−{v}" for v in t[1:-1]] + [f"≤ −{t[-1]}"], fontsize=11)
    cb.set_label("accuracy change (% points)", fontsize=12)
    cb.outline.set_visible(False)
    save(fig, "lesion_fam_cbar" + ("_I" if size == "I2" else ""), run=RUN)


def spec_panel(q, size, kind, ylab):
    fig = plt.figure(figsize=(PANEL + 0.9, PANEL + 0.7))
    ax = fig.add_axes([0.6 / (PANEL + 0.9), 0.55 / (PANEL + 0.7), PANEL / (PANEL + 0.9), PANEL / (PANEL + 0.7)])
    norm = SPEC_NORMS[size]
    v = q[f"{size}_s{kind}"].clip(norm.vmin, norm.vmax).to_numpy()
    front_panel(ax, q.x, q.y, v, CMAP, norm, s=30, xlim=XLIM, ylim=YLIM, levels=np.linspace(norm.vmin, norm.vmax, 16))
    if size == "I2":                               # few active I: random pairs often hold the top 2 -> lower bound
        h = (q.n_active_I < MIN_ACTIVE_I_SPEC).to_numpy()
        ax.scatter(q.x[h], q.y[h], s=30 * 0.3, facecolors="white", edgecolors="0.25", linewidths=0.35, zorder=3)
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    cost_arrows(ax, scale=0.85, y=ylab, short=True)
    save(fig, f"lesion_spec_{size[0]}_{kind}{'_y' if ylab else ''}", run=RUN)


def spec_colorbar(size):
    fig = plt.figure(figsize=(0.95, PANEL + 0.7))
    cax = fig.add_axes([0.1, 0.55 / (PANEL + 0.7), 0.14, PANEL / (PANEL + 0.7)])
    t = SPEC_TICKS[size]
    cb = fig.colorbar(ScalarMappable(norm=SPEC_NORMS[size], cmap=CMAP), cax=cax, ticks=t)
    cb.ax.set_yticklabels([f"{v:g}" for v in t[:-1]] + [f"≥ {t[-1]:g}"], fontsize=11)
    cb.set_label("specific loss (% points)", fontsize=12)
    cb.outline.set_visible(False)
    save(fig, f"lesion_spec_cbar_{size[0]}", run=RUN)


def spec_report(d, q):
    ctrl = q.point == "control"
    f, fn = q[~ctrl], d[d.point != "control"]
    print("specific loss = top group - random groups (per tested task); hollow I points:",
          list(f.point[f.n_active_I < MIN_ACTIVE_I_SPEC]))
    for size in SIZES:
        print(f"--- {size} specific (front points: median [10-90%] min/max; unconstrained; Spearman log rate / log syn)")
        for k in ("sown", "ssame", "sother"):
            c = f"{size}_{k}"
            v = f[c]
            print(f"{k:7s} {v.median():5.1f} [{v.quantile(.1):.1f}-{v.quantile(.9):.1f}] min {v.min():.2f} max "
                  f"{v.max():.1f}  unconstrained {q.loc[ctrl, c].mean():4.1f}  rho {spearmanr(v, f.x)[0]:+.2f} / "
                  f"{spearmanr(v, f.y)[0]:+.2f}")
        ratio = f[f"{size}_ssame"] / f[f"{size}_sother"].clip(lower=0.1)
        print(f"same/other: median {ratio.median():.2f} [{ratio.quantile(.1):.2f}-{ratio.quantile(.9):.2f}], same > other "
              f"at {(f[f'{size}_ssame'] > f[f'{size}_sother']).sum()}/{len(f)} points, "
              f"{(fn[f'{size}_ssame'] > fn[f'{size}_sother']).mean():.0%} of networks; rho {spearmanr(ratio, f.x)[0]:+.2f}"
              f" / {spearmanr(ratio, f.y)[0]:+.2f}; unconstrained "
              f"{(q.loc[ctrl, f'{size}_ssame'] / q.loc[ctrl, f'{size}_sother']).mean():.2f}")
        lo, hi = f.y <= f.y.quantile(1 / 3), f.y >= f.y.quantile(2 / 3)
        rl, rh = f.x <= f.x.quantile(1 / 3), f.x >= f.x.quantile(2 / 3)
        for k in ("ssame", "sother"):
            c = f"{size}_{k}"
            print(f"  {k}: tight / loose rate third {f[c][rl].median():.1f} / {f[c][rh].median():.1f}; "
                  f"tight / loose synaptic third {f[c][lo].median():.1f} / {f[c][hi].median():.1f}")
        print(f"  same/other: tight / loose rate third {ratio[rl].median():.2f} / {ratio[rh].median():.2f}; "
              f"tight / loose synaptic third {ratio[lo].median():.2f} / {ratio[hi].median():.2f}")
        print("  negative points (same / other):", (f[f"{size}_ssame"] < 0).sum(), (f[f"{size}_sother"] < 0).sum(),
              list(f.point[f[f"{size}_sother"] < 0]))


def spec_main():
    d = per_network()
    q = points(d)
    print(len(d), "networks,", len(q), "points")
    spec_report(d, q)
    for size in SIZES:
        for i, kind in enumerate(("same", "other")):
            for ylab in ((False, True) if i == 0 else (False,)):
                spec_panel(q, size, kind, ylab)
        spec_colorbar(size)


def diff_panel(q, size):
    fig = plt.figure(figsize=(PANEL + 0.9, PANEL + 0.7))
    ax = fig.add_axes([0.6 / (PANEL + 0.9), 0.55 / (PANEL + 0.7), PANEL / (PANEL + 0.9), PANEL / (PANEL + 0.7)])
    norm = DIFF_NORMS[size]
    v = q[f"{size}_diff"].clip(norm.vmin, norm.vmax).to_numpy()
    front_panel(ax, q.x, q.y, v, CMAP, norm, s=30, xlim=XLIM, ylim=YLIM, levels=np.linspace(norm.vmin, norm.vmax, 17))
    if size == "I2":                               # few active I: random pairs often hold the top 2 -> lower bound
        h = (q.n_active_I < MIN_ACTIVE_I_SPEC).to_numpy()
        ax.scatter(q.x[h], q.y[h], s=30 * 0.3, facecolors="white", edgecolors="0.25", linewidths=0.35, zorder=3)
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    cost_arrows(ax, scale=0.85, y=True, short=True)
    save(fig, f"lesion_diff_{size[0]}_y", run=RUN)


def diff_colorbar(size):
    fig = plt.figure(figsize=(0.95, PANEL + 0.7))
    cax = fig.add_axes([0.1, 0.55 / (PANEL + 0.7), 0.14, PANEL / (PANEL + 0.7)])
    t = DIFF_TICKS[size]                           # no point above the top of the scale: plain labels
    cb = fig.colorbar(ScalarMappable(norm=DIFF_NORMS[size], cmap=CMAP), cax=cax, ticks=t)
    cb.ax.set_yticklabels([f"{v:g}" for v in t], fontsize=11)
    cb.set_label("family − other (% points)", fontsize=12)
    cb.outline.set_visible(False)
    save(fig, f"lesion_diff_cbar_{size[0]}", run=RUN)


def partial_rho(df, v, x, z):
    """Spearman partial correlation of v and x with z held fixed (ranks, linear residuals)."""
    rk = lambda a: df[a].rank().to_numpy()
    B = np.c_[np.ones(len(df)), rk(z)]
    res = lambda a: a - B @ np.linalg.lstsq(B, a, rcond=None)[0]
    return np.corrcoef(res(rk(v)), res(rk(x)))[0, 1]


def diff_report(d, q):
    ctrl = q.point == "control"
    f, fn = q[~ctrl], d[d.point != "control"]
    print("diff = specific loss rest of the family - other families; hollow I points:",
          list(f.point[f.n_active_I < MIN_ACTIVE_I_SPEC]))
    for size in SIZES:
        c = f"{size}_diff"
        v = f[c]
        g = fn.groupby("point")[c]
        rl, rh = f.x <= f.x.quantile(1 / 3), f.x >= f.x.quantile(2 / 3)
        lo, hi = f.y <= f.y.quantile(1 / 3), f.y >= f.y.quantile(2 / 3)
        print(f"--- {size}: median {v.median():.1f} [{v.quantile(.1):.1f}-{v.quantile(.9):.1f}] min {v.min():.2f} max "
              f"{v.max():.1f}; > 0 at {(v > 0).sum()}/{len(f)} points, {(fn[c] > 0).mean():.0%} of networks; "
              f"unconstrained {q.loc[ctrl, c].mean():.1f}; below 0 (clipped): {dict(zip(f.point[v < 0], v[v < 0].round(2)))}")
        print(f"  rho log rate {spearmanr(v, f.x)[0]:+.2f} (partial | syn {partial_rho(f, c, 'x', 'y'):+.2f}); log syn "
              f"{spearmanr(v, f.y)[0]:+.2f} (partial | rate {partial_rho(f, c, 'y', 'x'):+.2f})")
        print(f"  tight / loose rate third {v[rl].median():.1f} / {v[rh].median():.1f}; tight / loose synaptic third "
              f"{v[lo].median():.1f} / {v[hi].median():.1f}; seed SD {g.std().median():.1f} vs between-point SD "
              f"{g.mean().std():.1f}; absolute diff median {f[f'{size}_absdiff'].median():.1f}")


def diff_main():
    d = per_network()
    q = points(d)
    print(len(d), "networks,", len(q), "points")
    diff_report(d, q)
    for size in SIZES:
        diff_panel(q, size)
        diff_colorbar(size)


def report(d, q):
    ctrl = q.point == "control"
    f, fn = q[~ctrl], d[d.point != "control"]
    for size in SIZES:
        print(f"--- {size} (front points: median [10-90%]; unconstrained; Spearman with log rate / log syn cost)")
        for k in ("own", "same", "other", "rand", "out"):
            c = f"{size}_{k}"
            v = f[c] if not (size == "I2" and k == "rand") else f[c][f.n_active_I >= MIN_ACTIVE_I]
            g = f.loc[v.index]
            print(f"{k:6s} {v.median():6.1f} [{v.quantile(.1):.1f}-{v.quantile(.9):.1f}]  unconstrained "
                  f"{q.loc[ctrl, c].mean():5.1f}  rho {spearmanr(v, g.x)[0]:+.2f} / {spearmanr(v, g.y)[0]:+.2f}")
        ratio = f[f"{size}_same"] / f[f"{size}_other"]
        okr = f.n_active_I >= MIN_ACTIVE_I if size == "I2" else f.n_active_I > -1
        lr = (f[f"{size}_other"] / f[f"{size}_rand"])[okr]
        print(f"same/other: median {ratio.median():.2f} [{ratio.quantile(.1):.2f}-{ratio.quantile(.9):.2f}], "
              f"> 1 at {(ratio > 1).sum()}/{len(f)} points, {(fn[f'{size}_same'] > fn[f'{size}_other']).mean():.0%} of "
              f"networks; rho {spearmanr(ratio, f.x)[0]:+.2f} / {spearmanr(ratio, f.y)[0]:+.2f}; unconstrained "
              f"{(q.loc[ctrl, f'{size}_same'] / q.loc[ctrl, f'{size}_other']).mean():.2f}")
        print(f"other/rand: median {lr.median():.2f}, > 1 at {(lr > 1).sum()}/{len(lr)} points")
        lo, hi = f.y <= f.y.quantile(1 / 3), f.y >= f.y.quantile(2 / 3)
        rl, rh = f.x <= f.x.quantile(1 / 3), f.x >= f.x.quantile(2 / 3)
        for k in ("same", "other"):
            c = f"{size}_{k}"
            print(f"  {k}: tight / loose synaptic third {f[c][lo].median():.1f} / {f[c][hi].median():.1f}; "
                  f"tight / loose rate third {f[c][rl].median():.1f} / {f[c][rh].median():.1f}")
        print(f"  same/other: tight / loose synaptic third {ratio[lo].median():.2f} / {ratio[hi].median():.2f}; "
              f"tight / loose rate third {ratio[rl].median():.2f} / {ratio[rh].median():.2f}")
    print(f"I2 random-group map: {(f.n_active_I >= MIN_ACTIVE_I).sum()} of {len(f)} points with >= {MIN_ACTIVE_I} active I")


def main():
    d = per_network()
    q = points(d)
    print(len(d), "networks,", len(q), "points")
    report(d, q)
    for size in SIZES:
        for i, kind in enumerate(KINDS):
            for ylab in ((False, True) if i == 0 else (False,)):
                panel(q, size, kind, ylab)
    colorbar("E10")
    colorbar("I2")
    for size in SIZES:
        m = q.loc[q.point != "control", [f"{size}_{k}" for k in KINDS]].max()
        print(size, "max of map values:", m.round(1).to_dict())


if __name__ == "__main__":
    if "--diff" in sys.argv[1:]:
        diff_main()
    elif "--specific" in sys.argv[1:]:
        spec_main()
    else:
        main()
