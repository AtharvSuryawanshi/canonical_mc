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

    CMC_FRONT=f66 python lesion_family_front_map.py      (from results/scripts)
        -> presentation/html/assets/lesion_fam_<E|I>_<same|other|rand>[_y]_f66.svg (_y: with the C_syn arrow, first
           panel of each row) and lesion_fam_cbar_f66.svg; styled as triads_front_map.py's panels (.trimap CSS).
           CMC_THEME=dark for the _dark twins. Prints the numbers used on the slide and in its notes.
"""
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
NORM = Normalize(0, 30)                           # % points; white = no loss (as the lesion matrices)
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
    front_panel(ax, q.x, q.y, q[f"{size}_{kind}"].clip(upper=NORM.vmax), CMAP, NORM, ok=ok, s=30, xlim=XLIM, ylim=YLIM,
                levels=np.linspace(NORM.vmin, NORM.vmax, 16))
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    cost_arrows(ax, scale=0.85, y=ylab, short=True)
    save(fig, f"lesion_fam_{size[0]}_{kind}{'_y' if ylab else ''}", run=RUN)


def colorbar():
    fig = plt.figure(figsize=(0.95, PANEL + 0.7))
    cax = fig.add_axes([0.1, 0.55 / (PANEL + 0.7), 0.14, PANEL / (PANEL + 0.7)])
    cb = fig.colorbar(ScalarMappable(norm=NORM, cmap=CMAP), cax=cax, ticks=[0, 10, 20, 30])
    cb.ax.set_yticklabels(["0", "−10", "−20", "≤ −30"], fontsize=11)
    cb.set_label("accuracy change (% points)", fontsize=12)
    cb.outline.set_visible(False)
    save(fig, "lesion_fam_cbar", run=RUN)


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
    colorbar()


if __name__ == "__main__":
    main()
