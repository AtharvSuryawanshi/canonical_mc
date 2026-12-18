"""Per-neuron lesion fingerprints over the front (slide "One neuron at a time: what each neuron does").

From the fingerprint files of lesion_fingerprint.py (<CACHE>/<run>/<point>_s<seed>_fingerprint.npz), no simulation.
Every active neuron (front_all._base: task variance total > 1% of max) was mean-clamped ALONE on paired noise-free
trials (10 eval seeds x 64 trials per task). Its damage on task t, in % points:
    d[j, t] = acc0.mean over eval seeds [t] - acc[j, t]          (positive = accuracy lost)
A task is HIT if d >= HIT (1 % point, ~6 of 640 trials). Each active neuron gets one class:
    spare      no task hit
    specialist exactly 1 task hit
    unit       >= 2 tasks hit, all sharing one functional unit (some unit of lesion_components.COMPONENTS is in every
               hit task: e.g. only memory tasks, only DM tasks)
    mixed      >= 2 tasks hit with no unit common to all of them
Fractions are of the active neurons of each population (E, I), per network, then the mean over a point's 3 seeds.
Checks printed: null lesion flips (must be 0) and the damage of 4 E + 4 I INACTIVE probe neurons (noise floor).
In the maps, a point whose networks have fewer than MIN_ACTIVE active neurons of a population (mean over seeds) is a
grey x for that population (a fraction of 2-3 neurons is not a fraction).

Writes <CACHE>/lesion_fingerprint_classes.csv (one row per network, also the 2 % point classes as *_2pp) and the
2 x 4 front maps (E row, I row; spare / specialist / unit / mixed).

    CMC_FRONT=l1 python lesion_fingerprint_front_map.py   (from results/scripts/figures) -> presentation/html/assets/lesion_fingerprint_l1.svg
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from scipy.stats import spearmanr

from front_map_style import CACHE, RUN, XLIM, XTICKS, YLIM, YTICKS, front_panel
from lesion_components import COMPONENTS
from talk_style import save

HIT = 1.0                     # % points
MIN_ACTIVE = 5
CLASSES = ("spare", "specialist", "unit", "mixed")
POPS = (("E", "E: active excitatory neurons"), ("I", "I: active inhibitory neurons"))


def classify(D, tasks, hit):
    """D: (L, 20) damage in % points -> class index per neuron (0 spare, 1 specialist, 2 unit, 3 mixed)."""
    H = D >= hit
    cls = np.zeros(len(D), int)
    for j, h in enumerate(H):
        k = h.sum()
        if k == 1:
            cls[j] = 1
        elif k >= 2:
            common = set.intersection(*(COMPONENTS[tasks[t]] for t in np.flatnonzero(h)))
            cls[j] = 2 if common else 3
    return cls


def per_network():
    rows, null, probe = [], [], []
    for f in sorted(CACHE.glob("*/*_fingerprint.npz")):
        d = np.load(f, allow_pickle=True)
        tasks = [str(t) for t in d["tasks"]]
        base = d["acc0"].mean(1)
        D = 100 * (base[None] - d["acc"])
        isE = d["units"] < int(d["n_e"])
        null.append(int(d["null_flips_max"]))
        if len(d["probes"]):
            probe.append(100 * (base[None] - d["probe_acc"]))
        r = dict(run=f.parent.name, point=f.name.split("_s")[0], seed=int(f.name.split("_s")[1].split("_")[0]))
        for pop, m in (("E", isE), ("I", ~isE)):
            r[f"n_{pop}"] = int(m.sum())
            r[f"dmg_{pop}"] = float(np.median(D[m].clip(0).sum(1))) if m.any() else np.nan
            r[f"hits_{pop}"] = float(np.mean((D[m] >= HIT).sum(1))) if m.any() else np.nan
            for hit, suf in ((HIT, ""), (2.0, "_2pp")):
                c = classify(D[m], tasks, hit)
                for i, name in enumerate(CLASSES):
                    r[f"{name}_{pop}{suf}"] = float((c == i).mean()) if m.any() else np.nan
        rows.append(r)
    P = np.concatenate([p.ravel() for p in probe])
    print(f"{len(rows)} networks; null lesion flips max {max(null)}; inactive probes ({len(probe)} networks, "
          f"{P.size} neuron x task): >= 1 pp in {100 * (P >= 1).mean():.2f}%, >= 2 pp in {100 * (P >= 2).mean():.2f}%, "
          f"99th percentile {np.percentile(P, 99):.2f} pp, max {P.max():.1f} pp")
    out = pd.DataFrame(rows)
    out.to_csv(CACHE / "lesion_fingerprint_classes.csv", index=False)
    print("->", CACHE / "lesion_fingerprint_classes.csv")
    return out


def main():
    d = per_network()
    p = pd.read_csv(CACHE / "metrics_points.csv")[["run", "point", "metabolic_cost", "wiring_cost"]]
    q = d.groupby(["run", "point"]).mean(numeric_only=True).reset_index().merge(p, on=["run", "point"])
    q["x"], q["y"] = np.log10(q.metabolic_cost), np.log10(q.wiring_cost)
    ctrl = q.point == "control"
    f = q[~ctrl]
    norm = Normalize(0, 1)
    fig, axes = plt.subplots(2, 4, figsize=(12.6, 6.3), gridspec_kw=dict(wspace=0.12, hspace=0.3))
    for row, (pop, label) in enumerate(POPS):
        ok = (f[f"n_{pop}"] >= MIN_ACTIVE).to_numpy()
        for k, (ax, name) in enumerate(zip(axes[row], CLASSES)):
            col = f"{name}_{pop}"
            sc = front_panel(ax, f.x, f.y, f[col], "Blues", norm, ok=ok, s=26, xlim=XLIM, ylim=YLIM,
                             levels=np.linspace(0, 1, 21))
            ax.set_xlim(*XLIM)
            ax.set_ylim(*YLIM)
            ax.set_xticks(XTICKS)
            ax.set_yticks(YTICKS)
            ax.tick_params(labelsize=8)
            head = f"{name}\n" if row == 0 else ""
            ax.set_title(f"{head}median {100 * f[col][ok].median():.0f}% · control {100 * q.loc[ctrl, col].mean():.0f}%",
                         fontsize=10, pad=5)
            if row == 1:
                ax.set_xlabel("rate cost (log$_{10}$)", fontsize=9)
            else:
                ax.set_xticklabels([])
            if k == 0:
                ax.set_ylabel(f"{label}\n\nsynaptic cost (log$_{{10}}$)", fontsize=9)
            else:
                ax.set_yticklabels([])
    cb = fig.colorbar(sc, ax=axes, fraction=0.012, pad=0.015, ticks=[0, 0.25, 0.5, 0.75, 1])
    cb.set_ticklabels(["0", "25", "50", "75", "100"])
    cb.set_label("% of the active neurons", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    cb.outline.set_visible(False)

    for pop, _ in POPS:
        ok = f[f"n_{pop}"] >= MIN_ACTIVE
        g = f[ok]
        print(f"--- {pop} ({ok.sum()} of {len(f)} points with >= {MIN_ACTIVE} active {pop}); "
              f"active: control {q.loc[ctrl, f'n_{pop}'].mean():.0f}, front median {g[f'n_{pop}'].median():.0f}")
        for suf in ("", "_2pp"):
            for name in CLASSES:
                c = f"{name}_{pop}{suf}"
                print(f"{name + suf:15s} control {100 * q.loc[ctrl, c].mean():5.1f}%  front median "
                      f"{100 * g[c].median():5.1f}% ({100 * g[c].min():.0f}-{100 * g[c].max():.0f})  Spearman log rate "
                      f"{spearmanr(g[c], g.x)[0]:+.2f}, log syn {spearmanr(g[c], g.y)[0]:+.2f}")
        for c in (f"dmg_{pop}", f"hits_{pop}"):
            print(f"{c:15s} control {q.loc[ctrl, c].mean():.2f}  front median {g[c].median():.2f}  Spearman log rate "
                  f"{spearmanr(g[c], g.x)[0]:+.2f}, log syn {spearmanr(g[c], g.y)[0]:+.2f}")
    for pt in ("control", "f63", "f19", "f10"):
        s = q[q.point == pt].iloc[0]
        print(pt, " ".join(f"{pop}:" + "/".join(f"{100 * s[f'{n}_{pop}']:.0f}" for n in CLASSES) +
                           f" (n {s[f'n_{pop}']:.0f}, dmg {s[f'dmg_{pop}']:.1f})" for pop, _ in POPS))
    save(fig, "lesion_fingerprint", run=RUN)


if __name__ == "__main__":
    main()
