"""Tables + summary png from memgroup_reset.py outputs (docs/HANDOFF.md 18.29)."""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[3]
D = REPO / "results/cache/front_all_f66/memgroup_reset"
NETS = ["g3_35_s0", "g0_41_s2", "g0_14_s4", "g4_06_s0", "control_s1"]
DIRS = ["in", "out", "among", "inout"]


def load(n):
    z = np.load(D / f"{n}.npz", allow_pickle=True)
    conds = [tuple(c) for c in z["conds"]]
    tasks = list(z["tasks"])
    wi = [tasks.index(t) for t in z["with_t"]]; wo = [tasks.index(t) for t in z["without_t"]]
    acc = z["acc"]
    W, O = acc[:, wi].mean(1), acc[:, wo].mean(1)
    idx = {c: i for i, c in enumerate(conds)}
    return z, conds, idx, tasks, W, O, acc


def get(idx, arr, kind, d, v, a, n=None):
    ii = [i for c, i in idx.items() if c[0] == kind and c[2] == d and c[3] == v and abs(float(c[4]) - a) < 1e-9]
    return arr[ii]


nets = [n for n in NETS if (D / f"{n}.npz").exists()]
print("network | budgets (rate, wiring) | costs (metab, wiring) | conn_frac | active | k50 (E/I) | in+out Wn group / rand mean | min acc | wall s")
for n in nets:
    z, *_ = load(n)
    print(f"{n} | {float(z['rate_budget']):.4f}, {float(z['conn_budget']):.4f} | {float(z['metabolic']):.4f}, "
          f"{float(z['wiring']):.4f} | {float(z['conn_frac']):.3f} | {int(z['n_active'])} | {int(z['k50'])} "
          f"({int(z['nE'])}/{int(z['nI'])}) | {float(z['group_tot']):.1f} / {z['rand_tot'].mean():.1f} | "
          f"{float(z['min_task_acc']):.3f} | {float(z['wall']):.0f}")

for v in ["full", "kept"]:
    print(f"\n== variant {v}: mean acc memory with-tasks / without-tasks at a = 0 (group | rand mean [min,max] | wmatch mean) and a = 0.5")
    for n in nets:
        z, conds, idx, tasks, W, O, acc = load(n)
        i0 = idx[("trained", -1, "-", "-", 1.0)]
        wh = idx[("whole", -1, "all", v, 0.0)]
        line = f"{n:11s} trained {W[i0]:.2f}/{O[i0]:.2f} whole-W {W[wh]:.2f}/{O[wh]:.2f}"
        print(line)
        for d in DIRS:
            s = f"   {d:6s}"
            for a in [0.0, 0.5]:
                g = get(idx, np.c_[W, O], "group", d, v, a)[0]
                r = get(idx, np.c_[W, O], "rand", d, v, a)
                m = get(idx, np.c_[W, O], "wmatch", d, v, a)
                s += (f" | a={a}: G {g[0]:.2f}/{g[1]:.2f}  R {r[:, 0].mean():.2f}[{r[:, 0].min():.2f},{r[:, 0].max():.2f}]"
                      f"/{r[:, 1].mean():.2f}[{r[:, 1].min():.2f}]  WM {m[:, 0].mean():.2f}/{m[:, 1].mean():.2f}")
            print(s)
        # group alpha curve
        print("   group alpha curve (with/without) inout:", " ".join(
            f"{a}:{get(idx, W, 'group', 'inout', v, a)[0]:.2f}/{get(idx, O, 'group', 'inout', v, a)[0]:.2f}"
            for a in [0, 0.25, 0.5, 0.75]))
        # perturbation magnitude
        dm = z["dmag"]
        gi = [idx[("group", 0, d, v, 0.0)] for d in DIRS]
        ri = [[i for c, i in idx.items() if c[0] == "rand" and c[2] == d and c[3] == v and float(c[4]) == 0] for d in DIRS]
        print("   sum|W_tr-W0| reset, group vs rand mean:", " ".join(f"{d}:{dm[g]:.1f}/{dm[r].mean():.1f}" for d, g, r in zip(DIRS, gi, ri)))

print("\n== per-task accuracy at a = 0, group in+out reset (full | kept), trained, rand inout full mean")
z, conds, idx, tasks, W, O, acc = load(nets[0])
hdr = "task           " + " ".join(f"{n[:9]:>22s}" for n in nets)
print(hdr)
print(" " * 15 + " ".join(f"{'tr  full kept  rnd':>22s}" for _ in nets))
L = {n: load(n) for n in nets}
for t in tasks:
    s = f"{t:15s}"
    for n in nets:
        z, conds, idx, tk, W, O, acc = L[n]
        ti = tk.index(t)
        tr = acc[idx[("trained", -1, "-", "-", 1.0)], ti]
        f = acc[idx[("group", 0, "inout", "full", 0.0)], ti]
        k = acc[idx[("group", 0, "inout", "kept", 0.0)], ti]
        r = get(idx, acc[:, ti], "rand", "inout", "full", 0.0).mean()
        mark = "*" if t in z["with_t"] else " "
        s += f"   {mark}{tr:.2f} {f:.2f} {k:.2f} {r:.2f}"
    print(s)

# figure: per network, a = 0, x = direction, bars: drop in with-acc and without-acc, group vs random
fig, axes = plt.subplots(2, len(nets), figsize=(3.2 * len(nets), 6), sharey=True, squeeze=False)
for vi, v in enumerate(["full", "kept"]):
    for ni, n in enumerate(nets):
        ax = axes[vi, ni]
        z, conds, idx, tasks, W, O, acc = L[n]
        i0 = idx[("trained", -1, "-", "-", 1.0)]
        x = np.arange(len(DIRS))
        for off, (arr, base, lab, col) in enumerate([(W, W[i0], "memory tasks", "#c0392b"),
                                                     (O, O[i0], "other tasks", "#2c7fb8")]):
            g = np.array([base - get(idx, arr, "group", d, v, 0.0)[0] for d in DIRS])
            r = np.array([base - get(idx, arr, "rand", d, v, 0.0) for d in DIRS])
            xs = x + (off - 0.5) * 0.38
            ax.bar(xs, g, 0.36, color=col, label=f"{lab}: memory group" if ni == 0 else None)
            ax.errorbar(xs, r.mean(1), yerr=[r.mean(1) - r.min(1), r.max(1) - r.mean(1)], fmt="o", color="k",
                        ms=4, capsize=2, label=("random sets (mean, range)" if (ni == 0 and off == 0) else None))
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels(DIRS)
        ax.set_title(f"{n} (k={int(z['k50'])}: {int(z['nE'])}E {int(z['nI'])}I)\n{v} reset, a = 0", fontsize=9)
        if ni == 0:
            ax.set_ylabel("accuracy drop vs trained")
axes[0, 0].legend(fontsize=7, loc="upper left")
fig.tight_layout()
FIG = REPO / "results/front_all_f66/memgroup_reset_summary.png"   # analysis figure, not git
FIG.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(FIG, dpi=130)
print("\nsaved", FIG)
