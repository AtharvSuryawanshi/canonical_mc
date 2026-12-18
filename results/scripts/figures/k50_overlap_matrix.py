"""Do the computations' own groups share neurons? (deck slide "Do computational groups overlap in neurons?"), k50 caches only.

Per feasible network (min_task_acc >= 0.6; <CACHE>/front66/*_components.npz + <CACHE>/l1front/control_s*, 278 of 333)
and per pair of computations that are both separable in it: shared = |A & B| of their smallest groups (`members`),
chance = k_a * k_b / L (L = active neurons, `units`). Cell colour/text: pooled ratio sum(shared) / sum(chance) over
those networks, diverging log map centred at 1 (blue below chance, red above). Small text: n networks. Lower triangle
without the diagonal (median group sizes are printed, for the notes). decision (1 network), context, modality, integration (0) never separable
together with another computation, so they are left out. Prints n, ratio, a 95% bootstrap CI over networks and the
fraction of the smaller group that is shared (for the notes).

    CMC_FRONT=f66 python results/scripts/figures/k50_overlap_matrix.py                    -> assets/k50_overlap_matrix_f66.svg
    CMC_FRONT=f66 CMC_THEME=dark python results/scripts/figures/k50_overlap_matrix.py     -> the _dark.svg twin
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import itertools
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from front_map_style import CACHE, FRONT, RUN   # noqa: E402
from talk_style import save                      # noqa: E402

FEASIBLE = 0.6
COMPS = [("memory", "memory"), ("anti", "anti"), ("nogo", "no-go"), ("match", "match")]
NORM = LogNorm(1 / 4, 4)
CMAP = ListedColormap(plt.get_cmap("RdBu_r")(np.linspace(0.07, 0.93, 256)), name="RdBu_r_mid")   # no near-black ends
rng = np.random.default_rng(0)


def load():
    files = sorted((CACHE / "front66").glob("*_components.npz")) + sorted((CACHE / "l1front").glob("control_s*_components.npz"))
    pairs = {}
    sizes = {c: [] for c, _ in COMPS}
    nfeas = 0
    for f in files:
        d = np.load(f, allow_pickle=True)
        if float(d["min_task_acc"]) < FEASIBLE:
            continue
        nfeas += 1
        comps, sep, mem, L = [str(c) for c in d["comps"]], d["separable"], d["members"], len(d["units"])
        sets = {c: set(mem[i][mem[i] >= 0].tolist()) for i, c in enumerate(comps) if sep[i]}
        for c in sets:
            if c in sizes:
                sizes[c].append(len(sets[c]))
        for a, b in itertools.combinations([c for c, _ in COMPS], 2):
            if a in sets and b in sets:
                A, B = sets[a], sets[b]
                pairs.setdefault((a, b), []).append((len(A & B), len(A), len(B), len(A) * len(B) / L))
    return nfeas, {k: np.array(v, float) for k, v in pairs.items()}, sizes


def stats(v):
    sh, ka, kb, ex = v.T
    ratio = sh.sum() / ex.sum()
    idx = rng.integers(0, len(v), (5000, len(v)))
    boot = sh[idx].sum(1) / ex[idx].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    km = np.minimum(ka, kb)
    return dict(n=len(v), ratio=ratio, lo=lo, hi=hi, shared=sh.mean(), chance=ex.mean(),
                frac_small=np.mean(sh / km), frac_small_chance=np.mean(ex / km), any=np.mean(sh > 0))


def figure(res, sizes):
    """Lower triangle without the diagonal: rows anti / no-go / match, columns memory / anti / no-go. Cell colour and
    big text = pooled ratio, small text = n networks. Drawn at its on-slide size (1 pt = 4/3 px)."""
    m = len(COMPS) - 1
    fig = plt.figure(figsize=(5.4, 4.1))
    ax = fig.add_axes([0.17, 0.15, 0.62, 0.82])
    ax.set_xlim(-0.5, m - 0.5); ax.set_ylim(m - 0.5, -0.5); ax.set_aspect(1)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, labelsize=15, pad=8)
    ax.set_yticks(range(m)); ax.set_yticklabels([t for _, t in COMPS[1:]])
    ax.set_xticks(range(m)); ax.set_xticklabels([t for _, t in COMPS[:-1]])
    V = np.full((m, m), np.nan)                  # one mesh (not patches): CMC_THEME=dark converts its colour map
    for r, (ci, _) in enumerate(COMPS[1:]):
        for j, (cj, _) in enumerate(COMPS[:-1]):
            if j > r:
                continue
            v = res[(cj, ci) if (cj, ci) in res else (ci, cj)]
            V[r, j] = np.clip(v["ratio"], NORM.vmin, NORM.vmax)
            strong = abs(np.log(v["ratio"])) > np.log(2.4)
            ax.text(j, r - 0.08, f"{v['ratio']:.2g}×", ha="center", va="center", fontsize=18, fontweight="bold",
                    color="white" if strong else "0.12")
            ax.text(j, r + 0.27, f"n = {v['n']}", ha="center", va="center", fontsize=11,
                    color="0.92" if strong else "0.4")
    e = np.arange(m + 1) - 0.5
    ax.pcolormesh(e, e, np.ma.masked_invalid(V), cmap=CMAP, norm=NORM, edgecolors="white", linewidth=2, zorder=0)
    cax = fig.add_axes([0.84, 0.15, 0.03, 0.5])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP), cax=cax, ticks=[1 / 4, 1 / 2, 1, 2, 4])
    cb.ax.set_yticklabels(["¼×", "½×", "1×", "2×", "4×"]); cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=13, length=0, pad=4); cb.outline.set_visible(False)
    cb.ax.set_title("shared neurons\nvs chance", fontsize=12, color="0.4", loc="left", pad=10, linespacing=1.15)
    return fig


def main():
    if FRONT != "f66":
        raise SystemExit("k50 caches exist for CMC_FRONT=f66 only")
    nfeas, pairs, sizes = load()
    print(f"feasible networks: {nfeas}")
    res = {k: stats(v) for k, v in pairs.items()}
    for k, r in sorted(res.items(), key=lambda x: -x[1]["n"]):
        print(f"{k[0]:>7}-{k[1]:<7} n={r['n']:3d} ratio {r['ratio']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]  shared "
              f"{r['shared']:.2f} vs chance {r['chance']:.2f}  frac of smaller group {r['frac_small']:.0%} "
              f"(chance {r['frac_small_chance']:.0%})  any shared {r['any']:.0%}")
    for c, _ in COMPS:
        print(f"{c:7s} separable in {len(sizes[c])}, median group {np.median(sizes[c]):.0f}")
    save(figure(res, sizes), "k50_overlap_matrix", run=RUN)


if __name__ == "__main__":
    main()
