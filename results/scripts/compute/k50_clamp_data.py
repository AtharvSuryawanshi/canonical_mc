"""Data of the deck slide "Clamping the 9 memory neurons breaks only memory tasks" (k50_clamp_anim.js).

Network: front66 point g3_35, seed 0; its memory k50 group (9 neurons: 5 E, 4 I) from
results/cache/front_all_f66/front66/g3_35_s0_components.npz (lesion_components_k50.py). Clamp = mean-clamping (rates
held at the trial-averaged time course), as in fig_k50_pca.py, whose 16 fixed noise-free trials and simulation this
reuses (no randomness: same numbers as the GIFs k50_pca_delayanti_f66.gif / k50_pca_dm1_f66.gif).

Per shown task (Dly Anti, DM 1): the 16 trials intact and with the 9 neurons clamped, in the top 3 PCs of the intact
rates of that task (same basis for both); the decoded answer (population vector of the output ring) at every step;
the targets; epochs; correct counts; accuracy on all held-out test trials (from the npz: acc0, acc0 - D_group).
All 20 tasks: intact accuracy and accuracy with the 9 clamped (npz), memory tasks flagged.

    CMC_FRONT=f66 python results/scripts/compute/k50_clamp_data.py
        -> presentation/html/assets/k50_clamp_data_f66.js (window.K50_CLAMP); CPU, ~10 s
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import json
import os
import sys
from pathlib import Path

os.environ["CMC_FRONT"] = "f66"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np

import fig_k50_pca as F                                                 # simulate(), load_components() (g3_35 seed 0)
from cmc.task import rule_name

OUT = F.ts.REPO / "presentation/html/assets/k50_clamp_data_f66.js"
SHOW = ["delayanti", "dm1"]
STEP = 2                                                                # every 2nd time step (dt 20 ms -> 40 ms)


def main():
    C = F.load_components()
    z, tasks, mem = C["z"], C["tasks"], set(C["memset"])
    assert F.POINT == "g3_35" and F.SEED == 0 and C["k50"] == 9, (F.POINT, F.SEED, C["k50"])
    out = dict(network=f"{F.POINT} seed {F.SEED}", group=[int(u) for u in C["group"]], n_e=C["n_e"],
               units=[int(u) for u in z["units"]],
               n_E=int((C["group"] < C["n_e"]).sum()), n_I=int((C["group"] >= C["n_e"]).sum()),
               tasks=[rule_name[t] for t in tasks], memory=[t in mem for t in tasks],
               acc0=[round(float(a), 4) for a in z["acc0"]],
               acc1=[round(float(a - d), 4) for a, d in zip(z["acc0"], z["D_group"][0])], trials={})
    for task in SHOW:
        R = F.simulate(task, C)
        idx = list(range(0, R["T"], STEP))
        if idx[-1] != R["T"] - 1:
            idx.append(R["T"] - 1)
        sc = float(np.abs(np.concatenate([R["P0"], R["P1"]])).max())   # PCs scaled to [-1, 1] (one factor, both)
        pc = lambda P: np.round(np.asarray(P[:, idx], float) / sc, 2).tolist()
        ang = lambda a: np.round(np.asarray(a[:, idx], float), 2).tolist()
        ep = {k: [int(round(v / STEP)) if v is not None else None for v in vv] for k, vv in R["ep"].items()}
        out["trials"][rule_name[task]] = dict(
            T=len(idx), epochs=ep, target=np.round(R["target"], 4).tolist(), P0=pc(R["P0"]), P1=pc(R["P1"]),
            a0=ang(R["a0"]), a1=ang(R["a1"]), ok0=R["ok0"], ok1=R["ok1"], n=F.NDIR, ev3=R["S"]["ev3_cum"],
            acc0=R["S"]["acc_intact"], acc1=R["S"]["acc_clamped"])
    OUT.write_text("// results/scripts/compute/k50_clamp_data.py (g3_35 seed 0, memory k50 group mean-clamped)\n"
                   "window.K50_CLAMP = " + json.dumps(out, separators=(",", ":")) + ";\n", encoding="utf-8")
    print("->", OUT, f"{OUT.stat().st_size / 1e3:.0f} kB")
    for t, a0, a1, m in zip(out["tasks"], out["acc0"], out["acc1"], out["memory"]):
        print(f"{t:16s} {'mem' if m else '   '} {100 * a0:5.1f} -> {100 * a1:5.1f}")


if __name__ == "__main__":
    main()
