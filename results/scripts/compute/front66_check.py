"""Sanity checks of the f66 caches (CMC_FRONT=f66), run by slurm/f66/final.sjob before DONE.txt is written.

- coverage: per front_all part and for *_fingerprint.npz / *_components.npz, networks with a cache out of 333;
- NaN: per part, the keys that are NaN in every f66 network although they are finite somewhere in the 70-point L1 cache
  (results/cache/front_all_l1); such a key points at a part that silently failed on this set;
- fingerprint / k50: null check (clamping nothing flips 0 trials), binarised gates (k50), device;
- the tables: metrics.csv rows, dist_hist / l2l_hist / hebb_hist present.
Writes <CACHE>/CHECK.txt; exit code 1 if any check fails.

    CMC_FRONT=f66 python results/scripts/compute/front66_check.py
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import json
import math
import sys

import numpy as np
import pandas as pd

from front_all import CACHE, FRONT, PARTS, REPO, networks

GPU_PARTS = ("lesion", "lesionw")
NOT_RUN = ("motifs",)                     # not needed for the deck (PLAN.md)
L1 = REPO / "results/cache/front_all_l1/l1front"


def numeric_keys(d):
    return {k: v for k, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}


def main():
    if FRONT != "f66":
        sys.exit("run with CMC_FRONT=f66")
    nets = networks()
    n = len(nets)
    L, bad = [f"f66 cache checks, {n} networks", ""], []
    for part in [p for p in PARTS if p not in NOT_RUN]:
        files = [CACHE / r.run / f"{r.point}_s{r.seed}_{part}.json" for r in nets.itertuples()]
        have = [f for f in files if f.exists()]
        ok = len(have) == n
        line = f"part {part:9s} {len(have):3d}/{n}"
        if have:
            allnan = None
            for f in have:
                nk = numeric_keys(json.load(open(f)))
                isn = {k for k, v in nk.items() if math.isnan(v)}
                allnan = isn if allnan is None else allnan & isn
            l1fin = set()
            for f in sorted(L1.glob(f"*_{part}.json"))[:60]:
                l1fin |= {k for k, v in numeric_keys(json.load(open(f))).items() if not math.isnan(v)}
            sus = sorted(allnan & l1fin)
            if sus:
                ok = False
                line += f"  NaN in every network but finite in L1: {sus[:8]}{' ...' if len(sus) > 8 else ''}"
        L.append(("ok   " if ok else "FAIL ") + line)
        bad += [] if ok else [part]
    for kind in ("fingerprint", "components"):
        files = [CACHE / r.run / f"{r.point}_s{r.seed}_{kind}.npz" for r in nets.itertuples()]
        have = [f for f in files if f.exists()]
        flips, binf, devs = [], [], set()
        for f in have:
            d = np.load(f)
            flips.append(float(d["null_flips_max"]))
            devs.add(str(d["device"]))
            if kind == "components":
                binf.append(float(np.min(d["binarised_frac"])))
        ok = len(have) == n and (not flips or max(flips) == 0) and (not binf or min(binf) >= 0.9)
        L.append(("ok   " if ok else "FAIL ") + f"{kind:11s} {len(have):3d}/{n}, null flips max "
                 f"{max(flips) if flips else float('nan')}, devices {sorted(devs)}"
                 + (f", binarised min {min(binf):.3f}" if binf else ""))
        bad += [] if ok else [kind]
    m = CACHE / "metrics.csv"
    rows = len(pd.read_csv(m)) if m.exists() else 0
    L.append(("ok   " if rows == n else "FAIL ") + f"metrics.csv rows {rows}/{n}")
    bad += [] if rows == n else ["metrics.csv"]
    for h in ("dist_hist.npz", "l2l_hist.npz", "hebb_hist.npz", "lesion_components_f66_summary.txt"):
        e = (CACHE / h).exists()
        L.append(("ok   " if e else "FAIL ") + h)
        bad += [] if e else [h]
    L += ["", "ALL OK" if not bad else f"FAILED: {bad}"]
    (CACHE / "CHECK.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
