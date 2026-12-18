"""Clustered task-variance maps (E and I) of one network per front point, for the hover maps of the deck: slide
"Clustering based on task variance across the front" (the inset follows the hovered point) and the appendix slide
"Task-variance maps across the front" (tv_front_anim.js).

Networks: every seed of each of the 66 front66 points (seeds 0-4, runs/moo_zoom/dale_all_front66_ratel1_fanin_150k_yang_
seeds0to4) and of the unconstrained network (seeds 0-2, runs/moo_zoom/dale_all_l1front_fanin_150k_yang_3seed/control) are
clustered; the one shown per point is its REPRESENTATIVE seed: the seed whose chosen k is closest to the mean chosen k
over the point's seeds, E and I jointly (min |kE - mean kE| + |kI - mean kI|; ties: smaller |kE - mean kE|, then the
lowest seed). Method exactly as the slide inset (fig_tv_ei_inset.py, i.e. fig_tv_ei_fanin.analyse with k_max_I = 20):
task variance stored in the checkpoint (nothing re-simulated), active = total task variance > 1% of the max, each neuron
divided by its own max, E and I clustered separately with k-means, k by the local-max silhouette rule (k = 3-20; I
networks with fewer than 21 active I: up to n - 1). Columns sorted by group (stable), groups ordered by preferred task as
in cluster_pop; rows reordered to the deck's family order (lesion_taskgroups.FAMILY, display names cmc.task.rule_name).

Map coordinates and point colour as the static silhouette map (silhouette_front_map.py): log10 of the point's mean rate /
synaptic cost (metrics_points.csv), colour = silhouette averaged over k = 3-20 and over the point's networks (5; the
unconstrained 3), shared viridis range = 2nd-98th percentile of the E and I point values. The hover label names the
representative seed and gives that network's own chosen k and its silhouette at that k (not the seed mean of the map
colour).

    CMC_FRONT=f66 python results/scripts/compute/tv_ei_front_data.py          (all 333 networks, joblib; a few minutes)
      -> results/cache/front_all_f66/tv_ei_front.npz (cache; per point: representative seed `seed`, mean chosen k over
         its seeds kEmean / kImean; per shown network: sorted normalised TV as uint8, group sizes)
      -> presentation/html/assets/tv_ei_front_data_f66.js (window.TV_FRONT; per point `seed`; matrices base64 uint8;
         cE / cI = the representative seed's silhouette curve s(k), k = 3-20, cmE / cmI its mean, from the per-network
         tv caches, add_curves; not drawn at present)
    CMC_FRONT=f66 python results/scripts/compute/tv_ei_front_data.py --js-only     (deck file from the cache)
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import base64
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("CMC_FRONT", "f66")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "presentation/html"))

from front_map_style import CACHE, FRONT  # noqa: E402

if FRONT != "f66":
    raise SystemExit("tv_ei_front_data.py is for CMC_FRONT=f66 only")

RUNS = {"front66": REPO / "runs/moo_zoom/dale_all_front66_ratel1_fanin_150k_yang_seeds0to4",
        "l1front": REPO / "runs/moo_zoom/dale_all_l1front_fanin_150k_yang_3seed"}
SEEDS = {"front66": range(5), "l1front": range(3)}
NPZ = CACHE / "tv_ei_front.npz"
JS = REPO / "presentation/html/assets/tv_ei_front_data_f66.js"


def _one(ck):
    if str(HERE) not in sys.path:                                     # joblib worker
        sys.path.insert(0, str(HERE))
    from fig_tv_ei_fanin import analyse
    R = analyse(ck, k_max_I=20)
    R.pop("Wn")
    for pop in "EI":
        R[pop].pop("sil_curve")
    return R


def representative(kE, kI):
    """Index of the seed whose (kE, kI) is closest to the seed means: min |kE - mean| + |kI - mean|, ties: smaller
    |kE - mean|, then the lowest seed (kE / kI in seed order)."""
    kE, kI = np.asarray(kE, float), np.asarray(kI, float)
    dE, dI = np.abs(kE - kE.mean()), np.abs(kI - kI.mean())
    return min(range(len(kE)), key=lambda i: (round(dE[i] + dI[i], 9), round(dE[i], 9), i))


def compute():
    import pandas as pd
    from joblib import Parallel, delayed
    from lesion_taskgroups import FAMILY
    from silhouette_front_map import table
    from cmc.task import rule_name

    order_tasks = [t for ts in FAMILY.values() for t in ts]
    _, pts = table()                                                  # seed-mean silhouette (k = 3-20) + costs
    pts = pts.set_index(["run", "point"])
    p = pd.read_csv(CACHE / "metrics_points.csv")
    jobs = [(r.run, r.point, s) for r in p.itertuples() for s in SEEDS[r.run]]
    t0 = time.time()
    res = Parallel(n_jobs=-2, verbose=5)(delayed(_one)(RUNS[run] / point / f"seed_{s:02d}.pt") for run, point, s in jobs)
    res = dict(zip(jobs, res))
    print(f"{len(jobs)} networks clustered in {time.time() - t0:.0f} s")
    rows, mats, n_changed = [], {"E": [], "I": []}, 0
    for r in p.itertuples():
        seeds = list(SEEDS[r.run])
        kE = [res[(r.run, r.point, s)]["E"]["K"] for s in seeds]
        kI = [res[(r.run, r.point, s)]["I"]["K"] for s in seeds]
        seed = seeds[representative(kE, kI)]
        n_changed += seed != 0
        R = res[(r.run, r.point, seed)]
        ridx = [R["tasks"].index(t) for t in order_tasks]
        row = dict(run=r.run, point=r.point, seed=seed, kEmean=float(np.mean(kE)), kImean=float(np.mean(kI)),
                   x=float(np.log10(r.metabolic_cost)), y=float(np.log10(r.wiring_cost)),
                   msE=float(pts.loc[(r.run, r.point), "sil_mean_E"]), msI=float(pts.loc[(r.run, r.point), "sil_mean_I"]),
                   acc=float(R["acc"]))
        for pop in "EI":
            P = R[pop]
            o = np.argsort(P["lab"], kind="stable")                    # as the inset: columns by group
            M = R["norm"][np.ix_(ridx, P["units"][o])]
            mats[pop].append(np.clip(np.rint(255 * M), 0, 255).astype(np.uint8))
            row[f"k{pop}"], row[f"s{pop}"], row[f"n{pop}"] = int(P["K"]), float(P["sil"]), int(len(P["units"]))
            row[f"g{pop}"] = np.bincount(P["lab"], minlength=P["K"]).tolist()
        rows.append(row)
        print(f"{r.run}/{r.point}: kE {kE} (mean {row['kEmean']:.1f}), kI {kI} (mean {row['kImean']:.1f}) -> seed {seed}: "
              f"E {row['nE']} k {row['kE']} s {row['sE']:.2f} | I {row['nI']} k {row['kI']} s {row['sI']:.2f}", flush=True)
    print(f"{len(rows)} points, {n_changed} with a representative seed other than 0")
    tasks = [rule_name[t] for t in order_tasks]
    out = dict(tasks=np.array(tasks), run=np.array([q["run"] for q in rows]), point=np.array([q["point"] for q in rows]))
    for k in ("x", "y", "msE", "msI", "acc", "sE", "sI", "kEmean", "kImean"):
        out[k] = np.array([q[k] for q in rows], float)
    for k in ("seed", "kE", "kI", "nE", "nI"):
        out[k] = np.array([q[k] for q in rows], int)
    for pop in "EI":                                                 # ragged -> flat + offsets (no pickle)
        out[f"tv{pop}"] = np.concatenate([m.T.ravel() for m in mats[pop]])            # per network: neurons x tasks
        out[f"groups{pop}"] = np.concatenate([q[f"g{pop}"] for q in rows]).astype(int)
    np.savez_compressed(NPZ, **out)
    print("->", NPZ, f"{NPZ.stat().st_size / 1e3:.0f} kB")


KS = np.arange(2, 21)


def add_curves():
    """Silhouette curves s(k) of each point's representative seed, k = 2-20 (NaN where k > n - 1), from the per-network
    tv caches (CACHE/<run>/<point>_s<seed>_tv.json, sil_curve_E / sil_curve_I: the same cluster_pop curves; front_all.py part tv), into
    the npz as silcurveE / silcurveI (networks x 19). Checks: the chosen k and its silhouette equal this script's
    (kE / sE ...), and the mean over k = 3-20 is the per-network value the maps average (silhouette_front_map.table)."""
    from silhouette_front_map import KS as MAP_KS, table
    z = dict(np.load(NPZ))
    n, _ = table()
    n = n.set_index(["run", "point", "seed"])
    for pop in "EI":
        C = np.full((len(z["run"]), len(KS)), np.nan)
        for i, (run, point, seed) in enumerate(zip(z["run"], z["point"], z["seed"])):
            d = json.loads((CACHE / str(run) / f"{point}_s{int(seed)}_tv.json").read_text())
            c = {int(k): v for k, v in d[f"sil_curve_{pop}"].items()}
            C[i] = [c.get(int(k), np.nan) for k in KS]
            k = int(z[f"k{pop}"][i])
            assert k == d[f"k_{pop}"] and abs(c[k] - z[f"s{pop}"][i]) < 1e-9, (run, point, pop)
            m = np.mean([c[kk] for kk in MAP_KS if kk in c])
            assert abs(m - n.loc[(run, point, int(seed)), f"sil_mean_{pop}"]) < 1e-12, (run, point, pop)
        z[f"silcurve{pop}"] = C
    np.savez_compressed(NPZ, **z)
    print("curves added and checked (chosen k, its s, mean over k = 3-20) ->", NPZ, f"{NPZ.stat().st_size / 1e3:.0f} kB")


def write_js():
    from build_figs import front_field
    from lesion_taskgroups import FAMILY
    z = np.load(NPZ)
    n_t = len(z["tasks"])
    vals = np.r_[z["msE"], z["msI"]]
    lo, hi = np.nanpercentile(vals, [2, 98])                         # as silhouette_front_map.py (Normalize)
    offs = {pop: np.r_[0, np.cumsum(z[f"n{pop}"] * n_t)] for pop in "EI"}
    goffs = {pop: np.r_[0, np.cumsum(z[f"k{pop}"])] for pop in "EI"}
    pts = []
    for i, (run, point) in enumerate(zip(z["run"], z["point"])):
        q = dict(id="unconstrained" if run == "l1front" else str(point), seed=int(z["seed"][i]), x=round(float(z["x"][i]), 4),
                 y=round(float(z["y"][i]), 4), acc=round(float(z["acc"][i]), 3))
        for pop in "EI":
            q[f"m{pop}"] = round(float(z[f"ms{pop}"][i]), 4)
            q[f"k{pop}"], q[f"s{pop}"], q[f"n{pop}"] = int(z[f"k{pop}"][i]), round(float(z[f"s{pop}"][i]), 3), int(z[f"n{pop}"][i])
            q[f"g{pop}"] = z[f"groups{pop}"][goffs[pop][i]:goffs[pop][i + 1]].tolist()
            c = z[f"silcurve{pop}"][i][1:]                             # k = 3-20 (null: k > n - 1)
            q[f"c{pop}"] = [None if not np.isfinite(v) else round(float(v), 4) for v in c]
            q[f"cm{pop}"] = round(float(np.nanmean(c)), 4)               # mean over k = 3-20: the maps' per-network value
            q[f"tv{pop}"] = base64.b64encode(z[f"tv{pop}"][offs[pop][i]:offs[pop][i + 1]].tobytes()).decode()
        pts.append(q)
    out = dict(tasks=[str(t) for t in z["tasks"]], families=[[f, len(ts)] for f, ts in FAMILY.items()],
               points=pts, lo=round(float(lo), 4), hi=round(float(hi), 4), xl=[-2.05, -0.38], yl=[-2.88, -1.25],
               fieldE=front_field(z["x"], z["y"], z["msE"]), fieldI=front_field(z["x"], z["y"], z["msI"]))
    JS.write_text("// tv_ei_front_data.py: per point (its representative seed, `seed`) tvE / tvI = base64 uint8, neurons (sorted by group) x tasks, "
                  "TV / its max x 255\nwindow.TV_FRONT = " + json.dumps(out, separators=(",", ":")) + ";\n", encoding="utf-8",
                  newline="\n")
    print("->", JS, f"{JS.stat().st_size / 1e3:.0f} kB, colour range {lo:.3f}-{hi:.3f}")


if __name__ == "__main__":
    if "--js-only" not in sys.argv:
        compute()
    if "--js-only" not in sys.argv or "silcurveE" not in np.load(NPZ).files:
        add_curves()
    write_js()
