"""Is the higher E silhouette at tight synaptic budgets a small-number-of-neurons effect? Cluster the SAME number of
neurons in every front66 network (E: n = 40, I: n = 15) and see whether the silhouette still follows the costs.

Networks: the 333 of CMC_FRONT=f66 (results/cache/front_all_f66/metrics.csv: front66, 66 points x 5 seeds, plus the
unconstrained network, l1front/control seeds 0-2). Method exactly as tv_ei_front_data.py, i.e. fig_tv_ei_fanin.analyse
with k_max_I = 20 (and front_all.py part tv, K_MAX = 20): task variance stored in the checkpoint (nothing re-simulated,
nothing trained), active = total TV > 1% of the max, each neuron divided by its own max, E and I separately, k-means and
silhouette by fig_tv_ei_fanin.cluster_pop (k = 2..min(20, n - 1), KMeans n_init=10 random_state=0, Euclidean silhouette,
chosen k = highest local silhouette peak with k > 2, else the global max). Per network and population:
  full  the whole active population (analyse itself; checked against sil_curve in the *_tv.json caches)
  rand  20 random subsets of n active neurons (rng seeded with zlib.crc32("run/point/seed/pop"); each subset sorted
        by neuron index before clustering, as the full population is)
  top   the n active neurons with the largest total TV (raw, before normalisation), sorted by neuron index
Per curve: mean silhouette over k = 3..min(20, n - 1) (the maps' per-network value) and the chosen k. Networks with fewer
than n active neurons of a population get NaN for rand / top of that population (full is still computed).

    CMC_FRONT=f66 python results/scripts/compute/sil_fixed_n.py [--jobs 8] [--limit 3]
      -> results/cache/front_all_f66/sil_fixed_n/{sil_fixed_n.csv, curves.npz, summary.txt}
    CMC_FRONT=f66 python results/scripts/compute/sil_fixed_n.py --summary-only      (summary.txt from the csv)
Text output only.
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import argparse
import json
import os
import socket
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("CMC_FRONT", "f66")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parents[2]

if os.environ["CMC_FRONT"] != "f66":
    raise SystemExit("sil_fixed_n.py is for CMC_FRONT=f66 only")

CACHE = REPO / "results/cache/front_all_f66"
OUT = CACHE / "sil_fixed_n"
N_FIX = {"E": 40, "I": 15}
N_SUB = 20
K_MAX = 20                                   # analyse(k_max_I=20): E and I both up to 20
KS = {pop: np.arange(3, min(K_MAX, n - 1) + 1) for pop, n in N_FIX.items()}     # E 3-20, I 3-14
KS_FULL = np.arange(3, K_MAX + 1)


def curve_stats(sil, ks):
    """Mean silhouette over the k in ks present in the curve, and the curve on ks (NaN where absent)."""
    c = np.array([sil.get(int(k), np.nan) for k in ks], float)
    return float(np.nanmean(c)), c


def one(run, point, seed, path):
    import torch
    from fig_tv_ei_fanin import analyse, cluster_pop
    t0 = time.time()
    R = analyse(path, k_max_I=K_MAX)                                     # full populations, as tv_ei_front_data.py
    tv = np.asarray(torch.load(path, map_location="cpu", weights_only=False)["task_variance"], dtype=float)
    total = tv.sum(0)                                                    # raw total TV (for "top")
    norm = R["norm"]
    assert np.array_equal(norm, tv / np.maximum(tv.max(0, keepdims=True), 1e-30))
    out = dict(run=run, point=point, seed=int(seed))
    curves = {}
    for pop in "EI":
        units = R[pop]["units"]
        n = N_FIX[pop]
        out[f"sil_full_{pop}"], curves[f"full_{pop}"] = curve_stats(R[pop]["sil_curve"], KS_FULL)
        out[f"k_full_{pop}"] = int(R[pop]["K"])
        if len(units) < n:
            for c in (f"sil_mean_rand_{pop}", f"sil_sd_rand_{pop}", f"k_rand_{pop}", f"k_sd_rand_{pop}",
                      f"sil_mean_top_{pop}", f"k_top_{pop}"):
                out[c] = np.nan
            curves[f"rand_{pop}"] = curves[f"randsd_{pop}"] = curves[f"top_{pop}"] = np.full(len(KS[pop]), np.nan)
            out[f"skip_{pop}"] = 1
            continue
        out[f"skip_{pop}"] = 0
        rng = np.random.default_rng(zlib.crc32(f"{run}/{point}/{int(seed)}/{pop}".encode()))
        means, ks, cs = [], [], []
        for _ in range(N_SUB):
            sub = np.sort(rng.choice(units, n, replace=False))
            _, K, sil = cluster_pop(norm[:, sub], K_MAX)
            m, c = curve_stats(sil, KS[pop])
            means.append(m), ks.append(K), cs.append(c)
        out[f"sil_mean_rand_{pop}"], out[f"sil_sd_rand_{pop}"] = float(np.mean(means)), float(np.std(means, ddof=1))
        out[f"k_rand_{pop}"], out[f"k_sd_rand_{pop}"] = float(np.mean(ks)), float(np.std(ks, ddof=1))
        curves[f"rand_{pop}"], curves[f"randsd_{pop}"] = np.mean(cs, 0), np.std(cs, 0, ddof=1)
        top = np.sort(units[np.argsort(-total[units], kind="stable")[:n]])
        _, K, sil = cluster_pop(norm[:, top], K_MAX)
        out[f"sil_mean_top_{pop}"], curves[f"top_{pop}"] = curve_stats(sil, KS[pop])
        out[f"k_top_{pop}"] = int(K)
    out["sec"] = time.time() - t0
    return out, curves


def log(msg, fh):
    print(msg, flush=True)
    fh.write(msg + "\n")
    fh.flush()


def compute(nets, jobs, fh):
    from joblib import Parallel, delayed
    t0 = time.time()
    if jobs == 1:
        res = []
        for i, r in enumerate(nets.itertuples()):
            res.append(one(r.run, r.point, r.seed, r.path))
            o = res[-1][0]
            log(f"[{i + 1}/{len(nets)}] {r.run}/{r.point}/s{r.seed}: {o['sec']:.1f} s  E full {o['sil_full_E']:.3f} "
                f"rand {o['sil_mean_rand_E']:.3f} top {o['sil_mean_top_E']:.3f} | I full {o['sil_full_I']:.3f} "
                f"rand {o['sil_mean_rand_I']:.3f} top {o['sil_mean_top_I']:.3f}", fh)
    else:
        res, it = [], Parallel(n_jobs=jobs, return_as="generator", verbose=0)(
            delayed(one)(r.run, r.point, r.seed, r.path) for r in nets.itertuples())
        for i, (o, c) in enumerate(it):
            res.append((o, c))
            if (i + 1) % 10 == 0 or i + 1 == len(nets):
                el = time.time() - t0
                log(f"[{i + 1}/{len(nets)}] {el / 60:.1f} min elapsed, ~{el / (i + 1) * (len(nets) - i - 1) / 60:.1f} "
                    f"min left (last: {o['run']}/{o['point']}/s{o['seed']} {o['sec']:.1f} s)", fh)
    return res, time.time() - t0


def write(nets, res):
    m = nets.drop(columns="path")
    r = pd.DataFrame([o for o, _ in res])
    d = m.merge(r, on=["run", "point", "seed"], how="left", validate="1:1")
    cols = ["run", "point", "seed", "metabolic_cost", "wiring_cost", "feasible", "n_active_E", "n_active_I"]
    for pop in "EI":
        cols += [f"sil_mean_rand_{pop}", f"sil_sd_rand_{pop}", f"k_rand_{pop}", f"k_sd_rand_{pop}",
                 f"sil_mean_top_{pop}", f"k_top_{pop}", f"sil_full_{pop}", f"k_full_{pop}"]
    cols += ["skip_E", "skip_I", "min_task_acc", "sec"]
    d = d[cols]
    d.to_csv(OUT / "sil_fixed_n.csv", index=False)
    key = {(o["run"], o["point"], o["seed"]): c for o, c in res}
    z = dict(run=d.run.to_numpy(str), point=d.point.to_numpy(str), seed=d.seed.to_numpy(int),
             ks_E=KS["E"], ks_I=KS["I"], ks_full=KS_FULL)
    for name in ("rand", "randsd", "top", "full"):
        for pop in "EI":
            z[f"{name}_{pop}"] = np.array([key[(a, b, int(s))][f"{name}_{pop}"] for a, b, s in zip(d.run, d.point, d.seed)])
    np.savez_compressed(OUT / "curves.npz", **z)
    return d


# ---------------------------------------------------------------- summary
def _rank(v):
    from scipy.stats import rankdata
    return rankdata(v)


def partial_spearman(y, x, z):
    """Spearman of y and x holding z fixed: Pearson of the rank residuals (ranks of y and x regressed on ranks of z)."""
    from scipy.stats import t as tdist
    ry, rx, rz = _rank(y), _rank(x), _rank(z)
    A = np.c_[np.ones_like(rz), rz]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    r = float(np.corrcoef(ey, ex)[0, 1])
    df = len(y) - 3
    p = float(2 * tdist.sf(abs(r) * np.sqrt(df / max(1 - r * r, 1e-300)), df))
    return r, p


def stats_block(df, metric, lab):
    from scipy.stats import mannwhitneyu, spearmanr
    v = df[[metric, "lr", "lw", "wiring_cost"]].dropna()
    y, x, w = v[metric].to_numpy(), v.lr.to_numpy(), v.lw.to_numpy()
    if len(v) < 5:
        return [f"  {lab:<12s} n = {len(v)}: too few"]
    sr, pr = spearmanr(y, x)
    sw, pw = spearmanr(y, w)
    prr, ppr = partial_spearman(y, x, w)
    pww, ppw = partial_spearman(y, w, x)
    q = pd.qcut(v.wiring_cost, 4, labels=False)                    # 0 = lowest synaptic cost = tightest
    med = [float(np.median(y[q.to_numpy() == i])) for i in range(4)]
    tight, rest = y[q.to_numpy() == 0], y[q.to_numpy() != 0]
    mw = mannwhitneyu(tight, rest, alternative="two-sided").pvalue
    return [f"  {lab:<12s} n = {len(v):3d}  rho(rate) {sr:+.2f} (p {pr:.1g})  rho(syn) {sw:+.2f} (p {pw:.1g})  "
            f"partial rate|syn {prr:+.2f} (p {ppr:.1g})  partial syn|rate {pww:+.2f} (p {ppw:.1g})",
            f"  {'':<12s} median by synaptic-cost quarter (Q1 tightest .. Q4 loosest): "
            + " ".join(f"{m:.3f}" for m in med)
            + f";  Q1 {np.median(tight):.3f} vs Q2-4 {np.median(rest):.3f} (diff {np.median(tight) - np.median(rest):+.3f}, "
              f"Mann-Whitney p {mw:.1g})"]


def summary(d, runtime, jobs, host=None):
    L = [f"sil_fixed_n.py (CMC_FRONT=f66)   host {host or socket.gethostname()}   "
         f"runtime {runtime / 60:.1f} min" + (f" with {jobs} workers" if jobs else ""),
         f"networks {len(d)} ({d.run.value_counts().to_dict()}); fixed n: E {N_FIX['E']}, I {N_FIX['I']}; "
         f"{N_SUB} random subsets; k = 2..min(20, n-1) clustered, mean silhouette over k = 3..min(20, n-1) "
         f"(E 3-{KS['E'][-1]}, I 3-{KS['I'][-1]}; full 3-20)", ""]
    for pop in "EI":
        sk = d[f"skip_{pop}"] == 1
        L.append(f"{pop}: done {int((~sk).sum())}, skipped (fewer than {N_FIX[pop]} active {pop}) {int(sk.sum())}"
                 + (f": {', '.join(f'{a}/{b}/s{s}' for a, b, s in d.loc[sk, ['run', 'point', 'seed']].values)}"
                    if sk.any() else "")
                 + f"; feasible among skipped {int(d.loc[sk, 'feasible'].sum())}")
        bad = [c for c in (f"sil_mean_rand_{pop}", f"sil_mean_top_{pop}", f"sil_sd_rand_{pop}")
               if d.loc[~sk, c].isna().any()]
        few = d[f"n_active_{pop}"] < 4                 # k = 3 needs >= 4 neurons: no curve over k = 3-20 (as front_all)
        bad += [f"sil_full_{pop}"] if d.loc[~few, f"sil_full_{pop}"].isna().any() else []
        L.append(f"   unexpected NaN: {bad if bad else 'none'}"
                 + (f"; sil_full_{pop} NaN (fewer than 4 active, no k >= 3; empty curve in the tv cache too): "
                    + ", ".join(f"{a}/{b}/s{s}" for a, b, s in d.loc[few, ['run', 'point', 'seed']].values) if few.any() else ""))
    # full-population consistency check against the per-network tv caches
    L += ["", "Full-population check (sil_full = mean over k = 3-20 of this run's curve vs the *_tv.json sil_curve):"]
    for pop in "EI":
        ref = []
        for a, b, s in d[["run", "point", "seed"]].values:
            j = json.loads((CACHE / a / f"{b}_s{s}_tv.json").read_text())
            c = {int(k): v for k, v in j[f"sil_curve_{pop}"].items()}
            ref.append(np.mean([c[k] for k in KS_FULL if k in c]) if c else np.nan)
        diff = np.abs(d[f"sil_full_{pop}"].to_numpy() - np.array(ref))
        L.append(f"  {pop}: max |diff| {np.nanmax(diff):.2e}, within 1e-6: {int((diff < 1e-6).sum())}/{len(d)}")
    # correlations
    pts = pd.read_csv(CACHE / "metrics_points.csv")[["run", "point", "metabolic_cost", "wiring_cost"]]
    metrics = [f"sil_{m}_{pop}" if m == "full" else f"sil_mean_{m}_{pop}" for pop in "EI" for m in ("full", "rand", "top")]
    g = d.groupby(["run", "point"])
    P = g[metrics].mean().reset_index().merge(pts, on=["run", "point"])
    nseed = g[[f"sil_mean_rand_{pop}" for pop in "EI"]].count().reset_index()
    F = d[d.feasible == 1].copy()
    for df in (P, F):
        df["lr"], df["lw"] = np.log10(df.metabolic_cost), np.log10(df.wiring_cost)
    L += ["", "Costs: log10 rate (metabolic) cost and log10 synaptic (wiring) cost; low synaptic cost = tight budget.",
          f"Points: {len(P)} front points (66 front66 + the unconstrained network), metric = mean over the point's "
          f"non-skipped seeds, costs from metrics_points.csv (seed means). Points with no valid seed drop out "
          f"(E rand: {int((nseed.sil_mean_rand_E == 0).sum())}, I rand: {int((nseed.sil_mean_rand_I == 0).sum())}). "
          f"Networks: the {len(F)} feasible ones, own costs.",
          "partial = Spearman on rank residuals (x and y ranks each regressed on the ranks of the held variable).", ""]
    for pop in "EI":
        for m in ("full", "rand", "top"):
            c = f"sil_full_{pop}" if m == "full" else f"sil_mean_{m}_{pop}"
            L.append(f"{c}:")
            L += stats_block(P, c, "points")
            L += stats_block(F, c, "feasible nets")
        L.append("")
    L += ["Mean chosen k (feasible networks): " + ", ".join(
        f"{c} {F[c].mean():.1f}" for c in ("k_full_E", "k_rand_E", "k_top_E", "k_full_I", "k_rand_I", "k_top_I"))]
    txt = "\n".join(L) + "\n"
    (OUT / "summary.txt").write_text(txt)
    return txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="first N networks only (timing test; writes nothing)")
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    nets = pd.read_csv(CACHE / "metrics.csv")[["run", "point", "seed", "metabolic_cost", "wiring_cost", "feasible",
                                                "n_active_E", "n_active_I", "min_task_acc", "path"]]
    if a.summary_only:
        d = pd.read_csv(OUT / "sil_fixed_n.csv")
        import re
        old = (OUT / "summary.txt").read_text() if (OUT / "summary.txt").exists() else ""
        m = re.search(r"host (\S+)\s+runtime ([0-9.]+) min with (\d+) workers", old)   # keep the job's host/runtime
        print(summary(d, float(m.group(2)) * 60 if m else float(d.sec.sum()), int(m.group(3)) if m else 0,
                      m.group(1) if m else None))
        return
    with open(OUT / "run.log", "a") as fh:
        log(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} host {socket.gethostname()} jobs {a.jobs} "
            f"slurm job {os.environ.get('SLURM_JOB_ID', '-')} networks {a.limit or len(nets)}", fh)
        if a.limit:
            sub = nets.iloc[:a.limit]
            res, rt = compute(sub, 1, fh)
            per = rt / len(sub)
            log(f"timing: {len(sub)} networks in {rt:.1f} s = {per:.1f} s/network -> projected {len(nets)} networks: "
                f"{per * len(nets) / 3600:.2f} h serial, {per * len(nets) / 3600 / 16:.2f} h with 16 workers", fh)
            return
        res, rt = compute(nets, a.jobs, fh)
        d = write(nets, res)
        txt = summary(d, rt, a.jobs)
        log(txt, fh)
        log(f"-> {OUT}", fh)


if __name__ == "__main__":
    main()
