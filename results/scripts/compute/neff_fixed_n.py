"""How many groups, and how crisp, at a FIXED number of neurons? Per front66 network, k-means groups of 40 random active E
(15 random active I) neurons, and the effective number of groups.

Networks: the 333 of CMC_FRONT=f66 (results/cache/front_all_f66/metrics.csv: front66, 66 points x 5 seeds, plus the
unconstrained network, l1front/control seeds 0-2). Task variance stored in the checkpoint (nothing re-simulated, nothing
trained); active = total TV > 1% of the network's max (E and I together, as fig_tv_ei_fanin.analyse), each neuron divided
by its own max, E and I separately. Per network and population: 10 random subsets of n active neurons (E n = 40, I n = 15;
rng seeded with zlib.crc32("run/point/seed/pop"), each subset sorted by neuron index), each clustered by
fig_tv_ei_fanin.cluster_pop (k-means k = 2..min(20, n - 1); chosen k = highest local silhouette peak with k > 2, else the
global max). Per subset:
  sK     silhouette at the chosen k
  neff   effective number of groups = exp(entropy of the group-size fractions)  (k equal groups: k; one big group: ~1)
  K      the chosen k
  crisp  sK x neff
mean over the 10 subsets. Networks with fewer than n active neurons of a population: NaN for that population.

    CMC_FRONT=f66 python results/scripts/compute/neff_fixed_n.py [--jobs 12]
      -> results/cache/front_all_f66/sil_fixed_n/{neff_fixed_n.csv, neff_summary.txt}
    CMC_FRONT=f66 python results/scripts/compute/neff_fixed_n.py --summary-only        (summary from the csv)
Maps: neff_front_map.py. Text output only.
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import argparse
import os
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
    raise SystemExit("neff_fixed_n.py is for CMC_FRONT=f66 only")

CACHE = REPO / "results/cache/front_all_f66"
OUT = CACHE / "sil_fixed_n"
N_FIX = {"E": 40, "I": 15}
N_SUB = 10
N_E = 204                                    # E neurons (frac_e 0.8 of 256)
K_MAX = 20
COLS = ("sK", "neff", "K", "crisp")
PREFIX = "/home/go23tan/canonical_mc/"


def one(run, point, seed, path):
    import warnings
    import torch
    from fig_tv_ei_fanin import cluster_pop
    warnings.filterwarnings("ignore")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    tv = np.asarray(ck["task_variance"], dtype=float)
    n_e = int(tv.shape[1] * ck["model_kwargs"].get("frac_e", 0.8))         # as DaleRNN: 204 of 256
    assert n_e == N_E, n_e
    total = tv.sum(0)
    active = total > 1e-2 * total.max()
    norm = tv / np.maximum(tv.max(0, keepdims=True), 1e-30)
    out = dict(run=run, point=point, seed=int(seed))
    idx = np.arange(tv.shape[1])
    for pop, sel in (("E", idx < n_e), ("I", idx >= n_e)):
        units = np.flatnonzero(active & sel)
        n = N_FIX[pop]
        out[f"n_active_{pop}"] = len(units)
        if len(units) < n:
            for c in COLS:
                out[f"{c}_{pop}"] = np.nan
            continue
        rng = np.random.default_rng(zlib.crc32(f"{run}/{point}/{int(seed)}/{pop}".encode()))
        vals = []
        for _ in range(N_SUB):
            sub = np.sort(rng.choice(units, n, replace=False))
            lab, K, sil = cluster_pop(norm[:, sub], K_MAX)
            sz = np.bincount(lab) / len(lab)
            sz = sz[sz > 0]
            neff = float(np.exp(-(sz * np.log(sz)).sum()))
            vals.append((sil[K], neff, K, sil[K] * neff))
        for c, x in zip(COLS, np.mean(vals, 0)):
            out[f"{c}_{pop}"] = float(x)
    return out


# ---------------------------------------------------------------- summary
def partial_spearman(y, x, z):
    """Spearman of y and x holding z fixed: Pearson of the rank residuals (ranks of y and x regressed on ranks of z)."""
    from scipy.stats import rankdata
    ry, rx, rz = rankdata(y), rankdata(x), rankdata(z)
    A = np.c_[np.ones_like(rz), rz]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    return float(np.corrcoef(ey, ex)[0, 1])


def points(d):
    """Per front point: mean over its seeds (NaN seeds skipped), costs from metrics_points.csv (seed means)."""
    cols = [f"{c}_{pop}" for c in COLS for pop in "EI"]
    pts = pd.read_csv(CACHE / "metrics_points.csv")[["run", "point", "metabolic_cost", "wiring_cost"]]
    q = d.groupby(["run", "point"])[cols].mean().reset_index().merge(pts, on=["run", "point"])
    q["lr"], q["lw"] = np.log10(q.metabolic_cost), np.log10(q.wiring_cost)
    return q


def summary(d):
    from scipy.stats import spearmanr
    q = points(d)
    b = q[q.point != "control"]
    unc = q[q.point == "control"].iloc[0]
    L = [f"neff_fixed_n.py (CMC_FRONT=f66): {len(d)} networks, {N_SUB} random subsets of "
         f"{N_FIX['E']} active E / {N_FIX['I']} active I; k-means k = 2..min(20, n-1), k = highest local silhouette peak",
         f"skipped (too few active): E {int(d.neff_E.isna().sum())}, I {int(d.neff_I.isna().sum())} networks; "
         f"points: {len(b)} front points (5-seed means) + unconstrained (3 seeds)",
         "partial = Spearman on rank residuals; lr = log10 rate cost, lw = log10 synaptic cost; "
         "thirds = tertiles of the rate cost over the 66 points (tight = lowest rate cost)", ""]
    for pop in "EI":
        for c in COLS:
            v = f"{c}_{pop}"
            bb = b.dropna(subset=[v])
            t = pd.qcut(bb.lr, 3, labels=False).to_numpy()
            # seeds: within-point SD (median over points) vs SD of the point means; per-seed rho with log rate
            m = d.merge(q[["run", "point", "lr", "lw"]], on=["run", "point"])
            mb = m[m.point != "control"]
            within = mb.groupby("point")[v].std().median()
            per_seed = [spearmanr(s.lr, s[v], nan_policy="omit")[0] for _, s in mb.groupby("seed")]
            L.append(f"{v:8s} median {bb[v].median():6.2f} [10-90%: {bb[v].quantile(.1):.2f}-{bb[v].quantile(.9):.2f}]  "
                     f"rho rate {spearmanr(bb.lr, bb[v])[0]:+.2f} syn {spearmanr(bb.lw, bb[v])[0]:+.2f}  "
                     f"partial rate|syn {partial_spearman(bb[v], bb.lr, bb.lw):+.2f} "
                     f"syn|rate {partial_spearman(bb[v], bb.lw, bb.lr):+.2f}  unconstrained {unc[v]:.2f}")
            L.append(f"{'':8s} tightest-rate third {bb[v][t == 0].mean():.2f} vs loosest {bb[v][t == 2].mean():.2f} "
                     f"(medians {bb[v][t == 0].median():.2f} vs {bb[v][t == 2].median():.2f});  seed SD within a point "
                     f"(median) {within:.2f} vs SD of point means {bb[v].std():.2f};  per-seed rho rate "
                     f"{min(per_seed):+.2f} to {max(per_seed):+.2f}")
        L.append("")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.summary_only:
        from joblib import Parallel, delayed
        nets = pd.read_csv(CACHE / "metrics.csv")[["run", "point", "seed", "path"]]
        nets["path"] = nets.path.str.replace(PREFIX, str(REPO).replace("\\", "/") + "/", regex=False)
        t0 = time.time()
        res = Parallel(n_jobs=a.jobs)(delayed(one)(r.run, r.point, r.seed, r.path) for r in nets.itertuples())
        d = pd.DataFrame(res)
        d = d[["run", "point", "seed", "n_active_E", "n_active_I"]
              + [f"{c}_{pop}" for pop in "EI" for c in COLS]]
        d.to_csv(OUT / "neff_fixed_n.csv", index=False)
        print(f"{time.time() - t0:.0f} s, {len(d)} networks -> {OUT / 'neff_fixed_n.csv'}")
    d = pd.read_csv(OUT / "neff_fixed_n.csv")
    txt = summary(d)
    (OUT / "neff_summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
