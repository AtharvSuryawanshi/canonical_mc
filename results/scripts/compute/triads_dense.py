"""Dense E-triplet motifs over the front: the directed triad census of the E-E subgraph against the degree-preserving
null of part motifs9d (front_all.ms_null).

Per network: Wn = |W| / c with zero diagonal and C = Wn > THRESH exactly as front_all.part_motifs9d; ms_null(C, Wn, ne,
rng) with N_SHUF9D (100) samples, burn 10, space 1 (all four blocks are swapped, as in motifs9d, so the rng stream is
the same; only the E-E block is used here, M[pre, post], all E neurons as in motifs9d). Every unordered E triple is
classified by the induced subgraph of the counted matrix (the 16 MAN classes, Holland & Leinhardt); reported are the
connected classes with >= 3 edges: 030T, 030C, 111D, 111U (3 edges), 201, 120D, 120U, 120C (4), 210 (5), 300 (6).
  counted:  the number of E triples of the class.
  weighted: the sum over those triples of the product of Wn over the triple's counted edges (on the null samples: the
            class from the counted null s[0], the weights from the weighted null s[1]; ms_null keeps them in sync).
Per class and kind: obs, null (mean), null_sd, ratio = obs / null mean (NaN if 0), pup / pdown = fraction of samples
>= / <= obs. Also n_E_active (front_all._base: task variance > 1% of the max) and n_edges_EE.

Vectorised: all C(ne, 3) triples (i < j < k) once, per matrix the 6 edge bits -> a 6-bit code -> class through a 64-entry
table (built with networkx.triadic_census on the 64 three-node graphs), then np.bincount (weights = edge products).

rng: np.random.default_rng([crc32(run/point), seed, crc32("triads_dense")]); front_all.rng_for indexes its PARTS
tuple, which has no "triads_dense" and is not edited here.

    CMC_FRONT=l1 python results/scripts/compute/triads_dense.py --only control:0 f10:0       (test, prints the ratios)
    CMC_FRONT=l1 python results/scripts/compute/triads_dense.py --jobs 32                    (all; resumes from the CSV)
Output: one row per network in <front_all CACHE>/triads_dense.csv (results/cache/front_all_l1/triads_dense.csv for l1).
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import argparse
import multiprocessing as mp
import os
import sys
import time
import zlib
from itertools import combinations

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import front_all as fa  # noqa: E402  (reads CMC_FRONT at import)

CSV = fa.CACHE / "triads_dense.csv"
CLASSES = ("030T", "030C", "111D", "111U", "201", "120D", "120U", "120C", "210", "300")
ALL16 = ("003", "012", "102", "021D", "021U", "021C", "111D", "111U", "030T", "030C", "201", "120D", "120U", "120C",
         "210", "300")
PAIRS = ((0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1))   # bit b of the code: edge PAIRS[b] (pre, post) in the triple


def _lut():
    """6-bit code -> index into ALL16, and one 3x3 representative adjacency per class (for the multiplicity check)."""
    import networkx as nx
    lut, rep = np.zeros(64, np.int64), {}
    for code in range(64):
        g = nx.DiGraph()
        g.add_nodes_from(range(3))
        A = np.zeros((3, 3))
        for b, (u, v) in enumerate(PAIRS):
            if code >> b & 1:
                g.add_edge(u, v)
                A[u, v] = 1
        name = [k for k, v in nx.triadic_census(g).items() if v == 1][0]
        lut[code] = ALL16.index(name)
        rep.setdefault(name, A)
    return lut, rep


LUT, REP = _lut()


def triples(ne):
    t = np.array(list(combinations(range(ne), 3)), dtype=np.int32)
    return t[:, 0], t[:, 1], t[:, 2]


def census(A, W, tri):
    """A bool (ne, ne), W float (ne, ne) or None; returns counted (16,), weighted (16,) per ALL16 class."""
    i, j, k = tri
    nodes = (i, j, k)
    code = np.zeros(len(i), np.int64)
    prod = np.ones(len(i)) if W is not None else None
    for b, (u, v) in enumerate(PAIRS):
        e = A[nodes[u], nodes[v]]
        code |= e.astype(np.int64) << b
        if W is not None:
            prod *= np.where(e, W[nodes[u], nodes[v]], 1.0)
    cls = LUT[code]
    cnt = np.bincount(cls, minlength=16).astype(float)
    wtd = np.bincount(cls, weights=prod, minlength=16) if W is not None else None
    return cnt, wtd


def one(row):
    t0 = time.time()
    model, _, ck = fa.fast_model(row["path"])
    _, active, Wn = fa._base(model, ck)
    ne = model.n_e
    C = Wn > fa.THRESH
    rng = np.random.default_rng([zlib.crc32(f"{row['run']}/{row['point']}".encode()), int(row["seed"]),
                                 zlib.crc32(b"triads_dense")])
    samples, st = fa.ms_null(C, Wn, ne, rng)
    tri = triples(ne)
    obs_c, obs_w = census(C[:ne, :ne], Wn[:ne, :ne], tri)
    null = [census(s[0][:ne, :ne] > 0, s[1][:ne, :ne], tri) for s in samples]
    out = dict(run=row["run"], point=row["point"], seed=int(row["seed"]), n_E=ne,
               n_E_active=int(active[:ne].sum()), n_edges_EE=int(C[:ne, :ne].sum()),
               ms_accept_EE=st["m9d_accept_EE"], ms_changed_EE=st["m9d_changed_EE"])
    for kind, o, nk in (("count", obs_c, np.array([n[0] for n in null])),
                        ("weighted", obs_w, np.array([n[1] for n in null]))):
        for c in CLASSES:
            x, v = nk[:, ALL16.index(c)], o[ALL16.index(c)]
            mu = x.mean()
            out[f"{kind}_{c}_obs"] = float(v)
            out[f"{kind}_{c}_null"] = float(mu)
            out[f"{kind}_{c}_null_sd"] = float(x.std())
            out[f"{kind}_{c}_ratio"] = float(v / mu) if mu > 0 else float("nan")
            out[f"{kind}_{c}_pup"] = float((x >= v).mean())
            out[f"{kind}_{c}_pdown"] = float((x <= v).mean())
    # non-induced feedforward triangles / 3-cycles of motifs9 (counted), rebuilt from the full census: the check
    # against m9d_count_e_fftri_obs / m9d_count_e_cycle_obs
    for key, f in (("e_fftri", lambda A: ((A @ A) * A).sum()), ("e_cycle", lambda A: np.trace(A @ A @ A) / 3)):
        out[f"check_{key}_from_census"] = float(sum(f(REP[c]) * obs_c[ALL16.index(c)] for c in ALL16))
    out["t"] = time.time() - t0
    return out


def _init():
    import torch
    torch.set_num_threads(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="point:seed ...")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--runs-root", default=str(fa.REPO))
    a = ap.parse_args()
    net = fa.networks(a.runs_root)
    if a.only:
        want = {(p, int(s)) for p, s in (x.split(":") for x in a.only)}
        net = net[[(p, s) in want for p, s in zip(net.point, net.seed)]]
    done = set()
    if CSV.exists():
        d = pd.read_csv(CSV)
        done = set(zip(d.run, d.point, d.seed))
    todo = [r for _, r in net.iterrows() if (r.run, r.point, int(r.seed)) not in done]
    print(f"CMC_FRONT={fa.FRONT}: {len(net)} networks selected, {len(net) - len(todo)} already in {CSV}, "
          f"{len(todo)} to do, {a.jobs} jobs", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.jobs, initializer=_init) as pool:
        for n, out in enumerate(pool.imap_unordered(one, [r.to_dict() for r in todo]), 1):
            pd.DataFrame([out]).to_csv(CSV, mode="a", header=not CSV.exists(), index=False)
            ratios = " ".join(f"{c} {out[f'count_{c}_ratio']:.2f}/{out[f'weighted_{c}_ratio']:.2f}"
                              for c in ("201", "120D", "120U", "120C", "210", "300"))
            print(f"[{n}/{len(todo)}] {out['point']}:{out['seed']} {out['t']:.0f} s, E edges {out['n_edges_EE']}, "
                  f"ratio count/weighted {ratios}  ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
