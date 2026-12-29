"""Do the memory (k50) neurons carry the over-represented E-E motifs?

Per network: E->E block of Wn (counted: Wn > THRESH; weighted: Wn). Motif instances (ee_recip, e_fftri, e_cycle,
e_clust, same definitions as motif_typed.counts) split by the number of their neurons inside a neuron set G
(E members only). Observed vs the degree-preserving null of front_all.ms_null (100 samples, group fixed).

Class counts without enumerating instances: per (null) matrix compute the symmetric pair-participation matrix Q
(Q_uv = summed weight of instances containing both u and v) and the in-set triple count n3; then
    n2 = g'Qg/2 - 3 n3,   n1 = g'P - 2 n2 - 3 n3 (P_v = sum_u Q_uv / 2),   n0 = total - n1 - n2 - n3.
For ee_recip (pairs): n2 = g'Rg/2, n1 = g'R(1-g), n0 = rest.

    OMP_NUM_THREADS=1 python results/scripts/compute/memgroup_motifs.py --jobs 3     all networks (memory or anti separable), ~15 min
    python results/scripts/compute/memgroup_motifs_report.py > results/cache/front_all_f66/memgroup_motifs/report.txt
Written by a subagent in a scratch folder on 2026-12-29 (docs/HANDOFF.md 18.29), copied here with the output paths changed.
"""
import os
import sys
from pathlib import Path
os.environ.setdefault("CMC_FRONT", "f66")
REPO = str(Path(__file__).resolve().parents[3])
sys.path[:0] = [f"{REPO}/results/scripts/compute", f"{REPO}/results/scripts", REPO]
import argparse
import pickle
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(REPO) / "results/cache/front_all_f66/memgroup_motifs"     # report.txt (git)
RES = Path(REPO) / "runs/memgroup_motifs"                            # per-network pickles with the null samples (1.2 GB, not git)
MOTIFS = ("ee_recip", "e_fftri", "e_cycle", "e_clust")
N_RAND, N_DEG = 50, 50


# ------------------------------------------------------------------ class counts

def mats(EE):
    """Per matrix: totals, pair-participation matrices Q (symmetric, zero diagonal) and R for recip."""
    R = EE * EE.T
    S = EE + EE.T
    EE2 = EE @ EE
    Qo_ff = EE * (EE @ EE.T) + EE * (EE.T @ EE) + EE * EE2                 # roles (i,j), (j,k), (i,k) of i->j->k, i->k
    Qo_cy = EE * EE2.T                                                      # cycles through edge a->b
    RS = R @ S
    Q_cl = R * (S @ S) + S * RS + (S * RS).T
    np.fill_diagonal(Q_cl, 0.0)
    Q = {"e_fftri": Qo_ff + Qo_ff.T, "e_cycle": Qo_cy + Qo_cy.T, "e_clust": Q_cl}
    tot = {"ee_recip": R.sum() / 2, "e_fftri": (EE2 * EE).sum(), "e_cycle": np.trace(EE2 @ EE) / 3,
           "e_clust": (R * (S @ S)).sum() / 2}
    return dict(EE=EE, R=R, Q=Q, P={k: v.sum(1) / 2 for k, v in Q.items()}, tot=tot)


def within(A):
    """motif counts inside a small submatrix A (all nodes in the set)."""
    R = A * A.T
    S = A + A.T
    A2 = A @ A
    return {"e_fftri": (A2 * A).sum(), "e_cycle": np.trace(A2 @ A) / 3, "e_clust": (R * (S @ S)).sum() / 2}


def class_counts(m, sets, G):
    """sets: list of index arrays; G: [n_sets, ne] indicator. Returns {motif: [n_sets, 4]} counts by #members 0..3
    (ee_recip uses columns 0..2)."""
    out = {}
    R = m["R"]
    RG = G @ R                                                               # [s, ne]
    n2 = (RG * G).sum(1) / 2
    n1 = (RG * (1 - G)).sum(1)
    out["ee_recip"] = np.stack([m["tot"]["ee_recip"] - n1 - n2, n1, n2, np.zeros_like(n1)], 1)
    w = [within(m["EE"][np.ix_(s, s)]) if len(s) >= 3 else {k: 0.0 for k in m["Q"]} for s in sets]
    for k, Q in m["Q"].items():
        n3 = np.array([x[k] for x in w])
        n2 = ((G @ Q) * G).sum(1) / 2 - 3 * n3
        n1 = G @ m["P"][k] - 2 * n2 - 3 * n3
        out[k] = np.stack([m["tot"][k] - n1 - n2 - n3, n1, n2, n3], 1)
    return out


def brute(EE, g):
    """slow reference: enumerate instances (counted matrices only)."""
    ne = EE.shape[0]
    c = {k: np.zeros(4) for k in MOTIFS}
    idx = np.nonzero(EE)
    for i, j in zip(*idx):
        if i < j and EE[j, i]:
            c["ee_recip"][g[i] + g[j]] += EE[i, j] * EE[j, i]
    S = EE + EE.T
    for i in range(ne):
        for j in range(ne):
            if i == j or not EE[i, j]:
                continue
            for k in range(ne):
                if k in (i, j):
                    continue
                m = g[i] + g[j] + g[k]
                c["e_fftri"][m] += EE[i, j] * EE[j, k] * EE[i, k]
                c["e_cycle"][m] += EE[i, j] * EE[j, k] * EE[k, i] / 3
                if i < j:
                    c["e_clust"][m] += EE[i, j] * EE[j, i] * S[i, k] * S[k, j]
    return c


# ------------------------------------------------------------------ one network

def degree_matched(deg, members, pool, rng, near=5):
    """for each member, a random non-member active E among the `near` closest in degree (no replacement)."""
    avail = list(pool)
    out = []
    for v in rng.permutation(members):
        d = np.abs(deg[avail] - deg[v])
        cand = np.argsort(d, kind="stable")[:near]
        pick = avail[cand[rng.integers(len(cand))]]
        out.append(pick)
        avail.remove(pick)
    return np.array(sorted(out))


def analyse(row):
    import front_all as fa
    r = pd.Series(row)
    t0 = time.time()
    rng = np.random.default_rng([zlib.crc32(f"{r.run}/{r.point}".encode()), int(r.seed), 777])
    model, cfg, ck = fa.fast_model(r.path)
    tv, active, Wn = fa._base(model, ck)
    ne = model.n_e
    z = np.load(fa.CACHE / r.run / f"{r.point}_s{r.seed}_components.npz")
    comps = list(z["comps"])
    C = Wn > fa.THRESH
    deg = C[:ne, :ne].sum(0) + C[:ne, :ne].sum(1)                            # E->E in + out degree
    actE = np.flatnonzero(active[:ne])
    groups = {}
    for name in ("memory", "anti"):
        c = comps.index(name)
        if not z["separable"][c]:
            continue
        mem = z["members"][c]
        mem = mem[mem >= 0]
        assert len(mem) == z["k50"][c] == z["n_E"][c] + z["n_I"][c]
        memE = np.sort(mem[mem < ne])
        assert active[mem].all()
        groups[name] = dict(all=mem, E=memE, nI=int((mem >= ne).sum()))
    if not groups:
        return None
    # sets: group E parts, random sets and degree-matched sets of the same size
    sets, labels = [], []
    for name, gr in groups.items():
        k = len(gr["E"])
        sets.append(gr["E"]); labels.append((name, "group", 0))
        if k == 0:
            continue
        for i in range(N_RAND):
            sets.append(np.sort(rng.choice(actE, k, replace=False))); labels.append((name, "rand", i))
        pool = np.setdiff1d(actE, gr["E"])
        if len(pool) >= k:
            for i in range(N_DEG):
                sets.append(degree_matched(deg, gr["E"], pool, rng)); labels.append((name, "deg", i))
    G = np.zeros((len(sets), ne))
    for i, s in enumerate(sets):
        G[i, s] = 1
    samples, st = fa.ms_null(C, Wn, ne, rng, n_samp=100)
    res = {"labels": labels, "sizes": [len(s) for s in sets]}
    for kind, M0, ii in (("count", C.astype(float), 0), ("weighted", Wn.astype(float), 1)):
        obs = class_counts(mats(M0[:ne, :ne]), sets, G)
        null = [class_counts(mats(s[ii][:ne, :ne]), sets, G) for s in samples]
        res[kind] = {k: dict(obs=obs[k], null=np.stack([n[k] for n in null])) for k in MOTIFS}   # null: [100, s, 4]
    # density / degree for the memory group
    if "memory" in groups and len(groups["memory"]["E"]) >= 2:
        g = groups["memory"]["E"]
        rest = np.setdiff1d(actE, g)

        def dens(A):
            return dict(mm=A[np.ix_(g, g)].sum() / (len(g) * (len(g) - 1)), mr=A[np.ix_(g, rest)].mean(),
                        rm=A[np.ix_(rest, g)].mean(), rr=A[np.ix_(rest, rest)].sum() / (len(rest) * (len(rest) - 1)))
        res["dens_obs"] = dens(C.astype(float))
        res["dens_null"] = pd.DataFrame([dens(s[0]) for s in samples]).mean().to_dict()
        EE = C[:ne, :ne]
        res["deg"] = dict(in_mem=EE[:, g].sum(0).mean(), out_mem=EE[g].sum(1).mean(),
                          in_rest=EE[:, rest].sum(0).mean(), out_rest=EE[rest].sum(1).mean(),
                          inall_mem=C[:, g].sum(0).mean(), outall_mem=C[g].sum(1).mean(),
                          inall_rest=C[:, rest].sum(0).mean(), outall_rest=C[rest].sum(1).mean())
    res.update(run=r.run, point=r.point, seed=int(r.seed), lm=float(np.log10(r.metabolic_cost)),
               lw=float(np.log10(r.wiring_cost)), groups={k: dict(nE=len(v["E"]), nI=v["nI"], E=v["E"])
                                                          for k, v in groups.items()},
               n_actE=len(actE), t=time.time() - t0)
    RES.mkdir(exist_ok=True)
    with open(RES / f"{r.run}_{r.point}_s{r.seed}.pkl", "wb") as f:
        pickle.dump(res, f)
    return f"{r.run}/{r.point}/{r.seed} {time.time() - t0:.1f}s"


def selftest():
    rng = np.random.default_rng(0)
    ne = 30
    EE = (rng.random((ne, ne)) < 0.3).astype(float)
    np.fill_diagonal(EE, 0)
    sets = [np.array([0, 3, 5, 7, 11]), np.array([2, 4]), np.arange(10, 25)]
    G = np.zeros((3, ne))
    for i, s in enumerate(sets):
        G[i, s] = 1
    m = mats(EE)
    cc = class_counts(m, sets, G)
    for i, s in enumerate(sets):
        g = G[i].astype(int)
        b = brute(EE, g)
        for k in MOTIFS:
            assert np.allclose(cc[k][i], b[k]), (k, i, cc[k][i], b[k])
    from motif_typed import counts
    M = np.zeros((40, 40)); M[:ne, :ne] = EE
    ref = counts(M, ne, False)
    for k in MOTIFS:
        assert np.isclose(m["tot"][k], ref[k]), k
    print("selftest ok")


# ------------------------------------------------------------------ report

def load_all():
    out = []
    for f in sorted(RES.glob("*.pkl")):
        with open(f, "rb") as fh:
            out.append(pickle.load(fh))
    return out


def ratios(res, kind, motif, comp):
    """observed/null-mean per class for the group, rand and deg sets; p for the group."""
    lab = res["labels"]
    d = res[kind][motif]
    obs, nm = d["obs"], d["null"].mean(0)                      # [s, 4]
    with np.errstate(invalid="ignore", divide="ignore"):
        rat = obs / nm
        touch = obs[:, 1:].sum(1) / nm[:, 1:].sum(1)
        core = obs[:, 2:].sum(1) / nm[:, 2:].sum(1)
    p = (d["null"] >= obs[None]).mean(0)
    idx = {t: [i for i, l in enumerate(lab) if l[0] == comp and l[1] == t] for t in ("group", "rand", "deg")}
    return rat, touch, core, p, idx, obs, nm


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        raise SystemExit
    import front_all as fa
    d = fa.networks()
    todo = []
    for _, r in d.iterrows():
        if a.only and f"{r.point}:{r.seed}" not in a.only.split(","):
            continue
        if (RES / f"{r.run}_{r.point}_s{r.seed}.pkl").exists():
            continue
        todo.append(r.to_dict())
    print(len(todo), "networks", flush=True)
    if a.jobs == 1:
        for r in todo:
            print(analyse(r), flush=True)
    else:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(a.jobs) as pool:
            for msg in pool.imap_unordered(analyse, todo):
                print(msg, flush=True)


# ------------------------------------------------------------------ summary (python memwiring_report.py)
def summarise(allres, kind="count", comp="memory", min_e=3):
    rows = []
    for r in allres:
        if comp not in r["groups"] or r["groups"][comp]["nE"] < min_e:
            continue
        for m in MOTIFS:
            rat, touch, core, p, idx, obs, nm = ratios(r, kind, m, comp)
            g = idx["group"][0]
            exc = obs[g] - nm[g]
            tr, td = touch[idx["rand"]], touch[idx["deg"]]
            cr, cd = core[idx["rand"]], core[idx["deg"]]
            rows.append(dict(run=r["run"], point=r["point"], seed=r["seed"], lm=r["lm"], lw=r["lw"],
                             nE=r["groups"][comp]["nE"], nI=r["groups"][comp]["nI"], motif=m,
                             total=obs[g].sum() / nm[g].sum(), r0=rat[g, 0], touch=touch[g], core=core[g],
                             p_touch=(r[kind][m]["null"][:, g, 1:].sum(-1) >= obs[g, 1:].sum()).mean(),
                             touch_rand=np.nanmedian(tr), touch_deg=np.nanmedian(td) if len(td) else np.nan,
                             pct_rand=np.mean(tr < touch[g]), pct_deg=np.mean(td < touch[g]) if len(td) else np.nan,
                             core_rand=np.nanmedian(cr), core_deg=np.nanmedian(cd) if len(cd) else np.nan,
                             pctc_rand=np.nanmean(cr < core[g]), pctc_deg=np.nanmean(cd < core[g]) if len(cd) else np.nan,
                             share_null=nm[g, 1:].sum() / nm[g].sum(),
                             share_exc=exc[1:].sum() / exc.sum() if exc.sum() > 0 else np.nan))
    return pd.DataFrame(rows)
