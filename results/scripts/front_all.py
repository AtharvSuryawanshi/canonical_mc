"""Analyses across the whole Yang-battery front: every saved network, from any run, treated alike.

Networks (`networks()`): Filippo's 90 front points x 5 seeds (`front90`), our 5 points x 5 seeds (`front4`: control,
loose, firing, wiring, both) and the older 4 points x 5 seeds (`4pt`: A3, B0, C0; its control is a near-duplicate
of front4's, same budgets and seeds, and is left out). Training settings are identical in all three (checked
2026-12-02: of 42 stored settings only the two budgets differ). A network is (run, point, seed); `run` is kept only as
a label (seeds of different runs are different networks: block = run x seed). Costs and accuracy come from each run's
runs.csv.

Parts, each cached per network as results/cache/front_all/<run>/<point>_s<seed>_<part>.json (resumable):
  l2l     like-to-like AUC for E->E, E->I, I->E, I->I, as `like2like.py --basis task`: active neurons (total task
          variance > 1% of the max), per-task task-variance profile / its max, Pearson similarity, connected =
          |W| / c_pre > 0.01, AUC = P(similarity of a connected pair > of an unconnected one); null: profiles shuffled
          within E and within I (N_SHUFFLE), two-sided p.
  tv      per population (E, I, active neurons): tasks per neuron (normalized task variance > 0.5); k-means on the
          profiles for k = 2-20 (fig_tv_ei_fanin.cluster_pop): chosen k (highest local silhouette peak, k > 2), its
          silhouette, best silhouette over k = 3-20.
  motifs  binary connections (|W| / c > 0.01), all neurons: reciprocity P(a<->b) / (P(a->b) P(b->a)) for E<->E, I<->I,
          E<->I, null = senders shuffled per target (N_PERM); triad census of E->E vs Song et al. 2005's pair null
          (observed / expected for 030T, 030C, 120 = 120D+120U+120C, 210, 300).
  motifs9 the 9 typed motifs chosen for the front, as on the motif slides (motif_typed.counts / .shuffle): E<->E,
          E<->I, I<->I reciprocal, feedforward inhibition, lateral inhibition, disinhibition, shared inhibition
          (I -> E1, I -> E2), E feedforward triangle, clustered E triads (reciprocal E pair both linked to a third E);
          plus E cycle and inhibition onto sender. All neurons, M[pre, post] = |W| / c; counted (M > 0.01) and
          weighted (M), each a sum of edge products; null: per target, E senders shuffled among E and I senders among
          I (N_SHUF9); observed, null mean, ratio = observed / null mean, p_up = fraction of shuffles >= observed.
  lesion  task-group lesions, mean-clamped (lesion_taskgroups.py, batched, exact): per task the top-m neurons by raw
          task variance, SIZES = E 10, E 20, I 2 (where the 4 points differed most); N_RAND random groups of m active
          neurons per size; family specificity (damage on the other tasks of the group's family / on other families),
          own-task, same-family, other-family and random-group damage, own / other-task ratio.

    python results/scripts/front_all.py --parts l2l,tv,motifs --jobs 4             (CPU, here: ~1 h for all)
    python results/scripts/front_all.py --parts lesion --device cuda --jobs 4      (GPU)
    python results/scripts/front_all.py --parts motifs9 --jobs 4                   (CPU only, ~2 s per network)
    python results/scripts/front_all.py --shard 3 --n-shards 16 ...                (one Slurm array task)
    python results/scripts/front_all.py --aggregate                                (tables + figures)
    python results/scripts/front_all.py --check                                    (vs the existing 4-point results)
    python results/scripts/front_all.py --slim OUT                                 (weights-only copies, ~0.7 MB each)
On LRZ: slurm/front_all.sjob. --runs-root DIR reads the weights from DIR/runs/moo_zoom/... (e.g. the slim copies);
runs.csv is read from there too if present (the slim copies carry it), else from the repo.
"""
import argparse
import contextlib
import io
import json
import multiprocessing as mp
import os
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parents[2]
CACHE = REPO / "results/cache/front_all"
FIGS = REPO / "results/front_all"
RUNS_ALL = {"front90": "runs/moo_zoom/dale_all_front90_fanin_150k_yang_seeds1to4",
            "front4": "runs/moo_zoom/dale_all_woutfree_fanin_front4_5seed_150k_yang",
            "4pt": "runs/moo_zoom/dale_all_woutfree_fanin_4pt_5seed_150k_yang"}
SKIP = {("4pt", "control")}
PARTS = ("l2l", "tv", "motifs", "lesion", "sparse", "motifs9")       # append only: the index seeds rng_for
SPARSE_THR = (0.01, 0.05, 0.10)
THRESH, N_SHUFFLE, N_PERM, N_RAND, K_MAX = 1e-2, 500, 200, 20, 20
SIZES = (("E", 10), ("E", 20), ("I", 2))
QUADS = ("EE", "EI", "IE", "II")
TRIADS = ("030T", "030C", "120", "210", "300")
N_SHUF9 = 100                                                                     # as motif_typed.NPERM (slides)
MOTIFS9 = ("ee_recip", "ei_recip", "ii_recip", "ffi", "lateral", "disinh", "shared_inh", "e_fftri", "e_clust",
           "e_cycle", "loop_inh")


# ------------------------------------------------------------------ networks

def networks(root=REPO):
    rows = []
    for run, rel in RUNS_ALL.items():
        table = Path(root) / rel / "runs.csv"                    # the slim copies carry their table
        d = pd.read_csv(table if table.exists() else REPO / rel / "runs.csv")
        d = d[[(run, p) not in SKIP for p in d.point]].copy()
        d["run"] = run
        d["path"] = [str(Path(root) / rel / p / f"seed_{s:02d}.pt") for p, s in zip(d.point, d.seed)]
        rows.append(d[["run", "point", "seed", "rate_budget", "conn_budget", "min_task_acc", "mean_acc",
                       "metabolic_cost", "wiring_cost", "conn_frac", "path"]])
    d = pd.concat(rows, ignore_index=True)
    d["feasible"] = d.min_task_acc >= 0.6
    return d


def cache_file(run, point, seed, part):
    return CACHE / run / f"{point}_s{seed}_{part}.json"


def rng_for(run, point, seed, part):
    return np.random.default_rng([zlib.crc32(f"{run}/{point}".encode()), int(seed), PARTS.index(part)])


def _base(model, ck):
    tv = np.asarray(ck["task_variance"], float)                                  # (tasks, N), raw
    total = tv.sum(0)
    active = total > 1e-2 * total.max()
    Wn = np.abs(model.effective_w_rec().detach().cpu().numpy()) / model.ei_row_scale().detach().cpu().numpy()[:, None]
    np.fill_diagonal(Wn, 0.0)
    return tv, active, Wn                                                         # Wn[pre, post]


# ------------------------------------------------------------------ parts

def _auc(sim, conn):
    n1, n0 = conn.sum(), (~conn).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    return (rankdata(sim)[conn].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def part_l2l(model, ck, rng):
    tv, active, Wn = _base(model, ck)
    units = np.flatnonzero(active)
    F = tv[:, units] / tv[:, units].max(0, keepdims=True)
    S = np.corrcoef(F.T)
    C = Wn[np.ix_(units, units)] > THRESH
    isE = units < model.n_e
    off = ~np.eye(len(units), dtype=bool)
    pop = lambda c: isE if c == "E" else ~isE
    masks = {q: off & np.outer(pop(q[0]), pop(q[1])) for q in QUADS}
    obs = {q: _auc(S[mk], C[mk]) for q, mk in masks.items()}
    iE, iI = np.flatnonzero(isE), np.flatnonzero(~isE)
    null = {q: [] for q in QUADS}
    for _ in range(N_SHUFFLE):
        perm = np.arange(len(units))
        perm[iE], perm[iI] = rng.permutation(iE), rng.permutation(iI)
        Sp = S[np.ix_(perm, perm)]
        for q, mk in masks.items():
            null[q].append(_auc(Sp[mk], C[mk]))
    out = dict(n_active_E=int(isE.sum()), n_active_I=int((~isE).sum()))
    for q, mk in masks.items():
        nul = np.array(null[q])
        out[f"auc_{q}"] = obs[q]
        out[f"auc_{q}_null"] = float(np.nanmean(nul))
        out[f"auc_{q}_p"] = float((np.sum(np.abs(nul - 0.5) >= abs(obs[q] - 0.5)) + 1) / (len(nul) + 1))
        out[f"n_conn_{q}"] = int(C[mk].sum())
    return out


def part_tv(model, ck, rng):
    from fig_tv_ei_fanin import cluster_pop
    tv, active, _ = _base(model, ck)
    norm = tv / np.maximum(tv.max(0, keepdims=True), 1e-30)
    idx = np.arange(model.n_rnn)
    out = {}
    for pop, sel in (("E", idx < model.n_e), ("I", idx >= model.n_e)):
        units = np.flatnonzero(active & sel)
        out[f"tasks_{pop}"] = float((norm[:, units] > 0.5).sum(0).mean())
        _, K, sil = cluster_pop(norm[:, units], K_MAX)
        out[f"k_{pop}"] = int(K)
        out[f"sil_k_{pop}"] = float(sil[K])
        out[f"sil_best_{pop}"] = float(max(v for k, v in sil.items() if k >= 3))
        out[f"sil_curve_{pop}"] = {int(k): float(v) for k, v in sil.items()}
    return out


def _permute_targets(A, rng, square):
    """Each target (column) keeps its inputs; which neuron sends them is shuffled (diagonal kept empty if square)."""
    if not square:
        return np.take_along_axis(A, rng.random(A.shape).argsort(0), 0)
    n = A.shape[0]
    off = ~np.eye(n, dtype=bool)
    v = A.T[off.T].reshape(n, n - 1).T
    v = np.take_along_axis(v, rng.random(v.shape).argsort(0), 0)
    out = np.zeros_like(A)
    out.T[off.T] = v.T.ravel()
    return out


def _triad_null(pn, pu, pb):
    """P(triad class) when the 3 pairs are independent: none / a->b / b->a / both with the measured rates."""
    import itertools

    import networkx as nx
    out = dict.fromkeys(nx.algorithms.triads.TRIAD_NAMES, 0.0)
    for states in itertools.product(range(4), repeat=3):
        G = nx.DiGraph()
        G.add_nodes_from(range(3))
        pr = 1.0
        for (a, b), st in zip([(0, 1), (0, 2), (1, 2)], states):
            pr *= (pn, pu / 2, pu / 2, pb)[st]
            if st in (1, 3):
                G.add_edge(a, b)
            if st in (2, 3):
                G.add_edge(b, a)
        out[next(k for k, v in nx.triadic_census(G).items() if v)] += pr
    return out


def part_motifs(model, ck, rng):
    from math import comb

    import networkx as nx
    _, _, Wn = _base(model, ck)
    ne = model.n_e
    C = Wn > THRESH
    EE, II, EI, IE = C[:ne, :ne], C[ne:, ne:], C[:ne, ne:], C[ne:, :ne]
    offE, offI = ~np.eye(ne, dtype=bool), ~np.eye(II.shape[0], dtype=bool)
    sq = lambda A, off: (A & A.T)[off].mean() / max(A[off].mean() ** 2, 1e-12)
    ei = lambda a, b: (a & b.T).mean() / max(a.mean() * b.mean(), 1e-12)
    out = dict(p_EE=float(EE[offE].mean()), p_II=float(II[offI].mean()), p_EI=float(EI.mean()), p_IE=float(IE.mean()),
               recip_EE=float(sq(EE, offE)), recip_II=float(sq(II, offI)), recip_EI=float(ei(EI, IE)))
    nE, nI, nEI = [], [], []
    for _ in range(N_PERM):
        nE.append(sq(_permute_targets(EE, rng, True), offE))
        nI.append(sq(_permute_targets(II, rng, True), offI))
        nEI.append(ei(_permute_targets(EI, rng, False), IE))
    out.update(recip_EE_null=float(np.mean(nE)), recip_II_null=float(np.mean(nI)), recip_EI_null=float(np.mean(nEI)))
    iu = np.triu_indices(ne, 1)
    ab, ba = EE[iu], EE.T[iu]
    pb, pu = (ab & ba).mean(), (ab ^ ba).mean()
    obs = nx.triadic_census(nx.from_numpy_array(EE.astype(int), create_using=nx.DiGraph))
    exp = {k: v * comb(ne, 3) for k, v in _triad_null(1 - pb - pu, pu, pb).items()}
    for t in TRIADS:
        keys = ("120D", "120U", "120C") if t == "120" else (t,)
        o, e = sum(obs[k] for k in keys), sum(exp[k] for k in keys)
        out[f"triad_{t}_n"], out[f"triad_{t}_exp"] = int(o), float(e)
        out[f"triad_{t}"] = float(o / e) if e > 0 else float("nan")
    return out


def part_motifs9(model, ck, rng):
    from motif_typed import counts, shuffle
    _, _, Wn = _base(model, ck)
    ne = model.n_e
    out = {}
    for kind, M in (("count", (Wn > THRESH).astype(float)), ("weighted", Wn)):
        obs = counts(M, ne, False)
        null = [counts(shuffle(M, ne, rng), ne, False) for _ in range(N_SHUF9)]
        for k in MOTIFS9:
            nk = np.array([n[k] for n in null])
            out[f"m9_{kind}_{k}_obs"] = float(obs[k])
            out[f"m9_{kind}_{k}_null"] = float(nk.mean())
            out[f"m9_{kind}_{k}"] = float(obs[k] / max(nk.mean(), 1e-12))
            out[f"m9_{kind}_{k}_pup"] = float((nk >= obs[k]).mean())
    return out


def _treves_rolls(r, axis):
    """Sparseness (Treves & Rolls 1991; Vinje & Gallant 2000): 0 = equal everywhere, 1 = a single nonzero entry."""
    n = r.shape[axis]
    a = r.mean(axis) ** 2 / np.maximum((r ** 2).mean(axis), 1e-30)
    return (1 - a) / (1 - 1 / n)


def part_sparse(model, ck, rng):
    """Silencing vs specialisation, from the stored per-task mean rates (no simulation). Per population: fraction of
    neurons whose mean rate over tasks is above 1 / 5 / 10% of the population's maximum; lifetime sparseness over the
    20 tasks among those neurons; population sparseness per task over all neurons of the population, mean over tasks;
    tasks per neuron (normalized TV > 0.5) among neurons whose total TV is above 1 / 5 / 10% of the network's maximum
    (1% = the usual `tasks_E`)."""
    R = np.asarray(ck["mean_rate"], float)                                       # (tasks, N), post-fixation mean
    tv = np.asarray(ck["task_variance"], float)
    total = tv.sum(0)
    norm = tv / np.maximum(tv.max(0, keepdims=True), 1e-30)
    idx = np.arange(model.n_rnn)
    out = {}
    for pop, sel in (("E", idx < model.n_e), ("I", idx >= model.n_e)):
        r = R[:, sel]
        m = r.mean(0)
        out[f"rate_mean_{pop}"] = float(m.mean())
        out[f"pop_sparse_{pop}"] = float(np.mean(_treves_rolls(r, axis=1)))
        for t in SPARSE_THR:
            k = f"{pop}{int(t * 100)}"
            act = m > t * m.max()
            out[f"frac_active_{k}"] = float(act.mean())
            out[f"life_sparse_{k}"] = float(np.mean(_treves_rolls(r[:, act], axis=0))) if act.any() else float("nan")
            strong = sel & (total > t * total.max())
            out[f"tasks_tv{int(t * 100)}_{pop}"] = (float((norm[:, strong] > 0.5).sum(0).mean())
                                                   if strong.any() else float("nan"))
            out[f"frac_tv{int(t * 100)}_{pop}"] = float(strong.sum() / sel.sum())
    return out


def part_lesion(model, ck, rng, cfg, device):
    from lesion_taskgroups import family_scores, lesion_changes, summary
    tv, active, _ = _base(model, ck)
    tasks = list(ck["active_tasks"])
    ne = model.n_e
    sets = {}
    for pop, m in SIZES:
        lo, hi = (0, ne) if pop == "E" else (ne, model.n_rnn)
        sets[f"{pop}{m}"] = [lo + np.argsort(-tv[a, lo:hi])[:m] for a in range(len(tasks))]
        act = lo + np.flatnonzero(active[lo:hi])
        sets[f"{pop}{m}_rand"] = [rng.choice(act, m, replace=False) for _ in range(N_RAND)]
    base, D = lesion_changes(model, cfg, ck, sets, device=device)
    out = dict(intact=base.tolist())
    for pop, m in SIZES:
        v = dict(tasks=tasks, d_mean=D[f"{pop}{m}"], r_mean=D[f"{pop}{m}_rand"])
        f, s = family_scores(v, "mean"), summary(v, "mean")
        k = f"les_{pop}{m}"
        out.update({f"{k}_fam": float(f["ratio"]), f"{k}_own": float(f["own"]), f"{k}_same": float(f["same"]),
                    f"{k}_other": float(f["other"]), f"{k}_rand": float(f["rand"]),
                    f"{k}_task_ratio": float(s["own"] / max(s["other"], 1e-9)),
                    f"{k}_D": D[f"{pop}{m}"].round(5).tolist(), f"{k}_R": D[f"{pop}{m}_rand"].round(5).tolist()})
    return out


# ------------------------------------------------------------------ running

def work(args):
    row, parts, threads, device, force = args
    torch.set_num_threads(threads)
    todo = [p for p in parts if force or not cache_file(row["run"], row["point"], row["seed"], p).exists()]
    if not todo:
        return row["run"], row["point"], row["seed"], "cached", 0.0
    t0 = time.time()
    if set(todo) <= {"sparse"}:                    # stored rates only: skip rebuilding the model (14 s vs 0.6 s)
        from types import SimpleNamespace
        ck = torch.load(row["path"], map_location="cpu", weights_only=False)
        kw = ck["model_kwargs"]
        model, cfg = SimpleNamespace(n_rnn=kw["n_neurons"], n_e=int(kw["n_neurons"] * kw["frac_e"])), None
    else:
        from cmc.train_cog import load_checkpoint
        with contextlib.redirect_stdout(io.StringIO()):
            model, cfg, ck = load_checkpoint(row["path"])
    for part in todo:
        rng = rng_for(row["run"], row["point"], row["seed"], part)
        with torch.no_grad():
            if part == "lesion":
                res = part_lesion(model, ck, rng, cfg, device)
            else:
                res = {"l2l": part_l2l, "tv": part_tv, "motifs": part_motifs, "sparse": part_sparse,
                       "motifs9": part_motifs9}[part](model, ck, rng)
        f = cache_file(row["run"], row["point"], row["seed"], part)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(dict(run=row["run"], point=row["point"], seed=int(row["seed"]), **res)))
    return row["run"], row["point"], row["seed"], ",".join(todo), time.time() - t0


def run_all(parts, jobs, threads, device, shard, n_shards, root, limit, only, force):
    net = networks(root)
    if only:
        net = net[net.run.isin(only.split(","))]
    net = net.iloc[shard::n_shards]
    if limit:
        net = net.head(limit)
    rows = net.to_dict("records")
    print(f"{len(rows)} networks, parts {parts}, {jobs} jobs x {threads} threads, device {device}", flush=True)
    args = [(r, parts, threads, device, force) for r in rows]
    t0 = time.time()
    if jobs == 1:
        it = map(work, args)
    else:
        pool = mp.get_context("spawn").Pool(jobs)                                 # spawn: safe with CUDA
        it = pool.imap_unordered(work, args)
    for i, (run, point, seed, what, dt) in enumerate(it, 1):
        print(f"[{i}/{len(rows)}] {run}/{point}/s{seed}: {what} {dt:.0f} s (elapsed {time.time() - t0:.0f} s)",
              flush=True)


def slim(out):
    """Weights-only copies (no per-step training history): ~0.7 MB instead of ~10.7 MB per network, plus each run's
    runs.csv / summary.json, mirroring the repo layout under OUT (use as --runs-root OUT)."""
    import shutil
    for rel in RUNS_ALL.values():
        for name in ("runs.csv", "summary.json"):
            if (REPO / rel / name).exists():
                (Path(out) / rel).mkdir(parents=True, exist_ok=True)
                shutil.copy2(REPO / rel / name, Path(out) / rel / name)
    for r in networks().to_dict("records"):
        dst = Path(out) / Path(r["path"]).relative_to(REPO)
        if dst.exists():
            continue
        ck = torch.load(r["path"], map_location="cpu", weights_only=False)
        ck.pop("history", None)
        dst.parent.mkdir(parents=True, exist_ok=True)
        torch.save(ck, dst)
    print("->", out)


# ------------------------------------------------------------------ aggregate

def table():
    net = networks()
    for part in PARTS:
        rows = [json.loads(f.read_text()) for f in sorted(CACHE.glob(f"*/*_{part}.json"))]
        if not rows:
            continue
        d = pd.DataFrame(rows)
        d = d[[c for c in d.columns if not (c.endswith("_D") or c.endswith("_R") or c.startswith("sil_curve")
                                            or c == "intact")]]
        net = net.merge(d, on=["run", "point", "seed"], how="left")
    net["feasible"] = net.feasible.astype(int)
    net["log_rate"], net["log_syn"] = np.log10(net.metabolic_cost), np.log10(net.wiring_cost)
    return net


METRICS = {
    "like-to-like": ["auc_EE", "auc_EI", "auc_IE", "auc_II"],
    "task variance": ["tasks_E", "tasks_I", "sil_best_E", "sil_best_I", "k_E", "k_I"],
    "motifs": ["recip_EE", "recip_II", "recip_EI", "triad_030T", "triad_030C", "triad_120"],
    "sparseness": ["frac_active_E5", "frac_active_E10", "life_sparse_E5", "pop_sparse_E", "tasks_tv10_E",
                   "frac_active_I5", "life_sparse_I5", "tasks_tv10_I"],
    "motifs9 counted": [f"m9_count_{k}" for k in MOTIFS9[:9]],
    "motifs9 weighted": [f"m9_weighted_{k}" for k in MOTIFS9[:9]],
    "lesions": ["les_E10_fam", "les_E20_fam", "les_I2_fam", "les_E10_other", "les_E20_own", "les_I2_own"],
}


def aggregate():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = table()
    CACHE.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    d.to_csv(CACHE / "metrics.csv", index=False)
    cols = [c for c in d.columns if c not in ("run", "point", "seed", "path")]
    num = d[cols].select_dtypes("number").columns
    pts = d.groupby(["run", "point"])[list(num)].agg(["mean", "std"])
    pts.columns = [f"{a}" if b == "mean" else f"{a}_sd" for a, b in pts.columns]
    pts = pts.reset_index()
    pts["n"] = d.groupby(["run", "point"]).size().values
    pts.to_csv(CACHE / "metrics_points.csv", index=False)
    print("->", CACHE / "metrics.csv", "and metrics_points.csv:", len(d), "networks,", len(pts), "points")
    for name, ms in METRICS.items():
        ms = [m for m in ms if m in pts]
        if not ms:
            continue
        fig, axes = plt.subplots(len(ms), 2, figsize=(10, 2.6 * len(ms)), squeeze=False, constrained_layout=True)
        for r, m in enumerate(ms):
            for c, (x, col, lab, clab) in enumerate((("log_rate", "log_syn", "rate cost (log10)", "synaptic cost"),
                                                     ("log_syn", "log_rate", "synaptic cost (log10)", "rate cost"))):
                ax = axes[r, c]
                for run, mk, s in (("front90", "o", 22), ("front4", "*", 150), ("4pt", "s", 40)):
                    q = pts[pts.run == run]
                    sc = ax.scatter(q[x], q[m], c=q[col], cmap="viridis", marker=mk, s=s, edgecolors="k",
                                    linewidths=np.where(q.feasible < 1, 0.0, 0.4), vmin=pts[col].min(),
                                    vmax=pts[col].max())
                    if run != "front90":
                        for _, p in q.iterrows():
                            ax.annotate(p.point, (p[x], p[m]), xytext=(4, 3), textcoords="offset points", fontsize=7)
                ax.set_xlabel(lab, fontsize=8)
                ax.set_ylabel(m, fontsize=8)
                ax.tick_params(labelsize=7)
                ax.spines[["top", "right"]].set_visible(False)
                if r == 0:
                    fig.colorbar(sc, ax=ax, label=f"{clab} (log10)", shrink=0.8)
        fig.suptitle(f"{name}: one marker per budget point (mean over its seeds). o front90, * front4, square 4pt",
                     fontsize=9)
        out = FIGS / f"{name.replace(' ', '_').replace('-', '')}.png"
        fig.savefig(out, dpi=140)
        plt.close(fig)
        print("->", out)


MAPS = [("min_task_acc", "worst-task accuracy", "RdYlGn", None),
        ("auc_EE", "like-to-like AUC, E→E", "viridis", None), ("auc_IE", "like-to-like AUC, I→E", "viridis", None),
        ("tasks_E", "tasks per E neuron", "magma_r", None), ("tasks_I", "tasks per I neuron", "magma_r", None),
        ("sil_best_E", "best silhouette, E (k = 3-20)", "viridis", None),
        ("recip_EE", "E↔E reciprocity (log10, × chance)", "viridis", np.log10),
        ("recip_EI", "E↔I reciprocity (× chance)", "viridis", None),
        ("triad_030T", "E feed-forward triangles (log10, × pair null)", "viridis", np.log10),
        ("les_E10_fam", "lesion family specificity, 10 E", "viridis", None),
        ("les_E10_other", "lesion damage on other families, 10 E", "magma_r", None),
        ("les_I2_own", "lesion own-task damage, 2 I", "magma_r", None)]

SPARSE_MAPS = [("tasks_E", "tasks per E neuron (all active)", "magma_r", None),
               ("tasks_tv10_E", "tasks per E neuron (TV > 10% of max)", "magma_r", None),
               ("frac_active_E5", "fraction of E active (rate > 5% of max)", "viridis", None),
               ("life_sparse_E5", "E lifetime sparseness (active)", "viridis", None),
               ("pop_sparse_E", "E population sparseness", "viridis", None),
               ("frac_active_I5", "fraction of I active (rate > 5% of max)", "viridis", None),
               ("life_sparse_I5", "I lifetime sparseness (active)", "viridis", None),
               ("tasks_tv10_I", "tasks per I neuron (TV > 10% of max)", "magma_r", None)]


def maps(smoothing=1.0, max_gap=0.3, panels=None, name="front_maps", shape=(3, 4)):
    """The front seen from above (log rate cost x log synaptic cost), one panel per metric: point means (5 seeds) as
    dots, a thin-plate fit over them as the background, drawn only within max_gap (log10 units) of a point (smoothing on the standardized metric,
    as front_yang.surface), our named points as stars."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.interpolate import RBFInterpolator
    from scipy.spatial import Delaunay
    p = pd.read_csv(CACHE / "metrics_points.csv")
    P = p[["log_rate", "log_syn"]].to_numpy()
    xx, yy = np.meshgrid(np.linspace(P[:, 0].min(), P[:, 0].max(), 200), np.linspace(P[:, 1].min(), P[:, 1].max(), 200))
    G = np.c_[xx.ravel(), yy.ravel()]
    from scipy.spatial import cKDTree
    inside = (Delaunay(P).find_simplex(G) >= 0) & (cKDTree(P).query(G)[0] < max_gap)   # only near data
    named = p[p.run != "front90"]
    fig, axes = plt.subplots(*shape, figsize=(4.25 * shape[1], 3.85 * shape[0]), sharex=True, sharey=True,
                             constrained_layout=True)
    for ax, (m, title, cmap, tf) in zip(axes.ravel(), panels or MAPS):
        v = p[m].to_numpy(float)
        v = tf(v) if tf else v
        ok = np.isfinite(v)
        mu, sd = v[ok].mean(), v[ok].std()
        zz = RBFInterpolator(P[ok], (v[ok] - mu) / sd, kernel="thin_plate_spline", smoothing=smoothing)(G) * sd + mu
        zz[~inside] = np.nan
        lo, hi = np.nanpercentile(v, [2, 98])
        ax.contourf(xx, yy, zz.reshape(xx.shape), levels=np.linspace(lo, hi, 15), cmap=cmap, alpha=0.55, extend="both")
        sc = ax.scatter(P[ok, 0], P[ok, 1], c=v[ok], cmap=cmap, vmin=lo, vmax=hi, s=30, edgecolors="k", linewidths=0.4)
        nv = tf(named[m].to_numpy(float)) if tf else named[m].to_numpy(float)
        ax.scatter(named.log_rate, named.log_syn, c=nv, cmap=cmap, vmin=lo, vmax=hi, s=230, marker="*",
                   edgecolors="k", linewidths=0.8, zorder=5)
        for _, r in named.iterrows():
            ax.annotate(r.point, (r.log_rate, r.log_syn), xytext=(5, 4), textcoords="offset points", fontsize=7.5)
        ax.set_title(title, fontsize=10)
        fig.colorbar(sc, ax=ax, shrink=0.85, pad=0.01)
        ax.tick_params(labelsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("rate cost (log10)")
    for ax in axes[:, 0]:
        ax.set_ylabel("synaptic cost (log10)")
    fig.suptitle("The front from above: 98 budget points (dots: mean of 5 seeds; background: smooth fit, shown "
                 "only near data; stars: our named points). Colour = the metric.", fontsize=11)
    out = FIGS / f"{name}.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print("->", out)


def check():
    """The pipeline vs the existing 4-point results (front4 run): like-to-like AUCs (like2like_task.csv), tasks per
    neuron, lesion family specificity at E m = 10 / 20 and I m = 2 (lesion_taskgroups caches; different random
    groups, so only the task-group numbers must agree)."""
    d = table()
    f4 = d[d.run == "front4"]
    ref = pd.read_csv(REPO / "results/cache/front/like2like_task.csv")
    ref = ref[ref["mode"] == "trained"].pivot_table(index=["point", "seed"], columns="type", values="auc")
    if "auc_EE" in f4:
        m = f4.set_index(["point", "seed"])
        for q, t in zip(QUADS, ("E→E", "E→I", "I→E", "I→I")):
            j = m[[f"auc_{q}"]].join(ref[[t]], how="inner").dropna()
            print(f"l2l {q}: {len(j)} networks, max |diff| {np.abs(j[f'auc_{q}'] - j[t]).max():.2e}")
    if "tasks_E" in f4:
        print("tasks per E neuron by point:", f4.groupby("point").tasks_E.mean().round(2).to_dict())
    if "m9_count_ee_recip_obs" in f4:
        ref = pd.read_csv(REPO / "results/cache/front/motif_typed.csv").set_index(["point", "seed", "kind", "motif"])
        diffs, ratios = [], []
        for _, r in f4[f4.point.isin(("control", "firing", "wiring", "both"))].iterrows():
            for kind in ("count", "weighted"):
                for k in ref.index.get_level_values("motif").unique():
                    if f"m9_{kind}_{k}_obs" in r and (r.point, r.seed, kind, k) in ref.index:
                        o = ref.loc[(r.point, r.seed, kind, k)]
                        diffs.append(abs(o.obs - r[f"m9_{kind}_{k}_obs"]) / max(abs(o.obs), 1e-12))
                        ratios.append((o.ratio, r[f"m9_{kind}_{k}"]))
        ratios = np.array(ratios)
        print(f"motifs9 vs motif_typed.csv: {len(diffs)} values, max relative |diff| of observed "
              f"{max(diffs) if diffs else float('nan'):.1e}; ratios (different shuffles) median |diff| "
              f"{np.median(np.abs(ratios[:, 0] - ratios[:, 1])) if len(ratios) else float('nan'):.3f}")
    if "les_E10_fam" in f4:
        from lesion_taskgroups import family_scores, load, path
        for (pop, m) in SIZES:
            diffs = []
            for _, r in f4.iterrows():
                if (r.point in ("control", "firing", "wiring", "both") and path(r.point, r.seed, m, pop).exists()
                        and pd.notna(r[f"les_{pop}{m}_same"])):
                    old = family_scores(load(r.point, r.seed, m, pop), "mean")
                    diffs.append(abs(old["same"] - r[f"les_{pop}{m}_same"]) + abs(old["other"] - r[f"les_{pop}{m}_other"]))
            print(f"lesion {pop}{m}: {len(diffs)} networks, max |diff| same + other family damage "
                  f"{max(diffs) if diffs else float('nan'):.2e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="l2l,tv,motifs")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", 2)))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--shard", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--runs-root", default=str(REPO))
    ap.add_argument("--only", default="", help="comma-separated runs: front90,front4,4pt")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--maps", action="store_true", help="2D maps of every metric over the front")
    ap.add_argument("--slim", default="")
    a = ap.parse_args()
    if a.slim:
        slim(a.slim)
    elif a.aggregate:
        aggregate()
        maps()
        maps(panels=SPARSE_MAPS, name="front_maps_sparseness", shape=(2, 4))
    elif a.maps:
        maps()
        maps(panels=SPARSE_MAPS, name="front_maps_sparseness", shape=(2, 4))
    elif a.check:
        check()
    else:
        run_all([p for p in a.parts.split(",") if p], a.jobs, a.threads, a.device, a.shard, a.n_shards,
                a.runs_root, a.limit, a.only, a.force)
