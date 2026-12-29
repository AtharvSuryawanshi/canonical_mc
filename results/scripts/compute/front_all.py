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
  motifs9d motifs9's 11 motifs (same matrices, counts and observed values) against a degree-preserving null: directed
          Maslov-Sneppen edge swaps (a->b, c->d -> a->d, c->b; no duplicates, no self-connections) on the counted
          edges, separately in the blocks EE, EI, IE, II, so every neuron keeps its in- and out-degree per block
          (isolated neurons stay isolated). Weighted: an edge's weight stays with its sender, the sub-threshold value
          it lands on moves to the vacated place, so each row's weights per block are permuted (out-strength kept,
          in-strength not); same swap sequence as counted. Chain per block: burn-in 10 |E_block| attempts, a sample
          every |E_block| attempts, N_SHUF9D samples; degrees and out-strengths asserted for every sample. m9d_<kind>_<k>
          (ratio, NaN if the null mean is 0), _obs, _null, _null_sd, _pup, _pdown; m9d_nedges / _accept / _changed
          (edges of the observed not in the last sample) per block; m9d_t. Under this null counted disinh and
          shared_inh (and weighted shared_inh) are fixed by the degrees (ratio exactly 1), counted lateral differs
          only through E<->I reciprocal pairs.
  weights connection sparsity and E/I balance, no simulation. w = |W| / c (as the synaptic cost and the 0.01 threshold),
          diagonal ignored; per block EE, EI, IE, II (pre -> post) and ALL: p = fraction of possible synapses with
          w > 0.01, S_kept = sum of w over those, pr_all = (sum w)^2 / (N sum w^2) over all N possible synapses,
          pr_kept = the same over the kept ones only, w_mean = mean w (ALL: = the synaptic cost). Balance from the stored
          post-fixation rates R (tasks x N) and raw |W|: mean E / I rate, rI / rE, inhibitory share of activity; total
          |W| from I senders / from E senders, and per target (median over E and over I targets); per target and task
          the E and I drives D_E = sum_{i in E} |W_ij| R_ti (D_I likewise), averaged over tasks: median D_I / D_E over E
          and I targets, Pearson / Spearman of D_E with D_I across neurons (all, E targets, I targets).
  popsparse population sparseness at each moment: the eval trials of cmc.runner.activity_summary (eval seeds, batch
          64, noise-free, easy task), rates from fixation onset on; at every (trial, time step), per population, the
          Treves-Rolls sparseness over its neurons (steps with all rates 0 skipped and counted) and the fraction active
          (r > 1% of the population's largest time-averaged rate); mean over steps and trials per task, then over
          tasks (pop_sparse_t_E/I, frac_active_t_E/I). The same two numbers from the time-averaged rates per task
          (pop_sparse_avg_*, frac_active_avg_*), and the max |difference| of those rates from ck["mean_rate"].
  l2ltop  like-to-like AUC as l2l, but "connected" = the k = round(x * n_pairs) strongest |W| / c of each type among the
          active pairs, x = 0.5 / 1 / 2 / 5 % (auctop_<0p5|1|2|5>_<type>, _null, _p, _k; n_kept_<type>): the same set
          everywhere on the front, where the 0.01 threshold keeps 0.17-76 % of synapses. NaN unless 20 <= k <= n_kept
          (pairs above 0.01: never pruned synapses). --aggregate --no-figs writes the tables only, with the number of
          valid networks per point (auctop_*_n).
  lesionw weight-matched random control for part lesion (E10, I2): per task the same top-m group T by raw task
          variance, and N_WMATCH control groups in which each neuron of T is replaced by a random active neuron of the
          same population among the K_NEAR nearest in log outgoing weight (sum_post |W| / c, diagonal 0), T excluded,
          no repeats. Same clamp and trials as part lesion, so the targeted changes are part lesion's les_*_D (checked
          identical on front4/control/s0; not recomputed). Stores the matched changes (lesw_*_W, groups x tasks,
          groups task-major) and the matched / targeted total outgoing weight (lesw_*_wratio).
  lesion  task-group lesions, mean-clamped (lesion_taskgroups.py, batched, exact): per task the top-m neurons by raw
          task variance, SIZES = E 10, E 20, I 2 (where the 4 points differed most); N_RAND random groups of m active
          neurons per size; family specificity (damage on the other tasks of the group's family / on other families),
          own-task, same-family, other-family and random-group damage, own / other-task ratio.
  hebb    fire together, wire together? Active neurons, w = |W| / c and connected = w > 0.01 as part l2l. Correlation
          matrices (Pearson, NaN for constant neurons), with the trials of part popsparse (eval seeds, batch 64,
          noise-free, easy task, from the end of fix1): sig_pool = over all tasks and eval seeds concatenated;
          sig_within = per task over (trial, time), then the mean over the tasks where both neurons vary; noise = per
          task the first eval seed's batch run HEBB_K = 5 times with recurrent noise (ck noise_level, torch seed k),
          residuals from the mean of the repeats, Pearson over (repeat, trial, time), mean over tasks as sig_within;
          init_sig_within / init_sig_pool = the same for the initial network of the seed (_init_model: the constructor
          without load_state_dict, compared with cmc.runner.make_fresh_model and the run's args: init_*_maxdiff). For
          C in sig_pool, sig_within, noise, init_sig_within and each type: auc_<C>_<q> with the l2l null (units
          shuffled within E and I, N_SHUFFLE) _null / _p; cmean / umean (connected / unconnected); rho_w (Spearman of w
          with C over kept synapses, NaN if < 20); auctop_<C>_<1|5>_<q> (the strongest 1 / 5 % of the type, as
          l2ltop); recip_<C>_<EE|II|EI>_<both|one|none> (mean C of reciprocal, one-way, unconnected pairs);
          frac_pos_<C>_IE (kept I->E synapses between positively correlated neurons). Training: w_init = |W_init| / c
          the same way; rho_dw / rho_lr (w - w_init, log10 w / w_init) over kept synapses and rho_dw_all over all pairs
          of the type, for sig_within, noise, init_sig_within. Structure only: auc_win_<q> (cosine of W_in columns),
          auc_wout_EE (cosine of W_out rows), same null. Checks: hebb_rate_maxrel (vs ck mean_rate), chk_<C>_asym /
          _diag / _min / _max / _nan, init_rho vs hebb_g. Full matrices (float16, active-neuron index `units`, ntask_*
          = tasks used per pair) in runs/hebb_mats/<run>/<point>_s<seed>.npz (not git).
  imotifs I-only triplets against the degree-preserving null of motifs9d (ms_null on the whole matrix with this
          part's seed; only its I->I block is used: every I neuron keeps its I->I in- and out-degree; weighted: weights
          stay with the sender). M = |W| / c on I->I, counted (M > 0.01) and weighted: i_cycle = trace(II^3) / 3 (I1->I2->I3
          ->I1), i_fftri = sum((II @ II) * II) (I1->I2->I3 and I1->I3), i_clust = clustered I triad (reciprocal I pair
          both linked to a third I, as e_clust), ii_recip (as motifs9d, a check). im_<kind>_<k> = observed / null mean
          (NaN if 0), _obs, _null, _null_sd, _pup, _pdown; im_nedges_II, im_accept_II, im_changed_II, im_n_active_I.
  wchange how far training moved each weight matrix from its initial value. Initial network rebuilt from the seed
          (_init_model; checked against cmc.runner.make_fresh_model: wc_init_*_maxdiff). For W_in (inputs x neurons;
          rows split into fix / stim / rule, columns into E / I targets), W_out (E neurons x outputs) and W_rec
          (w = |W| / c as everywhere, diagonal excluded; all and per block EE, EI, IE, II): rel = ||W - W0|| / ||W0||,
          nratio = ||W|| / ||W0|| (Frobenius), r = Pearson over entries of W with W0 (scale-free alignment; 1 = same
          pattern). W_rec also: r_kept (over the pairs kept, w > 0.01; NaN if < 20), auc_w0 = P(w0 of a kept pair > w0
          of a pruned pair) (did the survivors start strong?), p_kept. wc_<matrix>[_<group>]_<stat>.

    python results/scripts/compute/front_all.py --parts l2l,tv,motifs --jobs 4             (CPU, here: ~1 h for all)
    python results/scripts/compute/front_all.py --parts lesion --device cuda --jobs 4      (GPU)
    python results/scripts/compute/front_all.py --parts motifs9 --jobs 4                   (CPU only, ~2 s per network)
    python results/scripts/compute/front_all.py --parts motifs9d --jobs 4                  (CPU only, ~1.6 s per network)
    python results/scripts/compute/front_all.py --shard 3 --n-shards 16 ...                (one Slurm array task)
    python results/scripts/compute/front_all.py --aggregate                                (tables + figures)
    python results/scripts/compute/front_all.py --aggregate --no-figs                      (tables only: clusters)
    python results/scripts/compute/front_all.py --check                                    (vs the existing 4-point results)
    python results/scripts/compute/front_all.py --slim OUT                                 (weights-only copies, ~0.7 MB each)
On LRZ: slurm/front_all.sjob. --runs-root DIR reads the weights from DIR/runs/moo_zoom/... (e.g. the slim copies);
runs.csv is read from there too if present (the slim copies carry it), else from the repo.

Network set: the environment variable CMC_FRONT, read at import (so the spawn-started workers see it as well), selects
it. "l2" (default) = the networks above, cache results/cache/front_all. "l1" = the L1 rate-cost front
(`l1front`, runs/moo_zoom/dale_all_l1front_fanin_150k_yang_3seed: control + the 69 points f00-f68 of the pooled front
of three L1 NSGA-III searches, 3 seeds each, 210 networks; cmc.moo_zoom --rate-kind l1 --batched, 150k steps, fanin,
otherwise the front90 settings; its control is kept), cache results/cache/front_all_l1. There metabolic_cost is the
mean rate (L1), not the mean squared rate, so metrics.csv gets a column rate_kind = "l1"; --check (the L2 4-point
results) is refused. The Slurm scripts take it as an argument --front=l1 (--export=NONE drops environment variables):
    CMC_FRONT=l1 python results/scripts/compute/front_all.py --parts l2l --jobs 4
    sbatch --array=0-3 slurm/front_all_lrz_cpu.sjob --front=l1 --n-shards 4 --parts weights
"f66" = Filippo's L1 rate-cost front (`front66`, runs/moo_zoom/dale_all_front66_ratel1_fanin_150k_yang_seeds0to4: the
66 front points of his NSGA-III search dale_all_nsga3_budget_p48g6_150k_fanin_yang_ratel1, seeds 0-4, 330 networks,
cmc.moo_zoom --rate-kind l1 --batched --batch-pop 66, 150k steps, fanin; copied from his share of 2026-12-14 and
checked against its SHA256SUMS) plus the control of l1front (3 seeds; no budgets, so the rate kind does not matter),
333 networks, cache results/cache/front_all_f66 (rate_kind = "l1" as for l1). The l1front control caches computed here
use the same run name, so they must equal those in results/cache/front_all_l1/l1front/.
    CMC_FRONT=f66 python results/scripts/compute/front_all.py --parts l2l --jobs 4
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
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

REPO = Path(__file__).resolve().parents[3]
FRONT = os.environ.get("CMC_FRONT", "l2")             # read at import, so spawn-started workers see it too
if FRONT == "l2":
    CACHE = REPO / "results/cache/front_all"
    FIGS = REPO / "results/front_all"
    RUNS_ALL = {"front90": "runs/moo_zoom/dale_all_front90_fanin_150k_yang_seeds1to4",
                "front4": "runs/moo_zoom/dale_all_woutfree_fanin_front4_5seed_150k_yang",
                "4pt": "runs/moo_zoom/dale_all_woutfree_fanin_4pt_5seed_150k_yang"}
    SKIP = {("4pt", "control")}
elif FRONT == "l1":
    CACHE = REPO / "results/cache/front_all_l1"
    FIGS = REPO / "results/front_all_l1"
    RUNS_ALL = {"l1front": "runs/moo_zoom/dale_all_l1front_fanin_150k_yang_3seed"}
    SKIP = set()
elif FRONT == "f66":
    CACHE = REPO / "results/cache/front_all_f66"
    FIGS = REPO / "results/front_all_f66"
    RUNS_ALL = {"front66": "runs/moo_zoom/dale_all_front66_ratel1_fanin_150k_yang_seeds0to4",
                "l1front": "runs/moo_zoom/dale_all_l1front_fanin_150k_yang_3seed"}
    SKIP = {("l1front", f"f{i:02d}") for i in range(69)}          # of l1front only its control (3 seeds) is used
else:
    raise ValueError(f"CMC_FRONT must be 'l2', 'l1' or 'f66', not {FRONT!r}")
PARTS = ("l2l", "tv", "motifs", "lesion", "sparse", "motifs9", "weights", "popsparse", "l2ltop",
         "lesionw", "hebb", "motifs9d", "imotifs", "wchange")  # append only: index seeds rng_for
SPARSE_THR = (0.01, 0.05, 0.10)
THRESH, N_SHUFFLE, N_PERM, N_RAND, K_MAX = 1e-2, 500, 200, 20, 20
SIZES = (("E", 10), ("E", 20), ("I", 2))
W_SIZES, N_WMATCH, K_NEAR = (("E", 10), ("I", 2)), 1, 5                     # part lesionw
QUADS = ("EE", "EI", "IE", "II")
TRIADS = ("030T", "030C", "120", "210", "300")
EVAL_BATCH = 64                                                                   # eval_batch_size of all 3 runs
N_SHUF9 = 100                                                                     # as motif_typed.NPERM (slides)
N_SHUF9D = 100                                                                    # part motifs9d: null samples
TOP_X = ((0.005, "0p5"), (0.01, "1"), (0.02, "2"), (0.05, "5"))                  # part l2ltop: top x% per type
TOP_MIN_K = 20                                                                    # fewer strongest synapses: NaN
MOTIFS9 = ("ee_recip", "ei_recip", "ii_recip", "ffi", "lateral", "disinh", "shared_inh", "e_fftri", "e_clust",
           "e_cycle", "loop_inh")
HEBB_MATS = REPO / "runs/hebb_mats"                                               # part hebb: full matrices, not git
HEBB_C = ("sig_pool", "sig_within", "noise", "init_sig_within")                   # correlations scored against W
HEBB_DW_C = ("sig_within", "noise", "init_sig_within")                            # ... and against the weight change
HEBB_TOP = ((0.01, "1"), (0.05, "5"))
HEBB_K = 5                                                                        # noisy repeats per task
HEBB_PAIRS = ("EE", "II", "EI")                                                   # reciprocity: E<->E, I<->I, E<->I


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


def part_l2ltop(model, ck, rng):
    """Like-to-like AUC on a fixed fraction of synapses: in each type, the k = round(x * n_pairs) strongest |W|/c among
    the active pairs (stable sort), for x = 0.5 / 1 / 2 / 5 %. NaN unless 20 <= k <= n_kept (pairs above THRESH: only
    synapses the network kept). S and the within-E / within-I shuffle null as part_l2l; per shuffle S is ranked once
    per type and those ranks serve all four x."""
    tv, active, Wn = _base(model, ck)
    units = np.flatnonzero(active)
    F = tv[:, units] / tv[:, units].max(0, keepdims=True)
    S = np.corrcoef(F.T)
    W = Wn[np.ix_(units, units)]
    isE = units < model.n_e
    off = ~np.eye(len(units), dtype=bool)
    pop = lambda c: isE if c == "E" else ~isE
    masks = {q: off & np.outer(pop(q[0]), pop(q[1])) for q in QUADS}
    out, conns = {}, {}
    for q, mk in masks.items():
        w = W[mk]
        n_pairs, n_kept = w.size, int((w > THRESH).sum())
        order = np.argsort(-w, kind="stable")
        out[f"n_kept_{q}"] = n_kept
        for x, tag in TOP_X:
            k = int(round(x * n_pairs))
            out[f"auctop_{tag}_{q}_k"] = k
            if TOP_MIN_K <= k <= n_kept:
                c = np.zeros(n_pairs, bool)
                c[order[:k]] = True
                conns[q, tag] = c
    obs = {(q, tag): _auc(S[masks[q]], c) for (q, tag), c in conns.items()}
    iE, iI = np.flatnonzero(isE), np.flatnonzero(~isE)
    null = {key: [] for key in conns}
    for _ in range(N_SHUFFLE):
        perm = np.arange(len(units))
        perm[iE], perm[iI] = rng.permutation(iE), rng.permutation(iI)
        Sp = S[np.ix_(perm, perm)]
        for q, mk in masks.items():
            keys = [key for key in conns if key[0] == q]
            if not keys:
                continue
            r = rankdata(Sp[mk])
            for key in keys:
                c = conns[key]
                n1 = c.sum()
                null[key].append((r[c].sum() - n1 * (n1 + 1) / 2) / (n1 * (c.size - n1)))
    for q in QUADS:
        for _, tag in TOP_X:
            o, nul = obs.get((q, tag), np.nan), np.array(null.get((q, tag), []))
            ok = len(nul) > 0
            out[f"auctop_{tag}_{q}"] = float(o)
            out[f"auctop_{tag}_{q}_null"] = float(np.nanmean(nul)) if ok else np.nan
            out[f"auctop_{tag}_{q}_p"] = (float((np.sum(np.abs(nul - 0.5) >= abs(o - 0.5)) + 1) / (len(nul) + 1))
                                          if ok else np.nan)
    return out


def part_tv(model, ck, rng):
    from fig_tv_ei_fanin import cluster_pop
    tv, active, _ = _base(model, ck)
    norm = tv / np.maximum(tv.max(0, keepdims=True), 1e-30)
    idx = np.arange(model.n_rnn)
    out = {}
    for pop, sel in (("E", idx < model.n_e), ("I", idx >= model.n_e)):
        units = np.flatnonzero(active & sel)
        out[f"tasks_{pop}"] = float((norm[:, units] > 0.5).sum(0).mean()) if len(units) else float("nan")
        if len(units) < 4:                             # k = 3 needs >= 4 neurons; only L1 networks (silent neurons)
            out.update({f"k_{pop}": None, f"sil_k_{pop}": None, f"sil_best_{pop}": None, f"sil_curve_{pop}": {}})
            continue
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


def ms_null(C, Wn, ne, rng, n_samp=N_SHUF9D, burn=10, space=1, check=True):
    """Degree-preserving null of part motifs9d: directed Maslov-Sneppen edge swaps on the counted edges (C[pre, post]),
    separately in the blocks EE, EI, IE, II (rows = senders of the block's presynaptic type, columns = receivers of
    its postsynaptic type). A swap picks two edges a->b, c->d of one block and rewires them to a->d, c->b; rejected if
    a->d or c->b exists already or (EE, II) is a self-connection. Every neuron keeps, per block, its out-degree (to
    that type) and in-degree (from that type). Weighted null, the same swap sequence: each edge keeps its weight with
    its SENDER (a keeps w_ab on a->d); Wn is dense (softplus weights, none exactly 0), so the sub-threshold value that
    sat on a->d moves to the vacated a->b (likewise c->d <-> c->b). Each row's weights per block are thus only permuted
    (out-strength kept exactly, kept edges stay kept), the in-strength is not kept. Chain per block: burn * |E_block|
    attempts, then a sample every space * |E_block| attempts, n_samp samples. Blocks with < 2 edges: no swaps (null =
    observed). check: assert per sample and block every neuron's in- and out-degree and out-strength (1e-12).
    Returns [(counted, weighted) null matrix per sample], stats per block."""
    n = C.shape[0]
    blocks = {"EE": (0, ne, 0, ne), "EI": (0, ne, ne, n), "IE": (ne, n, 0, ne), "II": (ne, n, ne, n)}
    st, chains = {}, {}
    for q, (r0, r1, c0, c1) in blocks.items():
        A = C[r0:r1, c0:c1]
        src, dst = (x.tolist() for x in np.nonzero(A))
        chains[q] = dict(A=A.tolist(), W=Wn[r0:r1, c0:c1].astype(np.float64).tolist(), src=src, dst=dst,
                         sq=q in ("EE", "II"), acc=0, att=0)
        st[f"m9d_nedges_{q}"] = len(src)

    def run(q, n_att):
        ch = chains[q]
        A, W, src, dst, sq = ch["A"], ch["W"], ch["src"], ch["dst"], ch["sq"]
        m = len(src)
        if m < 2 or n_att == 0:
            return
        acc = 0
        for i, j in zip(rng.integers(0, m, n_att).tolist(), rng.integers(0, m - 1, n_att).tolist()):
            if j >= i:
                j += 1                                            # j != i
            a, b, c, d = src[i], dst[i], src[j], dst[j]
            if sq and (a == d or c == b):
                continue
            Aa, Ac = A[a], A[c]
            if Aa[d] or Ac[b]:                                    # also covers a == c and b == d
                continue
            Aa[b] = False; Ac[d] = False; Aa[d] = True; Ac[b] = True
            Wa, Wc = W[a], W[c]
            Wa[b], Wa[d] = Wa[d], Wa[b]
            Wc[d], Wc[b] = Wc[b], Wc[d]
            dst[i], dst[j] = d, b
            acc += 1
        ch["acc"] += acc
        ch["att"] += n_att

    Co, Wo = C.astype(float), Wn.astype(np.float64)

    def sample():
        Cn, Wnull = np.zeros((n, n)), np.zeros((n, n))
        for q, (r0, r1, c0, c1) in blocks.items():
            Cn[r0:r1, c0:c1] = chains[q]["A"]
            Wnull[r0:r1, c0:c1] = chains[q]["W"]
        if check:
            for q, (r0, r1, c0, c1) in blocks.items():
                o, x = Co[r0:r1, c0:c1], Cn[r0:r1, c0:c1]
                assert (o.sum(0) == x.sum(0)).all() and (o.sum(1) == x.sum(1)).all(), f"degrees changed in {q}"
                assert ((Wnull[r0:r1, c0:c1] > THRESH) == (x > 0)).all(), f"weights out of sync in {q}"
                assert np.abs(Wo[r0:r1, c0:c1].sum(1) - Wnull[r0:r1, c0:c1].sum(1)).max() <= 1e-12, \
                    f"out-strength changed in {q}"
                dg = np.array(chains[q]["dst"], int)
                assert len(set(zip(chains[q]["src"], dg.tolist()))) == len(dg) and x[np.array(chains[q]["src"], int), dg].all()
            assert np.diag(Cn).sum() == 0 and np.diag(Wnull).sum() == 0
        return Cn, Wnull

    out = []
    for q in blocks:
        run(q, burn * st[f"m9d_nedges_{q}"])
    for _ in range(n_samp):
        for q in blocks:
            run(q, space * st[f"m9d_nedges_{q}"])
        out.append(sample())
    for q, (r0, r1, c0, c1) in blocks.items():
        ch, m = chains[q], st[f"m9d_nedges_{q}"]
        st[f"m9d_accept_{q}"] = float(ch["acc"] / ch["att"]) if ch["att"] else float("nan")
        st[f"m9d_changed_{q}"] = float((C[r0:r1, c0:c1] & ~np.array(ch["A"], bool)).sum() / m) if m else float("nan")
    return out, st


def part_motifs9d(model, ck, rng, burn=10, space=1):
    """motifs9's 11 typed motifs against the degree-preserving null of ms_null (in- and out-degree of every neuron
    kept per block EE, EI, IE, II; weighted: weights stay with their sender). Same matrices and counts as part
    motifs9 (so m9d_*_obs == m9_*_obs); ratio = observed / null mean (NaN when the null mean is 0), pup / pdown =
    fraction of samples >= / <= observed, null_sd; per block the edge number, swap acceptance and the fraction of
    observed edges not present in the last sample (how far the chain moved)."""
    from motif_typed import counts
    t0 = time.time()
    _, _, Wn = _base(model, ck)
    ne = model.n_e
    C = Wn > THRESH
    samples, out = ms_null(C, Wn, ne, rng, burn=burn, space=space)
    for kind, M, i in (("count", C.astype(float), 0), ("weighted", Wn, 1)):
        obs = counts(M, ne, False)
        null = [counts(s[i], ne, False) for s in samples]
        for k in MOTIFS9:
            nk = np.array([x[k] for x in null])
            mu = nk.mean()
            out[f"m9d_{kind}_{k}_obs"] = float(obs[k])
            out[f"m9d_{kind}_{k}_null"] = float(mu)
            out[f"m9d_{kind}_{k}_null_sd"] = float(nk.std())
            out[f"m9d_{kind}_{k}"] = float(obs[k] / mu) if mu > 0 else float("nan")
            out[f"m9d_{kind}_{k}_pup"] = float((nk >= obs[k]).mean())
            out[f"m9d_{kind}_{k}_pdown"] = float((nk <= obs[k]).mean())
    out["m9d_t"] = time.time() - t0
    return out


def i_triplets(M, ne):
    """I-only motif counts of M[pre, post] (counted or weighted), from its I->I block."""
    II = M[ne:, ne:]
    S = II + II.T
    return {"ii_recip": (II * II.T).sum() / 2, "i_cycle": np.trace(II @ II @ II) / 3,
            "i_fftri": ((II @ II) * II).sum(), "i_clust": (II * II.T * (S @ S)).sum() / 2}


IMOTIFS = ("ii_recip", "i_cycle", "i_fftri", "i_clust")


def part_imotifs(model, ck, rng):
    tv, active, Wn = _base(model, ck)
    ne = model.n_e
    samples, st = ms_null(Wn > THRESH, Wn, ne, rng)
    out = {k.replace("m9d_", "im_"): v for k, v in st.items() if k.endswith("_II")}
    out["im_n_active_I"] = int(active[ne:].sum())
    for kind, M, i in (("count", (Wn > THRESH).astype(float), 0), ("weighted", Wn, 1)):
        obs = i_triplets(M, ne)
        null = [i_triplets(s[i], ne) for s in samples]
        for k in IMOTIFS:
            nk = np.array([x[k] for x in null])
            mu = nk.mean()
            out[f"im_{kind}_{k}_obs"] = float(obs[k])
            out[f"im_{kind}_{k}_null"] = float(mu)
            out[f"im_{kind}_{k}_null_sd"] = float(nk.std())
            out[f"im_{kind}_{k}"] = float(obs[k] / mu) if mu > 0 else float("nan")
            out[f"im_{kind}_{k}_pup"] = float((nk >= obs[k]).mean())
            out[f"im_{kind}_{k}_pdown"] = float((nk <= obs[k]).mean())
    return out


def _wstats(W, W0, key):
    """rel change, norm ratio and Pearson alignment of W with its initial value W0 (same-shape float arrays)."""
    a, b = W.ravel().astype(np.float64), W0.ravel().astype(np.float64)
    n0 = np.linalg.norm(b)
    r = np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else float("nan")
    return {f"wc_{key}_rel": float(np.linalg.norm(a - b) / n0), f"wc_{key}_nratio": float(np.linalg.norm(a) / n0),
            f"wc_{key}_r": float(r)}


def part_wchange(model, ck, rng, path):
    init = _init_model(ck)
    out = {f"wc_{k}": v for k, v in _fresh_check(init, ck, path).items() if k.endswith("maxdiff")}
    ne, n = model.n_e, model.n_rnn
    c = ck["config"]
    rs = c["rule_start"]
    win, win0 = model.w_in.detach().numpy(), init.w_in.detach().numpy()
    for g, rows in (("all", slice(None)), ("fix", slice(0, 1)), ("stim", slice(1, rs)), ("rule", slice(rs, None))):
        for t, cols in (("", slice(None)), ("_E", slice(0, ne)), ("_I", slice(ne, n))):
            out.update(_wstats(win[rows, cols], win0[rows, cols], f"win_{g}{t}"))
    out.update(_wstats(model.w_out.detach().numpy(), init.w_out.detach().numpy(), "wout"))
    _, _, Wn = _base(model, ck)
    W0 = np.abs(init.effective_w_rec().detach().numpy()) / init.ei_row_scale().detach().numpy()[:, None]
    off = ~np.eye(n, dtype=bool)
    blocks = {"all": (slice(None), slice(None)), "EE": (slice(0, ne), slice(0, ne)), "EI": (slice(0, ne), slice(ne, n)),
              "IE": (slice(ne, n), slice(0, ne)), "II": (slice(ne, n), slice(ne, n))}
    for q, (r_, c_) in blocks.items():
        o = off[r_, c_]
        w, w0 = Wn[r_, c_][o], W0[r_, c_][o]
        out.update(_wstats(w, w0, f"wrec_{q}"))
        kept = w > THRESH
        out[f"wc_wrec_{q}_p_kept"] = float(kept.mean())
        out[f"wc_wrec_{q}_r_kept"] = float(np.corrcoef(w[kept], w0[kept])[0, 1]) if kept.sum() >= 20 else float("nan")
        out[f"wc_wrec_{q}_auc_w0"] = _auc(w0, kept) if 0 < kept.sum() < kept.size else float("nan")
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


def _part_ratio(w):
    """(sum w)^2 / (n sum w^2): 1 when all n entries are equal, 1/n when one carries everything."""
    s2 = (w ** 2).sum()
    return float(w.sum() ** 2 / (w.size * s2)) if w.size and s2 > 0 else float("nan")


def part_weights(model, ck, rng):
    from scipy.stats import pearsonr, spearmanr
    ne, n = model.n_e, model.n_rnn
    W = np.abs(model.effective_w_rec().detach().cpu().numpy())                   # raw |W|[pre, post]
    np.fill_diagonal(W, 0.0)
    Wn = W / model.ei_row_scale().detach().cpu().numpy()[:, None]
    isE = np.arange(n) < ne
    off = ~np.eye(n, dtype=bool)
    out = {}
    for b in QUADS + ("ALL",):
        mk = off if b == "ALL" else off & np.outer(isE if b[0] == "E" else ~isE, isE if b[1] == "E" else ~isE)
        w = Wn[mk]
        kept = w[w > THRESH]
        out[f"p_{b}"] = float(kept.size / w.size)
        out[f"S_kept_{b}"] = float(kept.sum())
        out[f"w_mean_{b}"] = float(w.mean())
        out[f"pr_all_{b}"] = _part_ratio(w)
        out[f"pr_kept_{b}"] = _part_ratio(kept)
    R = np.asarray(ck["mean_rate"], float)                                       # (tasks, N), post-fixation mean
    rE, rI = R[:, isE].mean(), R[:, ~isE].mean()
    out.update(rate_E=float(rE), rate_I=float(rI), rate_ratio_IE=float(rI / rE) if rE > 0 else float("nan"),
               inh_share=float((~isE).sum() * rI / max(isE.sum() * rE + (~isE).sum() * rI, 1e-30)))
    fromE, fromI = W[isE].sum(0), W[~isE].sum(0)                                 # per target
    out["w_ratio_IE"] = float(fromI.sum() / fromE.sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        wr = fromI / fromE
        DE = (R[:, isE] @ W[isE]).mean(0)                                        # (N,): drive from E, mean over tasks
        DI = (R[:, ~isE] @ W[~isE]).mean(0)
        dr = DI / DE
    for pop, sel in (("E", isE), ("I", ~isE)):
        out[f"w_ratio_IE_med_{pop}"] = float(np.nanmedian(np.where(np.isfinite(wr[sel]), wr[sel], np.nan)))
        out[f"drive_ratio_med_{pop}"] = float(np.nanmedian(np.where(np.isfinite(dr[sel]), dr[sel], np.nan)))
    for pop, sel in (("all", np.ones(n, bool)), ("E", isE), ("I", ~isE)):
        x, y = DE[sel], DI[sel]
        ok = (x.std() > 0) and (y.std() > 0)
        out[f"drive_pearson_{pop}"] = float(pearsonr(x, y)[0]) if ok else float("nan")
        out[f"drive_spearman_{pop}"] = float(spearmanr(x, y)[0]) if ok else float("nan")
    return out


def part_popsparse(model, ck, rng, cfg):
    from cmc.task import generate_trials
    from cmc.train_cog import eval_config_from, trial_to_tensors
    ne, n = model.n_e, model.n_rnn
    pops = {"E": slice(0, ne), "I": slice(ne, n)}
    R = np.asarray(ck["mean_rate"], float)                                       # (tasks, N), stored
    thr = {p: 0.01 * R[:, sl].mean(0).max() for p, sl in pops.items()}           # 1% of the largest time-avg rate
    S_t, F_t, skipped, steps, Rsim = {p: [] for p in pops}, {p: [] for p in pops}, dict.fromkeys(pops, 0), 0, []
    for rule in ck["active_tasks"]:
        s_sum, f_sum, n_ok, rate = dict.fromkeys(pops, 0.0), dict.fromkeys(pops, 0.0), dict.fromkeys(pops, 0), []
        n_steps = 0
        for seed_k in ck["eval_seeds"]:                          # as activity_summary: one batch per eval seed
            c = eval_config_from(cfg, seed_k, easy_task=True)
            trial = generate_trials(rule, c, EVAL_BATCH, noise_on=False)
            x = trial_to_tensors(trial, "cpu")[0]
            h = model.simulate(x, noise_level=0.0)[0][:, trial.epochs["fix1"][1]:, :]     # (B, T, N)
            rate.append(h.mean(dim=(0, 1)).numpy())
            h = h.numpy().astype(np.float64)
            n_steps += h.shape[0] * h.shape[1]
            for p, sl in pops.items():
                r = h[..., sl]
                m2 = (r ** 2).mean(-1)
                ok = m2 > 0
                S = (1 - r.mean(-1) ** 2 / np.where(ok, m2, 1)) / (1 - 1 / r.shape[-1])
                s_sum[p] += S[ok].sum()
                n_ok[p] += int(ok.sum())
                skipped[p] += int((~ok).sum())
                f_sum[p] += (r > thr[p]).mean(-1).sum()
        steps += n_steps
        for p in pops:
            S_t[p].append(s_sum[p] / n_ok[p] if n_ok[p] else np.nan)
            F_t[p].append(f_sum[p] / n_steps)
        Rsim.append(np.mean(rate, axis=0))                       # mean over seeds of per-seed means, as stored
    Rsim = np.array(Rsim)
    out = dict(rate_maxdiff=float(np.abs(Rsim - R).max()), rate_maxrel=float(np.abs(Rsim - R).max() / R.max()),
               n_steps=int(steps))
    for p, sl in pops.items():
        out[f"pop_sparse_t_{p}"] = float(np.nanmean(S_t[p]))
        out[f"frac_active_t_{p}"] = float(np.mean(F_t[p]))
        out[f"skipped_{p}"] = int(skipped[p])
        out[f"pop_sparse_avg_{p}"] = float(np.mean(_treves_rolls(Rsim[:, sl], axis=1)))
        out[f"frac_active_avg_{p}"] = float((Rsim[:, sl] > thr[p]).mean())
        out[f"pop_sparse_t_{p}_task"] = [float(v) for v in S_t[p]]
    return out


def _init_model(ck):
    """The network of this checkpoint before training: the DaleRNN constructor from model_kwargs and the seed, without
    load_state_dict (W_rec and W_in from numpy RandomState(seed); torch seeded first, as make_dale_model, for W_out)."""
    from cmc.network import DaleRNN
    c, kw = ck["config"], ck["model_kwargs"]
    torch.manual_seed(int(kw["seed"]))
    model = DaleRNN(c["n_input"], kw["n_neurons"], c["n_output"], alpha=c["alpha"], sigma_rec=kw["sigma_rec"],
                    frac_e=kw["frac_e"], target_rho=kw["g"], prune_eps=kw["prune_eps"], seed=kw["seed"],
                    w_out_init=kw["w_out_init"])
    model.eval()
    return model


def _fresh_check(init, ck, path):
    """max |difference| of the rebuilt initial W_rec / W_in / W_out from what cmc.runner.make_fresh_model builds with the
    run's own arguments (parts/<part>_summary.json "args", as cmc.batched builds its networks), and its seed."""
    from types import SimpleNamespace

    from cmc.runner import make_fresh_model
    from cmc.train_cog import default_config
    run_dir = Path(path).parents[1]
    summ = sorted(run_dir.glob("parts/*_summary.json")) + [run_dir / "summary.json"]
    summ = [s for s in summ if s.exists()]
    if not summ:
        return dict(init_wrec_maxdiff=None, init_win_maxdiff=None, init_wout_maxdiff=None)
    args = SimpleNamespace(**json.loads(summ[0].read_text())["args"])
    seed = int(ck["seed"])
    cfg = default_config(n_eachring=args.n_eachring, seed=seed, easy_task=True)
    with contextlib.redirect_stdout(io.StringIO()):
        ref = make_fresh_model(args, cfg, "cpu", seed=seed)
    d = lambda a, b: float((a.detach() - b.detach()).abs().max())
    return dict(init_wrec_maxdiff=d(init.effective_w_rec(), ref.effective_w_rec()), init_win_maxdiff=d(init.w_in, ref.w_in),
                init_wout_maxdiff=d(init.w_out, ref.w_out), init_args_from=summ[0].name)


def _corr(X):
    """Pearson matrix of the columns of X (samples x neurons, float64), NaN rows / columns for constant neurons; also the
    column means, the centred cross-product and which columns vary (for pooling)."""
    mu = X.mean(0)
    Xc = X - mu
    M2 = Xc.T @ Xc
    ok = X.max(0) > X.min(0)
    sd = np.sqrt(np.diag(M2))
    with np.errstate(divide="ignore", invalid="ignore"):
        R = M2 / np.outer(sd, sd)
    R[~ok], R[:, ~ok] = np.nan, np.nan
    return R, (len(X), mu, M2, ok)


def _pool_corr(stats):
    """Pearson over the concatenation of all blocks, from each block's (n, mean, centred cross-product, varies)."""
    n = sum(s[0] for s in stats)
    mu = sum(s[0] * s[1] for s in stats) / n
    M2 = sum(s[2] + s[0] * np.outer(s[1] - mu, s[1] - mu) for s in stats)
    ok = np.any([s[3] for s in stats], axis=0) | (np.ptp([s[1] for s in stats], axis=0) > 0)
    sd = np.sqrt(np.diag(M2))
    with np.errstate(divide="ignore", invalid="ignore"):
        R = M2 / np.outer(sd, sd)
    R[~ok], R[:, ~ok] = np.nan, np.nan
    return R


class _MeanOverTasks:
    """Per-task correlation matrices averaged over the tasks where both neurons vary (count kept per pair)."""

    def __init__(self, n):
        self.s, self.k = np.zeros((n, n)), np.zeros((n, n), np.int32)

    def add(self, R):
        f = np.isfinite(R)
        self.s[f] += R[f]
        self.k += f

    def get(self):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(self.k > 0, self.s / np.maximum(self.k, 1), np.nan), self.k


def _cos(A):
    """Cosine similarity of the columns of A (NaN for zero columns)."""
    nrm = np.linalg.norm(A, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        U = A / nrm
    U[:, nrm == 0] = np.nan
    return U.T @ U


def _spear(x, y, n_min=20):
    from scipy.stats import spearmanr
    f = np.isfinite(x) & np.isfinite(y)
    if f.sum() < n_min or np.ptp(x[f]) == 0 or np.ptp(y[f]) == 0:
        return float("nan")
    return float(spearmanr(x[f], y[f])[0])


def _auc_sets(vals, sets):
    """AUC = P(value of a pair in the set > of a pair outside it), over pairs with a finite value, for several sets."""
    f = np.isfinite(vals)
    r = rankdata(vals[f])
    out = {}
    for k, c in sets.items():
        c = c[f]
        n1 = int(c.sum())
        n0 = c.size - n1
        out[k] = np.nan if n1 == 0 or n0 == 0 else (r[c].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return out


def part_hebb(model, ck, rng, cfg, path):
    """Fire together, wire together? Correlations of the active neurons' activity (Pearson; NaN for constant neurons)
    against the recurrent weights w = |W| / c (as part l2l): sig_pool (noise-free activity of all tasks and eval seeds
    concatenated), sig_within (per task over trials x time, then the mean over the tasks where both neurons vary),
    noise (per task the first eval seed's batch run HEBB_K times with recurrent noise, residuals from the mean over the
    repeats, then as sig_within), init_sig_within / init_sig_pool (the initial network of the same seed). See the
    module docstring for the metrics."""
    from cmc.task import generate_trials
    from cmc.train_cog import eval_config_from, trial_to_tensors
    t0 = time.time()
    tv, active, Wn = _base(model, ck)
    units = np.flatnonzero(active)
    n = len(units)
    ut = torch.as_tensor(units)
    isE = units < model.n_e
    init = _init_model(ck)
    out = dict(_fresh_check(init, ck, path), hebb_n_shuffle=N_SHUFFLE, hebb_k=HEBB_K, hebb_g=float(ck["model_kwargs"]["g"]),
               init_rho=float(init.recurrent_spectral_radius()), final_rho=float(model.recurrent_spectral_radius()))
    _, _, Wn0 = _base(init, ck)                                                  # |W_init| / c, diagonal 0 (same c)

    # ---- activity
    R = np.asarray(ck["mean_rate"], float)
    within, within0, noise = _MeanOverTasks(n), _MeanOverTasks(n), _MeanOverTasks(n)
    pool, pool0, Rsim = [], [], []
    nl = float(ck["noise_level"])
    for rule in ck["active_tasks"]:
        X, X0, rate = [], [], []
        for j, seed_k in enumerate(ck["eval_seeds"]):
            c = eval_config_from(cfg, seed_k, easy_task=True)
            trial = generate_trials(rule, c, EVAL_BATCH, noise_on=False)
            x = trial_to_tensors(trial, "cpu")[0]
            s = trial.epochs["fix1"][1]
            h = model.simulate(x, noise_level=0.0)[0][:, s:, :]                 # (B, T, N)
            rate.append(h.mean(dim=(0, 1)).numpy())
            X.append(h[..., ut].reshape(-1, n).numpy())
            X0.append(init.simulate(x, noise_level=0.0)[0][:, s:, ut].reshape(-1, n).numpy())
            if j == 0:                                                           # noise: first eval seed's batch
                H = []
                for k in range(HEBB_K):
                    torch.manual_seed(k)
                    H.append(model.simulate(x, noise_level=nl)[0][:, s:, ut])
                H = torch.stack(H).double()
                Rn, _ = _corr((H - H.mean(0)).reshape(-1, n).numpy())
                noise.add(Rn)
        Rsim.append(np.mean(rate, axis=0))
        for Xs, acc, pl in ((X, within, pool), (X0, within0, pool0)):
            Rt, st = _corr(np.concatenate(Xs).astype(np.float64))
            acc.add(Rt)
            pl.append(st)
    Rsim = np.array(Rsim)
    out.update(hebb_rate_maxdiff=float(np.abs(Rsim - R).max()), hebb_rate_maxrel=float(np.abs(Rsim - R).max() / R.max()))
    t_sim = time.time() - t0
    M, K = {}, {}
    M["sig_pool"], M["init_sig_pool"] = _pool_corr(pool), _pool_corr(pool0)
    M["sig_within"], K["sig_within"] = within.get()
    M["noise"], K["noise"] = noise.get()
    M["init_sig_within"], K["init_sig_within"] = within0.get()
    off = ~np.eye(n, dtype=bool)
    for name, A in M.items():                                                    # checks, then clip rounding to [-1, 1]
        d = np.diag(A)
        out[f"chk_{name}_asym"] = float(np.nanmax(np.abs(A - A.T))) if np.isfinite(A).any() else float("nan")
        out[f"chk_{name}_diag"] = float(np.nanmax(np.abs(d - 1))) if np.isfinite(d).any() else float("nan")
        out[f"chk_{name}_min"], out[f"chk_{name}_max"] = float(np.nanmin(A[off])), float(np.nanmax(A[off]))
        out[f"chk_{name}_nan"] = int(np.isnan(A[off]).sum())
        M[name] = np.clip(A, -1, 1)
    for name, k in K.items():
        out[f"hebb_ntask_mean_{name}"] = float(k[off].mean())

    # ---- weights, structure
    W, W0 = Wn[np.ix_(units, units)], Wn0[np.ix_(units, units)]
    C = W > THRESH
    pop = lambda c: isE if c == "E" else ~isE
    masks = {q: off & np.outer(pop(q[0]), pop(q[1])) for q in QUADS}
    S = {c: M[c] for c in HEBB_C}
    S["win"] = _cos(model.w_in.detach().numpy().astype(np.float64)[:, units])
    Eo = np.full((n, n), np.nan)
    eu = np.flatnonzero(isE)
    Eo[np.ix_(eu, eu)] = _cos(model.w_out.detach().numpy().astype(np.float64)[units[eu]].T)   # W_out rows (E only)
    S["wout"] = Eo
    sets = {}                                                                    # (measure, quad) -> {set: bool}
    for q, mk in masks.items():
        w = W[mk]
        n_pairs, n_kept = w.size, int((w > THRESH).sum())
        order = np.argsort(-w, kind="stable")
        tops = {}
        for x, tag in HEBB_TOP:
            k = int(round(x * n_pairs))
            out[f"hebbtop_{tag}_{q}_k"] = k
            if TOP_MIN_K <= k <= n_kept:
                c = np.zeros(n_pairs, bool)
                c[order[:k]] = True
                tops[tag] = c
        for name in HEBB_C:
            sets[name, q] = {"conn": C[mk], **tops}
        sets["win", q] = {"conn": C[mk]}
    sets["wout", "EE"] = {"conn": C[masks["EE"]]}
    obs = {key: _auc_sets(S[key[0]][masks[key[1]]], st) for key, st in sets.items()}
    iE, iI = np.flatnonzero(isE), np.flatnonzero(~isE)
    null = {key: {s: [] for s in st} for key, st in sets.items()}
    for _ in range(N_SHUFFLE):
        perm = np.arange(n)
        perm[iE], perm[iI] = rng.permutation(iE), rng.permutation(iI)
        for name in S:
            Sp = S[name][np.ix_(perm, perm)]
            for q, mk in masks.items():
                if (name, q) in sets:
                    for s, v in _auc_sets(Sp[mk], sets[name, q]).items():
                        null[name, q][s].append(v)
    for (name, q), st in sets.items():
        for s in st:
            key = f"auc_{name}_{q}" if s == "conn" else f"auctop_{name}_{s}_{q}"
            o, nul = obs[name, q][s], np.array(null[name, q][s], float)
            out[key] = float(o)
            out[f"{key}_null"] = float(np.nanmean(nul)) if np.isfinite(nul).any() else float("nan")
            out[f"{key}_p"] = (float((np.sum(np.abs(nul - 0.5) >= abs(o - 0.5)) + 1) / (len(nul) + 1))
                               if np.isfinite(o) else float("nan"))
        for x, tag in HEBB_TOP:                                                   # invalid top-x: NaN, as l2ltop
            if name in HEBB_C and tag not in st:
                key = f"auctop_{name}_{tag}_{q}"
                out[key] = out[f"{key}_null"] = out[f"{key}_p"] = float("nan")
    t_null = time.time() - t0 - t_sim

    # ---- means, rank correlations, reciprocity, co-tuned inhibition
    for q, mk in masks.items():
        kept = C[mk]
        out[f"hebb_n_conn_{q}"], out[f"hebb_n_pairs_{q}"] = int(kept.sum()), int(mk.sum())
        for name in HEBB_C:
            v = S[name][mk]
            out[f"cmean_{name}_{q}"] = float(np.nanmean(v[kept])) if np.isfinite(v[kept]).any() else float("nan")
            out[f"umean_{name}_{q}"] = float(np.nanmean(v[~kept])) if np.isfinite(v[~kept]).any() else float("nan")
            out[f"rho_w_{name}_{q}"] = _spear(W[mk][kept], v[kept])
        w, w0 = W[mk], W0[mk]
        dw = w - w0
        with np.errstate(divide="ignore", invalid="ignore"):
            lr = np.log10(w / w0)
        out[f"dw_frac_grew_{q}"] = float((dw[kept] > 0).mean()) if kept.any() else float("nan")
        out[f"dw_med_lr_{q}"] = float(np.median(lr[kept])) if kept.any() else float("nan")
        out[f"w_init_mean_{q}"], out[f"w_final_mean_{q}"] = float(w0.mean()), float(w.mean())
        for name in HEBB_DW_C:
            v = S[name][mk]
            out[f"rho_dw_{name}_{q}"] = _spear(dw[kept], v[kept])
            out[f"rho_lr_{name}_{q}"] = _spear(lr[kept], v[kept])
            out[f"rho_dw_all_{name}_{q}"] = _spear(dw, v)
    for name in HEBB_C:
        v = S[name][masks["IE"]][C[masks["IE"]]]
        v = v[np.isfinite(v)]
        out[f"frac_pos_{name}_IE"] = float((v > 0).mean()) if v.size else float("nan")
    for pr in HEBB_PAIRS:
        a, b = (iE, iE) if pr == "EE" else (iI, iI) if pr == "II" else (iE, iI)
        A, B = np.meshgrid(a, b, indexing="ij")
        keep = (A < B) if pr != "EI" else np.ones(A.shape, bool)                 # unordered pairs once
        A, B = A[keep], B[keep]
        fw, bw = C[A, B], C[B, A]
        groups = {"both": fw & bw, "one": fw ^ bw, "none": ~fw & ~bw}
        for g, m in groups.items():
            out[f"hebb_nrecip_{pr}_{g}"] = int(m.sum())
            for name in HEBB_C:
                v = S[name][A, B][m]
                out[f"recip_{name}_{pr}_{g}"] = (float(np.nanmean(v)) if v.size and np.isfinite(v).any()
                                                 else float("nan"))
    out.update(hebb_t_sim=t_sim, hebb_t_null=t_null, hebb_t_total=time.time() - t0)

    return out, dict(units=units.astype(np.int16), n_e=model.n_e, mats=M, counts=K)


def part_lesion(model, ck, rng, cfg, device):
    from lesion_taskgroups import family_scores, lesion_changes, summary
    tv, active, _ = _base(model, ck)
    tasks = list(ck["active_tasks"])
    ne = model.n_e
    sets, sizes = {}, []
    for pop, m in SIZES:
        lo, hi = (0, ne) if pop == "E" else (ne, model.n_rnn)
        act = lo + np.flatnonzero(active[lo:hi])
        if len(act) < m:                         # fewer active neurons than the group size: no random groups, size
            continue                             # left out (keys absent = NaN), as part lesionw (f66 front only)
        sets[f"{pop}{m}"] = [lo + np.argsort(-tv[a, lo:hi])[:m] for a in range(len(tasks))]
        sets[f"{pop}{m}_rand"] = [rng.choice(act, m, replace=False) for _ in range(N_RAND)]
        sizes.append((pop, m))
    base, D = lesion_changes(model, cfg, ck, sets, device=device)
    out = dict(intact=base.tolist())
    for pop, m in sizes:
        v = dict(tasks=tasks, d_mean=D[f"{pop}{m}"], r_mean=D[f"{pop}{m}_rand"])
        f, s = family_scores(v, "mean"), summary(v, "mean")
        k = f"les_{pop}{m}"
        out.update({f"{k}_fam": float(f["ratio"]), f"{k}_own": float(f["own"]), f"{k}_same": float(f["same"]),
                    f"{k}_other": float(f["other"]), f"{k}_rand": float(f["rand"]),
                    f"{k}_task_ratio": float(s["own"] / max(s["other"], 1e-9)),
                    f"{k}_D": D[f"{pop}{m}"].round(5).tolist(), f"{k}_R": D[f"{pop}{m}_rand"].round(5).tolist()})
    return out


def part_lesionw(model, ck, rng, cfg, device):
    from lesion_taskgroups import lesion_changes
    tv, active, Wn = _base(model, ck)
    w = Wn.sum(1)                                                                 # outgoing |W| / c per neuron
    lw = np.log10(w + 1e-12)
    ne, ntask = model.n_e, tv.shape[0]
    sets, ratio = {}, {}
    for pop, m in W_SIZES:
        lo, hi = (0, ne) if pop == "E" else (ne, model.n_rnn)
        act = lo + np.flatnonzero(active[lo:hi])
        T = [lo + np.argsort(-tv[a, lo:hi])[:m] for a in range(ntask)]
        if min(len(np.setdiff1d(act, T[a])) for a in range(ntask)) < m:   # too few active neurons to match: NaN
            continue                                                         # (only L1 networks, 2-3 active I)
        M, r = [], []
        for a in range(ntask):
            for _ in range(N_WMATCH):
                pool, g = np.setdiff1d(act, T[a]), []
                for i in T[a][np.argsort(-w[T[a]])]:                              # heaviest first
                    cand = pool[np.argsort(np.abs(lw[pool] - lw[i]), kind="stable")[:K_NEAR]]
                    j = rng.choice(cand)
                    g.append(j)
                    pool = pool[pool != j]
                M.append(np.array(g))
                r.append(float(w[g].sum() / w[T[a]].sum()))
        sets[f"{pop}{m}_w"], ratio[f"{pop}{m}"] = M, r
    base, D = lesion_changes(model, cfg, ck, sets, device=device)
    out = dict(intact=base.tolist(), n_wmatch=N_WMATCH, k_near=K_NEAR)
    for pop, m in W_SIZES:
        k = f"lesw_{pop}{m}"
        if f"{pop}{m}_w" not in sets:
            out.update({f"{k}_W": None, f"{k}_wratio": None})
            continue
        out.update({f"{k}_W": D[f"{pop}{m}_w"].round(5).tolist(),
                    f"{k}_wratio": np.round(ratio[f"{pop}{m}"], 4).tolist()})
    return out


# ------------------------------------------------------------------ running

FAST_PARTS = {"sparse", "weights", "popsparse", "motifs9", "l2ltop", "hebb", "motifs9d", "imotifs", "wchange"}


def fast_model(path):
    """The DaleRNN of a checkpoint built straight from model_kwargs + state_dict, and its config (as load_checkpoint:
    effective_w_rec() and ei_row_scale() checked identical on 2026-12-03; ~4x faster, no printing)."""
    from cmc.network import DaleRNN
    from cmc.train_cog import _restore_config
    ck = torch.load(path, map_location="cpu", weights_only=False)
    c, kw = ck["config"], ck["model_kwargs"]
    model = DaleRNN(c["n_input"], kw["n_neurons"], c["n_output"], alpha=c["alpha"], sigma_rec=kw["sigma_rec"],
                    frac_e=kw["frac_e"], target_rho=kw["g"], prune_eps=kw["prune_eps"], seed=kw["seed"],
                    w_out_init=kw["w_out_init"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, _restore_config(c, seed=ck.get("seed", 0)), ck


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
    elif set(todo) <= FAST_PARTS:                  # model from model_kwargs + state_dict: same weights, no reload
        model, cfg, ck = fast_model(row["path"])
    else:
        from cmc.train_cog import load_checkpoint
        with contextlib.redirect_stdout(io.StringIO()):
            model, cfg, ck = load_checkpoint(row["path"])
    for part in todo:
        rng = rng_for(row["run"], row["point"], row["seed"], part)
        with torch.no_grad():
            if part == "lesion":
                res = part_lesion(model, ck, rng, cfg, device)
            elif part == "lesionw":
                res = part_lesionw(model, ck, rng, cfg, device)
            elif part == "wchange":
                res = part_wchange(model, ck, rng, row["path"])
            elif part == "popsparse":
                res = part_popsparse(model, ck, rng, cfg)
            elif part == "hebb":
                res, mats = part_hebb(model, ck, rng, cfg, row["path"])
                mf = HEBB_MATS / row["run"] / f"{row['point']}_s{row['seed']}.npz"
                mf.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(mf, units=mats["units"], n_e=mats["n_e"],
                                    **{k: v.astype(np.float16) for k, v in mats["mats"].items()},
                                    **{f"ntask_{k}": v.astype(np.uint8) for k, v in mats["counts"].items()})
            else:
                res = {"l2l": part_l2l, "tv": part_tv, "motifs": part_motifs, "sparse": part_sparse,
                       "motifs9": part_motifs9, "weights": part_weights, "l2ltop": part_l2ltop,
                       "motifs9d": part_motifs9d, "imotifs": part_imotifs}[part](model, ck, rng)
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
        d = d[[c for c in d.columns if not (c.endswith(("_D", "_R", "_W", "_wratio")) or c.startswith("sil_curve")
                                            or c.endswith("_task") or c == "intact")]]
        d = d[[c for c in d.columns if c in ("run", "point", "seed") or c not in net]]   # weights' p_EE.. = motifs'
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
    "motifs9d counted": [f"m9d_count_{k}" for k in MOTIFS9[:9]],
    "motifs9d weighted": [f"m9d_weighted_{k}" for k in MOTIFS9[:9]],
    "I triplets": [f"im_{kind}_{k}" for kind in ("count", "weighted") for k in IMOTIFS[1:]],
    "weight change": ["wc_win_all_r", "wc_win_rule_r", "wc_win_stim_r", "wc_wout_r", "wc_wrec_all_r", "wc_wrec_all_r_kept"],
    "lesions": ["les_E10_fam", "les_E20_fam", "les_I2_fam", "les_E10_other", "les_E20_own", "les_I2_own"],
}


def aggregate(figs=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = table()
    if FRONT in ("l1", "f66"):
        d["rate_kind"] = "l1"                           # metabolic_cost = mean rate here, not mean squared rate
    CACHE.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    d.to_csv(CACHE / "metrics.csv", index=False)
    cols = [c for c in d.columns if c not in ("run", "point", "seed", "path")]
    num = d[cols].select_dtypes("number").columns
    pts = d.groupby(["run", "point"])[list(num)].agg(["mean", "std"])
    pts.columns = [f"{a}" if b == "mean" else f"{a}_sd" for a, b in pts.columns]
    pts = pts.reset_index()
    pts["n"] = d.groupby(["run", "point"]).size().values
    counted = [c for c in num if c.startswith("auctop_") and c.split("_")[-1] in QUADS]   # NaN by design (l2ltop,
                                                                                              # hebb); same set for l2
    cnt = d.groupby(["run", "point"])[counted].count().add_suffix("_n").reset_index()   # valid networks per point
    pts = pts.merge(cnt, on=["run", "point"], how="left")
    if FRONT in ("l1", "f66"):
        pts["rate_kind"] = "l1"
    pts.to_csv(CACHE / "metrics_points.csv", index=False)
    print("->", CACHE / "metrics.csv", "and metrics_points.csv:", len(d), "networks,", len(pts), "points")
    if not figs:
        return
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

BASIC_MAPS = [("p_ALL", "synapses kept, p (log10)", "viridis", np.log10),
              ("S_kept_ALL", "Σw over kept synapses (log10)", "viridis", np.log10),
              ("pr_all_ALL", "effective fraction of synapses, PR/N (log10)", "viridis", np.log10),
              ("pr_kept_ALL", "evenness among kept, PR/n_kept", "viridis", None),
              ("rate_E", "mean E rate (log10)", "magma", np.log10),
              ("rate_I", "mean I rate (log10)", "magma", np.log10),
              ("rate_ratio_IE", "I rate / E rate", "magma", None),
              ("pop_sparse_t_E", "E population sparseness, per time step", "viridis", None),
              ("w_ratio_IE", "total I / total E weight", "PuOr_r", None),
              ("drive_ratio_med_E", "I / E drive onto E neurons (median)", "PuOr_r", None),
              ("drive_pearson_E", "E-I drive correlation across E neurons", "viridis", None),
              ("frac_active_t_E", "fraction of E active, per time step", "viridis", None)]


def maps(panels=None, name="front_maps", shape=(3, 4)):
    """The front seen from above (log rate cost x log synaptic cost), one panel per metric: every budget point a circle
    coloured by its mean over 5 seeds (our points and Filippo's alike), with an interpolated contour filling the points'
    hull (front_map_style.front_panel)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    from front_map_style import front_panel
    p = pd.read_csv(CACHE / "metrics_points.csv")
    fig, axes = plt.subplots(*shape, figsize=(4.25 * shape[1], 3.85 * shape[0]), sharex=True, sharey=True,
                             constrained_layout=True)
    for ax, (m, title, cmap, tf) in zip(axes.ravel(), panels or MAPS):
        v = p[m].to_numpy(float)
        v = tf(v) if tf else v
        lo, hi = np.nanpercentile(v, [2, 98])
        sc = front_panel(ax, p.log_rate, p.log_syn, v, cmap, Normalize(lo, hi), s=30)
        ax.set_title(title, fontsize=10)
        fig.colorbar(sc, ax=ax, shrink=0.85, pad=0.01)
        ax.tick_params(labelsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("rate cost (log10)")
    for ax in axes[:, 0]:
        ax.set_ylabel("synaptic cost (log10)")
    fig.suptitle("The front from above: 98 budget points (circles: mean of 5 seeds; background: interpolated). "
                 "Colour = the metric.", fontsize=11)
    out = FIGS / f"{name}.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print("->", out)


def check():
    """The pipeline vs the existing 4-point results (front4 run): like-to-like AUCs (like2like_task.csv), tasks per
    neuron, lesion family specificity at E m = 10 / 20 and I m = 2 (lesion_taskgroups caches; different random
    groups, so only the task-group numbers must agree)."""
    if FRONT != "l2":
        raise SystemExit("--check compares with the L2 4-point results: run it with CMC_FRONT=l2 (the default)")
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
    ap.add_argument("--no-figs", action="store_true", help="--aggregate: the csv tables only (clusters make no figures)")
    ap.add_argument("--slim", default="")
    a = ap.parse_args()
    print(f"front set CMC_FRONT={FRONT}: runs {RUNS_ALL}, cache {CACHE}, {len(networks(a.runs_root))} networks",
          flush=True)
    if a.slim:
        slim(a.slim)
    elif a.aggregate and a.no_figs:
        aggregate(figs=False)
    elif a.aggregate:
        aggregate()
        maps()
        maps(panels=SPARSE_MAPS, name="front_maps_sparseness", shape=(2, 4))
        maps(panels=BASIC_MAPS, name="front_maps_basics", shape=(3, 4))
    elif a.maps:
        maps()
        maps(panels=SPARSE_MAPS, name="front_maps_sparseness", shape=(2, 4))
        maps(panels=BASIC_MAPS, name="front_maps_basics", shape=(3, 4))
    elif a.check:
        check()
    else:
        run_all([p for p in a.parts.split(",") if p], a.jobs, a.threads, a.device, a.shard, a.n_shards,
                a.runs_root, a.limit, a.only, a.force)
