"""Reset only the recurrent synapses of the memory (k50) group toward their initial values; everything else trained.

W_cond = W_tr except on mask M: W_init + a (W_tr - W_init).  M in {in = W[:, G], out = W[G, :], among = W[G, G],
inout = in | out}; variant full (all entries in M) or kept (only entries with trained Wn > 0.01).
Controls: 10 random E/I-matched sets of active units, 3 sets matched on total trained in+out Wn; controls at a in {0, 0.5} only.
Eval: noise-free, eval_config_from(cfg, seed, easy_task=True), 64 trials, first 3 eval seeds, batch_accuracy rule.
Writes results/cache/front_all_f66/memgroup_reset/<point>_s<seed>.npz (~20 min for the 5 networks, 4 threads).
Written by a subagent in a scratch folder on 2026-12-29 (docs/HANDOFF.md 18.29), copied here with the paths changed.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ["CMC_FRONT"] = "f66"
import sys, time, contextlib, io
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "results/scripts" / d) for d in ("", "compute", "figures")]
import numpy as np
import torch
torch.set_num_threads(4)
import front_all as fa
from lesion_masks import task_batch
from lesion_fingerprint import trial_scores

OUT = REPO / "results/cache/front_all_f66/memgroup_reset"
OUT.mkdir(parents=True, exist_ok=True)
NETS = [("front66", "g3_35", 0), ("front66", "g0_41", 2), ("front66", "g0_14", 4), ("front66", "g4_06", 0),
        ("l1front", "control", 1)]
ALPHAS = [0.0, 0.25, 0.5, 0.75]          # a = 1 is the trained network (computed once)
DIRS = ["in", "out", "among", "inout"]
VARIANTS = ["full", "kept"]
N_RAND, N_WM, BATCH, N_SEEDS, CHUNK = 10, 3, 64, 3, 64
CTRL_ALPHAS = [0.0, 0.5]                 # controls: fewer alphas (compute budget)


@torch.no_grad()
def sim_multi(model, drive, Ws):
    """drive (B, T, N), Ws (G, N, N) [pre, post] -> outputs (G, B, T, n_out), noise-free."""
    B, T, N = drive.shape
    G = Ws.shape[0]
    h = drive.new_zeros(G, B, N)
    a, Wo, ne = model.alpha, model.w_out, model.n_e
    ys = []
    for t in range(T):
        h = (1 - a) * h + a * model._cell_act(drive[:, t] + torch.bmm(h, Ws))
        ys.append(h[..., :ne] @ Wo)
    return torch.sigmoid(torch.stack(ys, 2) + model.b_out)


def masks(s, N):
    v = np.zeros(N, bool); v[s] = True
    return {"in": np.broadcast_to(v[None, :], (N, N)).copy(), "out": np.broadcast_to(v[:, None], (N, N)).copy(),
            "among": v[:, None] & v[None, :], "inout": v[None, :] | v[:, None]}


def run_net(run, point, seed):
    t0 = time.time()
    nets = fa.networks()
    r = nets[(nets.run == run) & (nets.point == point) & (nets.seed == seed)].iloc[0]
    with contextlib.redirect_stdout(io.StringIO()):
        model, cfg, ck = fa.fast_model(r.path)
    init = fa._init_model(ck)
    for p in list(model.parameters()) + list(init.parameters()):
        p.requires_grad_(False)
    Wtr = model.effective_w_rec().detach().double().numpy()
    W0 = init.effective_w_rec().detach().double().numpy()
    _, active, Wn = fa._base(model, ck)
    N, ne = model.n_rnn, model.n_e
    z = np.load(fa.CACHE / run / f"{point}_s{seed}_components.npz")
    assert np.array_equal(z["units"], np.flatnonzero(active))
    c = list(z["comps"]).index("memory")
    assert z["separable"][c]
    G = z["members"][c][z["members"][c] >= 0]
    k50, nE, nI = int(z["k50"][c]), int((G < ne).sum()), int((G >= ne).sum())
    assert len(G) == k50 == z["n_E"][c] + z["n_I"][c] and nE == z["n_E"][c]
    tasks = list(ck["active_tasks"])
    with_t = z["with_tasks"][c].split(","); without_t = z["without_tasks"][c].split(",")
    units = z["units"]; uE, uI = units[units < ne], units[units >= ne]
    rng = np.random.default_rng([seed, sum(map(ord, point)), 7])
    rand_sets = [np.concatenate([rng.choice(uE, nE, replace=False), rng.choice(uI, nI, replace=False)])
                 for _ in range(N_RAND)]
    tot = lambda s: Wn[:, s].sum() + Wn[s, :].sum() - Wn[np.ix_(s, s)].sum()
    cand = [np.concatenate([rng.choice(uE, nE, replace=False), rng.choice(uI, nI, replace=False)]) for _ in range(20000)]
    ct = np.array([tot(s) for s in cand]); gt = tot(G)
    cand = [cand[i] for i in np.argsort(np.abs(ct - gt))[:N_WM]]
    rand_tot = np.array([tot(s) for s in rand_sets]); wm_tot = np.array([tot(s) for s in cand])
    sets = [("group", 0, G)] + [("rand", i, s) for i, s in enumerate(rand_sets)] + [("wmatch", i, s) for i, s in enumerate(cand)]
    kept = Wn > 0.01
    dW = Wtr - W0
    conds, mats, dmag = [("trained", -1, "-", "-", 1.0)], [Wtr], [0.0]
    for v in VARIANTS:                                           # whole-matrix reference at a = 0
        M = np.ones((N, N), bool) if v == "full" else kept
        conds.append(("whole", -1, "all", v, 0.0)); mats.append(np.where(M, W0, Wtr)); dmag.append(np.abs(dW[M]).sum())
    for kind, i, s in sets:
        ms = masks(s, N)
        for d in DIRS:
            for v in VARIANTS:
                M = ms[d] if v == "full" else ms[d] & kept
                for a in (ALPHAS if kind == "group" else CTRL_ALPHAS):
                    conds.append((kind, i, d, v, a)); mats.append(np.where(M, W0 + a * dW, Wtr))
                    dmag.append((1 - a) * np.abs(dW[M]).sum())
    Ws = torch.as_tensor(np.stack(mats), dtype=torch.float32)
    nc, nt = len(conds), len(tasks)
    print(f"{point} s{seed}: k50 {k50} ({nE}E {nI}I) G={sorted(G.tolist())}, {nc} conditions, "
          f"group in+out Wn {gt:.2f}, rand {rand_tot.mean():.2f} [{rand_tot.min():.2f},{rand_tot.max():.2f}], "
          f"wmatch {wm_tot.min():.2f}-{wm_tot.max():.2f}", flush=True)
    acc = np.zeros((nc, nt))
    seeds = list(ck["eval_seeds"])[:N_SEEDS]
    for ti, rule in enumerate(tasks):
        for sd in seeds:
            b = task_batch(model, cfg, rule, sd, BATCH, "cpu")
            for g0 in range(0, nc, CHUNK):
                y = sim_multi(model, b["drive"], Ws[g0:g0 + CHUNK])
                ok, _ = trial_scores(y, b["y_loc"], b["prefs"], b["mask"], b["Y"], b["C"])
                acc[g0:g0 + CHUNK, ti] += ok.float().mean(1).numpy() / len(seeds)
        if ti == 0:
            print(f"  task 1/{nt} in {time.time() - t0:.0f} s", flush=True)
    wall = time.time() - t0
    print(f"  done {wall:.0f} s; trained acc min {acc[0].min():.3f} (npz acc0 min {z['acc0'].min():.3f})", flush=True)
    np.savez(OUT / f"{point}_s{seed}.npz", conds=np.array(conds, dtype=object), acc=acc, tasks=np.array(tasks),
             with_t=np.array(with_t), without_t=np.array(without_t), G=G, nE=nE, nI=nI, k50=k50,
             group_tot=gt, rand_tot=rand_tot, wm_tot=wm_tot, dmag=np.array(dmag), acc0_npz=z["acc0"],
             rate_budget=r.rate_budget, conn_budget=r.conn_budget, metabolic=r.metabolic_cost, wiring=r.wiring_cost,
             conn_frac=r.conn_frac, min_task_acc=r.min_task_acc, n_active=len(units),
             n_kept=int(kept.sum()), wall=wall, allow_pickle=True)


if __name__ == "__main__":
    sel = sys.argv[1:]
    for run, p, s in NETS:
        if sel and f"{p}:{s}" not in sel:
            continue
        run_net(run, p, s)
