"""Per-neuron lesion fingerprints: every active neuron mean-clamped ALONE, accuracy and task loss on all 20 tasks.

Lesion = mean-clamp (rate held at the intact batch-mean time course r_i(t) of the same trials, as
lesion_taskgroups.run_lesioned), never silencing. Paired: intact and lesioned runs use the SAME noise-free trials
(n_eval eval seeds x 64 trials per task, easy_task=True as lesion_changes), so small effects are not lost in trial noise.
Many single-neuron lesions run as one batch dimension (chunk). Row 0 of every chunk is a null lesion (float check).
Active = front_all._base (task variance total > 1% of max); inactive neurons count as spare (not simulated), except 4 E
+ 4 I inactive "probe" neurons clamped as a null control.

Output per network (small, git-tracked): <CACHE>/<run>/<point>_s<seed>_fingerprint.npz with
  units (L,) neuron index, n_e; acc, loss (L, 20) mean over eval seeds; lost, gained (L, 20) trials flipped;
  acc0, loss0 (20, n_eval) intact; probe_acc, probe_loss (8, 20); null_flips_max, null_loss_maxdiff; tv; tasks;
  wall_s, device.
Damage of neuron j on task t: acc0.mean(1)[t] - acc[j, t] (accuracy) or loss[j, t] - loss0.mean(1)[t].

    CMC_FRONT=l1 python results/scripts/compute/lesion_fingerprint.py --shard 0 --nshards 4 --device cuda
    CMC_FRONT=l1 python results/scripts/compute/lesion_fingerprint.py --only control:0 f19:1        (single networks)
Skips networks whose output exists (use --force). Timing: ~7.5 min per network on 14 laptop CPU threads.
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import argparse
import contextlib
import io
import os
import time
from pathlib import Path

import numpy as np
import torch

from cmc.task import generate_trials
from cmc.train_cog import (circular_mean, decode_ring, eval_config_from, response_mask, ring_prefs,
                           trial_to_tensors, wrap_to_pi)
from front_all import CACHE, _base, fast_model, networks

BATCH = 64
def trial_scores(y, y_loc, prefs, mask, Y, C, ang_thresh=np.pi / 5, fix_thresh=0.5):
    """Per-trial correctness (batch_accuracy's rule) and per-trial masked MSE (masked_mse's per-trial term).
    y: (..., B, T, n_out). Returns ok (..., B) bool, loss (..., B)."""
    lead = y.shape[:-3]
    yf = y.reshape(-1, *y.shape[-3:])
    pred = decode_ring(yf, prefs)                                           # (G, B, T)
    go = (y_loc >= 0) & mask
    has_go = go.any(1)
    pred_go = torch.stack([circular_mean(p, go) for p in pred])             # (G, B)
    tgt = circular_mean(y_loc, go)
    ang_ok = wrap_to_pi(pred_go - tgt).abs() < ang_thresh
    cnt = mask.sum(1).clamp_min(1)
    fixating = (yf[..., 0] * mask).sum(-1) / cnt > fix_thresh
    ok = torch.where(has_go, ang_ok & ~fixating, fixating)
    w = C.square()
    loss = (w * (yf - Y).square()).flatten(2).sum(-1) / w.flatten(1).sum(-1).clamp_min(1e-8)
    return ok.reshape(*lead, -1), loss.reshape(*lead, -1)


@torch.no_grad()
def sim(model, drive, W, K=None, mean=None):
    """Noise-free dynamics as lesion_taskgroups.run / run_lesioned. drive (B, T, N) = x @ w_in + bias.
    K (G, N): 1 free, 0 held at mean[t]. Returns outputs (G, B, T, n_out) (G = 1 if K is None) and rates if K None."""
    B, T, N = drive.shape
    G = 1 if K is None else K.shape[0]
    h = drive.new_zeros(G, B, N)
    a = model.alpha
    Kb = None if K is None else K[:, None, :]
    hs, ys = [], []
    Wo, bo, ne = model.w_out, model.b_out, model.n_e
    for t in range(T):
        h = (1 - a) * h + a * model._cell_act(drive[:, t] + h @ W)
        if Kb is not None:
            h = h * Kb + (1 - Kb) * mean[t]
        else:
            hs.append(h[0])
        ys.append(h[..., :ne] @ Wo)
    y = torch.sigmoid(torch.stack(ys, 2) + bo)                               # (G, B, T, n_out)
    return y, (torch.stack(hs, 1) if K is None else None)


@torch.no_grad()
def fingerprint(model, cfg, ck, sets, chunk=48, n_eval=10, device="cpu"):
    """sets: list of unit arrays (lesions). Returns dict with per-(lesion, task, eval-seed) accuracy and loss for the
    lesions and the intact net, the per-trial flip counts, and the null-lesion results."""
    tasks = list(ck["active_tasks"])
    model = model.to(device)
    W = model.effective_w_rec()
    N = model.n_rnn
    L = len(sets)
    keeps = torch.ones(L, N, device=device)
    for j, u in enumerate(sets):
        keeps[j, torch.as_tensor(np.asarray(u), dtype=torch.long, device=device)] = 0.0
    seeds = list(ck["eval_seeds"])[:n_eval]
    nt, ns = len(tasks), len(seeds)
    acc = np.zeros((L, nt, ns), np.float32)
    loss = np.zeros((L, nt, ns), np.float32)
    lost = np.zeros((L, nt), np.int32)
    gained = np.zeros((L, nt), np.int32)
    acc0 = np.zeros((nt, ns), np.float32)
    loss0 = np.zeros((nt, ns), np.float32)
    null_acc_diff, null_loss_diff = [], []
    tsteps = []
    t_start = time.time()
    nchunk = (L + chunk - 1) // chunk
    for ti, rule in enumerate(tasks):
        for si, s in enumerate(seeds):
            c = eval_config_from(cfg, s, easy_task=True)
            tr = generate_trials(rule, c, BATCH, noise_on=False)
            x, Y, C, y_loc = trial_to_tensors(tr, device)
            mask, prefs = response_mask(tr, device), ring_prefs(c, device, torch.float32)
            x = model._normalize_input(x)
            drive = x.permute(0, 2, 1) @ model.w_in + model.bias
            tsteps.append(drive.shape[1])
            y, H = sim(model, drive, W)
            ok0, l0 = trial_scores(y, y_loc, prefs, mask, Y, C)
            ok0, l0 = ok0[0], l0[0]
            acc0[ti, si], loss0[ti, si] = ok0.float().mean().item(), l0.mean().item()
            mean = H.mean(0)                                                 # (T, N)
            for a in range(0, L, chunk):
                Kc = torch.cat([torch.ones(1, N, device=device), keeps[a:a + chunk]])       # row 0: null lesion
                yl, _ = sim(model, drive, W, Kc, mean)
                ok, ll = trial_scores(yl, y_loc, prefs, mask, Y, C)
                null_acc_diff.append(float((ok[0].float() - ok0.float()).abs().sum()))
                null_loss_diff.append(float((ll[0] - l0).abs().max()))
                ok, ll = ok[1:], ll[1:]
                acc[a:a + chunk, ti, si] = ok.float().mean(1).cpu().numpy()
                loss[a:a + chunk, ti, si] = ll.mean(1).cpu().numpy()
                lost[a:a + chunk, ti] += (ok0[None] & ~ok).sum(1).cpu().numpy().astype(np.int32)
                gained[a:a + chunk, ti] += (~ok0[None] & ok).sum(1).cpu().numpy().astype(np.int32)
                done = (ti * ns + si) * nchunk + a // chunk + 1
                if si == ns - 1 and a + chunk >= L:
                    print(f"task {ti + 1}/{nt} {rule} batch {si + 1}/{ns} lesions {min(a + chunk, L)}/{L} "
                          f"T={drive.shape[1]} | chunk {done}/{nt * ns * nchunk} elapsed {time.time() - t_start:.0f} s "
                          f"ETA {(time.time() - t_start) / done * (nt * ns * nchunk - done):.0f} s", flush=True)
    return dict(acc=acc, loss=loss, lost=lost, gained=gained, acc0=acc0, loss0=loss0,
                null_flips=np.array(null_acc_diff), null_loss_maxdiff=np.array(null_loss_diff),
                tasks=np.array(tasks), tsteps=np.array(tsteps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--only", nargs="*", default=None, help="point:seed ...")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default)")
    ap.add_argument("--n-eval", type=int, default=10)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    nets = networks().sort_values(["run", "point", "seed"]).reset_index(drop=True)
    if a.only:
        want = {(p, int(s)) for p, s in (x.split(":") for x in a.only)}
        nets = nets[[(p, s) in want for p, s in zip(nets.point, nets.seed)]]
    nets = nets.iloc[a.shard::a.nshards]
    print(f"{len(nets)} networks on {a.device}, shard {a.shard}/{a.nshards}", flush=True)
    for _, r in nets.iterrows():
        out = CACHE / r.run / f"{r.point}_s{r.seed}_fingerprint.npz"
        if out.exists() and not a.force:
            print("skip", out.name, flush=True)
            continue
        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            model, cfg, ck = fast_model(r.path)
        tv, active, _ = _base(model, ck)
        units = np.flatnonzero(active)
        inact = np.flatnonzero(~active)
        rs = np.random.default_rng(int(r.seed))
        probes = np.concatenate([rs.permutation(inact[inact < model.n_e])[:4],
                                 rs.permutation(inact[inact >= model.n_e])[:4]])
        sets = [[u] for u in units] + [[u] for u in probes]
        res = fingerprint(model, cfg, ck, sets, chunk=a.chunk, n_eval=a.n_eval, device=a.device)
        L = len(units)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out, units=units, probes=probes, n_e=model.n_e, n=model.n_rnn, tv=np.asarray(tv, np.float32),
            tasks=res["tasks"], acc=res["acc"][:L].mean(2), loss=res["loss"][:L].mean(2),
            lost=res["lost"][:L], gained=res["gained"][:L], acc0=res["acc0"], loss0=res["loss0"],
            probe_acc=res["acc"][L:].mean(2), probe_loss=res["loss"][L:].mean(2),
            null_flips_max=res["null_flips"].max(), null_loss_maxdiff=res["null_loss_maxdiff"].max(),
            wall_s=time.time() - t0, device=a.device)
        print(f"{out.name}: {L} active ({(units < model.n_e).sum()} E, {(units >= model.n_e).sum()} I), "
              f"{time.time() - t0:.0f} s, null flips max {res['null_flips'].max():.0f}", flush=True)


if __name__ == "__main__":
    main()
