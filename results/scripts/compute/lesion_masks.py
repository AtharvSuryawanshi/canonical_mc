"""Optimised lesion masks: per task, a small group of neurons whose JOINT mean-clamp breaks that task and spares the rest.

Single-neuron lesions (lesion_fingerprint.py) miss redundant groups. Here, per network and target task a, a continuous
keep gate per ACTIVE neuron (keep_i = sigmoid(theta_i), inactive neurons stay free) is optimised with Adam, network
frozen, on OPTIMISATION trials (noise-free, seeds OPT_SEED0.. not in ck["eval_seeds"]):
    J_a = -min(dn_a, CAP) + MU * sum_{b != a} relu(dn_b - MARGIN) + lam * sum_i (1 - keep_i)
dn_t = (loss_t - loss0_t) / (lossC_t - loss0_t) is the task-loss damage normalised so 0 = intact and 1 = every active
neuron mean-clamped (lossC). All 20 targets x n_lam lam values are optimised together as rows of one K batch.
Lesion = mean-clamp, as lesion_fingerprint: the clamped rate is held at the intact batch-mean time course r_i(t) of the
same trials, never silenced.

Binarise: rank active neurons by 1 - keep; hard-clamp the top k on HELD-OUT trials (ck["eval_seeds"][:n_eval] x 64,
easy_task, noise-free, as fingerprint()). Chance per task = accuracy with all active neurons clamped. The group of task a
is the smallest k (over the lam rankings) with acc damage on a >= HALF * (acc0_a - chance_a) and no other task losing
more than OFF_TOL (5 pp). If none: the (lam, k) with the best on-target minus mean off-target damage, flagged
not separable. k runs over 1..16 for all (lam, a) (stage A), then 18..32 step 2 and 36..K_max step 4 for targets not yet
separable (stage B). K_max = min(64, n active).
Controls on the same held-out trials: N_RAND random sets of the same size and E/I mix from the active neurons; the top-k
neurons by single-lesion accuracy damage on a from <point>_s<seed>_fingerprint.npz.

Output: <CACHE>/<run>/<point>_s<seed>_masks.npz (see save()). Summary over all networks: --summary writes
<CACHE>/lesion_masks_summary.txt.

    CMC_FRONT=l1 python results/scripts/compute/lesion_masks.py --only control:0 --threads 8
    CMC_FRONT=l1 python results/scripts/compute/lesion_masks.py --summary
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import argparse
import contextlib
import io
import os
import socket
import time
from itertools import combinations

import numpy as np
import torch

from cmc.task import generate_trials
from cmc.train_cog import circular_mean, eval_config_from, response_mask, ring_prefs, trial_to_tensors, wrap_to_pi
from front_all import CACHE, _base, fast_model, networks
from lesion_fingerprint import BATCH, sim, trial_scores

OPT_SEED0 = 20000                 # optimisation trial seeds OPT_SEED0 + j (eval seeds are 10000..10009)
HALF, OFF_TOL = 0.5, 0.05
N_RAND = 20
K_STAGE_A = 16


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def task_batch(model, cfg, rule, seed, B, device):
    c = eval_config_from(cfg, seed, easy_task=True)
    tr = generate_trials(rule, c, B, noise_on=False)
    x, Y, C, y_loc = trial_to_tensors(tr, device)
    mask, prefs = response_mask(tr, device), ring_prefs(c, device, torch.float32)
    x = model._normalize_input(x)
    drive = (x.permute(0, 2, 1) @ model.w_in + model.bias).detach()
    return dict(drive=drive, Y=Y, C=C, y_loc=y_loc, mask=mask, prefs=prefs)


def sim_grad(model, drive, W, K, mean):
    """sim() with autograd through K (G, N). Returns outputs (G, B, T, n_out)."""
    B, T, N = drive.shape
    h = drive.new_zeros(K.shape[0], B, N)
    a, Kb = model.alpha, K[:, None, :]
    Wo, ne = model.w_out, model.n_e
    ys = []
    for t in range(T):
        h = (1 - a) * h + a * model._cell_act(drive[:, t] + h @ W)
        h = h * Kb + (1 - Kb) * mean[t]
        ys.append(h[..., :ne] @ Wo)
    return torch.sigmoid(torch.stack(ys, 2) + model.b_out)


def soft_acc(y, b, tau_ang, tau_fix):
    """Differentiable surrogate of trial_scores' correctness, mean over trials. y (G, B, T, n_out) -> (G,).
    Go trials: sigmoid((pi/5 - |angle error|) / tau_ang) * sigmoid((0.5 - mean fixation output) / tau_fix);
    no-go trials: sigmoid((mean fixation output - 0.5) / tau_fix). Same response window and decoder as the hard rule."""
    G = y.shape[0]
    mask, y_loc = b["mask"], b["y_loc"]
    go = (y_loc >= 0) & mask
    has_go = go.any(1)
    w = go.to(y.dtype)
    ring = y[..., 1:]
    cs = (ring * torch.cos(b["prefs"])).sum(-1)                              # (G, B, T)
    sn = (ring * torch.sin(b["prefs"])).sum(-1)
    pred = torch.atan2(torch.atan2(sn, cs).sin().mul(w).sum(-1), torch.atan2(sn, cs).cos().mul(w).sum(-1))
    tgt = circular_mean(y_loc, go)
    err = wrap_to_pi(pred - tgt).abs()
    cnt = mask.sum(1).clamp_min(1)
    fix = (y[..., 0] * mask).sum(-1) / cnt
    ok = torch.where(has_go, torch.sigmoid((np.pi / 5 - err) / tau_ang) * torch.sigmoid((0.5 - fix) / tau_fix),
                     torch.sigmoid((fix - 0.5) / tau_fix))
    return ok.mean(1) if G else ok


def mse(y, Y, C):
    w = C.square()
    return (w * (y - Y).square()).flatten(2).sum(-1) / w.flatten(1).sum(-1).clamp_min(1e-8)     # (G, B)


# ------------------------------------------------------------------ optimisation

def optimise(model, cfg, tasks, units, lams, a, device, targets=None):
    """targets: task indices to optimise a group for (default all). Returns keep (n_lam, n_targets, L)."""
    N, nt, L = model.n_rnn, len(tasks), len(units)
    targets = np.arange(nt) if targets is None else np.asarray(targets)
    nT = len(targets)
    torch.manual_seed(0)
    W = model.effective_w_rec().detach()
    ut = torch.as_tensor(units, dtype=torch.long, device=device)
    Kall = torch.ones(1, N, device=device)
    Kall[0, ut] = 0.0
    data = []                                    # per task: list of (batch, mean, loss0, lossC)
    with torch.no_grad():
        for rule in tasks:
            bl = []
            for j in range(a.opt_seeds):
                b = task_batch(model, cfg, rule, OPT_SEED0 + j, a.opt_batch, device)
                y, H = sim(model, b["drive"], W)
                mean = H.mean(0)
                l0 = mse(y, b["Y"], b["C"]).mean().item()
                yc, _ = sim(model, b["drive"], W, Kall, mean)
                lc = mse(yc, b["Y"], b["C"]).mean().item()
                ok0, _ = trial_scores(y, b["y_loc"], b["prefs"], b["mask"], b["Y"], b["C"])
                okc, _ = trial_scores(yc, b["y_loc"], b["prefs"], b["mask"], b["Y"], b["C"])
                b["acc0_soft"] = soft_acc(y, b, a.tau_ang, a.tau_fix).item()
                b["acc_margin"] = max(ok0.float().mean().item() - okc.float().mean().item(), a.min_margin)
                bl.append((b, mean, l0, lc))
            data.append(bl)
    R = len(lams) * nT
    tgt = torch.as_tensor(targets, device=device)[torch.arange(R, device=device) % nT]
    lam_row = torch.as_tensor(np.repeat(lams, nT), dtype=torch.float32, device=device)
    if a.gate == "hc":            # theta = log_alpha of the CLAMP gate; E[clamp] at init ~ 1 - keep0
        theta = torch.full((R, L), float(np.log((1 - a.keep0) / a.keep0)), device=device, requires_grad=True)
    else:                         # theta = logit of keep
        theta = torch.full((R, L), float(np.log(a.keep0 / (1 - a.keep0))), device=device, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=a.lr)
    rng = np.random.default_rng(0)
    hist = []
    nsub = a.tasks_per_step if a.tasks_per_step else nt
    for step in range(a.steps):
        opt.zero_grad()
        sub = np.sort(rng.choice(nt, nsub, replace=False)) if nsub < nt else np.arange(nt)
        scale = a.anneal ** (step / max(1, a.steps - 1)) if a.anneal else 1.0     # continuous sparsification
        if a.gate == "hc":        # one binary-ish mask sample per row per step, shared by all tasks of the step
            u_hc = torch.rand_like(theta).clamp(1e-6, 1 - 1e-6)
        dn_rec = torch.full((R, nt), float("nan"), device=device)
        for ti in sub:
            for b, mean, l0, lc in data[ti]:
                for r0 in range(0, R, a.opt_chunk):
                    rows = slice(r0, min(R, r0 + a.opt_chunk))
                    if a.gate == "hc":
                        keep = 1 - hc_sample(theta[rows], a.beta, u_hc[rows])
                    else:
                        keep = torch.sigmoid(theta[rows] * scale)
                    if a.gate != "hc" and a.st and step >= a.st_start:      # straight-through hard gates
                        keep = keep + ((keep > 0.5).float() - keep).detach()
                    K = _scatter(keep, ut, N)
                    y = sim_grad(model, b["drive"], W, K, mean)
                    dn = (mse(y, b["Y"], b["C"]).mean(1) - l0) / max(lc - l0, 1e-6)
                    is_t = tgt[rows] == ti
                    if a.obj == "acc":    # soft-accuracy drop: target normalised by its (intact - all-clamp) margin
                        dA = b["acc0_soft"] - soft_acc(y, b, a.tau_ang, a.tau_fix)
                        on_t = -(dA / b["acc_margin"]).clamp(max=a.cap) - a.w_loss * dn.clamp(max=1.0)
                        term = torch.where(is_t, on_t, a.mu * torch.relu(dA - a.margin)) * (nt / nsub)
                        dn = dA
                    else:
                        term = torch.where(is_t, -dn.clamp(max=a.cap) * (nt / nsub),
                                           a.mu * torch.relu(dn - a.margin) * (nt / nsub))
                    (term.sum() / a.opt_seeds).backward()
                    dn_rec[rows, ti] = dn.detach()
        if a.gate == "hc":        # expected L0: P(clamp gate > 0)
            size = (lam_row * torch.sigmoid(theta - a.beta * np.log(-HC_GAMMA / HC_ZETA)).sum(1)).sum()
        else:
            size = (lam_row * (1 - torch.sigmoid(theta * scale)).sum(1)).sum()
        size.backward()
        opt.step()
        if step % 10 == 0 or step == a.steps - 1:
            with torch.no_grad():
                k = keep_of(theta, a, scale)
                on = dn_rec[torch.arange(R), tgt]
                offm = dn_rec.clone()
                offm[torch.arange(R), tgt] = float("nan")
                bin_frac = ((k < 0.1) | (k > 0.9)).float().mean().item()
                n_cl = (k < 0.5).sum(1).float()
                rec = [step] + [float(np.nanmean(on[lam_row == l].cpu().numpy())) for l in lams] + \
                      [float(np.nanmean(np.nanmax(offm[lam_row == l].cpu().numpy(), 1))) for l in lams] + \
                      [float(n_cl[lam_row == l].mean()) for l in lams] + [bin_frac]
                hist.append(rec)
                log(f"  step {step}: on-target dn " + " ".join(f"{v:.2f}" for v in rec[1:1 + len(lams)]) +
                    " | max off dn " + " ".join(f"{v:.2f}" for v in rec[1 + len(lams):1 + 2 * len(lams)]) +
                    " | n keep<0.5 " + " ".join(f"{v:.1f}" for v in rec[1 + 2 * len(lams):1 + 3 * len(lams)]) +
                    f" | binarised {bin_frac:.3f}")
    keep = keep_of(theta, a, scale).detach().cpu().numpy().reshape(len(lams), nT, L)
    score = (theta if a.gate == "hc" else -theta).detach().cpu().numpy().reshape(len(lams), nT, L)
    lc = np.array([[x[3] for x in d] for d in data]).mean(1)
    l0 = np.array([[x[2] for x in d] for d in data]).mean(1)
    return keep, score, np.array(hist, np.float32), l0, lc


HC_GAMMA, HC_ZETA = -0.1, 1.1


def hc_sample(log_alpha, beta, u):
    """Hard-concrete sample (Louizos et al. 2018) of the clamp gate in [0, 1] from uniform noise u; exact 0 / 1 with
    finite probability."""
    s = torch.sigmoid((torch.log(u) - torch.log(1 - u) + log_alpha) / beta)
    return (s * (HC_ZETA - HC_GAMMA) + HC_GAMMA).clamp(0, 1)


def keep_of(theta, a, scale=1.0):
    """Continuous keep that is saved: sigmoid gates -> sigmoid(theta * scale); hard concrete -> 1 - sigmoid(log_alpha).
    Neurons are RANKED by the score optimise() returns (-theta, or log_alpha), since saturated keeps tie."""
    return 1 - torch.sigmoid(theta) if a.gate == "hc" else torch.sigmoid(theta * scale)


def _scatter(keep, ut, N):
    K = torch.ones(keep.shape[0], N, device=keep.device, dtype=keep.dtype)
    return K.index_copy(1, ut, keep)


# ------------------------------------------------------------------ held-out evaluation

@torch.no_grad()
def evaluate(model, cfg, ck, tasks, sets, n_eval, chunk, device):
    """Hard mean-clamp each unit set on held-out trials. Row 0 of every chunk is the keep = 1 null lesion.
    Returns acc, loss (S, nt) mean over seeds; acc0, loss0 (nt,); null flips max, null loss maxdiff."""
    W = model.effective_w_rec()
    N, S, nt = model.n_rnn, len(sets), len(tasks)
    keeps = torch.ones(S, N, device=device)
    for j, u in enumerate(sets):
        if len(u):
            keeps[j, torch.as_tensor(np.asarray(u), dtype=torch.long, device=device)] = 0.0
    seeds = list(ck["eval_seeds"])[:n_eval]
    acc = np.zeros((S, nt)); loss = np.zeros((S, nt)); acc0 = np.zeros(nt); loss0 = np.zeros(nt)
    nf, nl = 0.0, 0.0
    for ti, rule in enumerate(tasks):
        for s in seeds:
            b = task_batch(model, cfg, rule, s, BATCH, device)
            y, H = sim(model, b["drive"], W)
            ok0, l0 = trial_scores(y, b["y_loc"], b["prefs"], b["mask"], b["Y"], b["C"])
            ok0, l0 = ok0[0], l0[0]
            acc0[ti] += ok0.float().mean().item() / len(seeds)
            loss0[ti] += l0.mean().item() / len(seeds)
            mean = H.mean(0)
            for c0 in range(0, S, chunk):
                Kc = torch.cat([torch.ones(1, N, device=device), keeps[c0:c0 + chunk]])
                yl, _ = sim(model, b["drive"], W, Kc, mean)
                ok, ll = trial_scores(yl, b["y_loc"], b["prefs"], b["mask"], b["Y"], b["C"])
                nf = max(nf, float((ok[0].float() - ok0.float()).abs().sum()))
                nl = max(nl, float((ll[0] - l0).abs().max()))
                acc[c0:c0 + chunk, ti] += ok[1:].float().mean(1).cpu().numpy() / len(seeds)
                loss[c0:c0 + chunk, ti] += ll[1:].mean(1).cpu().numpy() / len(seeds)
    return acc, loss, acc0, loss0, nf, nl


def k_grid(kmax):
    g = list(range(1, min(K_STAGE_A, kmax) + 1))
    g += list(range(18, min(32, kmax) + 1, 2)) + list(range(36, kmax + 1, 4))
    if g[-1] != kmax:
        g.append(kmax)
    return np.array(g)


# ------------------------------------------------------------------ one network

def run_network(r, a, device):
    t0 = time.time()
    timing = {}
    with contextlib.redirect_stdout(io.StringIO()):
        model, cfg, ck = fast_model(r.path)
    model = model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    tv, active, _ = _base(model, ck)
    units = np.flatnonzero(active)
    tasks = list(ck["active_tasks"])
    nt, L, ne = len(tasks), len(units), model.n_e
    lams = np.array(a.lams, float)
    fp = np.load(CACHE / r.run / f"{r.point}_s{r.seed}_fingerprint.npz")
    assert np.array_equal(fp["units"], units), "fingerprint units differ from _base active units"
    log(f"{r.point}:{r.seed}: {L} active ({(units < ne).sum()} E, {(units >= ne).sum()} I), lams {lams}")

    # 1. optimise gates
    keep, score, hist, l0_opt, lc_opt = optimise(model, cfg, tasks, units, lams, a, device)
    timing["opt_s"] = time.time() - t0
    log(f"  optimisation {timing['opt_s']:.0f} s; opt loss0 {np.round(l0_opt, 3)} lossC {np.round(lc_opt, 3)}")
    order = np.argsort(-score, axis=2, kind="stable")                     # (nlam, nt, L) most-clamped first
    kmax = min(a.kmax, L)
    grid = k_grid(kmax)
    nl = len(lams)

    # 2. stage A: k = 1..16 for all (lam, target), plus the all-active clamp (chance) and empty set
    sets, index = [], {}

    def add(u):
        key = tuple(sorted(int(x) for x in u))
        if key not in index:
            index[key] = len(sets)
            sets.append(np.array(key, int))
        return index[key]

    add(units)                                   # row 0: all active clamped -> chance
    rowid = -np.ones((nl, nt, len(grid)), int)
    for li in range(nl):
        for ti in range(nt):
            for gi, k in enumerate(grid):
                if k <= K_STAGE_A:
                    rowid[li, ti, gi] = add(units[order[li, ti, :k]])
    t1 = time.time()
    accA, lossA, acc0, loss0, nf, nlm = evaluate(model, cfg, ck, tasks, sets, a.n_eval, a.chunk, device)
    timing["stageA_s"] = time.time() - t1
    null_flips, null_loss = [nf], [nlm]
    chance = accA[0]
    margin = acc0 - chance
    accs, losses = {i: accA[i] for i in range(len(sets))}, {i: lossA[i] for i in range(len(sets))}
    log(f"  stage A: {len(sets)} sets, {timing['stageA_s']:.0f} s, null flips {nf:.0f} loss diff {nlm:.2e}")

    def met(i, ti):
        d = acc0 - accs[i]
        off = np.delete(d, ti)
        return d[ti] >= HALF * margin[ti] and off.max() <= OFF_TOL

    def separable_targets():
        return {ti for ti in range(nt) for li in range(nl) for gi in range(len(grid))
                if rowid[li, ti, gi] >= 0 and met(rowid[li, ti, gi], ti)}

    # 3. stage B: larger k for targets without a group yet
    todo = [ti for ti in range(nt) if ti not in separable_targets()]
    if todo and grid.max() > K_STAGE_A:
        newsets = []
        base = len(sets)
        for li in range(nl):
            for ti in todo:
                for gi, k in enumerate(grid):
                    if k > K_STAGE_A:
                        n0 = len(sets)
                        rowid[li, ti, gi] = add(units[order[li, ti, :k]])
                        if rowid[li, ti, gi] >= base and rowid[li, ti, gi] == n0:
                            newsets.append(sets[-1])
        t1 = time.time()
        accB, lossB, acc0B, _, nf, nlm = evaluate(model, cfg, ck, tasks, newsets, a.n_eval, a.chunk, device)
        assert np.allclose(acc0B, acc0)
        for j in range(len(newsets)):
            accs[base + j], losses[base + j] = accB[j], lossB[j]
        null_flips.append(nf); null_loss.append(nlm)
        timing["stageB_s"] = time.time() - t1
        log(f"  stage B: {len(todo)} targets, {len(newsets)} sets, {timing['stageB_s']:.0f} s")

    # 4. choose groups
    sweep_acc = np.full((nl, nt, len(grid), nt), np.nan, np.float32)
    for li in range(nl):
        for ti in range(nt):
            for gi in range(len(grid)):
                if rowid[li, ti, gi] >= 0:
                    sweep_acc[li, ti, gi] = accs[rowid[li, ti, gi]]
    group_k = np.zeros(nt, int); group_lam = np.zeros(nt, int); separable = np.zeros(nt, bool)
    members = -np.ones((nt, kmax), int)
    group_row = np.zeros(nt, int)
    for ti in range(nt):
        best = None
        for gi, k in enumerate(grid):
            cand = [(li, rowid[li, ti, gi]) for li in range(nl)
                    if rowid[li, ti, gi] >= 0 and met(rowid[li, ti, gi], ti)]
            if cand:
                li, i = max(cand, key=lambda c: (acc0 - accs[c[1]])[ti])
                best = (li, gi, i, True)
                break
        if best is None:
            sc = []
            for li in range(nl):
                for gi in range(len(grid)):
                    i = rowid[li, ti, gi]
                    if i >= 0:
                        d = acc0 - accs[i]
                        sc.append((d[ti] - np.delete(d, ti).mean(), -grid[gi], li, gi, i))
            s, _, li, gi, i = max(sc)
            best = (li, gi, i, False)
        li, gi, i, ok = best
        group_k[ti], group_lam[ti], separable[ti], group_row[ti] = grid[gi], li, ok, i
        members[ti, :grid[gi]] = units[order[li, ti, :grid[gi]]]
    D_set = np.stack([acc0 - accs[group_row[ti]] for ti in range(nt)])
    D_set_loss = np.stack([losses[group_row[ti]] - loss0 for ti in range(nt)])

    # 5. controls: random sets (same size, E/I mix) and single-lesion top-k
    rs = np.random.default_rng([int(r.seed), sum(map(ord, r.point)), 7])
    uE, uI = units[units < ne], units[units >= ne]
    csets = []
    for ti in range(nt):
        m = members[ti, :group_k[ti]]
        kE, kI = int((m < ne).sum()), int((m >= ne).sum())
        for _ in range(N_RAND):
            csets.append(np.concatenate([rs.choice(uE, kE, replace=False), rs.choice(uI, kI, replace=False)]))
    fdam = fp["acc0"].mean(1)[None, :] - fp["acc"]                       # (L, nt) single-lesion acc damage
    fdl = fp["loss"] - fp["loss0"].mean(1)[None, :]
    single = -np.ones((nt, kmax), int)
    for ti in range(nt):
        o = np.lexsort((-fdl[:, ti], -fdam[:, ti]))[:group_k[ti]]       # by acc damage, ties by loss damage
        single[ti, :group_k[ti]] = units[o]
        csets.append(units[o])
    t1 = time.time()
    accC, lossC, acc0C, _, nf, nlm = evaluate(model, cfg, ck, tasks, csets, a.n_eval, a.chunk, device)
    assert np.allclose(acc0C, acc0)
    null_flips.append(nf); null_loss.append(nlm)
    timing["controls_s"] = time.time() - t1
    D_rand = (acc0[None] - accC[:nt * N_RAND]).reshape(nt, N_RAND, nt)
    D_single = acc0[None] - accC[nt * N_RAND:]
    idx = np.arange(nt)
    offmask = ~np.eye(nt, dtype=bool)
    rand_on = D_rand[idx, :, idx]                                         # (nt, N_RAND)
    rand_off = np.stack([D_rand[ti][:, offmask[ti]].mean(1) for ti in range(nt)])
    log(f"  controls: {len(csets)} sets, {timing['controls_s']:.0f} s")
    wall = time.time() - t0
    out = CACHE / r.run / f"{r.point}_s{r.seed}_masks.npz"
    tmp = out.with_suffix(".tmp.npz")
    gates = np.ones((nl, nt, model.n_rnn), np.float32)
    gates[:, :, units] = keep
    np.savez_compressed(
        tmp, tasks=np.array(tasks), units=units, n_e=ne, n=model.n_rnn, lams=lams, gates=gates, opt_hist=hist,
        opt_hist_cols=np.array(["step"] + [f"on_dn_lam{i}" for i in range(nl)] + [f"maxoff_dn_lam{i}" for i in range(nl)]
                               + [f"n_keep_lt_half_lam{i}" for i in range(nl)] + ["binarised_frac"]),
        opt_loss0=l0_opt, opt_lossC=lc_opt, k_grid=grid, sweep_acc=sweep_acc,
        group_k=group_k, group_lam=group_lam, group_members=members, separable=separable,
        D_set=D_set, D_set_loss=D_set_loss, acc0=acc0, loss0=loss0, chance=chance,
        D_rand=D_rand, rand_on=rand_on, rand_off=rand_off, rand_members=np.stack(
            [np.pad(c, (0, kmax - len(c)), constant_values=-1) for c in csets[:nt * N_RAND]]).reshape(nt, N_RAND, kmax),
        single_members=single, D_single=D_single, single_on=D_single[idx, idx],
        single_off=np.array([D_single[ti][offmask[ti]].mean() for ti in range(nt)]),
        null_flips_max=max(null_flips), null_loss_maxdiff=max(null_loss),
        hp=np.array([f"{k}={v}" for k, v in sorted(vars(a).items()) if k not in ("only",)]),
        wall_s=wall, timing=np.array([f"{k}={v:.1f}" for k, v in timing.items()]), device=device,
        host=socket.gethostname())
    os.replace(tmp, out)
    log(f"{out.name}: {separable.sum()}/{nt} separable, group k {group_k.tolist()}, {wall:.0f} s, "
        f"null flips max {max(null_flips):.0f}")
    return out


# ------------------------------------------------------------------ summary

def jacc(x, y):
    x, y = set(x), set(y)
    return len(x & y) / max(1, len(x | y))


def summary(path=None):
    path = path or CACHE / "lesion_masks_summary.txt"
    nets = networks().sort_values(["run", "point", "seed"])
    order = ["control", "f19", "f63", "f10", "f60", "f46", "f35", "f25", "f42"]
    rows = []
    for _, r in nets.iterrows():
        f = CACHE / r.run / f"{r.point}_s{r.seed}_masks.npz"
        if f.exists():
            rows.append((order.index(r.point) if r.point in order else 99, r.seed, r, f))
    rows.sort(key=lambda x: (x[1], x[0], x[2].point))
    L = [f"Optimised lesion masks (mean-clamp), CMC_FRONT=l1. {len(rows)} networks. Generated {time.strftime('%F %T')}.",
         "Group of task a = smallest top-k (by optimised gate) whose held-out clamp costs a >= 50% of its (intact - chance)",
         "accuracy margin with no other task losing > 5 pp. chance = all active neurons clamped. Damage = accuracy drop",
         "(fraction of trials), held-out eval seeds x 64 trials. 'off' = mean over the 19 other tasks. Controls of equal",
         "size: random (20 sets, same E/I mix; mean), single-lesion top-k (largest single-neuron damage on a).",
         "k@10pp / k@20pp: smallest swept k meeting the criterion with the off-target tolerance relaxed to 10 / 20 pp (-1: none).",
         "Not-separable tasks get the brief's fallback group (best on-target minus mean off-target damage).", ""]
    for _, _, r, f in rows:
        d = np.load(f)
        tasks = [str(t) for t in d["tasks"]]
        nt = len(tasks)
        k, sep, ne = d["group_k"], d["separable"], int(d["n_e"])
        units, mem = d["units"], d["group_members"]
        groups = [mem[t, :k[t]] for t in range(nt)]
        idx = np.arange(nt)
        off = ~np.eye(nt, dtype=bool)
        on_set = d["D_set"][idx, idx]
        off_set = np.array([d["D_set"][t][off[t]].mean() for t in range(nt)])
        maxoff = np.array([d["D_set"][t][off[t]].max() for t in range(nt)])
        L.append(f"=== {r.point} seed {r.seed}  (rate_budget {r.rate_budget:.3g}, conn_budget {r.conn_budget:.3g}, "
                 f"min_task_acc {r.min_task_acc:.2f}); {len(units)} active ({(units < ne).sum()} E, "
                 f"{(units >= ne).sum()} I); lams {np.round(d['lams'], 4).tolist()}; {float(d['wall_s']):.0f} s "
                 f"on {d['device']} ({d['host'] if 'host' in d else '?'}); null flips {float(d['null_flips_max']):.0f}")
        sw, grid, acc0 = d["sweep_acc"], d["k_grid"], d["acc0"]
        marg = acc0 - d["chance"]
        relax = {}
        for tol in (0.10, 0.20):
            ks = np.full(nt, -1)
            for t in range(nt):
                for gi, kk in enumerate(grid):
                    a_ = sw[:, t, gi]                                          # (n_lam, nt)
                    ok = [li for li in range(len(a_)) if np.isfinite(a_[li]).all() and
                          (acc0 - a_[li])[t] >= HALF * marg[t] and np.delete(acc0 - a_[li], t).max() <= tol]
                    if ok:
                        ks[t] = kk
                        break
            relax[tol] = ks
        L.append(f"separable: {sep.sum()}/{nt} (off-target tolerance 5 pp); relaxed: {(relax[0.10] > 0).sum()}/{nt} at "
                 f"10 pp, {(relax[0.20] > 0).sum()}/{nt} at 20 pp (same sweep; stage B ks only for 5-pp-non-separable tasks)")
        L.append(f"group size median {np.median(k):.0f}, mean {k.mean():.1f}, "
                 f"range {k.min()}-{k.max()} (separable only: median "
                 f"{np.median(k[sep]) if sep.any() else float('nan'):.0f})")
        L.append(f"{'task':16s} {'k':>3s} {'E':>3s} {'I':>3s} sep lam  acc0  chance | group on/off(max) | "
                 f"random on/off | single on/off | k@10pp k@20pp | co-broken by the group (> 5 pp)")
        for t in range(nt):
            g = groups[t]
            L.append(f"{tasks[t]:16s} {k[t]:3d} {(g < ne).sum():3d} {(g >= ne).sum():3d}  {'y' if sep[t] else 'n'}  "
                     f"{d['group_lam'][t]:d}   {d['acc0'][t]:.2f}  {d['chance'][t]:.2f} | "
                     f"{on_set[t]:+.2f} / {off_set[t]:+.3f} ({maxoff[t]:+.2f}) | "
                     f"{d['rand_on'][t].mean():+.2f} / {d['rand_off'][t].mean():+.3f} | "
                     f"{d['single_on'][t]:+.2f} / {d['single_off'][t]:+.3f} | {relax[0.10][t]:4d} {relax[0.20][t]:4d}  | "
                     + ",".join([f"{tasks[b]}({d['D_set'][t, b]:.2f})" for b in np.argsort(-d["D_set"][t])
                                if b != t and d["D_set"][t, b] > OFF_TOL][:6])
                     + (f" +{n_cb - 6} more" if (n_cb := int(((d["D_set"][t] > OFF_TOL) & (idx != t)).sum())) > 6 else ""))
        L.append(f"MEAN over tasks: group on {on_set.mean():+.3f} off {off_set.mean():+.3f} | random on "
                 f"{d['rand_on'].mean():+.3f} off {d['rand_off'].mean():+.3f} | single-top-k on {d['single_on'].mean():+.3f} "
                 f"off {d['single_off'].mean():+.3f}")
        fracE_act = (units < ne).mean()
        if sep.any():
            L.append(f"separable groups: on {on_set[sep].mean():+.3f} off {off_set[sep].mean():+.3f} | random on "
                     f"{d['rand_on'][sep].mean():+.3f} off {d['rand_off'][sep].mean():+.3f} | single-top-k on "
                     f"{d['single_on'][sep].mean():+.3f} off {d['single_off'][sep].mean():+.3f}")
        for lab, ts in (("separable groups", np.flatnonzero(sep)), ("all groups (incl. not-separable fallbacks)",
                                                                   np.arange(nt))):
            L.append(f"-- {lab}: {len(ts)} tasks")
            if len(ts) == 0:
                continue
            allm = np.concatenate([groups[t] for t in ts])
            L.append(f"   E/I: members {(allm < ne).sum()} E / {(allm >= ne).sum()} I (I fraction "
                     f"{(allm >= ne).mean():.2f} vs active I fraction {1 - fracE_act:.2f})")
            if len(ts) >= 2:
                J = {(i, j): jacc(groups[i], groups[j]) for i, j in combinations(ts, 2)}
                top = sorted(J.items(), key=lambda x: -x[1])[:3]
                L.append(f"   Jaccard between task groups: mean {np.mean(list(J.values())):.3f}; top: " +
                         ", ".join(f"{tasks[i]}-{tasks[j]} {v:.2f}" for (i, j), v in top))
            cnt = {}
            for t in ts:
                for u in groups[t]:
                    cnt.setdefault(int(u), []).append(tasks[t])
            hubs = sorted([(u, x) for u, x in cnt.items() if len(x) >= 3], key=lambda x: -len(x[1]))
            L.append(f"   shared hubs (in >= 3 task groups): {len(hubs)} of {len(cnt)} neurons in any group" +
                     ("" if not hubs else "; " + "; ".join(f"{u}{'E' if u < ne else 'I'} x{len(x)} ({','.join(x)})"
                                                        for u, x in hubs[:12])))
        L.append("")
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as fh:
        fh.write("\n".join(L) + "\n")
    os.replace(tmp, path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="point:seed ... (processed in this order)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--lams", type=float, nargs="+", default=[0.002, 0.005, 0.02])
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--keep0", type=float, default=0.5)
    ap.add_argument("--cap", type=float, default=1.0)
    ap.add_argument("--mu", type=float, default=2.0)
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--obj", default="acc", choices=["acc", "loss"], help="acc: soft-accuracy objective")
    ap.add_argument("--tau-ang", type=float, default=0.2)
    ap.add_argument("--tau-fix", type=float, default=0.05)
    ap.add_argument("--w-loss", type=float, default=0.2, help="obj acc: weight of the capped loss damage on the target")
    ap.add_argument("--min-margin", type=float, default=0.05)
    ap.add_argument("--opt-batch", type=int, default=32)
    ap.add_argument("--opt-seeds", type=int, default=1)
    ap.add_argument("--opt-chunk", type=int, default=20)
    ap.add_argument("--tasks-per-step", type=int, default=0, help="0 = all tasks every step")
    ap.add_argument("--gate", default="sigmoid", choices=["hc", "sigmoid"])
    ap.add_argument("--anneal", type=float, default=100.0, help="sigmoid gates: keep = sigmoid(theta * s), s from 1 to this")
    ap.add_argument("--beta", type=float, default=0.5, help="hard-concrete temperature")
    ap.add_argument("--st", action="store_true", help="straight-through hard gates after --st-start steps")
    ap.add_argument("--st-start", type=int, default=100)
    ap.add_argument("--kmax", type=int, default=64)
    ap.add_argument("--n-eval", type=int, default=10)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        print(summary())
        return
    if a.threads:
        torch.set_num_threads(a.threads)
    log(f"host {socket.gethostname()} device {a.device} threads {torch.get_num_threads()} args {vars(a)}")
    nets = networks()
    for spec in a.only:
        p, s = spec.split(":")
        r = nets[(nets.point == p) & (nets.seed == int(s))].iloc[0]
        out = CACHE / r.run / f"{r.point}_s{r.seed}_masks.npz"
        if out.exists() and not a.force:
            log("skip", out.name)
            continue
        run_network(r, a, a.device)


if __name__ == "__main__":
    main()
