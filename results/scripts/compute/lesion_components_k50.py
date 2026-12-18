"""Component lesions: per network and per computation C, the smallest group of active neurons whose joint mean-clamp
removes >= 50% of the margin on the tasks that need C while sparing every task that does not.

k50(C) = the smallest k (over the lam rankings) such that hard-clamping the top-k neurons (by optimised gate) on
HELD-OUT trials gives
    mean_{t in with(C)} min((acc0_t - acc_t) / margin_t, 1) >= 0.5     and     max_{t in without(C)} (acc0_t - acc_t) <= 0.05
margin_t = acc0_t - chance_t, chance = all active neurons clamped. Tasks with margin < 0.1 are undefined and left out of
both lists. If no k up to all active neurons meets this, C is not separable (k50 = inf). A C whose with-list is empty
after dropping undefined tasks is undefined (k50 = nan).

Computations (design table DESIGN of lesion_masks_log/analysis/nmf_components.py, copied below):
  memory, anti, decision, nogo, match: with = tasks needing C; without = all other defined tasks.
  context: with = contextdm1/2, contextdelaydm1/2.   modality: with = the mod1 tasks (dm1, contextdm1, delaydm1,
  contextdelaydm1).   integrate: with = multidm, multidelaydm.   (without = every other defined task in all cases,
  which protects the dm / mod2 / context twins named in the brief.)

Gates: one keep gate per active neuron and (lam, C) row, keep = sigmoid(theta * s), s annealed 1 -> 100, start keep 0.5,
200 Adam steps, lr 0.1, network frozen; optimisation trials 32 per task, noise-free, seed 20000 (lesion_masks.task_batch).
Row objective:  - mean_{with} min(dA_t / m_t, 1) - 0.2 * mean_{with} min(dn_t, 1) + 2 * sum_{without} relu(dA_t - 0.02)
                + lam * sum_i (1 - keep_i)
(dA = soft-accuracy drop, m = opt-trial accuracy margin, dn = normalised loss damage, as lesion_masks.optimise).

Sweep on held-out trials (ck eval_seeds x 64, lesion_masks.evaluate): k = 1..16, 18..32 step 2, 36..64 step 4,
72..128 step 8, 144.. step 16, and L = all active. Evaluated in k blocks; a (lam, C) series stops once C's criterion has
been met by any lam at a smaller or equal k (k50 is the min over lam), or once EVERY without-task loses > 5 pp at two
consecutive k. Controls at k50: 20 random sets with the same E/I mix; top-k by summed single-lesion accuracy damage on
the with-tasks (fingerprint). Null check: clamping nothing must flip 0 trials, else the network is aborted.

    CMC_FRONT=l1 python results/scripts/compute/lesion_components_k50.py --only control:0 --threads 8 [--device cuda]
    CMC_FRONT=l1 python results/scripts/compute/lesion_components_k50.py --summary      (lesion_components_summary.txt)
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

import numpy as np
import torch

from front_all import CACHE, _base, fast_model, networks
from lesion_masks import OPT_SEED0, N_RAND, _scatter, evaluate, mse, sim_grad, soft_acc, task_batch
from lesion_fingerprint import sim, trial_scores

HALF, OFF_TOL, MIN_MARGIN = 0.5, 0.05, 0.1
DESIGN = {                      # = nmf_components.DESIGN (lesion_masks_log/analysis), copied
    "fdgo": [], "reactgo": ["react"], "delaygo": ["memory"],
    "fdanti": ["anti"], "reactanti": ["anti", "react"], "delayanti": ["anti", "memory"],
    "dm1": ["decision", "mod1"], "dm2": ["decision", "mod2"],
    "contextdm1": ["decision", "mod1", "context"], "contextdm2": ["decision", "mod2", "context"],
    "multidm": ["decision", "integrate"],
    "delaydm1": ["decision", "mod1", "memory"], "delaydm2": ["decision", "mod2", "memory"],
    "contextdelaydm1": ["decision", "mod1", "context", "memory"],
    "contextdelaydm2": ["decision", "mod2", "context", "memory"],
    "multidelaydm": ["decision", "integrate", "memory"],
    "dmsgo": ["match", "memory"], "dmsnogo": ["match", "memory", "nogo"],
    "dmcgo": ["match", "memory", "category"], "dmcnogo": ["match", "memory", "category", "nogo"],
}
COMPS = ["memory", "anti", "decision", "nogo", "match", "context", "modality", "integrate"]
COL = {"modality": "mod1"}       # modality: break the mod1 tasks, protect their mod2 twins and everything else


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def comp_lists(tasks, defined):
    """with / without task-index lists per computation (defined tasks only)."""
    W, O = [], []
    for c in COMPS:
        col = COL.get(c, c)
        w = [i for i, t in enumerate(tasks) if defined[i] and col in DESIGN[t]]
        o = [i for i, t in enumerate(tasks) if defined[i] and col not in DESIGN[t]]
        W.append(w); O.append(o)
    return W, O


def k_grid(L):
    g = list(range(1, 17)) + list(range(18, 33, 2)) + list(range(36, 65, 4)) + list(range(72, 129, 8)) \
        + list(range(144, L + 1, 16))
    g = [k for k in g if k <= L]
    if g[-1] != L:
        g.append(L)
    return np.array(g)


STAGES = [8, 16, 32, 64, 128, 10 ** 9]      # evaluation blocks (upper k bounds)


def scores(d, margin, w, o):
    """d: (..., nt) accuracy damage. Returns on = mean_with min(d/margin, 1), maxoff, meanoff."""
    on = np.minimum(d[..., w] / margin[w], 1.0).mean(-1)
    off = d[..., o]
    return on, off.max(-1) if len(o) else np.zeros(on.shape), off.mean(-1) if len(o) else np.zeros(on.shape)


# ------------------------------------------------------------------ optimisation

def optimise(model, cfg, tasks, units, lams, W_, O_, cidx, a, device):
    """Rows = lam x defined computations (cidx). Returns keep, score (nl, nc, L), hist."""
    N, nt, L = model.n_rnn, len(tasks), len(units)
    torch.manual_seed(0)
    Wr = model.effective_w_rec().detach()
    ut = torch.as_tensor(units, dtype=torch.long, device=device)
    Kall = torch.ones(1, N, device=device)
    Kall[0, ut] = 0.0
    data = []
    with torch.no_grad():
        for rule in tasks:
            b = task_batch(model, cfg, rule, OPT_SEED0, a.opt_batch, device)
            y, H = sim(model, b["drive"], Wr)
            mean = H.mean(0)
            l0 = mse(y, b["Y"], b["C"]).mean().item()
            yc, _ = sim(model, b["drive"], Wr, Kall, mean)
            lc = mse(yc, b["Y"], b["C"]).mean().item()
            ok0, _ = trial_scores(y, b["y_loc"], b["prefs"], b["mask"], b["Y"], b["C"])
            okc, _ = trial_scores(yc, b["y_loc"], b["prefs"], b["mask"], b["Y"], b["C"])
            b["acc0_soft"] = soft_acc(y, b, a.tau_ang, a.tau_fix).item()
            b["acc_margin"] = max(ok0.float().mean().item() - okc.float().mean().item(), a.min_margin)
            data.append((b, mean, l0, lc))
    nl, nc = len(lams), len(cidx)
    R = nl * nc
    role = np.zeros((R, nt))                  # +1/|with| on with-tasks, -1 on without-tasks, 0 undefined
    for r in range(R):
        c = cidx[r % nc]
        role[r, W_[c]] = 1.0 / len(W_[c])
        role[r, O_[c]] = -1.0
    role = torch.as_tensor(role, dtype=torch.float32, device=device)
    lam_row = torch.as_tensor(np.repeat(lams, nc), dtype=torch.float32, device=device)
    theta = torch.full((R, L), float(np.log(a.keep0 / (1 - a.keep0))), device=device, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=a.lr)
    hist = []
    for step in range(a.steps):
        opt.zero_grad()
        scale = a.anneal ** (step / max(1, a.steps - 1))
        on_rec = torch.zeros(R, device=device); off_rec = torch.zeros(R, device=device)
        for ti in range(nt):
            b, mean, l0, lc = data[ti]
            wt, isw, iso = role[:, ti].clamp(min=0), role[:, ti] > 0, role[:, ti] < 0
            if not (isw.any() or iso.any()):
                continue
            for r0 in range(0, R, a.opt_chunk):
                rows = slice(r0, min(R, r0 + a.opt_chunk))
                keep = torch.sigmoid(theta[rows] * scale)
                y = sim_grad(model, b["drive"], Wr, _scatter(keep, ut, N), mean)
                dn = (mse(y, b["Y"], b["C"]).mean(1) - l0) / max(lc - l0, 1e-6)
                dA = b["acc0_soft"] - soft_acc(y, b, a.tau_ang, a.tau_fix)
                on_t = -wt[rows] * ((dA / b["acc_margin"]).clamp(max=a.cap) + a.w_loss * dn.clamp(max=1.0))
                off_t = a.mu * torch.relu(dA - a.margin)
                term = torch.where(isw[rows], on_t, torch.where(iso[rows], off_t, torch.zeros_like(off_t)))
                term.sum().backward()
                with torch.no_grad():
                    on_rec[rows] += torch.where(isw[rows], wt[rows] * (dA / b["acc_margin"]).clamp(max=1), 0 * dA)
                    off_rec[rows] = torch.maximum(off_rec[rows], torch.where(iso[rows], dA, 0 * dA))
        size = (lam_row * (1 - torch.sigmoid(theta * scale)).sum(1)).sum()
        size.backward()
        opt.step()
        if step % 10 == 0 or step == a.steps - 1:
            with torch.no_grad():
                k = torch.sigmoid(theta * scale)
                bin_frac = ((k < 0.1) | (k > 0.9)).float().mean().item()
                ncl = (k < 0.5).sum(1).float().cpu().numpy()
                hist.append([step, bin_frac] + on_rec.cpu().tolist() + off_rec.cpu().tolist() + ncl.tolist())
                log(f"  step {step}: binarised {bin_frac:.3f} | n clamped per lam (mean over C) " +
                    " ".join(f"{ncl[li * nc:(li + 1) * nc].mean():.1f}" for li in range(nl)) +
                    " | on (soft) per lam " + " ".join(f"{on_rec[li * nc:(li + 1) * nc].mean():.2f}" for li in range(nl)) +
                    " | max off per lam " + " ".join(f"{off_rec[li * nc:(li + 1) * nc].mean():.2f}" for li in range(nl)))
    keep = torch.sigmoid(theta * scale).detach().cpu().numpy().reshape(nl, nc, L)
    score = (-theta).detach().cpu().numpy().reshape(nl, nc, L)
    return keep, score, np.array(hist, np.float32)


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
    assert set(tasks) == set(DESIGN)
    lams = np.array(a.lams, float)
    nl, nC = len(lams), len(COMPS)
    fp = np.load(CACHE / r.run / f"{r.point}_s{r.seed}_fingerprint.npz")
    assert np.array_equal(fp["units"], units), "fingerprint units differ from _base active units"
    log(f"{r.point}:{r.seed}: {L} active ({(units < ne).sum()} E, {(units >= ne).sum()} I), lams {lams}, "
        f"rate_budget {r.rate_budget}, conn_budget {r.conn_budget}, min_task_acc {r.min_task_acc:.3f}")
    null_flips, null_loss = [], []

    # 0. intact and chance on held-out trials; null check
    t1 = time.time()
    accX, _, acc0, loss0, nf, nlm = evaluate(model, cfg, ck, tasks, [units], a.n_eval, a.chunk, device)
    chance = accX[0]
    margin = acc0 - chance
    defined = margin >= MIN_MARGIN
    null_flips.append(nf); null_loss.append(nlm)
    log(f"  chance eval {time.time() - t1:.0f} s; null flips {nf:.0f} loss diff {nlm:.2e}; undefined tasks: "
        f"{[tasks[i] for i in np.flatnonzero(~defined)]}")
    if nf > 0:
        raise SystemExit(f"NULL CHECK FAILED: {nf} flipped trials with nothing clamped -- network aborted")
    W_, O_ = comp_lists(tasks, defined)
    cdef = np.array([len(w) > 0 for w in W_])
    cidx = list(np.flatnonzero(cdef))
    for c in range(nC):
        log(f"  {COMPS[c]:9s} with {[tasks[i] for i in W_[c]]}" + ("" if cdef[c] else "  -> UNDEFINED"))

    # 1. optimise gates
    t1 = time.time()
    keep_d, score_d, hist = optimise(model, cfg, tasks, units, lams, W_, O_, cidx, a, device)
    timing["opt_s"] = time.time() - t1
    keep = np.full((nl, nC, L), np.nan, np.float32); score = np.full((nl, nC, L), np.nan, np.float32)
    keep[:, cidx], score[:, cidx] = keep_d, score_d
    binf = ((keep_d < 0.1) | (keep_d > 0.9)).mean(-1)                   # (nl, ncdef)
    ncl = (keep_d < 0.5).sum(-1)
    log(f"  optimisation {timing['opt_s']:.0f} s; binarised frac min {binf.min():.3f} mean {binf.mean():.3f}; "
        f"n clamped (keep<0.5) per lam x C:\n" + "\n".join(f"    lam {lams[li]:g}: " + " ".join(
            f"{COMPS[c]}={ncl[li, j]}" for j, c in enumerate(cidx)) for li in range(nl)))
    order = np.argsort(np.nan_to_num(-score, nan=0), axis=2, kind="stable")       # most clamped first
    grid = k_grid(L)
    nk = len(grid)

    # 2. sweep in k blocks with early stopping
    sweep = np.full((nl, nC, nk, nt), np.nan, np.float32)
    kstop = np.full(nC, np.inf)
    alive = np.zeros((nl, nC), bool); alive[:, cidx] = True
    viol = np.zeros((nl, nC), int)
    lo = 0
    t1 = time.time()
    n_sets = 0
    for hi in STAGES:
        gis = [gi for gi, k in enumerate(grid) if lo < k <= hi]
        lo = hi
        if not gis:
            continue
        sets, where = [], []
        for li in range(nl):
            for c in range(nC):
                if not alive[li, c]:
                    continue
                for gi in gis:
                    if grid[gi] < kstop[c]:
                        sets.append(units[order[li, c, :grid[gi]]]); where.append((li, c, gi))
        if not sets:
            break
        acc, _, acc0b, _, nf, nlm = evaluate(model, cfg, ck, tasks, sets, a.n_eval, a.chunk, device)
        assert np.allclose(acc0b, acc0)
        null_flips.append(nf); null_loss.append(nlm)
        n_sets += len(sets)
        for (li, c, gi), ac in zip(where, acc):
            sweep[li, c, gi] = ac
        for li in range(nl):
            for c in range(nC):
                if not alive[li, c]:
                    continue
                for gi in gis:
                    if np.isnan(sweep[li, c, gi, 0]):
                        continue
                    d = acc0 - sweep[li, c, gi]
                    on, mo, _ = scores(d, margin, W_[c], O_[c])
                    if on >= HALF and mo <= OFF_TOL:
                        kstop[c] = min(kstop[c], grid[gi])
                        alive[li, c] = False
                        break
                    if len(O_[c]) and (d[O_[c]] > OFF_TOL).all():
                        viol[li, c] += 1
                        if viol[li, c] >= 2:
                            alive[li, c] = False
                            break
                    else:
                        viol[li, c] = 0
        for c in range(nC):                                  # all series of C are done once k reaches kstop
            if np.isfinite(kstop[c]) and grid[gis[-1]] + 1 >= kstop[c]:
                alive[:, c] = False
        log(f"  block k<={hi if hi < 10 ** 8 else L}: {len(sets)} sets, {time.time() - t1:.0f} s cum; "
            f"k50 so far {dict((COMPS[c], kstop[c]) for c in cidx)}; alive series {alive.sum()}")
        if not alive.any():
            break
    timing["sweep_s"] = time.time() - t1

    # 3. k50, groups
    k50 = np.full(nC, np.nan); k50_lam = -np.ones(nC, int); sep = np.zeros(nC, bool)
    members = -np.ones((nC, L), int)
    D_group = np.full((nC, nt), np.nan)
    best_on_feas = np.full(nC, np.nan); best_on_feas_k = np.full(nC, np.nan)
    for c in cidx:
        k50[c] = np.inf
        for gi in range(nk):
            cand = []
            for li in range(nl):
                if np.isnan(sweep[li, c, gi, 0]):
                    continue
                on, mo, _ = scores(acc0 - sweep[li, c, gi], margin, W_[c], O_[c])
                if mo <= OFF_TOL:
                    if not (best_on_feas[c] >= on):
                        best_on_feas[c], best_on_feas_k[c] = on, grid[gi]
                    if on >= HALF:
                        cand.append((on, li))
            if cand and not sep[c]:
                on, li = max(cand)
                k50[c], k50_lam[c], sep[c] = grid[gi], li, True
                members[c, :grid[gi]] = units[order[li, c, :grid[gi]]]
                D_group[c] = acc0 - sweep[li, c, gi]
    nE = np.array([(members[c][members[c] >= 0] < ne).sum() for c in range(nC)])
    nI = np.array([(members[c] >= ne).sum() for c in range(nC)])

    # 4. controls at k50
    rs = np.random.default_rng([int(r.seed), sum(map(ord, r.point)), 11])
    uE, uI = units[units < ne], units[units >= ne]
    fdam = fp["acc0"].mean(1)[None, :] - fp["acc"]                       # (L, nt) single-lesion accuracy damage
    fdl = fp["loss"] - fp["loss0"].mean(1)[None, :]
    csets, cwhere = [], []
    single_members = -np.ones((nC, L), int)
    for c in np.flatnonzero(sep):
        k = int(k50[c])
        for _ in range(N_RAND):
            csets.append(np.concatenate([rs.choice(uE, nE[c], replace=False), rs.choice(uI, nI[c], replace=False)]))
            cwhere.append((c, "rand"))
        sd, sl = fdam[:, W_[c]].sum(1), fdl[:, W_[c]].sum(1)
        o = np.lexsort((-sl, -sd))[:k]
        single_members[c, :k] = units[o]
        csets.append(units[o]); cwhere.append((c, "single"))
    D_rand = np.full((nC, N_RAND, nt), np.nan); D_single = np.full((nC, nt), np.nan)
    t1 = time.time()
    if csets:
        accC, _, acc0C, _, nf, nlm = evaluate(model, cfg, ck, tasks, csets, a.n_eval, a.chunk, device)
        assert np.allclose(acc0C, acc0)
        null_flips.append(nf); null_loss.append(nlm)
        cnt = np.zeros(nC, int)
        for (c, kind), ac in zip(cwhere, accC):
            if kind == "rand":
                D_rand[c, cnt[c]] = acc0 - ac; cnt[c] += 1
            else:
                D_single[c] = acc0 - ac
    timing["controls_s"] = time.time() - t1
    ctrl = {k: np.full(nC, np.nan) for k in ("group_on", "group_off", "group_maxoff", "rand_on", "rand_off",
                                             "rand_maxoff", "single_on", "single_off", "single_maxoff")}
    for c in np.flatnonzero(sep):
        ctrl["group_on"][c], ctrl["group_maxoff"][c], ctrl["group_off"][c] = scores(D_group[c], margin, W_[c], O_[c])
        on, mo, mf = scores(D_rand[c], margin, W_[c], O_[c])
        ctrl["rand_on"][c], ctrl["rand_maxoff"][c], ctrl["rand_off"][c] = on.mean(), mo.mean(), mf.mean()
        ctrl["single_on"][c], ctrl["single_maxoff"][c], ctrl["single_off"][c] = scores(D_single[c], margin, W_[c], O_[c])
    wall = time.time() - t0
    if max(null_flips) > 0:
        raise SystemExit(f"NULL CHECK FAILED in a later block: {max(null_flips)} flips -- network aborted")
    out = CACHE / r.run / f"{r.point}_s{r.seed}_components{a.suffix}.npz"
    tmp = out.with_suffix(".tmp.npz")
    gates = np.ones((nl, nC, model.n_rnn), np.float32)
    gates[:, :, units] = keep
    np.savez_compressed(
        tmp, comps=np.array(COMPS), tasks=np.array(tasks), units=units, n_e=ne, n=model.n_rnn,
        with_tasks=np.array([",".join(tasks[i] for i in w) for w in W_]),
        without_tasks=np.array([",".join(tasks[i] for i in o) for o in O_]), comp_defined=cdef, task_defined=defined,
        lams=lams, gates=gates, gate_score=score, binarised_frac=np.where(np.isnan(keep).all(-1), np.nan,
                                                                           ((keep < 0.1) | (keep > 0.9)).mean(-1)),
        n_clamped=np.where(np.isnan(keep).all(-1), -1, (keep < 0.5).sum(-1)), opt_hist=hist,
        k_grid=grid, sweep_acc=sweep, k50=k50, k50_lam=k50_lam, separable=sep, members=members, n_E=nE, n_I=nI,
        D_group=D_group, best_on_feasible=best_on_feas, best_on_feasible_k=best_on_feas_k,
        D_rand=D_rand, D_single=D_single, single_members=single_members, **{f"ctrl_{k}": v for k, v in ctrl.items()},
        acc0=acc0, loss0=loss0, chance=chance, margin=margin,
        rate_budget=float(r.rate_budget), conn_budget=float(r.conn_budget), min_task_acc=float(r.min_task_acc),
        null_flips_max=max(null_flips), null_loss_maxdiff=max(null_loss), n_sweep_sets=n_sets,
        hp=np.array([f"{k}={v}" for k, v in sorted(vars(a).items()) if k not in ("only",)]),
        wall_s=wall, timing=np.array([f"{k}={v:.1f}" for k, v in timing.items()]), device=device,
        host=socket.gethostname())
    os.replace(tmp, out)
    log(f"{out.name}: k50 " + ", ".join(f"{COMPS[c]}={k50[c]:g}" for c in range(nC)) +
        f"; {n_sets} sweep sets; {wall:.0f} s; null flips max {max(null_flips):.0f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="point:seed ... (processed in this order)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--lams", type=float, nargs="+", default=[0.0005, 0.008, 0.03])
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--keep0", type=float, default=0.5)
    ap.add_argument("--cap", type=float, default=1.0)
    ap.add_argument("--mu", type=float, default=2.0)
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--tau-ang", type=float, default=0.2)
    ap.add_argument("--tau-fix", type=float, default=0.05)
    ap.add_argument("--w-loss", type=float, default=0.2)
    ap.add_argument("--min-margin", type=float, default=0.05)
    ap.add_argument("--opt-batch", type=int, default=32)
    ap.add_argument("--opt-chunk", type=int, default=64)
    ap.add_argument("--anneal", type=float, default=100.0)
    ap.add_argument("--n-eval", type=int, default=10)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--suffix", default="", help="output name suffix (pilots)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        from lesion_components_k50_summary import summary
        print(summary())
        return
    if a.threads:
        torch.set_num_threads(a.threads)
    log(f"host {socket.gethostname()} device {a.device} threads {torch.get_num_threads()} args {vars(a)}")
    nets = networks()
    for spec in a.only:
        p, s = spec.split(":")
        r = nets[(nets.point == p) & (nets.seed == int(s))].iloc[0]
        out = CACHE / r.run / f"{r.point}_s{r.seed}_components{a.suffix}.npz"
        if out.exists() and not a.force:
            log("skip", out.name)
            continue
        run_network(r, a, a.device)


if __name__ == "__main__":
    main()
