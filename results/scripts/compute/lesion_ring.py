"""Memory-unit lesions, step by step, in four networks of the L1 front (slide "Lesions teach us what a unit does").

Four networks, the same seed, at four front points acting as four constraints (POINTS): control, rate-limited (tight
rate, loose wiring), synaptic-limited (tight wiring, loose rate), both tight. Per network:

  memory score  per neuron: tvn = task variance divided by its task's maximum over all neurons (so every task counts
                the same, the neuron's size is kept); score = mean tvn over the 11 memory tasks (unit "memory" in
                lesion_components.COMPONENTS) - mean tvn over the 9 others. Ranked within the active E and within the
                active I (active as front_all._base: summed task variance > 1% of the maximum).
  steps         k = round(f * n_active) top-ranked neurons mean-clamped (rates held at the intact trial average at
                each time step, front_all part lesion; never silenced), f on one grid per population shared by all four
                networks: 0 .. the smallest f at which Delay Go is below 40% in every network (delay-Go-only scan
                first), N_STEP steps.
  accuracy      all 20 tasks per step (lesion_taskgroups.lesion_changes: noise-free dynamics, N_EVAL x 64 trials, the
                trials of the cached lesion matrices), and the same k random active neurons (mean of N_RAND draws).
  ring          Delay Go with 16 stimulus directions (stimulus 500 ms on, 400 ms long, 1600 ms delay, ring 1), no input
                noise, noise-free dynamics: the delay-period states (stimulus offset -> go cue, N_T samples) minus the
                INTACT mean over the 16 directions at that time (the shared drift over the delay removed), projected on
                two fixed "memory axes": a ridge read-out fitted on the intact network's centred delay states to
                (cos, sin) of the stimulus direction, on N_FIT = 64 directions (1024 samples > 256 neurons; R^2 as
                fit_r2 / show_r2). Intact, the 16 directions sit near the unit circle; a lesion shrinks, shifts or
                scrambles it. Same centring and axes at every step. (The first two
                PCs hold only 45-65 % of the intact direction-code variance and give a lumpy ring; pc_var kept.)
                The clamp value is the intact average over the 16 directions. States beyond RUNAWAY are clipped for
                display; steps where the delay rates exceed BLOWUP x the intact maximum are flagged (runaway).

    CMC_FRONT=l1 python lesion_ring.py [--fmax-E 0.775 --fmax-I 1.0]   (from results/scripts/compute; cmc_env; CPU)
        the scans gave (seed 0): E 0.775 control, 0.70 f63, 0.55 f19, 0.175 f10; I 0.275, 0.175, 0.925, > 1 (never)
        -> presentation/html/assets/lesion_ring_data.js (window.LESION_RING) and a printed summary
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import contextlib
import io
import json
import os

os.environ.setdefault("CMC_FRONT", "l1")

import numpy as np
import pandas as pd
import torch

from cmc.task import generate_trials
from cmc.train_cog import batch_accuracy, response_mask, ring_prefs, trial_to_tensors
from front_all import REPO, _base, fast_model, networks
from front_yang import TASK
from lesion_components import COMPONENTS
from lesion_taskgroups import lesion_changes, run

SEED = 0
POINTS = [("control", "control"), ("f63", "rate budget"), ("f19", "synaptic budget"), ("f10", "both")]
N_STEP, N_RAND, N_DIR, N_T, GAMMA = 21, 3, 16, 16, 1.6
FMAX = {}                                                        # e.g. {"E": 0.775}: skip that population's scan
FAIL = 0.40                                                      # Delay Go accuracy that ends the grid
RUNAWAY = 3000                                                   # display clip: 3x the intact ring radius
BLOWUP = 5                                                       # flag: delay rates > 5x the intact maximum
N_FIT, RIDGE = 64, 1e-2                                          # read-out fit: directions, ridge (x mean eigval)
OUT = REPO / "presentation/html/assets/lesion_ring_data.js"


class FixedRNG:
    """Stands in for config["rng"] in cmc.task._delaygo: N_DIR evenly spaced directions, fixed epochs."""
    PICK = {(300, 500, 700): 500, (200, 400, 600): 400, (200, 400, 800, 1600): 1600, (1, 2): 1}

    def rand(self, n):
        return np.arange(n) / n

    def choice(self, opts):
        return self.PICK[tuple(int(o) for o in np.atleast_1d(opts))]


def ring_trials(cfg, n=N_DIR):
    c = dict(cfg)
    c["rng"] = FixedRNG()
    tr = generate_trials("delaygo", c, n, noise_on=False)
    x, _, _, _ = trial_to_tensors(tr, "cpu")
    return x, tr.epochs["delay1"]


def ranking(model, ck):
    tv, active, _ = _base(model, ck)
    tasks = list(ck["active_tasks"])
    mem = np.array(["memory" in COMPONENTS[t] for t in tasks])
    tvn = tv / tv.max(1, keepdims=True)
    score = tvn[mem].mean(0) - tvn[~mem].mean(0)
    ne = model.n_e
    out = {}
    for pop, lo, hi in (("E", 0, ne), ("I", ne, model.n_rnn)):
        act = lo + np.flatnonzero(active[lo:hi])
        out[pop] = act[np.argsort(-score[act], kind="stable")]
    return out


@torch.no_grad()
def delaygo_acc(model, cfg, ck, groups):
    """Delay Go accuracy (absolute) for many groups: the trials of lesion_changes, Delay Go only."""
    base, D = lesion_changes(model, cfg, dict(ck, active_tasks=["delaygo"]), {"g": groups})
    return base[0] + D["g"][:, 0]


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    nets = networks()
    nets = nets[nets.seed == SEED].set_index("point")
    M = {}
    for p, _ in POINTS:
        with contextlib.redirect_stdout(io.StringIO()):
            model, cfg, ck = fast_model(nets.loc[p, "path"])
        M[p] = dict(model=model, cfg=cfg, ck=ck, order=ranking(model, ck))
        print(p, "active E", len(M[p]["order"]["E"]), "active I", len(M[p]["order"]["I"]), flush=True)

    # 1. the grid: the smallest fraction that takes Delay Go below FAIL in every network
    scan = np.round(np.arange(0, 1.0001, 0.025), 3)
    fmax = dict(FMAX)
    for pop in [q for q in ("E", "I") if q not in fmax]:
        worst = 0.0
        for p, _ in POINTS:
            o = M[p]["order"][pop]
            a = delaygo_acc(M[p]["model"], M[p]["cfg"], M[p]["ck"], [o[:int(round(f * len(o)))] for f in scan])
            below = np.flatnonzero(a < FAIL)
            f = scan[below[0]] if len(below) else 1.0
            print(f"  scan {pop} {p}: Delay Go intact {a[0]:.2f}, < {FAIL} at f = {f}", flush=True)
            worst = max(worst, f)
        fmax[pop] = float(worst)
    # denser at small fractions (the tight networks fail early): f_i = fmax * (i / (N_STEP - 1)) ** GAMMA
    grid = {pop: np.round(fmax[pop] * np.linspace(0, 1, N_STEP) ** GAMMA, 4) for pop in ("E", "I")}

    data = dict(points=[], tasks=[], units=[], memory=[], fracs={k: v.tolist() for k, v in grid.items()},
                n_dir=N_DIR, n_t=N_T, fail=FAIL, seed=SEED)
    tasks = list(M[POINTS[0][0]]["ck"]["active_tasks"])
    data["tasks"] = [TASK[t] for t in tasks]
    data["units"] = [sorted(COMPONENTS[t]) for t in tasks]
    data["memory"] = ["memory" in COMPONENTS[t] for t in tasks]
    pts = pd.read_csv(REPO / "results/cache/front_all_l1/metrics_points.csv")
    pts = pts[pts.run == "l1front"].set_index("point")
    jg = tasks.index("delaygo")

    for p, label in POINTS:
        model, cfg, ck = M[p]["model"], M[p]["cfg"], M[p]["ck"]
        rng = np.random.default_rng([SEED, POINTS.index((p, label))])
        rec = dict(key=p, label=label, rate=float(np.log10(nets.loc[p, "metabolic_cost"])),
                   syn=float(np.log10(nets.loc[p, "wiring_cost"])), min_acc=float(nets.loc[p, "min_task_acc"]))
        # 2. accuracy on all tasks: ranked groups and random groups of the same size
        sets, ks = {}, {}
        for pop in ("E", "I"):
            o = M[p]["order"][pop]
            ks[pop] = [int(round(f * len(o))) for f in grid[pop]]
            sets[pop] = [o[:k] for k in ks[pop]]
            for r in range(N_RAND):
                sets[f"{pop}r{r}"] = [rng.choice(o, k, replace=False) for k in ks[pop]]
        base, D = lesion_changes(model, cfg, ck, sets)
        rec["intact"] = np.round(base, 4).tolist()
        # 3. the ring
        x, (s0, s1) = ring_trials(cfg)
        _, h = run(model, x)
        idx = np.unique(np.round(np.linspace(s0 - 1, s1 - 1, N_T)).astype(int))
        Z = h[:, idx].numpy()                                                    # (dir, t, N)
        mu = Z.mean(0)                                                           # (t, N): intact mean over directions
        Zc = (Z - mu).reshape(-1, Z.shape[-1])                                   # direction code only, drift removed
        # read-out axes fitted on N_FIT directions (4x the shown ones, so 1024 samples > 256 neurons), ridge
        xf, _ = ring_trials(cfg, N_FIT)
        _, hf = run(model, xf)
        Zf = hf[:, idx].numpy()
        Zf = (Zf - Zf.mean(0)).reshape(-1, Zf.shape[-1])
        thf = 2 * np.pi * np.arange(N_FIT) / N_FIT                               # FixedRNG: stim_loc = rand * 2 pi
        Yf = np.repeat(np.c_[np.cos(thf), np.sin(thf)], len(idx), 0)             # (dir * t, 2)
        lam = RIDGE * np.trace(Zf.T @ Zf) / Zf.shape[1]
        V = np.linalg.solve(Zf.T @ Zf + lam * np.eye(Zf.shape[1]), Zf.T @ Yf)    # (N, 2): memory read-out axes
        proj = lambda H: (H[:, idx].numpy() - mu) @ V                            # noqa: E731
        th = 2 * np.pi * np.arange(N_DIR) / N_DIR
        Y = np.repeat(np.c_[np.cos(th), np.sin(th)], len(idx), 0)
        rec["fit_r2"] = float(1 - ((Zf @ V - Yf) ** 2).sum() / (Yf ** 2).sum())
        rec["show_r2"] = float(1 - ((Zc @ V - Y) ** 2).sum() / (Y ** 2).sum())   # the 16 shown (a subset of the 64)
        _, sv, _ = np.linalg.svd(Zc, full_matrices=False)
        rec["pc_var"] = float((sv[:2] ** 2).sum() / (sv ** 2).sum())
        scale = 1.0                                                              # 1000 = unit circle (intact ring)
        mean = h.mean(0)
        for pop in ("E", "I"):
            rec[f"{pop}_n_active"] = len(M[p]["order"][pop])
            rec[f"{pop}_k"] = ks[pop]
            rec[f"{pop}_acc"] = np.round(base[None] + D[pop], 3).tolist()
            rec[f"{pop}_rand"] = np.round(base[None] + np.mean([D[f"{pop}r{r}"] for r in range(N_RAND)], 0), 3).tolist()
            ring, runaway = [], []
            for g in sets[pop]:
                _, hl = run(model, x, g if len(g) else None, "mean", mean)
                r = 1000 * proj(hl) / scale                                          # (dir, t, 2), x1000
                hmax = float(hl[:, idx].abs().max()) if torch.isfinite(hl).all() else np.inf
                runaway.append(bool(hmax > BLOWUP * float(h[:, idx].abs().max())))  # rates blew up
                ring.append(np.round(np.clip(np.nan_to_num(r, posinf=RUNAWAY, neginf=-RUNAWAY), -RUNAWAY, RUNAWAY))
                            .astype(int).tolist())
            rec[f"{pop}_ring"] = ring
            rec[f"{pop}_runaway"] = runaway             # activity blew up (e.g. most I clamped): states clipped
            # summary: where Delay Go goes below 50 %, and the other tasks there
            acc = np.array(rec[f"{pop}_acc"])
            mem = np.array(data["memory"])
            below = np.flatnonzero(acc[:, jg] < 0.5)
            if len(below):
                i = below[0]
                print(f"{p:8s} {pop}: Delay Go < 50% at f = {grid[pop][i]:.3f} (k = {ks[pop][i]}); "
                      f"memory tasks {acc[i, mem].mean():.2f} (intact {base[mem].mean():.2f}), "
                      f"others {acc[i, ~mem].mean():.2f} (intact {base[~mem].mean():.2f}); "
                      f"random same k: Delay Go {rec[f'{pop}_rand'][i][jg]:.2f}", flush=True)
            else:
                print(f"{p:8s} {pop}: Delay Go stays >= 50% up to f = {grid[pop][-1]:.3f} "
                      f"(end: {acc[-1, jg]:.2f})", flush=True)
        data["points"].append(rec)

    OUT.write_text("window.LESION_RING = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print("->", OUT, f"{OUT.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    import sys
    args = sys.argv[1:]                                          # --fmax-E 0.775 --fmax-I 1.0: skip the scans
    for i, a in enumerate(args):
        if a.startswith("--fmax-"):
            FMAX[a[len("--fmax-"):]] = float(args[i + 1])
    main()
