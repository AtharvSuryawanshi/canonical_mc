"""Lesions scored by shared functional units instead of task families (HANDOFF 18.16 / 18.21).

Each Yang task is built from units (COMPONENTS, read off the generators in cmc/task.py). Lesioning the top-m
task-variance neurons of task A should damage the tasks that share a unit with A, and spare the tasks that share none.
No new simulation: the cached lesion matrices of front_all.py part lesion (les_<pop><m>_D: row a = task a's neurons
mean-clamped, column t = accuracy change on task t; les_<pop><m>_R: accuracy change on task t for each of 20 random groups
of m active neurons) and part lesionw (lesw_<pop><m>_W: per task a, a weight-matched random group, all tasks).

Per network and lesion size, over the off-diagonal pairs (a, t), damage = max(0, -change) and
    x[a, t] = damage[a, t] - damage_random[t]          (excess over a random lesion of the same size, per task)
    s[a, t] = number of units shared by tasks a and t   (from COMPONENTS)
    auc     = P(x on a pair sharing >= 1 unit > x on a pair sharing none)   (pooled over a; ties count 1/2)
    rho     = Spearman(x, s)
    on, off = mean x over pairs sharing >= 1 unit / sharing none   (off > 0: damage outside the shared units)
    own     = mean x on the lesioned task itself
    xw_*    = the same with the weight-matched group instead of the random groups (E10, I2 only)
and per unit u: mean x on the tasks whose only shared unit with a is u (which unit the task neurons carry).
The old family score (Yang's 5 families) is recomputed alongside for comparison.

    CMC_FRONT=l1 python lesion_components.py   (from results/scripts/compute; cmc_env; seconds)
        -> results/cache/front_all_l1/lesion_components.csv (one row per network) and a printed summary
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from front_all import CACHE, networks
from lesion_taskgroups import FAMILY

# units per task, from the generators in cmc/task.py (Yang 2019 version):
#   single   : one stimulus, respond to its location or the opposite (Go and Anti tasks)
#   anti     : respond opposite to the stimulus
#   rt       : respond at stimulus onset, no go cue (fixation input stays on): RT Go / RT Anti, and the 4 matching
#              tasks (fixation output off at stimulus-2 onset)
#   memory   : a delay between a stimulus and its use
#   dm       : compare the strength of two stimuli
#   mod1/mod2: the stimuli to use are on ring 1 / ring 2 (DM tasks only; Go/Anti/matching draw the ring at random)
#   ctx      : both rings shown, ignore one
#   multi    : integrate both rings
#   match    : compare stimulus 2 with stimulus 1 (go / no-go)
#   category : compare by ring half, not by identity
#   nonmatch : respond on non-match (reversed rule)
COMPONENTS = {
    "fdgo": {"single"}, "reactgo": {"single", "rt"}, "delaygo": {"single", "memory"},
    "fdanti": {"single", "anti"}, "reactanti": {"single", "anti", "rt"}, "delayanti": {"single", "anti", "memory"},
    "dm1": {"dm", "mod1"}, "dm2": {"dm", "mod2"},
    "contextdm1": {"dm", "mod1", "ctx"}, "contextdm2": {"dm", "mod2", "ctx"}, "multidm": {"dm", "multi"},
    "delaydm1": {"dm", "mod1", "memory"}, "delaydm2": {"dm", "mod2", "memory"},
    "contextdelaydm1": {"dm", "mod1", "ctx", "memory"}, "contextdelaydm2": {"dm", "mod2", "ctx", "memory"},
    "multidelaydm": {"dm", "multi", "memory"},
    "dmsgo": {"match", "memory", "rt"}, "dmsnogo": {"match", "memory", "rt", "nonmatch"},
    "dmcgo": {"match", "memory", "rt", "category"}, "dmcnogo": {"match", "memory", "rt", "category", "nonmatch"},
}
UNITS = ["single", "anti", "rt", "memory", "dm", "mod1", "mod2", "ctx", "multi", "match", "category", "nonmatch"]
SIZES = ("E10", "E20", "I2")
OUT = CACHE / "lesion_components.csv"


def shared(tasks, comp):
    n = len(tasks)
    S = np.array([[len(comp[tasks[a]] & comp[tasks[t]]) for t in range(n)] for a in range(n)])
    only = [[(comp[tasks[a]] & comp[tasks[t]]) if S[a, t] == 1 else set() for t in range(n)] for a in range(n)]
    return S, only


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = rankdata(np.concatenate([pos, neg]))
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def scores(X, S, only, tasks, fam):
    n = len(tasks)
    off = ~np.eye(n, dtype=bool)
    x, s = X[off], S[off]
    o = dict(auc=auc(x[s > 0], x[s == 0]), rho=spearmanr(x, s).correlation, on=x[s > 0].mean(),
             off=x[s == 0].mean(), own=np.diag(X).mean())
    for k in (1, 2, 3):
        m = s == k if k < 3 else s >= 3
        o[f"on{k}"] = x[m].mean() if m.any() else np.nan
    same = (fam[:, None] == fam[None, :]) & off
    o["fam_same"], o["fam_other"] = X[same].mean(), X[~same & off].mean()
    for u in UNITS:                                     # tasks whose single shared unit with a is u
        v = [X[a, t] for a in range(n) for t in range(n) if a != t and only[a][t] == {u}]
        o[f"only_{u}"] = float(np.mean(v)) if v else np.nan
    return o


def task_order(net):
    """Task order of the cached lesion matrices: the checkpoints' active_tasks (the same in every network: checked)."""
    import torch
    orders = {tuple(torch.load(p, map_location="cpu", weights_only=False)["active_tasks"]) for p in net["path"].iloc[::23]}
    assert len(orders) == 1, orders
    tasks = list(orders.pop())
    assert set(tasks) == set(COMPONENTS), set(tasks) ^ set(COMPONENTS)
    return tasks


def main():
    net = networks()
    tasks = task_order(net)
    S, only = shared(tasks, COMPONENTS)
    fam = np.array([next(k for k, ts in FAMILY.items() if t in ts) for t in tasks])
    rows = []
    for r in net.to_dict("records"):
        f = lambda part: CACHE / r["run"] / f"{r['point']}_s{r['seed']}_{part}.json"
        L, W = json.loads(f("lesion").read_text()), json.loads(f("lesionw").read_text())
        row = dict(run=r["run"], point=r["point"], seed=r["seed"])
        for size in SIZES:
            if f"les_{size}_D" not in L:     # size skipped by front_all (fewer active neurons than m): NaN columns
                continue
            D = np.clip(-np.array(L[f"les_{size}_D"]), 0, None)
            R = np.clip(-np.array(L[f"les_{size}_R"]), 0, None).mean(0)      # 20 random groups x tasks -> per task
            row.update({f"{size}_{k}": v for k, v in scores(D - R[None, :], S, only, tasks, fam).items()})
            if W.get(f"lesw_{size}_W") is not None:
                Wm = np.clip(-np.array(W[f"lesw_{size}_W"]), 0, None)
                row.update({f"{size}_w_{k}": v for k, v in scores(D - Wm, S, only, tasks, fam).items()
                            if k in ("auc", "rho", "on", "off", "own")})
        rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(OUT, index=False)
    print("->", OUT, len(d), "networks")
    return d


if __name__ == "__main__":
    main()
