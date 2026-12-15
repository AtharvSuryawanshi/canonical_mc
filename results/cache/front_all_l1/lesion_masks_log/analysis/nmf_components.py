"""Lesion components: non-negative factorisation of damage patterns (no new simulation, no labels).

Probe sets per network: every (lam, target, k) set of the saved sweep (`sweep_acc`, held-out accuracy on all 20 tasks)
plus the 400 random control sets (`D_rand`). Each gives a damage pattern over the defined tasks
(margin acc0 - chance >= 0.1):  x_t = clip(drop_t / margin_t, 0, 1). Only sets that break something (peak x >= 0.3)
are kept, and each pattern is scaled to its peak (= 1), so the factorisation sees which tasks go down together, not
how much damage a set does. (Unscaled, one "damage everything" factor dominates and cross-validation always picks
K = 1.)

  X (sets x tasks) ~ W H, W, H >= 0.  Rows of H = lesion components (which tasks go down together).
  K chosen by masked cross-validation: probe sets come in series (the top-k sets of one (lam, target), or the 20
  random sets of one target), which are near-duplicates of each other, so whole (series, task) blocks are hidden
  (15% of them per split), a masked NMF (multiplicative updates) is fitted on the rest, and the error on the hidden
  blocks is recorded. K = the smallest K within 1 standard error of the minimum mean held-out error (12 splits).
  (Plain bi-cross-validation with whole tasks held out was tried first and always gives K = 1: it cannot predict a
  component that loads on one or two tasks once those tasks are held out.)
  Components are matched to a task-by-computation design table (cosine of the H row with each design column).

Per component: tasks with loading >= 0.5 x its max; best design column and cosine; participation ratio
(effective number of tasks); smallest group that expresses it on its own: smallest k among sweep sets whose damage
pattern has cosine >= 0.9 with the component and peak damage >= 0.5.

Single-neuron fingerprints (`*_fingerprint.npz`): the same factorisation on per-neuron damage (relative loss increase,
per task scaled by its 95th percentile, clipped to 1; accuracy damage of one neuron is mostly 0). Each group component
is matched to its best fingerprint component (cosine), to see which components single lesions already show.
"""
import os
import socket
import time
import warnings

import numpy as np
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)
D = os.path.expanduser("~/canonical_mc/results/cache/front_all_l1")
ORDER = ["control", "f60", "f46", "f35", "f25", "f19", "f63", "f42", "f10"]
MIN_MARGIN, KMAX, NSPLIT, PEAK = 0.1, 8, 12, 0.3
# task-by-computation design table (1 = the task needs it)
DESIGN_COLS = ["memory", "anti", "react", "decision", "mod1", "mod2", "context", "integrate", "match", "category", "nogo"]
DESIGN = {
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
SHORT = {"contextdelaydm1": "ctxdlydm1", "contextdelaydm2": "ctxdlydm2", "contextdm1": "ctxdm1",
         "contextdm2": "ctxdm2", "multidelaydm": "multidlydm"}


def nmf(X, k, seed=0):
    m = NMF(n_components=k, init="nndsvda", max_iter=3000, tol=1e-5, random_state=seed)
    W = m.fit_transform(X)
    return W, m.components_


def masked_nmf(X, M, k, rng, iters=600):
    n, p = X.shape
    W = rng.random((n, k)) * X.mean() + 1e-3; H = rng.random((k, p)) + 1e-3
    MX = M * X
    for _ in range(iters):
        WH = W @ H
        H *= (W.T @ MX) / (W.T @ (M * WH) + 1e-9)
        WH = W @ H
        W *= (MX @ H.T) / ((M * WH) @ H.T + 1e-9)
    return W, H


def cv_k(X, series, rng):
    n, p = X.shape
    us = np.unique(series); inv = np.searchsorted(us, series)
    err = np.zeros((NSPLIT, KMAX))
    for s in range(NSPLIT):
        hide = rng.random((len(us), p)) < 0.15
        M = (~hide[inv]).astype(float)
        for k in range(1, KMAX + 1):
            W, H = masked_nmf(X, M, k, np.random.default_rng([s, k]))
            P = np.clip(W @ H, 0, 1)                              # data are in [0, 1]; stops runaway hidden entries
            err[s, k - 1] = (((X - P) ** 2) * (1 - M)).sum() / (1 - M).sum()
    e, se = err.mean(0), err.std(0) / np.sqrt(NSPLIT)
    i = int(np.argmin(e))
    K = int(np.flatnonzero(e <= e[i] + se[i])[0]) + 1
    return K, e


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0


def design_matrix(tasks):
    return np.array([[1.0 if c in DESIGN[t] else 0.0 for c in DESIGN_COLS] for t in tasks])


def load(p, s):
    f = f"{D}/l1front/{p}_s{s}_masks.npz"
    if not os.path.exists(f):
        return None
    z = np.load(f)
    T = np.array(z["tasks"]); acc0, ch = z["acc0"], z["chance"]
    marg = acc0 - ch; ok = marg >= MIN_MARGIN
    S = z["sweep_acc"]                                         # (lam, target, k, task)
    nl, nt, nk, _ = S.shape
    kk = np.broadcast_to(z["k_grid"][None, None, :], (nl, nt, nk)).reshape(-1)
    ser = np.broadcast_to((np.arange(nl)[:, None] * nt + np.arange(nt)[None])[:, :, None], (nl, nt, nk)).reshape(-1)
    S = S.reshape(-1, len(T)); good = ~np.isnan(S).any(1)
    Xs = np.clip((acc0[None] - S[good]) / marg[None], 0, 1)[:, ok]
    Xr = np.clip(z["D_rand"].reshape(-1, len(T)) / marg[None], 0, 1)[:, ok]   # D_rand = accuracy damage
    fp = np.load(f"{D}/l1front/{p}_s{s}_fingerprint.npz")
    l0 = fp["loss0"].mean(1)
    dl = np.clip((fp["loss"] - l0[None]) / l0[None], 0, None)[:, ok]
    q = np.percentile(dl, 95, axis=0); q[q <= 0] = 1
    Xf = np.clip(dl / q[None], 0, 1)
    ser_r = 1000 + np.repeat(np.arange(z["D_rand"].shape[0]), z["D_rand"].shape[1])
    return T[ok], Xs, kk[good], Xr, Xf, ser[good], ser_r


def main():
    print(f"{socket.gethostname()}  {time.strftime('%Y-%m-%d %H:%M')}")
    print(__doc__.strip().splitlines()[0])
    print(f"MIN_MARGIN {MIN_MARGIN}, K 1..{KMAX}, {NSPLIT} masked cross-validation splits\n")
    summary = []
    for p in ORDER:
        for s in range(3):
            r = load(p, s)
            if r is None:
                continue
            T, Xs, kk, Xr, Xf, ser_s, ser_r = r
            X = np.vstack([Xs, Xr]); ser = np.concatenate([ser_s, ser_r])
            pk = X.max(1); nz = pk >= PEAK                        # sets that break something; pattern scaled to peak
            X, ser = X[nz] / pk[nz, None], ser[nz]
            rng = np.random.default_rng([s, len(p), 7])
            K, e = cv_k(X, ser, rng)
            W, H = nmf(X, K)
            ev = 1 - ((X - W @ H) ** 2).sum() / (X ** 2).sum()
            pf = Xf.max(1); Xf = Xf[pf >= PEAK] / pf[pf >= PEAK, None]
            Kf, _ = cv_k(Xf, np.arange(len(Xf)), rng)          # single neurons: each row its own series
            _, Hf = nmf(Xf, Kf)
            Dm = design_matrix(T)
            print(f"=== {p} seed {s}: {len(T)} defined tasks, {len(X)} breaking probe sets (peak >= {PEAK}); K = {K} "
                  f"(held-out error by K: {' '.join(f'{v:.4f}' for v in e)}); variance explained {ev:.3f}; "
                  f"fingerprint K = {Kf} ({len(Xf)} neurons with peak >= {PEAK})")
            comps = []
            for j in np.argsort(-H.max(1)):
                h = H[j]; hn = h / h.max()
                top = [SHORT.get(t, t) for t in T[np.argsort(-hn)] if hn[list(T).index(t)] >= 0.5]
                cs = [cos(h, Dm[:, c]) for c in range(len(DESIGN_COLS))]
                best = int(np.argmax(cs))
                pr = h.sum() ** 2 / (h ** 2).sum()
                pat = np.vstack([Xs])
                cc = np.array([cos(x, h) for x in Xs])
                hit = (cc >= 0.9) & (Xs.max(1) >= 0.5)
                kmin = int(kk[hit].min()) if hit.any() else -1
                fpc = max(cos(h, hf) for hf in Hf)
                comps.append((DESIGN_COLS[best], cs[best], pr, kmin, fpc))
                print(f"   comp: best design '{DESIGN_COLS[best]}' cos {cs[best]:.2f} | eff. tasks {pr:4.1f} | "
                      f"smallest k {kmin:3d} | best fingerprint match cos {fpc:.2f} | tasks: {', '.join(top)}")
            summary.append((p, s, K, Kf, ev, comps))
            print()

    print("=== summary per network: K (group probes) | K (single-neuron fingerprints) | mean best design cosine | "
          "mean eff. tasks per component | median smallest k | mean fingerprint match | design labels")
    for p, s, K, Kf, ev, comps in summary:
        lab = ",".join(sorted({c[0] for c in comps if c[1] >= 0.6}))
        ks = [c[3] for c in comps if c[3] > 0]
        print(f"{p:7s} {s}  K {K}  Kfp {Kf}  design cos {np.mean([c[1] for c in comps]):.2f}  "
              f"eff.tasks {np.mean([c[2] for c in comps]):4.1f}  k {np.median(ks) if ks else float('nan'):4.0f}  "
              f"fp match {np.mean([c[4] for c in comps]):.2f}  [{lab}]")
    print("\n=== label frequency: how many of the networks have a component whose best design match (cos >= 0.6) is ...")
    from collections import Counter
    cnt = Counter(l for *_, comps in summary for l in {c[0] for c in comps if c[1] >= 0.6})
    for l in DESIGN_COLS:
        print(f"   {l:10s} {cnt.get(l, 0):2d} / {len(summary)}")


if __name__ == "__main__":
    main()
