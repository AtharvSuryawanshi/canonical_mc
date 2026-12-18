"""Summary and pre-registered fits for lesion_components_k50.py (all *_components.npz of the l1front run).

Writes results/cache/front_all_l1/lesion_components_summary.txt:
  1. one row per network: budgets, min_task_acc, n_active, k50 per C (inf = not separable, - = undefined),
     I fraction per group; then one row per (network, separable C) with the controls;
  2. separability map (seed 0, front points sorted by log rate budget then log wiring budget);
  3. pre-registered fits over the seed-0 networks of the 69 budgeted front points (control excluded):
       separable ~ logistic(a + c_rate log10 rate + c_wire log10 wiring)          (every C with both classes;
                   Firth-penalised, because with few separable networks the plain MLE diverges;
                   95% CI = profile penalised likelihood, bootstrap printed alongside)
       log10 k50 ~ a + b_rate log10 rate + b_wire log10 wiring  (OLS)             (every C separable in >= 20)
     95% CIs: percentile bootstrap over points (2000 resamples, seed 0); Wald CIs printed for the logistic too;
  4. seed variability on the 9 core points x 3 seeds;
  5. outcome A/B/C/D per C and overall, by the rules fixed in the brief.

    CMC_FRONT=l1 python results/scripts/compute/lesion_components_k50_summary.py
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import os
import socket
import time

import numpy as np

from front_all import CACHE, networks

COMPS = ["memory", "anti", "decision", "nogo", "match", "context", "modality", "integrate"]
CORE = ["control", "f19", "f63", "f10", "f60", "f46", "f35", "f25", "f42"]
NBOOT, MIN_SEP_FIT = 2000, 20


def load_all():
    nets = networks()
    rows = []
    for _, r in nets.iterrows():
        f = CACHE / r.run / f"{r.point}_s{r.seed}_components.npz"
        if f.exists():
            rows.append((r, dict(np.load(f))))
    return rows


def logistic(X, y, iters=200):
    """Firth bias-reduced logistic regression (Firth 1993; Heinze & Schemper 2002): finite estimates under complete or
    quasi-complete separation, where the plain MLE diverges. Returns beta, cov (inverse Fisher information)."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        W = p * (1 - p)
        I = X.T @ (X * W[:, None])
        Iinv = np.linalg.pinv(I)
        h = np.einsum("ij,jk,ik->i", X * np.sqrt(W)[:, None], Iinv, X * np.sqrt(W)[:, None])
        U = X.T @ (y - p + h * (0.5 - p))
        step = Iinv @ U
        mx = np.abs(step).max()
        if mx > 5:
            step *= 5 / mx
        b += step
        if mx < 1e-8:
            break
    return b, Iinv


def pen_loglik(b, X, y):
    eta = np.clip(X @ b, -30, 30)
    p = 1 / (1 + np.exp(-eta))
    W = p * (1 - p)
    sign, logdet = np.linalg.slogdet(X.T @ (X * W[:, None]))
    return np.sum(y * eta - np.log1p(np.exp(eta))) + 0.5 * logdet


def profile_ci(X, y, b, j, level=3.841):
    """95% profile penalised-likelihood CI of coefficient j of the Firth fit (Heinze & Schemper 2002)."""
    from scipy.optimize import brentq, minimize
    lmax = pen_loglik(b, X, y)
    others = [i for i in range(X.shape[1]) if i != j]

    def prof(v):
        def f(bo):
            bb = np.empty(X.shape[1]); bb[j] = v; bb[others] = bo
            return -pen_loglik(bb, X, y)
        r = minimize(f, b[others], method="BFGS")
        return 2 * (lmax + r.fun) - level                                  # < 0 inside the CI
    out = []
    for sgn in (-1, 1):
        step, v = 1.0, b[j]
        while prof(v + sgn * step) < 0 and step < 1e4:
            step *= 2
        out.append(np.nan if step >= 1e4 else brentq(prof, b[j] + sgn * step / 2 if step > 1 else b[j],
                                                       b[j] + sgn * step, xtol=1e-4))
    return np.array(out)


def ols(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def boot(X, y, fn, need_both=False, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    out, skipped = [], 0
    for _ in range(NBOOT):
        i = rng.integers(0, n, n)
        if need_both and (y[i].min() == y[i].max()):
            skipped += 1
            continue
        out.append(fn(X[i], y[i]))
    out = np.array(out)
    return np.percentile(out, [2.5, 97.5], axis=0), skipped


def excl0(ci):
    return ci[0] > 0 or ci[1] < 0


def fmt_k(k):
    return "-" if np.isnan(k) else ("inf" if np.isinf(k) else f"{int(k)}")


def summary(path=None):
    path = path or CACHE / "lesion_components_summary.txt"
    rows = load_all()
    rows.sort(key=lambda x: (x[0].seed, CORE.index(x[0].point) if x[0].point in CORE else 99, x[0].point))
    L = [f"Component lesions (lesion_components_k50.py), CMC_FRONT=l1, run l1front. {len(rows)} networks. "
         f"Generated {time.strftime('%F %T')} on {socket.gethostname()}.",
         "k50(C) = smallest k (top-k by optimised gate, min over lam) whose held-out mean-clamp removes >= 50% of the",
         "margin (mean over with-tasks of min(drop/margin, 1)) with every without-task within 5 pp of intact.",
         "inf = not separable up to all active neurons; - = C undefined (no with-task has margin >= 0.1).", ""]
    hdr = f"{'point':8s} {'s':>1s} {'rate_b':>8s} {'wire_b':>8s} {'minacc':>6s} {'nact':>4s} " + \
          " ".join(f"{c[:8]:>8s}" for c in COMPS) + " | I fraction per group (active I frac)"
    L += ["== 1. per network: k50 per computation", hdr]
    for r, d in rows:
        k50, ne, units = d["k50"], int(d["n_e"]), d["units"]
        ifr = [f"{d['n_I'][c] / k50[c]:.2f}" if d["separable"][c] else "  - " for c in range(len(COMPS))]
        L.append(f"{r.point:8s} {r.seed:1d} {r.rate_budget:8.4f} {r.conn_budget:8.5f} {r.min_task_acc:6.3f} "
                 f"{len(units):4d} " + " ".join(f"{fmt_k(k):>8s}" for k in k50) + " | " + " ".join(ifr) +
                 f" ({(units >= ne).mean():.2f})")
    L += ["", "== 1b. controls at k50 (separable C only). on = mean_with min(drop/margin,1); off = mean drop on "
              "without-tasks; max = max drop on without-tasks",
          f"{'point':8s} s {'C':9s} {'k50':>4s} {'E':>3s} {'I':>3s} | {'group on/off/max':>20s} | "
          f"{'random(20) on/off/max':>22s} | {'single top-k on/off/max':>24s}"]
    for r, d in rows:
        for c in np.flatnonzero(d["separable"]):
            g = lambda k: d[f"ctrl_{k}"][c]
            L.append(f"{r.point:8s} {r.seed} {COMPS[c]:9s} {int(d['k50'][c]):4d} {d['n_E'][c]:3d} {d['n_I'][c]:3d} | "
                     f"{g('group_on'):5.2f} {g('group_off'):5.3f} {g('group_maxoff'):5.2f}      | "
                     f"{g('rand_on'):5.2f} {g('rand_off'):5.3f} {g('rand_maxoff'):5.2f}       | "
                     f"{g('single_on'):5.2f} {g('single_off'):5.3f} {g('single_maxoff'):5.2f}")
    # ---- seed-0 front
    s0 = [(r, d) for r, d in rows if r.seed == 0 and r.point != "control"]
    s0.sort(key=lambda x: (np.log10(x[0].rate_budget), np.log10(x[0].conn_budget)))
    ctrl = [(r, d) for r, d in rows if r.point == "control"]
    L += ["", f"== 2. separability map, seed 0, {len(s0)} budgeted front points (sorted by log10 rate budget, then "
              f"wiring). S = separable, . = not separable, - = undefined"]
    L.append(f"{'point':8s} {'log_rate':>8s} {'log_wire':>8s} " + " ".join(f"{c[:4]:>4s}" for c in COMPS))
    for r, d in s0:
        L.append(f"{r.point:8s} {np.log10(r.rate_budget):8.3f} {np.log10(r.conn_budget):8.3f} " + " ".join(
            f"{'-' if np.isnan(k) else ('.' if np.isinf(k) else 'S'):>4s}" for k in d["k50"]))
    for r, d in ctrl:
        L.append(f"control (seed {r.seed}, no budgets, not in fits): " + " ".join(
            f"{COMPS[c]}={fmt_k(k)}" for c, k in enumerate(d["k50"])))
    # ---- fits
    L += ["", "== 3. pre-registered fits (seed 0, budgeted points only). 95% CI: OLS = percentile bootstrap over points, logistic = Firth profile likelihood "
              f"({NBOOT} resamples)"]
    res = {}
    if s0:
        lr = np.array([np.log10(r.rate_budget) for r, _ in s0]); lw = np.array([np.log10(r.conn_budget) for r, _ in s0])
        K = np.array([d["k50"] for _, d in s0])                                     # (n, nC)
        for c, name in enumerate(COMPS):
            dfd = ~np.isnan(K[:, c])
            sep = np.isfinite(K[:, c]) & dfd
            n_def, n_sep = int(dfd.sum()), int(sep.sum())
            frac = n_sep / max(n_def, 1)
            R = dict(n_def=n_def, n_sep=n_sep, frac=frac)
            line = f"{name:9s} defined {n_def:2d}, separable {n_sep:2d} ({frac:.2f})"
            X = np.column_stack([np.ones(n_def), lr[dfd], lw[dfd]]); y = sep[dfd].astype(float)
            if n_def >= 5 and 0 < y.sum() < n_def:
                b, cov = logistic(X, y)
                se = np.sqrt(np.diag(cov))
                pci = np.array([profile_ci(X, y, b, j) for j in (1, 2)])          # (2 coefs, lo/hi)
                ci, sk = boot(X, y, lambda X_, y_: logistic(X_, y_)[0], need_both=True)
                R["logit"] = (b, pci, ci, sk)
                R["logit_dep"] = bool(excl0(pci[0]) or excl0(pci[1]))
                line += (f" | Firth logistic c_rate {b[1]:+.2f} [{pci[0, 0]:+.2f}, {pci[0, 1]:+.2f}], "
                         f"c_wire {b[2]:+.2f} [{pci[1, 0]:+.2f}, {pci[1, 1]:+.2f}] (profile CIs; bootstrap c_rate "
                         f"[{ci[0, 1]:+.2f}, {ci[1, 1]:+.2f}], c_wire [{ci[0, 2]:+.2f}, {ci[1, 2]:+.2f}], "
                         f"{sk} single-class resamples skipped)")
            else:
                R["logit_dep"] = False
                line += " | logistic: not fitted (one class only, or < 5 defined): no budget dependence possible"
            L.append(line)
            if n_sep >= MIN_SEP_FIT:
                Xs = np.column_stack([np.ones(n_sep), lr[sep], lw[sep]]); ys = np.log10(K[sep, c])
                b = ols(Xs, ys)
                ci, _ = boot(Xs, ys, ols)
                resid = ys - Xs @ b
                r2 = 1 - resid.var() / ys.var() if ys.var() > 0 else np.nan
                R["ols"] = (b, ci)
                L.append(f"{'':9s} OLS log10 k50 = {b[0]:+.2f} + b_rate {b[1]:+.3f} [{ci[0, 1]:+.3f}, {ci[1, 1]:+.3f}]"
                         f" + b_wire {b[2]:+.3f} [{ci[0, 2]:+.3f}, {ci[1, 2]:+.3f}];  R2 {r2:.2f}, n {n_sep}, "
                         f"SD of log10 k50 across front {ys.std(ddof=1):.3f}")
            else:
                L.append(f"{'':9s} OLS not fitted: separable in {n_sep} < {MIN_SEP_FIT} networks")
            res[name] = R
    # ---- seed variability
    L += ["", "== 4. seed variability: 9 core points x seeds 0-2 (log10 k50; inf = not separable)"]
    core = {}
    for r, d in rows:
        if r.point in CORE:
            core.setdefault(r.point, {})[r.seed] = d["k50"]
    for c, name in enumerate(COMPS):
        sds, agree, n3 = [], 0, 0
        cells = []
        for p in CORE:
            ks = [core.get(p, {}).get(s, np.full(len(COMPS), np.nan))[c] for s in range(3)]
            cells.append(f"{p}:" + "/".join(fmt_k(k) for k in ks))
            have = [k for k in ks if not np.isnan(k)]
            if len(have) == 3:
                n3 += 1
                agree += len(set(np.isfinite(have))) == 1
            fin = np.log10([k for k in have if np.isfinite(k)])
            if len(fin) >= 2:
                sds.append(fin.std(ddof=1))
        front_sd = np.nan
        if name in res and "ols" in res[name]:
            front_sd = np.std(np.log10([d["k50"][c] for _, d in s0 if np.isfinite(d["k50"][c])]), ddof=1)
        msd = np.mean(sds) if sds else np.nan
        flag = " ** seed SD exceeds the front spread **" if np.isfinite(msd) and np.isfinite(front_sd) and msd > front_sd else ""
        L.append(f"{name:9s} mean within-point SD {msd:.3f} ({len(sds)} points with >= 2 separable seeds); "
                 f"front SD (seed 0) {front_sd:.3f}; separability agrees across 3 seeds at {agree}/{n3} points{flag}")
        L.append("          " + "  ".join(cells))
        if name in res:
            res[name]["seed_sd"], res[name]["front_sd"] = msd, front_sd
    # ---- outcomes
    L += ["", "== 5. outcomes by the pre-registered rules"]
    if res:
        fitted = [n for n in COMPS if "ols" in res[n]]
        stable_all = all((res[n]["frac"] >= 0.8 or res[n]["frac"] <= 0.2) and not res[n]["logit_dep"]
                         for n in COMPS if res[n]["n_def"] > 0)
        pos = lambda n, j: excl0(res[n]["ols"][1][:, j]) and res[n]["ols"][0][j] > 0
        n_pos_any = sum(pos(n, 1) or pos(n, 2) for n in fitted)
        n_wire_only = sum(pos(n, 2) and not excl0(res[n]["ols"][1][:, 1]) for n in fitted)
        most = len(fitted) > 0 and n_pos_any > len(fitted) / 2
        for n in COMPS:
            R = res[n]
            if R["n_def"] == 0:
                L.append(f"{n:9s}: undefined everywhere"); continue
            parts = []
            stab = (R["frac"] >= 0.8 or R["frac"] <= 0.2) and not R["logit_dep"]
            parts.append("separability " + ("STABLE" if stab else ("BUDGET-DEPENDENT (B)" if R["logit_dep"]
                                                                     else "intermediate, no budget dependence")))
            if "ols" in R:
                b, ci = R["ols"]
                parts.append(f"size: b_rate {'>0 sig' if pos(n, 1) else ('<0 sig' if excl0(ci[:, 1]) else 'ns')}, "
                             f"b_wire {'>0 sig' if pos(n, 2) else ('<0 sig' if excl0(ci[:, 2]) else 'ns')}")
            else:
                parts.append("size: not fitted")
            L.append(f"{n:9s}: " + "; ".join(parts))
        A = stable_all and most
        Cc = stable_all and len(fitted) > 0 and n_wire_only > len(fitted) / 2
        B = [n for n in COMPS if res[n].get("logit_dep")]
        L.append(f"A (stable map and positive size slope for most fitted C): {A}  [map stable for all C: {stable_all}; "
                 f"{n_pos_any}/{len(fitted)} fitted C with a positive significant slope]")
        L.append(f"B (some C changes separability with budget): {bool(B)} {B}")
        L.append(f"C (as A, wiring carries it, rate CI includes 0, for most fitted C): {Cc}  [{n_wire_only}/{len(fitted)}]")
        L.append(f"D (none of A, B, C): {not (A or B or Cc)}")
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as fh:
        fh.write("\n".join(L) + "\n")
    os.replace(tmp, path)
    return path


if __name__ == "__main__":
    print(summary())
