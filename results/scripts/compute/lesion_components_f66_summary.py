"""Final k50 summary for the front66 set (CMC_FRONT=f66): pre-registered readouts of results/cache/front_all_f66/PLAN.md.

Input:
- every <CACHE>/<run>/<point>_s<seed>_components.npz of lesion_components_k50.py. The method is unchanged from the
  70-point L1 run (lesion_masks_REPORT.md section 10).
- the seed-0 l1front networks of results/cache/front_all_l1, for the side-by-side comparison only.

Writes <CACHE>/lesion_components_f66_summary.txt:
  0. coverage: networks found / expected, feasible (min_task_acc >= 0.6), control;
  1. per network: budgets, min_task_acc, n_active, k50 per C, I fraction per group (all networks, infeasible marked);
     1b. controls at k50 (group vs 20 random same-E/I sets vs single-lesion top-k);
  2. separability per point: separable / defined over its FEASIBLE seeds, per C;
  3. fits over the feasible networks of the budgeted points, all seeds. 95% CIs from a CLUSTER bootstrap over points
     (a point's seeds are resampled together, so seed noise widens the CI), NBOOT resamples, seed 0:
       separable ~ Firth logistic(a + c_rate log10 rate_budget + c_wire log10 conn_budget)  (every C with both
                   classes; the per-network profile CI is printed alongside, but it treats seeds as independent);
       log10 k50 ~ OLS(a + b_rate .. + b_wire ..)               (every C separable in >= MIN_SEP_FIT networks)
       log10 (k50 / n_active) ~ the same                        (pre-registered here; exploratory in section 10)
  4. seed reproducibility per C (feasible networks, points with >= 2 feasible seeds):
       separability agreement = fraction of points where all feasible seeds agree;
       seed SD = pooled within-point SD of log10 k50 (points with >= 2 separable seeds);
       front SD = SD across points of the point-mean log10 k50 (points with >= 1 separable seed);
  5. evenness at k50: per separable (network, C), normalised drop min(drop / margin, 1) over the with-tasks: min and
     median; fraction of groups whose weakest with-task keeps >= 75% of its margin (normalised drop < 0.25);
  6. infeasible networks: k50 per C and the number of undefined tasks;
  7. the 70-point l1front (seed 0) refitted the same way (feasible only, per-network fits; it has one seed, so a plain
     bootstrap over points), side by side;
  8. outcomes A/B/C/D per C and overall. Rules, fixed in PLAN.md before any front66 k50 was computed:
       a separability effect counts if a cluster-bootstrap CI of c_rate or c_wire excludes 0;
       a size effect counts if a cluster-bootstrap CI of b_rate or b_wire excludes 0 AND seed SD < 0.5 x front SD;
       stable map for a C: separable fraction >= 0.8 or <= 0.2 and no separability effect.
       A = stable map for all C and a positive counted size slope for most fitted C;
       B = some C has a counted separability effect;
       C = as A, but the counted slopes are wiring-only for most fitted C;
       D = none of A, B, C.

    CMC_FRONT=f66 python results/scripts/compute/lesion_components_f66_summary.py
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np

from front_all import CACHE, FRONT, REPO, networks
from lesion_components_k50_summary import excl0, fmt_k, logistic, ols, profile_ci

COMPS = ["memory", "anti", "decision", "nogo", "match", "context", "modality", "integrate"]
NBOOT, MIN_SEP_FIT, FEAS = 2000, 20, 0.6
L1_CACHE = REPO / "results/cache/front_all_l1/l1front"


def load_all():
    nets = networks()
    rows, missing = [], []
    for _, r in nets.iterrows():
        f = CACHE / r.run / f"{r.point}_s{r.seed}_components.npz"
        if f.exists():
            rows.append((r, dict(np.load(f))))
        else:
            missing.append(f"{r.point}:{r.seed}")
    return nets, rows, missing


def cluster_boot(groups, fn, need_both_y=None, seed=0):
    """Percentile CI of fn(index array) over NBOOT resamples of whole groups (points). need_both_y: a 0/1 array; skip
    resamples in which it has one class only. Returns (2.5 / 97.5 percentiles, n skipped)."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    out, skipped = [], 0
    for _ in range(NBOOT):
        i = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        if need_both_y is not None and need_both_y[i].min() == need_both_y[i].max():
            skipped += 1
            continue
        out.append(fn(i))
    return np.percentile(np.array(out), [2.5, 97.5], axis=0), skipped


def evenness(d, c):
    tasks = list(d["tasks"])
    w = [tasks.index(t) for t in str(d["with_tasks"][c]).split(",") if t]
    nd = np.minimum(d["D_group"][c, w] / d["margin"][w], 1.0)
    return nd.min(), np.median(nd)


def fits(lr, lw, K, nact, groups, L, label):
    """Section-3-style fits on arrays over networks; returns per-C results."""
    res = {}
    for c, name in enumerate(COMPS):
        dfd = ~np.isnan(K[:, c])
        sep = np.isfinite(K[:, c]) & dfd
        n_def, n_sep = int(dfd.sum()), int(sep.sum())
        R = dict(n_def=n_def, n_sep=n_sep, frac=n_sep / max(n_def, 1), logit_dep=False)
        line = f"{name:9s} defined {n_def:3d}, separable {n_sep:3d} ({R['frac']:.2f})"
        X = np.column_stack([np.ones(n_def), lr[dfd], lw[dfd]]); y = sep[dfd].astype(float); g = groups[dfd]
        if n_def >= 5 and 0 < y.sum() < n_def:
            b, _ = logistic(X, y)
            pci = np.array([profile_ci(X, y, b, j) for j in (1, 2)])
            ci, sk = cluster_boot(g, lambda i: logistic(X[i], y[i])[0], need_both_y=y)
            R["logit"] = (b, ci, pci)
            R["logit_dep"] = bool(excl0(ci[:, 1]) or excl0(ci[:, 2]))
            line += (f" | Firth logistic c_rate {b[1]:+.2f} [{ci[0, 1]:+.2f}, {ci[1, 1]:+.2f}], c_wire {b[2]:+.2f} "
                     f"[{ci[0, 2]:+.2f}, {ci[1, 2]:+.2f}] ({label}; {sk} single-class resamples skipped; per-network "
                     f"profile CIs c_rate [{pci[0, 0]:+.2f}, {pci[0, 1]:+.2f}], c_wire [{pci[1, 0]:+.2f}, "
                     f"{pci[1, 1]:+.2f}])")
        else:
            line += " | logistic: not fitted (one class only, or < 5 defined)"
        L.append(line)
        if n_sep >= MIN_SEP_FIT:
            Xs = np.column_stack([np.ones(n_sep), lr[sep], lw[sep]]); gs = groups[sep]
            for key, ys, what in (("ols", np.log10(K[sep, c]), "log10 k50"),
                                  ("ols_frac", np.log10(K[sep, c] / nact[sep]), "log10 k50/n_active")):
                b = ols(Xs, ys)
                ci, _ = cluster_boot(gs, lambda i: ols(Xs[i], ys[i]))
                resid = ys - Xs @ b
                r2 = 1 - resid.var() / ys.var() if ys.var() > 0 else np.nan
                R[key] = (b, ci)
                L.append(f"{'':9s} OLS {what:18s} = {b[0]:+.2f} + b_rate {b[1]:+.3f} [{ci[0, 1]:+.3f}, {ci[1, 1]:+.3f}]"
                         f" + b_wire {b[2]:+.3f} [{ci[0, 2]:+.3f}, {ci[1, 2]:+.3f}];  R2 {r2:.2f}, n {n_sep}")
        else:
            L.append(f"{'':9s} OLS not fitted: separable in {n_sep} < {MIN_SEP_FIT} networks")
        res[name] = R
    return res


def summary(path=None):
    if FRONT != "f66":
        sys.exit("run with CMC_FRONT=f66")
    path = path or CACHE / "lesion_components_f66_summary.txt"
    nets, rows, missing = load_all()
    rows.sort(key=lambda x: (x[0].point != "control", x[0].point, x[0].seed))
    feas = lambda r: r.min_task_acc >= FEAS
    L = [f"Component lesions, final front66 set (CMC_FRONT=f66; lesion_components_k50.py, method as section 10). "
         f"Generated {time.strftime('%F %T')} on {socket.gethostname()}.",
         "k50(C) = smallest k (top-k by optimised gate, min over lam) whose held-out mean-clamp removes >= 50% of the",
         "margin (mean over with-tasks of min(drop/margin, 1)) with every without-task within 5 pp of intact.",
         "inf = not separable up to all active neurons; - = C undefined (no with-task has margin >= 0.1).", "",
         "== 0. coverage",
         f"networks expected {len(nets)}, with k50 {len(rows)}, missing {len(missing)}"
         + (f": {' '.join(missing[:40])}{' ...' if len(missing) > 40 else ''}" if missing else ""),
         f"feasible (min_task_acc >= {FEAS}): {sum(feas(r) for r, _ in rows)} of {len(rows)}; control networks: "
         f"{sum(r.point == 'control' for r, _ in rows)}"]
    # ---- 1. per network
    hdr = f"{'point':8s} {'s':>1s} {'rate_b':>8s} {'wire_b':>8s} {'minacc':>6s} {'nact':>4s} " + \
          " ".join(f"{c[:8]:>8s}" for c in COMPS) + " | I fraction per group (active I frac)"
    L += ["", "== 1. per network: k50 per computation (x = infeasible)", hdr]
    for r, d in rows:
        k50, ne, units = d["k50"], int(d["n_e"]), d["units"]
        ifr = [f"{d['n_I'][c] / k50[c]:.2f}" if d["separable"][c] else "  - " for c in range(len(COMPS))]
        L.append(f"{r.point:8s} {r.seed:1d} {r.rate_budget:8.4f} {r.conn_budget:8.5f} {r.min_task_acc:6.3f}"
                 f"{' ' if feas(r) else 'x'}{len(units):4d} " + " ".join(f"{fmt_k(k):>8s}" for k in k50) + " | " +
                 " ".join(ifr) + f" ({(units >= ne).mean():.2f})")
    L += ["", "== 1b. controls at k50 (separable C only). on = mean_with min(drop/margin,1); off = mean drop on "
              "without-tasks; max = max drop on without-tasks",
          f"{'point':8s} s {'C':9s} {'k50':>4s} {'E':>3s} {'I':>3s} | {'group on/off/max':>20s} | "
          f"{'random(20) on/off/max':>22s} | {'single top-k on/off/max':>24s}"]
    agg = {k: [] for k in ("group_on", "rand_on", "single_on", "group_maxoff", "rand_maxoff", "single_maxoff")}
    for r, d in rows:
        for c in np.flatnonzero(d["separable"]):
            g = lambda k: d[f"ctrl_{k}"][c]
            for k in agg:
                agg[k].append(g(k))
            L.append(f"{r.point:8s} {r.seed} {COMPS[c]:9s} {int(d['k50'][c]):4d} {d['n_E'][c]:3d} {d['n_I'][c]:3d} | "
                     f"{g('group_on'):5.2f} {g('group_off'):5.3f} {g('group_maxoff'):5.2f}      | "
                     f"{g('rand_on'):5.2f} {g('rand_off'):5.3f} {g('rand_maxoff'):5.2f}       | "
                     f"{g('single_on'):5.2f} {g('single_off'):5.3f} {g('single_maxoff'):5.2f}")
    if agg["group_on"]:
        L.append("median over all separable groups: on group/random/single " + "/".join(
            f"{np.nanmedian(agg[k]):.2f}" for k in ("group_on", "rand_on", "single_on")) + ", max off " + "/".join(
            f"{np.nanmedian(agg[k]):.2f}" for k in ("group_maxoff", "rand_maxoff", "single_maxoff")))
    # ---- 2. per point
    bud = [(r, d) for r, d in rows if r.point != "control"]
    pts = sorted({r.point for r, _ in bud}, key=lambda p: next((np.log10(r.rate_budget), np.log10(r.conn_budget))
                                                                 for r, _ in bud if r.point == p))
    L += ["", "== 2. separability per point over its feasible seeds: separable/defined (. = 0 separable, - = no "
              "feasible seed); sorted by log10 rate budget, then wiring",
          f"{'point':8s} {'log_rate':>8s} {'log_wire':>8s} {'feas':>4s} " + " ".join(f"{c[:5]:>5s}" for c in COMPS)]
    for p in pts:
        pr = [(r, d) for r, d in bud if r.point == p]
        fr = [(r, d) for r, d in pr if feas(r)]
        cells = []
        for c in range(len(COMPS)):
            dfd = [d for _, d in fr if not np.isnan(d["k50"][c])]
            ns = sum(np.isfinite(d["k50"][c]) for d in dfd)
            cells.append("-" if not dfd else ("." if ns == 0 else f"{ns}/{len(dfd)}"))
        L.append(f"{p:8s} {np.log10(pr[0][0].rate_budget):8.3f} {np.log10(pr[0][0].conn_budget):8.3f} "
                 f"{len(fr):2d}/{len(pr)} " + " ".join(f"{x:>5s}" for x in cells))
    for r, d in rows:
        if r.point == "control":
            L.append(f"control (seed {r.seed}, no budgets, not in fits): " + " ".join(
                f"{COMPS[c]}={fmt_k(k)}" for c, k in enumerate(d["k50"])))
    # ---- 3. fits
    fe = [(r, d) for r, d in bud if feas(r)]
    L += ["", f"== 3. pre-registered fits: feasible networks of the budgeted points, all seeds ({len(fe)} networks, "
              f"{len({r.point for r, _ in fe})} points). 95% CIs: cluster bootstrap over points ({NBOOT} resamples)"]
    res = {}
    if fe:
        lr = np.log10([r.rate_budget for r, _ in fe]); lw = np.log10([r.conn_budget for r, _ in fe])
        K = np.array([d["k50"] for _, d in fe]); nact = np.array([len(d["units"]) for _, d in fe], float)
        groups = np.array([r.point for r, _ in fe])
        res = fits(lr, lw, K, nact, groups, L, "cluster bootstrap over points")
    # ---- 4. seed reproducibility
    L += ["", "== 4. seed reproducibility (feasible networks; points with >= 2 feasible seeds)"]
    for c, name in enumerate(COMPS):
        agree, n2, within, means = 0, 0, [], []
        for p in pts:
            ks = [d["k50"][c] for r, d in fe if r.point == p and not np.isnan(d["k50"][c])]
            if len(ks) >= 2:
                n2 += 1
                agree += len(set(np.isfinite(ks))) == 1
            fin = np.log10([k for k in ks if np.isfinite(k)])
            if len(fin) >= 1:
                means.append(fin.mean())
            if len(fin) >= 2:
                within.append(((fin - fin.mean()) ** 2, len(fin) - 1))
        seed_sd = np.sqrt(sum(s.sum() for s, _ in within) / sum(df for _, df in within)) if within else np.nan
        front_sd = np.std(means, ddof=1) if len(means) >= 3 else np.nan
        ok = np.isfinite(seed_sd) and np.isfinite(front_sd) and seed_sd < 0.5 * front_sd
        L.append(f"{name:9s} separability agrees across feasible seeds at {agree}/{n2} points; seed SD of log10 k50 "
                 f"{seed_sd:.3f} ({len(within)} points), front SD of point means {front_sd:.3f} ({len(means)} points); "
                 f"seed SD < 0.5 x front SD: {ok}")
        if name in res:
            res[name].update(seed_sd=seed_sd, front_sd=front_sd, sd_ok=ok)
    # ---- 5. evenness
    L += ["", "== 5. evenness at k50 (separable groups, all networks): normalised drop min(drop/margin, 1) over the "
              "with-tasks"]
    for c, name in enumerate(COMPS):
        ev = [evenness(d, c) for _, d in rows if d["separable"][c]]
        if not ev:
            L.append(f"{name:9s} no separable group"); continue
        mn, md = np.array(ev).T
        L.append(f"{name:9s} {len(ev):3d} groups: weakest with-task median {np.median(mn):.2f} (IQR {np.percentile(mn, 25):.2f}-"
                 f"{np.percentile(mn, 75):.2f}), median with-task {np.median(md):.2f}; weakest with-task < 0.25 in "
                 f"{(mn < 0.25).mean():.2f} of groups")
    # ---- 6. infeasible
    inf = [(r, d) for r, d in rows if not feas(r)]
    L += ["", f"== 6. infeasible networks ({len(inf)}): k50 per C, undefined tasks (margin < 0.1)"]
    for r, d in inf:
        L.append(f"{r.point:8s} {r.seed} minacc {r.min_task_acc:.3f} undefined {int((~d['task_defined']).sum()):2d}: " +
                 " ".join(f"{COMPS[c][:5]}={fmt_k(k)}" for c, k in enumerate(d["k50"])))
    # ---- 7. l1front comparison
    L += ["", "== 7. the 70-point l1front, seed 0, refitted the same way (feasible budgeted networks; one seed, so the "
              "bootstrap is over points = networks)"]
    l1 = []
    for f in sorted(L1_CACHE.glob("*_s0_components.npz")):
        d = dict(np.load(f))
        if np.isfinite(d["rate_budget"]) and d["min_task_acc"] >= FEAS:
            l1.append(d)
    res_l1 = {}
    if l1:
        lr1 = np.log10([float(d["rate_budget"]) for d in l1]); lw1 = np.log10([float(d["conn_budget"]) for d in l1])
        K1 = np.array([d["k50"] for d in l1]); n1 = np.array([len(d["units"]) for d in l1], float)
        res_l1 = fits(lr1, lw1, K1, n1, np.arange(len(l1)), L, "bootstrap over points")
        L.append("side by side (front66 | l1front): separable fraction; b_rate; b_wire of log10 k50")
        for name in COMPS:
            a, b = res.get(name, {}), res_l1.get(name, {})
            f = lambda R: (f"{R['frac']:.2f}" if R else "  - ")
            s = lambda R, j: (f"{R['ols'][0][j]:+.2f}" if R and "ols" in R else "  - ")
            L.append(f"  {name:9s} {f(a)} | {f(b)};  b_rate {s(a, 1)} | {s(b, 1)};  b_wire {s(a, 2)} | {s(b, 2)}")
    # ---- 8. outcomes
    L += ["", "== 8. outcomes by the rules of PLAN.md"]
    if res:
        fitted = [n for n in COMPS if "ols" in res[n]]
        cnt = lambda n, j: (excl0(res[n]["ols"][1][:, j]) and res[n].get("sd_ok", False))
        pos = lambda n, j: cnt(n, j) and res[n]["ols"][0][j] > 0
        stable = lambda n: (res[n]["frac"] >= 0.8 or res[n]["frac"] <= 0.2) and not res[n]["logit_dep"]
        stable_all = all(stable(n) for n in COMPS if res[n]["n_def"] > 0)
        n_pos = sum(pos(n, 1) or pos(n, 2) for n in fitted)
        n_wire_only = sum(pos(n, 2) and not excl0(res[n]["ols"][1][:, 1]) for n in fitted)
        for n in COMPS:
            R = res[n]
            if R["n_def"] == 0:
                L.append(f"{n:9s}: undefined everywhere"); continue
            parts = ["separability " + ("STABLE" if stable(n) else ("BUDGET-DEPENDENT (counted)" if R["logit_dep"]
                                                                       else "intermediate, no budget dependence"))]
            if "ols" in R:
                sig = lambda j: (">0" if R["ols"][0][j] > 0 else "<0") + (" counted" if cnt(n, j) else
                                                                           (" CI excl 0, seed-noisy" if excl0(R["ols"][1][:, j]) else " ns"))
                parts.append(f"size: b_rate {sig(1)}, b_wire {sig(2)} (seed SD < 0.5 front SD: {R.get('sd_ok')})")
            else:
                parts.append("size: not fitted")
            L.append(f"{n:9s}: " + "; ".join(parts))
        A = stable_all and len(fitted) > 0 and n_pos > len(fitted) / 2
        Cc = stable_all and len(fitted) > 0 and n_wire_only > len(fitted) / 2
        B = [n for n in COMPS if res[n].get("logit_dep")]
        L.append(f"A (stable map, counted positive size slope for most fitted C): {A}  [stable for all C: {stable_all}; "
                 f"{n_pos}/{len(fitted)}]")
        L.append(f"B (some C changes separability with budget, cluster-bootstrap CI): {bool(B)} {B}")
        L.append(f"C (as A, wiring-only, for most fitted C): {Cc}  [{n_wire_only}/{len(fitted)}]")
        L.append(f"D (none of A, B, C): {not (A or B or Cc)}")
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as fh:
        fh.write("\n".join(L) + "\n")
    os.replace(tmp, path)
    return path


if __name__ == "__main__":
    print(summary())
