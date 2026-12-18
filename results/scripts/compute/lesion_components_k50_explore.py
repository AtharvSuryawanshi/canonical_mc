"""EXPLORATORY (not pre-registered) tables from the *_components.npz of lesion_components_k50.py.

Per computation C over the seed-0 budgeted front (control separately):
  k_on50  = smallest swept k (any lam) whose clamp removes >= 50% of the with-task margin IGNORING the off-target
            limit, and the max off-target drop there (how much collateral damage breaking C costs);
  best_on = largest on-target score over sets that keep every without-task within 5 pp (how close C gets to separable);
  Spearman correlations of these with log10 rate and log10 wiring budget (feasible networks only, min_task_acc >= 0.6,
  and all networks);
  the same for k50 of memory restricted to feasible networks; the I fraction of separable groups against the active
  I fraction; the excess of the group's on-target damage over the random and single-lesion controls.

    CMC_FRONT=l1 python results/scripts/compute/lesion_components_k50_explore.py > <log>/analysis/explore.out.txt
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import numpy as np
from scipy.stats import spearmanr

from front_all import CACHE, networks
from lesion_components_k50_summary import COMPS, load_all

HALF, OFF_TOL = 0.5, 0.05


def per_net(d):
    T = list(d["tasks"]); acc0, m, S, g = d["acc0"], d["margin"], d["sweep_acc"], d["k_grid"]
    out = {}
    for c, name in enumerate(COMPS):
        if not d["comp_defined"][c]:
            out[name] = (np.nan, np.nan, np.nan); continue
        w = [T.index(t) for t in str(d["with_tasks"][c]).split(",") if t]
        o = [T.index(t) for t in str(d["without_tasks"][c]).split(",") if t]
        kon, offat = np.inf, np.nan
        for gi, k in enumerate(g):
            for li in range(S.shape[0]):
                if np.isnan(S[li, c, gi, 0]):
                    continue
                dd = acc0 - S[li, c, gi]
                on = np.minimum(dd[w] / m[w], 1).mean()
                if on >= HALF and k < kon:
                    kon, offat = k, dd[o].max() if o else 0.0
        out[name] = (kon, offat, d["best_on_feasible"][c])
    return out


def main():
    rows = load_all()
    s0 = [(r, d) for r, d in rows if r.seed == 0 and r.point != "control"]
    print(f"EXPLORATORY. {len(s0)} seed-0 budgeted networks ({sum(r.min_task_acc >= 0.6 for r, _ in s0)} feasible)\n")
    print("== k_on50 (ignoring off-target), max off-target drop there, best feasible on-target score; per C")
    print(f"{'C':9s} {'n':>3s} {'k_on50 med':>10s} {'(IQR)':>12s} {'off@kon50 med':>13s} {'best_on med':>11s} | "
          f"Spearman with log rate / log wire: k_on50, best_on  (all | feasible)")
    lr = np.log10([r.rate_budget for r, _ in s0]); lw = np.log10([r.conn_budget for r, _ in s0])
    feas = np.array([r.min_task_acc >= 0.6 for r, _ in s0])
    P = [per_net(d) for _, d in s0]
    for name in COMPS:
        kon = np.array([p[name][0] for p in P]); off = np.array([p[name][1] for p in P]); bo = np.array([p[name][2] for p in P])
        ok = ~np.isnan(kon)                                   # C defined
        bo = np.where(ok & np.isnan(bo), 0.0, bo)             # defined but no set within 5 pp: best_on = 0
        fin = ok & np.isfinite(kon)
        q = np.percentile(kon[fin], [25, 50, 75]) if fin.any() else [np.nan] * 3

        def sp(x, msk):
            if msk.sum() < 5:
                return "  n/a  "
            a = spearmanr(x[msk], lr[msk])[0]; b = spearmanr(x[msk], lw[msk])[0]
            return f"{a:+.2f}/{b:+.2f}"
        kk = np.where(np.isfinite(kon), kon, 10 ** 4)
        print(f"{name:9s} {ok.sum():3d} {q[1]:10.0f} {f'({q[0]:.0f}-{q[2]:.0f})':>12s} {np.nanmedian(off[fin]) if fin.any() else np.nan:13.2f} "
              f"{np.nanmedian(bo):11.2f} | k_on50 {sp(kk, ok)} | {sp(kk, ok & feas)};  best_on {sp(bo, ok)} | {sp(bo, ok & feas)}")
    print("\n== memory k50 (separable networks): Spearman with log rate / log wire, all vs feasible only")
    k = np.array([d["k50"][0] for _, d in s0]); sep = np.isfinite(k)
    for lab, msk in (("all", sep), ("feasible", sep & feas)):
        if msk.sum() >= 5:
            print(f"  {lab:9s} n {msk.sum():2d}: rho(rate) {spearmanr(k[msk], lr[msk])[0]:+.2f}, "
                  f"rho(wire) {spearmanr(k[msk], lw[msk])[0]:+.2f}; median k50 {np.median(k[msk]):.0f}")
    nact = np.array([len(d["units"]) for _, d in s0])
    if sep.sum() >= 5:
        print(f"  k50 / n_active: rho(rate) {spearmanr(k[sep] / nact[sep], lr[sep])[0]:+.2f}, rho(wire) "
              f"{spearmanr(k[sep] / nact[sep], lw[sep])[0]:+.2f}; rho(n_active, log rate) {spearmanr(nact, lr)[0]:+.2f}, "
              f"rho(n_active, log wire) {spearmanr(nact, lw)[0]:+.2f}")
    print("\n== E/I and controls of separable groups (all networks, all seeds)")
    for c, name in enumerate(COMPS):
        g = [(d["n_I"][c] / d["k50"][c], (d["units"] >= d["n_e"]).mean(), d["ctrl_group_on"][c], d["ctrl_rand_on"][c],
              d["ctrl_single_on"][c], d["ctrl_single_maxoff"][c], d["ctrl_rand_maxoff"][c], d["k50"][c])
             for _, d in rows if d["separable"][c]]
        if not g:
            print(f"{name:9s} no separable group"); continue
        g = np.array(g)
        print(f"{name:9s} n {len(g):3d}  k50 median {np.median(g[:, 7]):.0f}; I fraction {g[:, 0].mean():.2f} (active "
              f"{g[:, 1].mean():.2f}); on-target: group {g[:, 2].mean():.2f}, random {g[:, 3].mean():.2f}, single top-k "
              f"{g[:, 4].mean():.2f}; max off-target: random {g[:, 6].mean():.2f}, single top-k {g[:, 5].mean():.2f}")
    print("\n== undefined tasks (margin < 0.1) by feasibility, seed 0")
    for lab, msk in (("feasible", feas), ("infeasible", ~feas)):
        nund = [int((~d["task_defined"]).sum()) for (r, d), f in zip(s0, msk) if f]
        print(f"  {lab:10s} n {len(nund):2d}: undefined tasks per network median {np.median(nund) if nund else np.nan}, "
              f"max {max(nund) if nund else 0}")


if __name__ == "__main__":
    main()


def feasible_refit():
    """EXPLORATORY sensitivity: the pre-registered fits restricted to feasible networks (min_task_acc >= 0.6)."""
    from lesion_components_k50_summary import excl0, logistic, ols, boot, profile_ci
    rows = load_all()
    s0 = [(r, d) for r, d in rows if r.seed == 0 and r.point != "control" and r.min_task_acc >= 0.6]
    print(f"\n== EXPLORATORY: fits on the {len(s0)} FEASIBLE seed-0 budgeted networks only")
    lr = np.log10([r.rate_budget for r, _ in s0]); lw = np.log10([r.conn_budget for r, _ in s0])
    K = np.array([d["k50"] for _, d in s0])
    for c, name in enumerate(COMPS):
        dfd = ~np.isnan(K[:, c]); sep = np.isfinite(K[:, c]) & dfd
        X = np.column_stack([np.ones(dfd.sum()), lr[dfd], lw[dfd]]); y = sep[dfd].astype(float)
        line = f"{name:9s} separable {int(sep.sum())}/{int(dfd.sum())}"
        if 0 < y.sum() < len(y):
            b, _ = logistic(X, y)
            p = np.array([profile_ci(X, y, b, j) for j in (1, 2)])
            line += f" | Firth c_rate {b[1]:+.2f} [{p[0, 0]:+.2f}, {p[0, 1]:+.2f}], c_wire {b[2]:+.2f} [{p[1, 0]:+.2f}, {p[1, 1]:+.2f}]"
        if sep.sum() >= 20:
            Xs = np.column_stack([np.ones(sep.sum()), lr[sep], lw[sep]]); ys = np.log10(K[sep, c])
            b = ols(Xs, ys); ci, _ = boot(Xs, ys, ols)
            line += f" | OLS b_rate {b[1]:+.3f} [{ci[0, 1]:+.3f}, {ci[1, 1]:+.3f}], b_wire {b[2]:+.3f} [{ci[0, 2]:+.3f}, {ci[1, 2]:+.3f}]"
        print(line)
    print("\n== not-separable memory networks (seed 0): point, budgets, min_task_acc, n_active, best_on")
    for r, d in rows:
        if r.seed == 0 and r.point != "control" and not d["separable"][0]:
            print(f"  {r.point} rate {r.rate_budget:.4f} wire {r.conn_budget:.5f} min_acc {r.min_task_acc:.3f} "
                  f"n_active {len(d['units'])} best_on {d['best_on_feasible'][0]:.2f} undefined tasks "
                  f"{[str(t) for t, ok in zip(d['tasks'], d['task_defined']) if not ok]}")


if __name__ == "__main__":
    feasible_refit()
