"""Pilot for lesion_masks.py: 2 target tasks per network, 5 lam values, plain sigmoid vs straight-through."""
import sys, time, contextlib, io, argparse, numpy as np, torch
sys.path.insert(0, '/home/go23tan/canonical_mc/results/scripts')
import lesion_masks as lm
from front_all import networks, fast_model, _base, CACHE
ap = argparse.ArgumentParser()
ap.add_argument('net'); ap.add_argument('--st', action='store_true'); ap.add_argument('--threads', type=int, default=8)
ap.add_argument('--steps', type=int, default=200); ap.add_argument('--tasks', nargs='+', default=['fdgo', 'dmsgo'])
ap.add_argument('--lams', type=float, nargs='+', default=[0.001, 0.003, 0.01, 0.03, 0.1])
ap.add_argument('--cap', type=float, default=1.0); ap.add_argument('--mu', type=float, default=2.0)
ap.add_argument('--margin', type=float, default=0.02); ap.add_argument('--gate', default='sigmoid'); ap.add_argument('--obj', default='acc'); ap.add_argument('--tau-ang', type=float, default=0.2); ap.add_argument('--w-loss', type=float, default=0.2); ap.add_argument('--opt-batch', type=int, default=32); ap.add_argument('--anneal', type=float, default=0); ap.add_argument('--beta', type=float, default=0.5); ap.add_argument('--keep0', type=float, default=0.95); ap.add_argument('--n-eval', type=int, default=4); ap.add_argument('--lr', type=float, default=0.1)
p = ap.parse_args()
torch.set_num_threads(p.threads)
a = argparse.Namespace(obj=p.obj, tau_ang=p.tau_ang, tau_fix=0.05, w_loss=p.w_loss, min_margin=0.05, anneal=p.anneal, gate=p.gate, beta=p.beta, keep0=p.keep0, lr=p.lr, steps=p.steps, cap=p.cap, mu=p.mu, margin=p.margin, opt_batch=p.opt_batch,
                       opt_seeds=1, opt_chunk=1000, tasks_per_step=0, st=p.st, st_start=p.steps // 2)
n = networks(); pt, sd = p.net.split(':')
r = n[(n.point == pt) & (n.seed == int(sd))].iloc[0]
with contextlib.redirect_stdout(io.StringIO()): m, cfg, ck = fast_model(r.path)
for q in m.parameters(): q.requires_grad_(False)
tv, act, _ = _base(m, ck); units = np.flatnonzero(act); tasks = list(ck['active_tasks'])
targets = [tasks.index(t) for t in p.tasks]
lams = np.array(p.lams)
print(f"PILOT {vars(p)} {p.net} st={p.st} active {len(units)} targets {p.tasks} lams {lams} cap {p.cap} mu {p.mu} margin {p.margin}", flush=True)
t0 = time.time()
keep, score, hist, l0, lc = lm.optimise(m, cfg, tasks, units, lams, a, 'cpu', targets=targets)
t_opt = time.time() - t0
print(f"opt time {t_opt:.0f} s ({t_opt / p.steps:.2f} s/step)", flush=True)
kmax = min(64, len(units)); grid = lm.k_grid(kmax)
sets = [np.array([], int), units]
for li in range(len(lams)):
    for j in range(len(targets)):
        o = np.argsort(-score[li, j], kind='stable')
        for k in grid: sets.append(units[o[:k]])
t1 = time.time()
acc, loss, acc0, loss0, nf, nl = lm.evaluate(m, cfg, ck, tasks, sets, p.n_eval, 128, 'cpu')
t_ev = time.time() - t1
print(f"eval {len(sets)} sets {t_ev:.0f} s ({t_ev / len(sets):.2f} s/set)")
print(f"NULL CHECK: chunk-row-0 null flips max {nf:.0f}, loss maxdiff {nl:.2e}; explicit empty-set row: acc diff max "
      f"{np.abs(acc[0] - acc0).max():.2e} loss diff max {np.abs(loss[0] - loss0).max():.2e}")
chance = acc[1]; margin = acc0 - chance
print("acc0  ", np.round(acc0, 2)); print("chance", np.round(chance, 2))
i = 2
for li, lam in enumerate(lams):
    for j, ti in enumerate(targets):
        kp = keep[li, j]
        binf = ((kp < 0.1) | (kp > 0.9)).mean(); ncl = (kp < 0.5).sum()
        hit = None; best = None
        for k in grid:
            d = acc0 - acc[i]; off = np.delete(d, ti)
            ok = d[ti] >= 0.5 * margin[ti] and off.max() <= 0.05
            sc = d[ti] - off.mean()
            if ok and hit is None: hit = (k, d[ti], off.max(), off.mean())
            if best is None or sc > best[1]: best = (k, sc, d[ti], off.max())
            i += 1
        print(f"lam {lam:<6} {tasks[ti]:8s} binarised {binf:.2f}, n keep<0.5 {ncl:3d}, keep quantiles "
              f"{np.round(np.quantile(kp, [0, .05, .5]), 2)} | first k meeting criterion: "
              + (f"k={hit[0]} on {hit[1]:.2f} maxoff {hit[2]:.2f} meanoff {hit[3]:.3f}" if hit else "none")
              + f" | best on-off k={best[0]} ({best[2]:.2f}, maxoff {best[3]:.2f})", flush=True)
print(f"total {time.time() - t0:.0f} s")
