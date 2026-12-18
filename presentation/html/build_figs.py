"""Optional interactive extras for the deck appendix (slides.qmd), from the same data as the PDF figures.

  _front3d.qmd            rotatable 3D front (5 NSGA-III searches pooled), hover = one network; the 4 points as stars
  _auc.qmd                like-to-like AUC table, 4 connection types x 4 points (mean over 5 seeds), colour-coded
  assets/plotly.min.js    plotly.js, loaded once by the deck (inlined by Quarto: works offline)
  assets/nsga_data.js     data for the NSGA-III animation (nsga_anim.js): every generation of NSGA_RUN (since
                          2026-12-15 Filippo's L1 search, 6 x 48; 2026-12-07 to 12-14 the first LRZ L1 search, 4 x 24;
                          before: Filippo's p48g6 L2 search, 6 x 48)
  assets/front_data.js    data for the rotating front (front_anim.js): FRONT = "l1": Filippo's L1 search (since
                          2026-12-15; before: the 3 LRZ L1 searches pooled) and the surface, no stars (no four points
                          on the L1 front); "l2": the 5 searches, the 4 points
  assets/l2l_data.js      data for the like-to-like animation (l2l_anim.js): the slide-15 example network
  assets/tv_data.js       data for the task-variance explainer (tv_anim.js): two neurons of the same network
  assets/lesion_data.js   data for the lesion explainer (lesion_anim.js): rate-constraint network, seed 0
  assets/lesion_front_data.js  data for the hover-a-point lesion matrices (lesion_front_anim.js): all 98 points
  assets/dist_front_data.js    data for the hover-a-point rate / weight histograms (dist_front_anim.js), from
                               results/cache/front_all_l1/dist_hist.npz (results/scripts/compute/dist_hist_front.py)
  assets/k50_data.js           data for the k50 explainer (k50_anim.js): f63 seed 0, memory and decision, and the
                               separable count per computation over the front (lesion_components_k50.py output)
  assets/hebb_front_data.js    data for the hover-a-point activity-correlation histograms (l2l_front_anim.js), from
                               results/cache/front_all_l1/hebb_hist.npz (results/scripts/compute/hebb_hist_front.py)

    python presentation/html/build_figs.py [nsga] [front] [l2l]   (cmc_env, repo root; plotly; names = only those)
    nsga: run with PYTHONHASHSEED=0 (the pymoo replay depends on the hash seed)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib import colormaps, colors

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / "results/scripts" / d) for d in ("", "compute", "figures")]   # helpers, compute/, figures/
from front_yang import POINTS, SEARCHES, load_front, load_points  # noqa: E402
from talk_style import LABEL  # noqa: E402

OUT = HERE / "assets"
COL = {"control": "#4a4a4a", "firing": "#d62728", "wiring": "#1f77b4", "both": "#2ca02c"}
RDYLGN = colormaps["RdYlGn"]
FONT = dict(family="Inter, 'Segoe UI', Helvetica, Arial, sans-serif", size=13, color="#1d1d1f")
CSCALE = [[i / 10, colors.to_hex(RDYLGN(i / 10))] for i in range(11)]


def hover(d):
    search = {r: f"search {i + 1}" for i, r in enumerate(SEARCHES)}
    return [f"{search[r.run]} · budgets rate {r.rate_budget:.3g}, synaptic {r.conn_budget:.3g}<br>"
            f"worst-task accuracy <b>{r.z:.2f}</b><br>rate cost {r.metabolic_cost:.3g} · synaptic cost "
            f"{r.wiring_cost:.3g} · {100 * r.conn_frac:.1f}% synapses kept" for r in d.itertuples()]


def write(fig, name, height):
    """The plot as an HTML div in _<name>.qmd, included straight into a slide. plotly.js itself is loaded once for
    the whole deck (assets/plotly.min.js, see slides.qmd); iframes don't work in the one-file deck (Chrome refuses
    data-URL frames over 2 MB)."""
    div = fig.to_html(full_html=False, include_plotlyjs=False, div_id=name, default_height=f"{height}px",
                      default_width="100%",
                      config=dict(displaylogo=False, modeBarButtonsToRemove=["toImage"], responsive=True))
    (HERE / f"_{name}.qmd").write_text("```{=html}\n" + div + "\n```\n", encoding="utf-8")
    print("->", HERE / f"_{name}.qmd")


def front3d(d, z):
    feas, par, inf = d[d.feasible & ~d.pareto], d[d.pareto], d[~d.feasible]
    fig = go.Figure()
    fig.add_mesh3d(x=par.x, y=par.y, z=par.z, intensity=par.z, colorscale=CSCALE, cmin=0, cmax=1, opacity=0.22,
                   delaunayaxis="z", showscale=False, hoverinfo="skip")
    fig.add_scatter3d(x=feas.x, y=feas.y, z=feas.z, mode="markers", name="network",
                      marker=dict(size=2.5, color="#9a9a9a", opacity=0.6), text=hover(feas), hoverinfo="text")
    fig.add_scatter3d(x=par.x, y=par.y, z=par.z, mode="markers", name="on the front",
                      marker=dict(size=4, color=par.z, colorscale=CSCALE, cmin=0, cmax=1,
                                  line=dict(color="#222", width=1)), text=hover(par), hoverinfo="text")
    fig.add_scatter3d(x=inf.x, y=inf.y, z=np.full(len(inf), 0.6), mode="markers", name="fails a task",
                      marker=dict(size=3, symbol="x", color="#E0393E"), text=hover(inf), hoverinfo="text")
    for p in POINTS:
        g = z[z.point == p]
        fig.add_scatter3d(x=[g.x.mean()], y=[g.y.mean()], z=[g.z.mean()], mode="markers", name=LABEL[p],
                          marker=dict(size=9, symbol="diamond", color=COL[p], line=dict(color="white", width=2)),
                          hovertemplate=f"<b>{LABEL[p]}</b><br>5 seeds, mean accuracy {g.z.mean():.2f}<extra></extra>")
    axis = dict(backgroundcolor="white", gridcolor="#e5e5e5", zerolinecolor="#e5e5e5", showspikes=False)
    fig.update_layout(font=FONT, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      legend=dict(x=0.0, y=0.98, bgcolor="rgba(255,255,255,0.8)", font=dict(size=12)),
                      scene=dict(xaxis=dict(title="rate cost (log₁₀)", **axis),
                                 yaxis=dict(title="synaptic cost (log₁₀)", **axis),
                                 zaxis=dict(title="worst-task accuracy", range=[0.6, 1.0], **axis),
                                 camera=dict(eye=dict(x=-1.6, y=-1.5, z=0.8)), aspectmode="manual",
                                 aspectratio=dict(x=1.25, y=1, z=0.75)))
    write(fig, "front3d", 510)


def auc_table():
    d = pd.read_csv(REPO / "results/cache/front/like2like_task.csv")
    t = d[d["mode"] == "trained"]
    m = t.groupby(["type", "point"]).auc.mean()
    sig = t.assign(s=t.p < 0.05).groupby(["type", "point"]).s.sum()
    div = colormaps["PuOr"]                                       # purple = like-to-like (> 0.5), orange = unlike
    rows = ""
    for q in ["E→E", "E→I", "I→E", "I→I"]:
        pre, post = q.split("→")
        cells = ""
        for p in POINTS:
            a = m[(q, p)]
            bg = colors.to_hex(div(0.5 + (a - 0.5) * 2.2))
            fg = "white" if abs(a - 0.5) > 0.1 else "#1d1d1f"
            cells += f'<td style="background:{bg};color:{fg}" title="{int(sig[(q, p)])}/5 seeds p &lt; 0.05">{a:.2f}</td>'
        rows += (f'<tr><th><span class="{pre}">{pre}</span> → <span class="{post}">{post}</span></th>{cells}</tr>')
    head = "".join(f'<th style="color:{COL[p]}">{LABEL[p]}</th>' for p in POINTS)
    html = f'<table class="auc"><tr><th></th>{head}</tr>{rows}</table>'
    (HERE / "_auc.qmd").write_text("```{=html}\n" + html + "\n```\n", encoding="utf-8")
    print("->", HERE / "_auc.qmd")


FRONT = "l1"                                    # rate cost of the deck's front slides; "l2" = the deck before 2026-12-07
NSGA_RUN = {"l1": "runs/moo/dale_all_nsga3_budget_p48g6_150k_fanin_yang_ratel1",   # before 12-15: ..._p24g4_..._l1_ms1
            "l2": "runs/moo/dale_all_nsga3_budget_p48g6_150k_fanin_yang"}[FRONT]
# example network of the task-variance and like-to-like explainers (tv_data, l2l_data): (run, point, seed, tv units).
# L1: front point f26 (median rate cost, synaptic cost below the median, 1.9% of synapses kept, E->E AUC 0.64, min
# task accuracy 0.90, 40 of 52 I active), the analogue of the L2 "both constraints" example; units 199 (Ctx DM 1 only,
# silent in Ctx DM 2) and 136 (8 of 20 tasks, clearly active in both Ctx DM tasks), picked as the L2 ones were.
# front66 (since 2026-12-16): g5_31 seed 0, the closest analogue of f26 (median rate cost, synaptic cost below the median,
# 2.1% of synapses kept, E->E AUC 0.65, min task accuracy 0.93, 41 of 52 I active); units 192 (Ctx DM 1 only, silent in
# Ctx DM 2) and 202 (broad: 14 of 20 tasks above 10% of its max, active in both Ctx DM tasks), picked as 199 / 136.
# front of the analysis slides (hover-a-point data, k50, lesion explainer, examples): "f66" (since 2026-12-16: front66,
# Filippo's L1 search, its 66 front points x 5 seeds + the unconstrained network; files NAME_f66.js) or "l1" (before: the
# 3-seed L1 front, 70 points; files NAME.js). Environment variable CMC_FRONT overrides it (CMC_FRONT=l1: the old files).
import os  # noqa: E402
ANALYSIS = os.environ.get("CMC_FRONT", "f66")
EXAMPLE = {"f66": ("front66", "g5_31", 0, (192, 202)), "l1": ("l1front", "f26", 0, (199, 136)),
           "l2": ("front", "both", 0, (74, 47))}["l2" if FRONT == "l2" else ANALYSIS]
CACHES = {"l2": "results/cache/front_all", "l1": "results/cache/front_all_l1", "f66": "results/cache/front_all_f66"}
AXES = {"l2": dict(xl=[-3.25, 0.1], yl=[-2.75, -1.2], xt=[-3, -2, -1, 0]),          # as front_map_style
        "l1": dict(xl=[-2.05, -0.38], yl=[-2.88, -1.25], xt=[-2, -1.5, -1, -0.5]),
        "f66": dict(xl=[-2.05, -0.38], yl=[-2.88, -1.25], xt=[-2, -1.5, -1, -0.5])}


def front_field(x, y, v):
    """Interpolated colour field behind a hover map, the same as the static front maps (front_map_style.front_panel):
    thin-plate RBF (smoothing on the standardized values) through the points with a finite value (5-seed means, the
    unconstrained point included like any other), on the N_GRID x N_GRID grid over the map axes (AXES[ANALYSIS]), blank
    (None) outside the points' convex hull. Returns {xs: [lo, hi, n], ys: [lo, hi, n], v: row-major values (rows = ys
    from lo to hi) in thousandths, None = blank}."""
    from scipy.interpolate import RBFInterpolator
    from scipy.spatial import Delaunay, cKDTree
    from front_map_style import MAX_GAP, N_GRID, SMOOTHING
    x, y, v = (np.asarray(a, float) for a in (x, y, v))
    ok = np.isfinite(v)
    P = np.c_[x[ok], y[ok]]
    (lo_x, hi_x), (lo_y, hi_y) = AXES[ANALYSIS]["xl"], AXES[ANALYSIS]["yl"]
    xx, yy = np.meshgrid(np.linspace(lo_x, hi_x, N_GRID), np.linspace(lo_y, hi_y, N_GRID))
    G = np.c_[xx.ravel(), yy.ravel()]
    mu, sd = v[ok].mean(), v[ok].std() or 1.0
    zz = RBFInterpolator(P, (v[ok] - mu) / sd, kernel="thin_plate_spline", smoothing=SMOOTHING)(G) * sd + mu
    out = Delaunay(P).find_simplex(G) < 0
    if MAX_GAP is not None:
        out |= cKDTree(P).query(G)[0] > MAX_GAP
    return dict(xs=[lo_x, hi_x, N_GRID], ys=[lo_y, hi_y, N_GRID],
                v=[None if o else int(round(1000 * z)) for z, o in zip(zz, out)])


def js_name(name):
    """Output file of the analysis data: NAME_f66.js for front66, NAME.js otherwise (the old l1 / l2 files)."""
    return name.replace(".js", "_f66.js") if ANALYSIS == "f66" else name


def nsga_data():
    """All 6 generations of one real search (NSGA_RUN, 288 networks) for nsga_anim.js: per network its generation,
    budgets (log, before training), reached costs (log), worst-task accuracy, k = bit G set if it is in the population
    NSGA-III kept after generation G, f = bit G set if it is on the front of generations 0..G.
    The kept populations are not stored by cmc.moo: the search is replayed with pymoo from runs.csv (ask() is
    deterministic given the seed and what was told, as for resuming), checking every asked genome is the stored one."""
    import json
    from pymoo.algorithms.moo.nsga3 import NSGA3
    from pymoo.core.duplicate import DefaultDuplicateElimination
    from pymoo.core.evaluator import Evaluator
    from pymoo.core.problem import Problem
    from pymoo.problems.static import StaticProblem
    from pymoo.util.ref_dirs import get_reference_directions
    from cmc.front import pareto_mask
    from cmc.moo import genome_key
    a = json.loads((REPO / NSGA_RUN / "summary.json").read_text())["args"]
    d = pd.read_csv(REPO / NSGA_RUN / "runs.csv").sort_values(["generation", "index"]).reset_index(drop=True)
    d["key"] = [genome_key((u, v)) for u, v in zip(d.x0, d.x1)]
    row = {k: i for i, k in enumerate(d.key)}
    from cmc.moo import OBJECTIVE_NAMES
    # the objectives and constraint the search was told (runs.csv); recomputing them from min_task_acc and the costs
    # differs in the last digits and breaks the replay of the L1 searches at generation 1
    obj = d[list(OBJECTIVE_NAMES)].to_numpy()
    con = d[["constraint_g"]].to_numpy()
    problem = Problem(n_var=2, n_obj=3, n_ieq_constr=1, xl=np.log10([a["rate_budget_min"], a["conn_budget_min"]]),
                      xu=np.log10([a["rate_budget_max"], a["conn_budget_max"]]))
    alg = NSGA3(ref_dirs=get_reference_directions("das-dennis", 3, n_partitions=a["n_partitions"]),
                pop_size=a["pop_size"], eliminate_duplicates=DefaultDuplicateElimination(epsilon=a["dedup_eps"]))
    alg.setup(problem, termination=("n_gen", a["n_gen"]), seed=a["moo_seed"], verbose=False)
    kept, front, g = np.zeros(len(d), int), np.zeros(len(d), int), 0
    while alg.has_next():
        pop = alg.ask()
        missing = [x for x in pop.get("X") if genome_key(x) not in row]
        # pymoo's NSGA-III iterates a set somewhere, so the replay depends on Python's hash seed: for the L1 search
        # PYTHONHASHSEED=0, 2, 3 replay it exactly (identical output), 1, 4, 5 do not
        assert not missing, (f"replay asked a genome not in {NSGA_RUN} at generation {g}; the replay depends on the "
                             "hash seed: rerun with PYTHONHASHSEED=0")
        idx = [row[genome_key(x)] for x in pop.get("X")]
        assert (d.generation[idx] == g).all(), f"replay differs from {NSGA_RUN} at generation {g}"
        Evaluator().eval(StaticProblem(problem, F=obj[idx], G=con[idx]), pop)
        alg.tell(infills=pop)
        state = np.random.get_state()                # pymoo draws from numpy's global RNG: nothing below may shift it
        kept[[row[genome_key(x)] for x in alg.pop.get("X")]] |= 1 << g
        sub = np.where((d.generation <= g) & (d.min_task_acc >= a["feasible_min_task_acc"]))[0]
        front[sub[pareto_mask(d.loc[sub, ["min_task_acc", "metabolic_cost", "wiring_cost"]].to_numpy(),
                              maximize=(True, False, False))]] |= 1 << g
        np.random.set_state(state)
        g += 1
    L = lambda v: round(float(np.log10(v)), 4)
    rows = [dict(g=int(r.generation), bx=round(r.x0, 4), by=round(r.x1, 4), rx=L(r.metabolic_cost),
                 ry=L(r.wiring_cost), a=round(r.min_task_acc, 4), k=int(kept[i]), f=int(front[i]))
            for i, r in d.iterrows()]
    meta = dict(pop=int(a["pop_size"]), ngen=int(a["n_gen"]), rate_kind=a.get("rate_kind", "l2"))
    (OUT / "nsga_data.js").write_text("window.NSGA_DATA = " + json.dumps(rows, separators=(",", ":")) + ";\n"
                                      + "window.NSGA_META = " + json.dumps(meta) + ";\n", encoding="utf-8")
    print("->", OUT / "nsga_data.js", f"({len(rows)} networks, {g} generations, front per generation:",
          [int((front >> j & 1).sum()) for j in range(g)], ")")


def front_data(n=44):
    """The pooled Yang front for front_anim.js: every network (log costs, worst-task accuracy, kind 0 = fails a task,
    1 = feasible, 2 = on the front), the 4 points (5-seed mean and seeds), the smoothed accuracy surface over every
    network, failing ones included (as the top view, front_yang.top), on an n x n grid (null outside the networks'
    hull), and the RdYlGn lookup table."""
    import json
    from fig_front_l1 import load_l1
    from front_yang import surface
    d, z = (load_l1("fil"), None) if FRONT == "l1" else (load_front(), load_points())
    kind = np.where(d.pareto, 2, np.where(d.feasible, 1, 0))
    nets = [[round(a, 4), round(b, 4), round(c, 4), int(k)] for a, b, c, k in zip(d.x, d.y, d.z, kind)]
    pts = []
    for p in (POINTS if z is not None else ()):
        g = z[z.point == p]
        pts.append(dict(name=LABEL[p], col=COL[p], x=round(g.x.mean(), 4), y=round(g.y.mean(), 4),
                        z=round(g.z.mean(), 4), seeds=[[round(a, 4), round(b, 4), round(c, 4)]
                                                       for a, b, c in zip(g.x, g.y, g.z)]))
    xx, yy, zz = surface(d, n=n, everyone=True)          # failing networks included: the surface dips below 0.6
    grid = [[None if np.isnan(v) else round(float(v), 4) for v in row] for row in zz]
    out = dict(nets=nets, points=pts, xs=[round(v, 4) for v in xx[0]], ys=[round(v, 4) for v in yy[:, 0]],
               zz=grid, lut=[colors.to_hex(RDYLGN(i / 100)) for i in range(101)],
               counts=dict(n=len(d), feasible=int(d.feasible.sum()), front=int(d.pareto.sum())))
    (OUT / "front_data.js").write_text("window.FRONT_DATA = " + json.dumps(out, separators=(",", ":")) + ";\n",
                                       encoding="utf-8")
    print("->", OUT / "front_data.js", out["counts"], "x", d.x.min().round(2), d.x.max().round(2),
          "y", d.y.min().round(2), d.y.max().round(2), "z", d.z.min().round(2))


def l2l_data(run=None, point=None, seed=None):
    """Like-to-like on one network, as fig_like2like_schematic.py (E->E pairs, per-task profiles): the connected and
    the unconnected example pair (profiles, r), histograms of r for connected and unconnected pairs, and the ROC as a
    threshold on r sweeps from +1 to -1."""
    import json
    from fig_like2like_schematic import network, pick_pairs
    from fig_wiring_like2like import auc
    run, point, seed = (run or EXAMPLE[0]), (point or EXAMPLE[1]), (EXAMPLE[2] if seed is None else seed)
    tasks, X, S, C, E = network(run, point, seed)
    pc, pu = pick_pairs(S, C, X)
    off = ~np.eye(len(S), dtype=bool)
    r, c = S[off], C[off]
    bins = np.linspace(-1, 1, 41)
    hc = np.histogram(r[c], bins)[0] / c.sum()
    hu = np.histogram(r[~c], bins)[0] / (~c).sum()
    th = np.linspace(1, -1, 201)
    out = dict(
        pairs=[dict(a=[round(v, 3) for v in X[:, i]], b=[round(v, 3) for v in X[:, j]], r=round(float(S[i, j]), 2),
                    conn=bool(k == 0)) for k, (i, j) in enumerate((pc, pu))],
        bins=[round(v, 3) for v in bins], hc=[round(v, 5) for v in hc], hu=[round(v, 5) for v in hu],
        th=[round(v, 3) for v in th], tpr=[round(float((r[c] >= t).mean()), 4) for t in th],
        fpr=[round(float((r[~c] >= t).mean()), 4) for t in th], auc=round(float(auc(r, c)), 2),
        n_conn=int(c.sum()), n_unconn=int((~c).sum()), n_e=len(E), label=f"{LABEL.get(point, point)}, seed {seed}")
    (OUT / js_name("l2l_data.js")).write_text("window.L2L_DATA = " + json.dumps(out, separators=(",", ":")) + ";\n",
                                              encoding="utf-8")
    print("->", OUT / js_name("l2l_data.js"), f"AUC {out['auc']}, {out['n_conn']} connected / {out['n_unconn']} unconnected "
          f"E->E pairs, examples r = {out['pairs'][0]['r']}, {out['pairs'][1]['r']}")


def _pick_units(tv, idx, n):
    """n units of idx with distinct preferred tasks where possible: for each task in turn, the unit of idx whose
    normalized task variance peaks on that task and that has the largest variance there."""
    tv = tv[:, idx]
    pref, peak = tv.argmax(0), tv.max(0)
    chosen, order = [], np.argsort(-peak)
    for t in np.argsort(-tv.max(1)):                               # tasks, most strongly represented first
        cand = [u for u in order if pref[u] == t and u not in chosen]
        if cand:
            chosen.append(cand[0])
        if len(chosen) == n:
            break
    chosen += [u for u in order if u not in chosen][:n - len(chosen)]
    return [int(idx[u]) for u in chosen]


def trials_data(run="front", seed=0, eval_seed=1, n_e=16, n_i=4):
    """Task simulator (slide "Setup", trial_sim.js): one noise-free trial per task (the same trial for every point),
    run through the seed-0 network of each of the 4 points. Kept per point: the outputs and the rates of 16 E and 4 I
    neurons (80/20, chosen with distinct preferred tasks), each neuron scaled by its own max over all 20 trials;
    synapses among them (|W|/c > 0.01). Values as integers 0-100."""
    import contextlib
    import io
    import json
    import torch
    from cmc.task import generate_trials, rule_name
    from cmc.train_cog import eval_config_from, load_checkpoint, trial_to_tensors
    from fig_tv_ei_fanin import RUNS
    q = lambda a: np.clip(np.rint(np.asarray(a) * 100), 0, 100).astype(int).tolist()
    tasks, nets = None, {}
    runs = pd.read_csv(RUNS[run] / "runs.csv").set_index(["point", "seed"])
    for p in POINTS:
        with contextlib.redirect_stdout(io.StringIO()):
            model, config, ck = load_checkpoint(RUNS[run] / p / f"seed_{seed:02d}.pt")
        tasks = tasks or list(ck["active_tasks"])
        ne = model.n_e
        tv = np.asarray(ck["task_variance"], float)
        units = _pick_units(tv, np.arange(ne), n_e) + _pick_units(tv, np.arange(ne, tv.shape[1]), n_i)
        Wn = (np.abs(model.effective_w_rec().detach().numpy()) / model.ei_row_scale().detach().numpy()[:, None])
        W = Wn[np.ix_(units, units)]                                         # W[pre, post]
        rates, outs, trials = [], [], []
        with torch.no_grad():
            for rule in tasks:
                trial = generate_trials(rule, eval_config_from(config, eval_seed, easy_task=True), 1, noise_on=False)
                x, _, _, _ = trial_to_tensors(trial, "cpu")
                h, _, y = model.simulate(x, noise_level=0.0)
                rates.append(h[0][:, units].numpy())
                outs.append(y[0].numpy())
                trials.append(trial)
        top = np.max([r.max(0) for r in rates], axis=0)
        nets[p] = dict(label=LABEL[p], n_e=n_e, n_i=n_i,
                       pref=[rule_name[tasks[int(tv[:, u].argmax())]] for u in units],
                       syn=[[int(a), int(b)] for a, b in zip(*np.nonzero((W > 1e-2) & ~np.eye(len(units), dtype=bool)))],
                       rates=[q(r / np.maximum(top, 1e-9)) for r in rates], out=[q(o) for o in outs],
                       acc=[round(float(runs.loc[(p, seed), f"acc_{t}"]), 3) for t in tasks],
                       rate_cost=float(runs.loc[(p, seed), "metabolic_cost"]),
                       syn_cost=float(runs.loc[(p, seed), "wiring_cost"]),
                       kept=round(float(runs.loc[(p, seed), "conn_frac"]), 4))
    T = []
    for rule, tr in zip(tasks, trials):
        n = tr.config["n_eachring"]
        ep = {k: [int(a or 0), int(tr.tdim if b is None else b)] for k, (a, b) in tr.epochs.items()}
        loc = tr.y_loc[:, 0]
        T.append(dict(rule=rule, name=rule_name[rule], tdim=int(tr.tdim), epochs=ep,
                      fix=q(tr.x[:, 0, 0]), ring1=q(tr.x[:, 0, 1:1 + n]), ring2=q(tr.x[:, 0, 1 + n:1 + 2 * n]),
                      fix_target=q(tr.y[:, 0, 0] > 0.5), target=[round(float(v), 3) for v in loc]))
    out = dict(dt=int(trials[0].dt), tasks=T, points=list(POINTS), nets=nets)
    (OUT / "trial_data.js").write_text("window.TRIAL_DATA = " + json.dumps(out, separators=(",", ":")) + ";\n",
                                       encoding="utf-8")
    kb = (OUT / "trial_data.js").stat().st_size / 1e3
    print("->", OUT / "trial_data.js", f"{kb:.0f} kB; synapses shown:", {p: len(v["syn"]) for p, v in nets.items()})


def tv_data(run=None, point=None, seed=None, units=None, task_a="contextdm1", task_b="contextdm2",
            eval_seed=1, batch=64, n_a=6, n_b=4):
    """Task-variance explainer (slide "What is task variance?", tv_anim.js), two real E neurons of one network (the
    l2l example). Neuron 1 varies a lot across trials of task_a and not at all in task_b (same stimuli, other modality
    attended); neuron 2 is a broad one (varies in both, and in 9 of 20 tasks). Per shown trial: the two input rings
    averaged over the stimulus period (16 values each, 0-100), the response direction, each neuron's rate over time
    (0-100) and its mean rate after fixation (the trial's dot), both scaled to that neuron's max over the shown
    trials. Bars: each neuron's stored task variance over the 20 tasks (as on the like-to-like slide). Trials picked
    to spread neuron 1's response evenly. Same trials as activity_summary (eval seed 1, noise-free)."""
    import contextlib
    import io
    import json
    import torch
    from cmc.task import generate_trials, rule_name
    from cmc.train_cog import eval_config_from, load_checkpoint, trial_to_tensors
    from fig_tv_ei_fanin import RUNS
    run, point, seed = (run or EXAMPLE[0]), (point or EXAMPLE[1]), (EXAMPLE[2] if seed is None else seed)
    units = units or EXAMPLE[3]
    with contextlib.redirect_stdout(io.StringIO()):
        model, config, ck = load_checkpoint(RUNS[run] / point / f"seed_{seed:02d}.pt")
    tasks = list(ck["active_tasks"])
    tv = np.asarray(ck["task_variance"], float)
    units = list(units)
    out = dict(tasks=[rule_name[t] for t in tasks], units=units, tv=[[float(v) for v in tv[:, u]] for u in units],
               demo=[])
    raw = []
    for rule, n_show in ((task_a, n_a), (task_b, n_b)):
        trial = generate_trials(rule, eval_config_from(config, eval_seed, easy_task=True), batch, noise_on=False)
        x, _, _, _ = trial_to_tensors(trial, "cpu")
        with torch.no_grad():
            h, _, _ = model.simulate(x, noise_level=0.0)
        r = h[:, :, units].numpy()                                            # (B, T, 2)
        s0 = trial.epochs["fix1"][1]
        resp = r[:, s0:].mean(1)                                              # (B, 2)
        pick = []                                                             # neuron 1's responses evenly spread
        for v in np.linspace(resp[:, 0].min(), resp[:, 0].max(), n_show):
            pick.append(min((b for b in range(batch) if b not in pick), key=lambda b: abs(resp[b, 0] - v)))
        pick = np.array(pick)[np.random.RandomState(3).permutation(n_show)]
        raw.append((rule, trial, r, resp, pick))
    top = np.max([r[pick].max((0, 1)) for _, _, r, _, pick in raw], 0)      # per neuron
    q = lambda a: np.clip(np.rint(np.asarray(a) * 100), 0, 100).astype(int).tolist()
    for rule, trial, r, resp, pick in raw:
        st, n = trial.epochs["stim1"], trial.config["n_eachring"]
        ring = lambda k, b: trial.x[st[0]:st[1], b, 1 + k * n:1 + (k + 1) * n].mean(0)
        rmax = max(trial.x[st[0]:st[1], :, 1:1 + 2 * n].mean(0).max(), 1e-9)
        out["demo"].append(dict(
            rule=rule, name=rule_name[rule], task_index=tasks.index(rule), tdim=int(trial.tdim),
            epochs={k: [int(a or 0), int(trial.tdim if b is None else b)] for k, (a, b) in trial.epochs.items()},
            trials=[dict(ring1=q(ring(0, b) / rmax), ring2=q(ring(1, b) / rmax), target=round(float(trial.y_loc[-1, b]), 3),
                         rate=[q(r[b, :, j] / max(top[j], 1e-9)) for j in range(2)],
                         resp=[round(float(resp[b, j] / max(top[j], 1e-9)), 4) for j in range(2)]) for b in pick]))
    (OUT / js_name("tv_data.js")).write_text("window.TV_DATA = " + json.dumps(out, separators=(",", ":")) + ";\n",
                                             encoding="utf-8")
    print("->", OUT / js_name("tv_data.js"), f"{(OUT / js_name('tv_data.js')).stat().st_size / 1e3:.0f} kB;",
          {d["name"]: [t["resp"] for t in d["trials"]] for d in out["demo"]})


def lesion_data(front=None, point=None, seed=None, task="dmsgo", eval_seed=1, batch=64, n_show=6, n_neur=3):
    """Lesion explainer (slide "Lesions: ...", lesion_anim.js), one real network. front "l1": a network of the L1 front
    (default f42 seed 1: median rate and synaptic cost of the front, typical unit AUC), matrices from front_all.py part
    lesion (results/cache/front_all_l1/l1front/<point>_s<seed>_lesion.json, les_E10_D / les_E10_R), groups rebuilt as
    there (top 10 E by the checkpoint's raw task variance per task). front "l2": the old front4 network (point
    "firing", seed 0, lesion_taskgroups.py caches). E groups of m = 10 (5% of E), mean-clamped. D[a, b] = max(0,
    accuracy drop on task b with task a's group clamped), the same for the 20 random groups; each neuron's task variance
    (dot sizes); each task's functional units (lesion_components.COMPONENTS) and the unit-sharing summary (mean loss on
    the pairs sharing >= 1 unit / none, raw and beyond random, and the AUC of lesion_components.py). Plus, for the demo
    task, n_neur group neurons' rates on n_show trials and their trial average (eval seed 1, noise-free), each scaled
    to its own max, 0-100."""
    import contextlib
    import io
    import json
    import torch
    from cmc.task import generate_trials, rule_name
    from cmc.train_cog import eval_config_from, load_checkpoint, trial_to_tensors
    from lesion_components import COMPONENTS, UNITS, scores, shared
    from lesion_taskgroups import FAMILY, family_scores, path
    # front66 (default since 2026-12-16): g2_21 seed 4, the analogue of f42 seed 1 (the point nearest the median rate
    # and synaptic cost of the front, every seed feasible; seed 4 has the median unit AUC of the front, 0.70)
    front = front or ("l2" if FRONT == "l2" else ANALYSIS)
    point = point or {"l1": "f42", "f66": "g2_21", "l2": "firing"}[front]
    seed = {"l1": 1, "f66": 4, "l2": 0}[front] if seed is None else seed
    if front in ("l1", "f66"):
        run = {"l1": ("l1front", "runs/moo_zoom/dale_all_l1front_fanin_150k_yang_3seed"),
               "f66": ("front66", "runs/moo_zoom/dale_all_front66_ratel1_fanin_150k_yang_seeds0to4")}[front]
        ckpt = REPO / run[1] / point / f"seed_{seed:02d}.pt"
        with contextlib.redirect_stdout(io.StringIO()):
            model, config, ck = load_checkpoint(ckpt)
        tasks = list(ck["active_tasks"])
        L = json.loads((REPO / CACHES[front] / run[0] / f"{point}_s{seed}_lesion.json").read_text())
        tv = np.asarray(ck["task_variance"], float)
        v = dict(tasks=tasks, d_mean=np.array(L["les_E10_D"]), r_mean=np.array(L["les_E10_R"]), tv=tv,
                 groups=[np.argsort(-tv[a, :model.n_e])[:10] for a in range(len(tasks))])
        label = f"{'L1 front' if front == 'l1' else 'front66'}, point {point}, seed {seed}"
    else:
        from fig_tv_ei_fanin import RUNS
        v = dict(np.load(path(point, seed), allow_pickle=True))
        t = v["tasks"].item() if v["tasks"].ndim == 0 else list(v["tasks"])
        tasks = json.loads(t) if isinstance(t, str) else list(t)
        v["tasks"] = tasks
        with contextlib.redirect_stdout(io.StringIO()):
            model, config, ck = load_checkpoint(RUNS["front"] / point / f"seed_{seed:02d}.pt")
        label = LABEL[point]
    fam_names = list(FAMILY)
    fam = np.array([fam_names.index(next(f for f, ts in FAMILY.items() if r in ts)) for r in tasks])
    sc = family_scores(v, "mean")
    D, Rd = np.clip(-v["d_mean"], 0, None), np.clip(-v["r_mean"], 0, None)
    S, only = shared(tasks, COMPONENTS)
    us = scores(D - Rd.mean(0)[None, :], S, only, tasks, fam)                 # beyond random, as lesion_components.py
    off = ~np.eye(len(tasks), dtype=bool)
    a = tasks.index(task)
    trial = generate_trials(task, eval_config_from(config, eval_seed, easy_task=True), batch, noise_on=False)
    x, _, _, _ = trial_to_tensors(trial, "cpu")
    with torch.no_grad():
        h, _, _ = model.simulate(x, noise_level=0.0)
    group = [int(u) for u in v["groups"][a]]
    neur = sorted(group, key=lambda u: -v["tv"][a, u])[:n_neur]
    r = h.numpy()[:, :, neur]                                                 # (B, T, n)
    q = lambda z: np.clip(np.rint(np.asarray(z) * 100), 0, 100).astype(int).tolist()
    traces = []
    for j in range(len(neur)):                       # per neuron: trials spread evenly over its own response range
        show = np.argsort(r[:, trial.epochs["fix1"][1]:, j].mean(1))[np.linspace(0, batch - 1, n_show).round().astype(int)]
        top = max(r[:, :, j].max(), 1e-9)
        traces.append(dict(trials=[q(r[b, :, j] / top) for b in show], mean=q(r[:, :, j].mean(0) / top)))
    out = dict(tasks=[rule_name[t] for t in tasks], family=fam.tolist(), families=fam_names, n_e=int(model.n_e),
               n=int(model.n_rnn), m=len(group), demo=a, groups=[[int(u) for u in g] for g in v["groups"]],
               tv=[round(float(z), 5) for z in v["tv"][a]], D=np.round(D, 3).tolist(), R=np.round(Rd, 3).tolist(),
               ratio=round(float(sc["ratio"]), 2), own=round(float(sc["own"]), 3), same=round(float(sc["same"]), 3),
               other=round(float(sc["other"]), 3), rand=round(float(sc["rand"]), 3),
               units=[sorted(COMPONENTS[t], key=UNITS.index) for t in tasks], unit_names=UNITS, S=S.tolist(),
               on_raw=round(float(D[off & (S > 0)].mean()), 4), off_raw=round(float(D[off & (S == 0)].mean()), 4),
               on=round(float(us["on"]), 4), off=round(float(us["off"]), 4), auc=round(float(us["auc"]), 3),
               traces=traces, epochs={k: [int(e0 or 0), int(trial.tdim if e1 is None else e1)]
                                      for k, (e0, e1) in trial.epochs.items()},
               label=label, seed=seed, dt=int(config["dt"]))
    name = "lesion_data_f66.js" if front == "f66" else "lesion_data.js"
    (OUT / name).write_text("window.LESION_DATA = " + json.dumps(out, separators=(",", ":")) + ";\n", encoding="utf-8")
    print("->", OUT / name, f"{(OUT / name).stat().st_size / 1e3:.0f} kB; {label}; units: on "
          f"{out['on_raw']} (beyond random {out['on']}), off {out['off_raw']} ({out['off']}), auc {out['auc']}, random "
          f"{out['rand']}; family ratio {out['ratio']}; demo row", np.round(D[a], 2).tolist())


def lesion_front_data():
    """Hover-a-point lesion matrices (slide "Lesion matrices across the front", lesion_front_anim.js): for every one of
    the 98 front points (metrics_points.csv), the 20 x 20 accuracy loss matrices of the E groups of 10 and the I groups
    of 2 (front_all.py part lesion, mean-clamped), mean over its seeds of max(0, -change), in tenths of a % point; its
    costs and family specificity. Task order = lesion_taskgroups.FAMILY (the caches' order). FRONT: the 98 L2 points
    or the 70 L1 points (results/cache/front_all_l1)."""
    import json
    from cmc.task import rule_name
    from lesion_taskgroups import FAMILY
    tasks = [t for ts in FAMILY.values() for t in ts]
    cache = REPO / CACHES[ANALYSIS]
    p = pd.read_csv(cache / "metrics_points.csv")
    named = {("front4", k): LABEL[k] for k in ("control", "firing", "wiring", "both")} if ANALYSIS == "l2" else {}
    pts = []
    for r in p.itertuples():
        files = sorted((cache / r.run).glob(f"{r.point}_s*_lesion.json"))
        L = [json.loads(f.read_text()) for f in files]
        mat = {k: np.rint(1000 * np.mean([np.clip(-np.array(d[f"les_{k}_D"]), 0, None) for d in L], 0)).astype(int)
               for k in ("E10", "I2")}
        # specific: loss beyond random = loss with the task's group - mean loss with the random groups, per tested task
        spec = {k: np.rint(1000 * np.mean([np.clip(-np.array(d[f"les_{k}_D"]), 0, None)
                                            - np.clip(-np.array(d[f"les_{k}_R"]), 0, None).mean(0)[None, :] for d in L], 0)
                           ).astype(int) for k in ("E10", "I2")}
        pts.append(dict(x=round(float(np.log10(r.metabolic_cost)), 4), y=round(float(np.log10(r.wiring_cost)), 4),
                        n=len(L), name=named.get((r.run, r.point), "control: no costs" if r.point == "control" else ""),
                        key=named.get((r.run, r.point), r.point),
                        fE=round(float(r.les_E10_fam), 2), fI=round(float(r.les_I2_fam), 2),
                        E=mat["E10"].ravel().tolist(), I=mat["I2"].ravel().tolist(),
                        Es=spec["E10"].ravel().tolist(), Is=spec["I2"].ravel().tolist()))
    fams = [[name, len(ts)] for name, ts in FAMILY.items()]
    axes = AXES[ANALYSIS]
    from lesion_components import COMPONENTS, UNITS, shared                   # functional units, as slide 42
    S, _ = shared(tasks, COMPONENTS)
    out = dict(tasks=[rule_name[t] for t in tasks], families=fams, points=pts,
               units=[sorted(COMPONENTS[t], key=UNITS.index) for t in tasks], unit_names=UNITS, S=S.tolist(), **axes)
    name = js_name("lesion_front_data.js")
    (OUT / name).write_text("window.LESION_FRONT = " + json.dumps(out, separators=(",", ":")) + ";\n", encoding="utf-8")
    print("->", OUT / name, f"{(OUT / name).stat().st_size / 1e3:.0f} kB,",
          len(pts), "points, seeds per point", sorted({q['n'] for q in pts}))


def l2l_front_data(npz="l2l_hist.npz", keys=("hist", "n", "auc"), var="L2L_FRONT", name="l2l_front_data.js", extra=None,
                   fields=()):
    """Hover-a-point like-to-like histograms (slide "Like-to-like histograms across the front", l2l_front_anim.js): for
    every front point (FRONT: the 98 L2 points or the 70 L1 points), per type E->E, E->I, I->E, I->I the histogram of profile similarity r for
    connected and unconnected pairs (results/cache/front_all/l2l_hist.npz, from l2l_hist_front.py; definitions as
    front_all.py part l2l), each a fraction of its pairs, mean over the point's seeds, in units of 1e-4; mean AUC and
    the mean fraction of pairs connected. Other histograms of the same layout (hebb_front_data) via npz / keys / var /
    name; `extra` is merged into the output (x label, map colour range); `fields`: connection types whose mean-AUC map
    gets an interpolated colour field (front_field) as field<type>."""
    import json
    cache = REPO / CACHES[ANALYSIS]
    z = np.load(cache / npz)
    kh, kn, ka = keys
    key = [f"{r}/{p}" for r, p in zip(z["run"], z["point"])]
    p = pd.read_csv(cache / "metrics_points.csv")
    named = {("front4", k): LABEL[k] for k in ("control", "firing", "wiring", "both")} if ANALYSIS == "l2" else {}
    quads = [str(q) for q in z["quads"]]
    pts = []
    for r in p.itertuples():
        m = np.array([k == f"{r.run}/{r.point}" for k in key])
        H, N, A = z[kh][m], z[kn][m], z[ka][m]               # (seeds, 4, 2, 40), (seeds, 4, 2), (seeds, 4)
        frac = N[:, :, 0] / np.maximum(N.sum(2), 1)
        pt = dict(x=round(float(np.log10(r.metabolic_cost)), 4), y=round(float(np.log10(r.wiring_cost)), 4),
                  n=int(m.sum()), name=named.get((r.run, r.point), ""))
        for k, q in enumerate(quads):
            pt[q] = dict(c=np.rint(1e4 * H[:, k, 0].mean(0)).astype(int).tolist(),
                         u=np.rint(1e4 * H[:, k, 1].mean(0)).astype(int).tolist(),
                         auc=round(float(np.nanmean(A[:, k])), 3), p=round(float(100 * frac[:, k].mean()), 1))
        pts.append(pt)
    axes = AXES[ANALYSIS]
    out = dict(bins=[round(float(v), 3) for v in z["bins"]], quads=quads, points=pts, **axes, **(extra or {}))
    for q in fields:
        out[f"field{q}"] = front_field([t["x"] for t in pts], [t["y"] for t in pts], [t[q]["auc"] for t in pts])
    name = js_name(name)
    (OUT / name).write_text(f"window.{var} = " + json.dumps(out, separators=(",", ":")) + ";\n", encoding="utf-8")
    print("->", OUT / name, f"{(OUT / name).stat().st_size / 1e3:.0f} kB,", len(pts),
          "points, seeds per point", sorted({q['n'] for q in pts}))


def hebb_front_data():
    """Hover-a-point activity-correlation histograms (slide "Fire together, wire together across the front",
    l2l_front_anim.js with data-front HEBB_FRONT): as l2l_front_data, but the correlation of two neurons' activity within a
    task (sig_within of front_all.py part hebb, mean over tasks) for connected and unconnected pairs, from
    <cache>/hebb_hist.npz (results/scripts/compute/hebb_hist_front.py)."""
    l2l_front_data("hebb_hist.npz", ("hist_sig_within", "n_sig_within", "auc_sig_within"), "HEBB_FRONT",
                   "hebb_front_data.js", dict(xlab="activity correlation within a task", amin=0.0, amax=1.0,
                        aticks=[0, 0.25, 0.5, 0.75, 1]), fields=("EE", "IE"))     # as hebb_front_map.py


def dist_front_data():
    """Hover-a-point rate and synaptic-weight histograms (slide "Rates and synaptic weights across the front",
    dist_front_anim.js): for every front point (FRONT), from <cache>/dist_hist.npz (results/scripts/compute/dist_hist_front.py),
    the point's seeds pooled: E and I mean-rate histograms (fraction of the population's neurons, bin 0 = below 10^-3)
    and the kept-weight histogram per type (fraction of the kept synapses of that type), in units of 1e-4; mean kept
    synapses per network and their share of the possible ones; mean Gini of the E and I rates; mean Gini of the rates of
    all neurons (gR) and of the kept |W|/c of all synapses (gW), E/I pooled, from <cache>/dist_gini.npz
    (dist_hist_front.py --gini, exact per network); fieldR / fieldW: their interpolated colour fields (front_field)."""
    import json
    cache = REPO / CACHES[ANALYSIS]
    z = np.load(cache / "dist_hist.npz")
    key = np.array([f"{r}/{p}" for r, p in zip(z["run"], z["point"])])
    zg = np.load(cache / "dist_gini.npz")
    gkey = np.array([f"{r}/{p}" for r, p in zip(zg["run"], zg["point"])])
    quads = [str(q) for q in z["quads"]]
    p = pd.read_csv(cache / "metrics_points.csv")
    n_e, n_i = 204, 52
    possible = {"EE": n_e * (n_e - 1), "EI": n_e * n_i, "IE": n_i * n_e, "II": n_i * (n_i - 1)}
    frac = lambda c: np.rint(1e4 * c / max(c.sum(), 1)).astype(int).tolist()
    pts = []
    for r in p.itertuples():
        m = key == f"{r.run}/{r.point}"
        R, W, N, G = z["rate"][m].sum(0), z["w"][m].sum(0), z["n_syn"][m], z["gini"][m]
        pt = dict(x=round(float(np.log10(r.metabolic_cost)), 4), y=round(float(np.log10(r.wiring_cost)), 4),
                  n=int(m.sum()), name="Control" if r.point == "control" else "",
                  rE=frac(R[0]), rI=frac(R[1]), gE=round(float(G[:, 0].mean()), 3), gI=round(float(G[:, 1].mean()), 3))
        g = gkey == f"{r.run}/{r.point}"
        pt.update(gR=round(float(np.nanmean(zg["gini_rate"][g])), 3), gW=round(float(np.nanmean(zg["gini_w"][g])), 3))
        for k, q in enumerate(quads):
            pt[q] = dict(h=frac(W[k]), n=round(float(N[:, k].mean()), 1), p=round(float(100 * N[:, k].mean() / possible[q]), 2))
        pts.append(pt)
    axes = AXES[ANALYSIS]
    out = dict(rate_bins=[float(v) for v in z["rate_bins"]], w_bins=[float(v) for v in z["w_bins"]], quads=quads,
               points=pts, **axes)
    for k in ("gR", "gW"):                       # interpolated colour field behind each map (front_field)
        out["field" + k[1]] = front_field([t["x"] for t in pts], [t["y"] for t in pts], [t[k] for t in pts])
    name = js_name("dist_front_data.js")
    (OUT / name).write_text("window.DIST_FRONT = " + json.dumps(out, separators=(",", ":")) + ";\n", encoding="utf-8")
    print("->", OUT / name, f"{(OUT / name).stat().st_size / 1e3:.0f} kB,", len(pts),
          "points, seeds per point", sorted({q['n'] for q in pts}))


def k50_data(point=None, seed=0, show=("memory", "decision")):
    """k50 explainer (k50_anim.js, slide "Smallest group that breaks one computation"), from the k50 run
    (results/scripts/compute/lesion_components_k50.py, results/cache/front_all_l1/l1front/<point>_s<seed>_components.npz;
    lesion_masks_REPORT.md section 10). Demo network L1 front f63 seed 0 (tight rate budget). Per shown computation C:
    the with-tasks, the clamp order (active neurons by optimised gate, the lambda shown) and the held-out accuracy of all
    20 tasks at each k of the sweep. memory: the lambda that gave k50 (k50 = 7), sweep up to k50; decision (not
    separable): the lambda whose with-tasks reach half their margin first, sweep up to that k. Summary: seed 0 of the 69
    budgeted points, per C how many are separable and the median k50 of those."""
    import json
    from cmc.task import rule_name
    # front66 (ANALYSIS "f66", since 2026-12-16): g3_35 seed 0, the analogue of f63 (rate budget 0.011, synaptic budget
    # 0.024, min task accuracy 0.97, 202 active; memory k50 = 9); summary over seed 0 of its 66 budgeted points
    D = REPO / CACHES[ANALYSIS] / {"l1": "l1front", "f66": "front66"}[ANALYSIS]
    point = point or {"l1": "f63", "f66": "g3_35"}[ANALYSIS]
    z = np.load(D / f"{point}_s{seed}_components.npz")
    tasks, kg, units, comps = list(z["tasks"]), z["k_grid"], z["units"], list(z["comps"])
    acc0, chance, margin = z["acc0"], z["chance"], z["margin"]
    out = dict(tasks=[rule_name[t] for t in tasks], n_e=int(z["n_e"]), units=units.tolist(),
               acc0=[round(float(v), 4) for v in acc0], chance=[round(float(v), 4) for v in chance], comps=[])
    for c in show:
        ci = comps.index(c)
        W = [tasks.index(t) for t in str(z["with_tasks"][ci]).split(",")]
        O = [tasks.index(t) for t in str(z["without_tasks"][ci]).split(",")]
        def crit(l, k):
            a = z["sweep_acc"][l, ci, k]
            return (float(np.mean(np.minimum((acc0[W] - a[W]) / margin[W], 1))), float(np.max(acc0[O] - a[O])))
        if np.isfinite(z["k50"][ci]):
            lam = int(z["k50_lam"][ci]); kmax = int(z["k50"][ci])
        else:                                       # the lambda that reaches half the margin first (ignoring the others)
            best = []
            for l in range(len(z["lams"])):
                ok = [k for k in range(len(kg)) if not np.isnan(z["sweep_acc"][l, ci, k, 0]) and crit(l, k)[0] >= 0.5]
                best.append(kg[ok[0]] if ok else 10 ** 9)
            lam = int(np.argmin(best)); kmax = int(min(best))
        ks = [k for k in range(len(kg)) if kg[k] <= kmax]
        order = units[np.argsort(-z["gate_score"][lam, ci])][:kmax]
        out["comps"].append(dict(name=c, with_=W, k50=None if not np.isfinite(z["k50"][ci]) else int(z["k50"][ci]),
                                 order=order.tolist(), ks=[int(kg[k]) for k in ks],
                                 acc=[[round(float(v), 4) for v in z["sweep_acc"][lam, ci, k]] for k in ks],
                                 n_with=len(W)))
    summ = {c: [] for c in comps}
    for f in sorted(D.glob("*_s0_components.npz")):
        if f.name.startswith("control"):
            continue
        q = np.load(f)
        for c, v in zip(q["comps"], q["k50"]):
            summ[str(c)].append(float(v))
    out["summary"] = [dict(name=c, n=len(v), sep=int(np.isfinite(v).sum()),
                           med=(float(np.median([x for x in v if np.isfinite(x)])) if np.isfinite(v).any() else None))
                      for c, v in summ.items()]
    (OUT / js_name("k50_data.js")).write_text("window.K50_DATA = " + json.dumps(out, separators=(",", ":")) + ";\n",
                                              encoding="utf-8")
    print("->", OUT / js_name("k50_data.js"), [(c["name"], c["k50"], c["ks"][-1]) for c in out["comps"]],
          [(s["name"], s["sep"], s["n"], s["med"]) for s in out["summary"]])


def main():
    only = sys.argv[1:]
    if only:
        for name in only:
            {"nsga": nsga_data, "front": front_data, "l2l": l2l_data, "trials": trials_data, "tv": tv_data, "lesion": lesion_data,
             "lesion_front": lesion_front_data, "l2l_front": l2l_front_data, "dist_front": dist_front_data,
             "hebb_front": hebb_front_data, "k50": k50_data}[name]()
        return
    from plotly.offline import get_plotlyjs
    OUT.mkdir(exist_ok=True)
    (OUT / "plotly.min.js").write_text(get_plotlyjs(), encoding="utf-8")
    for old in ("front3d.html", "front_top.html"):
        (OUT / old).unlink(missing_ok=True)
    d, z = load_front(), load_points()
    front3d(d, z)
    auc_table()
    nsga_data()
    front_data()
    l2l_data()


if __name__ == "__main__":
    main()
