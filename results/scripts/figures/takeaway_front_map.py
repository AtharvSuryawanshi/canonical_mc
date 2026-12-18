"""Takeaway figures of the deck (slides "Takeaways: what each budget does, and where" and "What the front tells us, and
what it does not"), front66, from the caches only: nothing is retrained or re-simulated.

Per budget point (66 front points, 5 seeds each; the unconstrained network, 3 seeds) the properties shown on the main
slides, computed exactly as their own scripts do (the loaders are imported, so the numbers are the same):
  function (rate side)   fraction of E active at a moment (popsparse, as slide "synapses kept and neurons active"),
                         tasks per E neuron (normalized task variance > 0.5; metrics_points tasks_E), E clusters at a
                         fixed number of neurons (neff_front_map: silhouette x effective number, "crisp"), lesion
                         damage kept in the family (lesion_family_front_map: specific loss, rest of the family - other
                         families, E groups of 10), memory group size (k50_memory_front_map: mean log10 k50 over the
                         feasible separable seeds)
  wiring (synaptic side) shared task profiles (l2l AUC, mean of the four types), E->E co-firing (hebb AUC within task),
                         weighted E<->E and I<->I reciprocity and the 111D E triad vs the degree-preserving null
                         (motif9_front_map / triads_front_map rules: ratio clipped 0.1-10, geometric mean over seeds,
                         "too few" if observed and expected counted < 5), single-neuron necessity (median single-lesion
                         damage per active E neuron, lesion_fingerprint_redundancy)
  inhibition             E<->I reciprocity and feedforward inhibition (weighted, degree-preserving null; low = avoided),
                         I->E opposition (1 - hebb AUC)
  both / edge            E neurons used in any task (total task variance > 1% of the max), worst-task accuracy, feasible seeds

Direction of each property on the front (the "which budget" plot): ranks of the value regressed on the ranks of
log10 rate cost and log10 synaptic cost (standardised), over the 66 front points; the coefficient vector, oriented to
tighter budgets, gives an angle: 0 deg = grows as the rate budget tightens, 90 deg = as the synaptic budget tightens,
45 deg = both, 135+ deg = tighter synaptic but looser rate. Interval: 2.5-97.5% of 2000 bootstrap resamples of the
points. Also printed: Spearman rho and partial rho (rank residuals, the other cost held fixed; the two costs are
anti-correlated along the front, rho -0.43) and medians per third of each cost.

Map regions: per group, the mean percentile rank of its properties (each property oriented so that high = the effect;
NaN where a point has too few motifs), a thin-plate fit over the 66 front points (as front_map_style.front_panel) and
the region where the fit is above the group's upper third over the points. Edge: points where at most 2 of the 5 seeds do
every task (x) or 3-4 of 5 (open ring).

    CMC_FRONT=f66 python results/scripts/figures/takeaway_front_map.py          -> assets/takeaway_map_L{0..5}_f66.svg,
                                                                           assets/takeaway_dirs_f66.svg,
                                                                           results/cache/front_all_f66/takeaway_summary.txt
    CMC_FRONT=f66 CMC_THEME=dark python results/scripts/figures/takeaway_front_map.py   -> the _dark twins
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import contextlib
import io
import os
import sys
from pathlib import Path

os.environ.setdefault("CMC_FRONT", "f66")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt                                              # noqa: E402
import numpy as np                                                           # noqa: E402
import pandas as pd                                                          # noqa: E402
from matplotlib.patches import PathPatch                                     # noqa: E402
from scipy.interpolate import RBFInterpolator                                # noqa: E402
from scipy.spatial import Delaunay                                           # noqa: E402
from scipy.stats import rankdata, spearmanr                                  # noqa: E402

import k50_memory_front_map as km                                            # noqa: E402
import lesion_family_front_map as lf                                         # noqa: E402
import lesion_fingerprint_redundancy as fr                                   # noqa: E402
import neff_front_map as nf                                                  # noqa: E402
from front_map_style import CACHE, FRONT, RUN, XLIM, YLIM                    # noqa: E402
from talk_style import DARK, I_COL, cost_arrows, save                        # noqa: E402

assert FRONT == "f66", "takeaway figures are for front66 (CMC_FRONT=f66)"
COL = {"rate": "#e8890c", "syn": "#2ca02c", "inh": I_COL, "both": "#4a4a4a"}  # deck --les, --both, --I (talk_style PARTNER)
CLIP, MIN_N = (0.1, 10.0), 5.0

# (key, label, group, sign): sign +1 = higher value is the effect
EFFECTS = [
    ("frac_t_E", "fewer E neurons active at a moment", "rate", -1),
    ("spec_E", "E neurons take part in fewer tasks", "rate", -1),
    ("crisp_E", "more, crisper E clusters", "rate", +1),
    ("E10_diff", "lesion damage stays in the family", "rate", +1),
    ("lk", "memory in fewer neurons", "rate", -1),
    ("l2l_mean", "connected neurons share task profiles", "syn", +1),
    ("cofire_EE", "connected E neurons co-fire", "syn", +1),
    ("ee_recip", "reciprocal E↔E pairs", "syn", +1),
    ("ii_recip", "reciprocal I↔I pairs", "syn", +1),
    ("t111D", "E triads with a reciprocal pair (111D)", "syn", +1),
    ("med_E", "single E neurons become necessary", "syn", +1),
    ("ei_recip", "E↔I reciprocal pairs avoided", "inh", -1),
    ("ffi", "feedforward inhibition avoided", "inh", -1),
    ("oppose_IE", "I synapses join opposing neurons", "inh", +1),
    ("n_act_E", "fewer E neurons used in any task", "both", -1),
    ("min_acc", "lower worst-task accuracy", "both", -1),
]
LAYERS = ("rate", "syn", "inh")


def lg(v):
    return np.log10(np.clip(v, *CLIP))


def table():
    """One row per budget point (66 + unconstrained) with every property of EFFECTS, as the deck's own scripts."""
    with contextlib.redirect_stdout(io.StringIO()):
        mp = pd.read_csv(CACHE / "metrics_points.csv")
        p = mp[["run", "point", "metabolic_cost", "wiring_cost", "min_task_acc", "feasible", "n_active_E", "tasks_E",
                "auc_EE", "auc_EI", "auc_IE", "auc_II", "auc_sig_within_EE", "auc_sig_within_IE",
                "frac_active_t_E"]].copy()
        p["frac_t_E"] = p.frac_active_t_E
        p["l2l_mean"] = p[["auc_EE", "auc_EI", "auc_IE", "auc_II"]].mean(axis=1)
        p["spec_E"], p["cofire_EE"], p["oppose_IE"] = p.tasks_E, p.auc_sig_within_EE, 1 - p.auc_sig_within_IE
        p["n_act_E"], p["min_acc"] = p.n_active_E, p.min_task_acc
        m = pd.read_csv(CACHE / "metrics.csv")
        mc = pd.DataFrame({"run": m.run, "point": m.point, "seed": m.seed})
        for k in ("ee_recip", "ii_recip", "ei_recip", "ffi"):
            mc[k] = lg(m[f"m9d_weighted_{k}"])
            mc[f"n_{k}"] = np.maximum(m[f"m9d_count_{k}_null"], m[f"m9d_count_{k}_obs"])
        t = pd.read_csv(CACHE / "triads_dense.csv")
        o, n = t["weighted_111D_obs"], t["weighted_111D_null"]
        r = (o / n.where(n > 0)).fillna(pd.Series(np.where(o > 0, 10.0, 0.1), index=t.index))
        t = pd.DataFrame({"run": t.run, "point": t.point, "seed": t.seed, "t111D": lg(r),
                          "n_t111D": np.maximum(t["count_111D_obs"], t["count_111D_null"])})
        mc = mc.merge(t, on=["run", "point", "seed"], how="left")
        g = mc.groupby(["run", "point"]).mean(numeric_only=True).reset_index().drop(columns="seed")
        for k in ("ee_recip", "ii_recip", "ei_recip", "ffi", "t111D"):          # too few to tell: out
            g.loc[g[f"n_{k}"] < MIN_N, k] = np.nan
        p = p.merge(g, on=["run", "point"], how="left")
        q = lf.points(lf.per_network())[["run", "point", "E10_diff"]]
        p = p.merge(q, on=["run", "point"], how="left")
        k = km.points(km.networks()).reset_index()[["point", "lk", "n_act", "frac_sep"]]
        p = p.merge(k, on="point", how="left")
        rd = fr.per_network().groupby(["run", "point"]).mean(numeric_only=True).reset_index()[["run", "point", "med_E"]]
        p = p.merge(rd, on=["run", "point"], how="left")
        p = p.merge(nf.table()[["run", "point", "crisp_E", "neff_E"]], on=["run", "point"], how="left")
    p["x"], p["y"] = np.log10(p.metabolic_cost), np.log10(p.wiring_cost)
    p["unc"] = p.point == "control"
    return p


def _res(a, b):
    ra, rb = rankdata(a), rankdata(b)
    B = np.c_[np.ones(len(rb)), rb]
    return ra - B @ np.linalg.lstsq(B, ra, rcond=None)[0]


def partial(v, a, b):
    return np.corrcoef(_res(v, b), _res(a, b))[0, 1]


def direction(v, x, y):
    """Angle (deg) of the direction of growth on the front, 0 = tighter rate, 90 = tighter synaptic; and R^2."""
    z = lambda a: (rankdata(a) - rankdata(a).mean()) / rankdata(a).std()
    Z = np.c_[np.ones(len(v)), z(x), z(y)]
    rv = z(v)
    b = np.linalg.lstsq(Z, rv, rcond=None)[0]
    r2 = 1 - ((rv - Z @ b) ** 2).sum() / (rv ** 2).sum()
    return np.degrees(np.arctan2(-b[2], -b[1])), r2


def effects(p):
    f = p[~p.unc]
    rows = []
    rng = np.random.default_rng(0)
    for key, lab, grp, sign in EFFECTS:
        v = sign * f[key].to_numpy(float)
        ok = np.isfinite(v)
        if key == "lk":                                   # as the memory slide: > 180 active neurons (else n limits k50)
            ok &= (f.n_act > km.MIN_ACTIVE).to_numpy()
        v, x, y = v[ok], f.x.to_numpy()[ok], f.y.to_numpy()[ok]
        ang, r2 = direction(v, x, y)
        boot = []
        for _ in range(2000):
            i = rng.integers(0, len(v), len(v))
            if np.ptp(v[i]) > 0:
                boot.append(direction(v[i], x[i], y[i])[0])
        boot = np.unwrap(np.radians(np.r_[ang, boot]))
        lo, hi = np.degrees(np.quantile(boot[1:], [0.025, 0.975]))
        rows.append(dict(key=key, label=lab, group=grp, n=len(v), angle=ang, lo=lo, hi=hi, r2=r2,
                         rho_rate=spearmanr(v, x)[0], prt_rate=partial(v, x, y),
                         rho_syn=spearmanr(v, y)[0], prt_syn=partial(v, y, x)))
    return pd.DataFrame(rows)


def thirds(p, key):
    f = p[~p.unc]
    tx, ty = f.x.quantile([1 / 3, 2 / 3]).to_numpy(), f.y.quantile([1 / 3, 2 / 3]).to_numpy()
    rt = np.where(f.x <= tx[0], "rate tight", np.where(f.x >= tx[1], "rate loose", "rate mid"))
    st = np.where(f.y <= ty[0], "syn tight", np.where(f.y >= ty[1], "syn loose", "syn mid"))
    t = pd.DataFrame({"rt": rt, "st": st, "v": f[key].to_numpy()}).pivot_table(index="st", columns="rt", values="v",
                                                                               aggfunc="median")
    return t.reindex(index=["syn loose", "syn mid", "syn tight"], columns=["rate tight", "rate mid", "rate loose"])


def composite(p, grp):
    """Mean percentile rank (front points; high = the effect) of the group's properties, NaN-tolerant."""
    f = p[~p.unc]
    cols = []
    for key, _, g, sign in EFFECTS:
        if g != grp:
            continue
        v = sign * f[key].to_numpy(float)
        r = np.full(len(v), np.nan)
        ok = np.isfinite(v)
        r[ok] = rankdata(v[ok]) / ok.sum()
        cols.append(r)
    return np.nanmean(np.vstack(cols), axis=0)


def region(ax, x, y, c, col, ls="-", fill=True):
    """Thin-plate fit of c over the points (hull only); fill + outline where it is above the upper third of c."""
    P = np.c_[x, y]
    xx, yy = np.meshgrid(np.linspace(*XLIM, 300), np.linspace(*YLIM, 300))
    G = np.c_[xx.ravel(), yy.ravel()]
    mu, sd = c.mean(), c.std()
    zz = RBFInterpolator(P, (c - mu) / sd, kernel="thin_plate_spline", smoothing=1.0)(G) * sd + mu
    zz[Delaunay(P).find_simplex(G) < 0] = np.nan
    zz = zz.reshape(xx.shape)
    thr = np.quantile(c, 2 / 3)
    cs = ax.contourf(xx, yy, zz, levels=[thr, np.inf])
    paths = cs.get_paths()
    cs.remove()
    arts = []
    for pth in paths:
        if len(pth.vertices) == 0:
            continue
        if fill:
            arts.append(ax.add_patch(PathPatch(pth, facecolor=col, alpha=0.20, edgecolor="none", zorder=1)))
        arts.append(ax.add_patch(PathPatch(pth, facecolor="none", edgecolor=col, lw=2.2, ls=ls, zorder=1.5)))
    return arts, thr


def map_figs(p):
    f, u = p[~p.unc], p[p.unc].iloc[0]
    x, y = f.x.to_numpy(), f.y.to_numpy()
    nfeas = np.rint(5 * f.feasible.to_numpy()).astype(int)
    for L in range(6):                                  # L0 base, L1 rate, L2 syn, L3 inh, L4 edge, L5 unconstrained
        fig = plt.figure(figsize=(5.0, 5.0))
        ax = fig.add_axes([0.12, 0.11, 0.86, 0.86])
        for i, grp in enumerate(LAYERS, start=1):
            inh = grp == "inh"                          # inhibition: dashed outline only (it lies inside the synaptic one)
            arts, _ = region(ax, x, y, composite(p, grp), COL[grp], ls=(0, (4, 2)) if inh else "-", fill=not inh)
            for a in arts:                              # everything inside the axes: same bounding box in every layer
                a.set_visible(L >= i)
        ax.scatter(x, y, s=34, c="0.62", edgecolors="0.3", linewidths=0.5, zorder=3)
        fail, some = nfeas <= 2, (nfeas >= 3) & (nfeas <= 4)
        # Line2D markers (not scatter): talk_style.darken converts their colours reliably
        a1, = ax.plot(x[fail], y[fail], ls="none", marker="x", ms=8.5, mew=1.9, color="0.1", mec="0.1", zorder=4)
        a2, = ax.plot(x[some], y[some], ls="none", marker="o", ms=10.5, mew=1.3, mfc="none", mec="0.1", zorder=4)
        for a in (a1, a2):
            a.set_visible(L >= 4)
        ax.scatter([u.x], [u.y], s=90, marker="D", c="0.1", edgecolors="0.1", zorder=5)
        ring = ax.scatter([u.x], [u.y], s=520, facecolors="none", edgecolors="0.1", linewidths=1.6, zorder=5)
        ring.set_alpha(1.0 if L >= 5 else 0.0)
        ax.set_xlim(*XLIM)
        ax.set_ylim(*YLIM)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        cost_arrows(ax, scale=1.0, short=True)
        save(fig, f"takeaway_map_L{L}", run=RUN)


def dirs_fig(e):
    """Which budget each property follows: angle of growth on the front, with its bootstrap interval."""
    order = [g for g in ("rate", "syn", "inh", "both")]
    e = pd.concat([e[e.group == g] for g in order]).reset_index(drop=True)
    n = len(e)
    H = 0.25 * n + 1.2
    fig = plt.figure(figsize=(7.2, H))
    ax = fig.add_axes([0.48, 1.0 / H, 0.51, 0.25 * n / H])
    ypos, yy, prev = [], 0.0, None
    for g in e.group:
        if prev is not None and g != prev:
            yy += 0.7
        ypos.append(yy)
        yy += 1.0
        prev = g
    ypos = np.array(ypos)
    for xv in (0, 45, 90, 135):
        ax.axvline(xv, color="0.85", lw=0.9, zorder=0)
    for i, r in e.iterrows():
        c = COL[r.group]
        ax.plot([r.lo, r.hi], [ypos[i]] * 2, color=c, lw=2.4, solid_capstyle="round", alpha=0.45, zorder=1)
        ax.scatter([r.angle], [ypos[i]], s=30 + 90 * r.r2, color=c, edgecolors="none", zorder=2)
    ax.set_yticks(ypos)
    ax.set_yticklabels(e.label, fontsize=12.5)
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlim(-40, 175)
    ax.set_xticks([0, 45, 90, 135])
    ax.set_xticklabels(["←\nrate", "↙\nboth", "↓\nsynaptic", "↘\nsynaptic +\nlooser rate"],
                       fontsize=11.5, color="0.3", linespacing=1.15)
    lab = ax.get_xticklabels()[-1]                      # the last label runs to the right: no overlap with "synaptic"
    lab.set_horizontalalignment("left")
    lab.set_x(126)
    ax.tick_params(axis="x", length=0, pad=4)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("0.6")
    save(fig, "takeaway_dirs", run=RUN)


def report(p, e):
    out = io.StringIO()
    pr = lambda *a: print(*a, file=out)
    u = p[p.unc].iloc[0]
    f = p[~p.unc]
    pr(f"front66: {len(f)} front points (+ unconstrained); rho(log rate, log syn) = {spearmanr(f.x, f.y)[0]:+.2f}")
    pr("\nDirection of growth (0 = tighter rate, 90 = tighter synaptic), rank regression on log costs; 95% bootstrap;"
       " rho / partial rho of the effect (sign as the label) with log rate and log syn cost")
    for _, r in e.iterrows():
        pr(f"  {r.group:4s} {r.label:42s} n={r.n:2d} angle {r.angle:+5.0f} [{r.lo:+4.0f},{r.hi:+4.0f}] R2 {r.r2:.2f} | "
           f"rate rho {r.rho_rate:+.2f} partial {r.prt_rate:+.2f} | syn rho {r.rho_syn:+.2f} partial {r.prt_syn:+.2f}")
    pr("\nMedians per third of each cost (rows: synaptic third, columns: rate third), front points; unconstrained")
    show = {"tasks_E": 1, "crisp_E": 1, "E10_diff": 1, "lk": -1, "l2l_mean": 1, "auc_EE": 1, "cofire_EE": 1,
            "ee_recip": 0, "ii_recip": 0, "t111D": 0, "med_E": 1, "ei_recip": 0, "ffi": 0, "oppose_IE": 1,
            "n_act_E": 1, "min_acc": 1}
    for k, kind in show.items():
        t = thirds(p, k)
        uv = u[k]
        if kind == 0:                                   # log10 ratio -> ratio
            t, uv = 10 ** t, 10 ** uv
        if k == "lk":
            t, uv = 10 ** t, 10 ** uv
            k = "memory k50 (10^mean log10)"
        pr(f"  {k}  (unconstrained {uv:.3g})")
        pr("    " + t.round(3).to_string().replace("\n", "\n    "))
    for grp in LAYERS:
        c = composite(p, grp)
        top = f.point.to_numpy()[c >= np.quantile(c, 2 / 3)]
        pr(f"\nregion {grp}: upper third of the composite, {len(top)} points: {' '.join(sorted(top))}")
    nfeas = np.rint(5 * f.feasible).astype(int)
    pr(f"\nseeds feasible per point: {nfeas.value_counts().sort_index().to_dict()}; <= 2 of 5: "
       f"{' '.join(f.point[nfeas <= 2])}")
    txt = out.getvalue()
    print(txt)
    (CACHE / "takeaway_summary.txt").write_text(txt, encoding="utf-8")


def main():
    p = table()
    if not DARK:
        e = effects(p)
        report(p, e)
        e.to_csv(CACHE / "takeaway_effects.csv", index=False)
    else:
        e = pd.read_csv(CACHE / "takeaway_effects.csv")
    map_figs(p)
    dirs_fig(e)


if __name__ == "__main__":
    main()
