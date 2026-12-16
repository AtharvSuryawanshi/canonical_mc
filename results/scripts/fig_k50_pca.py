"""k50 memory group of one network, shown in state space and on all 20 tasks (deck slide after "The smallest group
that breaks one computation: k50").

Network: L1 front point f63, seed 0 (networks via front_all with CMC_FRONT=l1, the default here); with CMC_FRONT=f66
front66 point g3_35, seed 0 (outputs k50_pca_TASK_f66.gif, k50_strip_g3_35.svg). k50 group of the memory
computation: the first k50 = 7 neurons of members[0] in results/cache/front_all_l1/l1front/f63_s0_components.npz
(lesion_components_k50.py). "Clamped" = rates held at the intact trial-averaged time course (mean-clamping, as
lesion_taskgroups.run mode "mean"), not silenced.

  python results/scripts/fig_k50_pca.py delayanti dm1 strip          (any task name of the battery also works)
  CMC_THEME=dark python results/scripts/fig_k50_pca.py delayanti dm1 strip      -> the dark-mode twins
  CMC_FRONT=f66 CMC_K50_POINT=g0_31 CMC_K50_SEED=3 python results/scripts/fig_k50_pca.py delayanti strip
      -> k50_pca_delayanti_g0_31.gif, k50_strip_g0_31.svg (loose-rate example, slide "Same computation, more neurons")

TASK -> presentation/html/assets/k50_pca_TASK.gif (dark: k50_pca_TASK_dark.gif). 16 noise-free trials of TASK with
fixed timing (directions evenly spaced, middle coherence / epoch lengths). Left: intact; right: the 7 neurons clamped.
State = population rates minus the global intact mean (one vector over trials and times), projected on the top 3 PCs
of the intact rates of that task; same PCs and axes for both panels. Rotating camera, epoch timeline, output-ring
inset (circle = correct answer, dot = the network's answer, population-vector readout; correct = within 36 deg at
the last step). Panel subtitles: accuracy on all held-out test trials from the npz (acc0, acc0 - D_group[0]).

strip -> presentation/html/assets/k50_strip_f63.svg (talk_style.save; dark: k50_strip_f63_dark.svg): accuracy change
(points) on all 20 tasks with the same 7 neurons clamped (-100 * D_group[0]), memory tasks first.
"""
import contextlib
import io
import itertools
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CMC_FRONT", "l1")          # l1: f63 seed 0 (files as before); f66: front66 g3_35 seed 0 (*_f66)
FRONT = os.environ["CMC_FRONT"]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import talk_style as ts                                                   # sets Agg; DARK from CMC_THEME
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import to_hex, to_rgb
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from cmc.task import rule_name

# f66 (since 2026-12-16): g3_35 seed 0, the front66 analogue of f63 (rate budget 0.011 vs 0.011, synaptic budget 0.024 vs
# 0.030, min task accuracy 0.97 vs 0.97, 202 vs 198 active neurons; memory k50 = 9: 5 E, 4 I)
POINT, SEED, NDIR = {"l1": "f63", "f66": "g3_35"}[FRONT], 0, 16
# other network: CMC_K50_POINT / CMC_K50_SEED (e.g. f66 g0_31 seed 3, the loose-rate example: memory k50 = 36, 30 E / 6 I).
# Its GIFs are named k50_pca_TASK_<point>[_dark].gif, the strip k50_strip_<point>.svg (the defaults' files are untouched).
_OVR = "CMC_K50_POINT" in os.environ or "CMC_K50_SEED" in os.environ
POINT = os.environ.get("CMC_K50_POINT", POINT)
SEED = int(os.environ.get("CMC_K50_SEED", SEED))
_RUN = {"l1": "front_all_l1/l1front", "f66": "front_all_f66/front66"}[FRONT]
NPZ = ts.REPO / f"results/cache/{_RUN}/{POINT}_s{SEED}_components.npz"
SUF = f"_{POINT}" if _OVR else "_f66" if FRONT == "f66" else ""          # GIF names: k50_pca_TASK[_f66][_dark].gif
ASSETS = ts.SVG_OUT
DARK = ts.DARK


def _mix(c, bg, f):
    """f of colour c over bg (as CSS color-mix)."""
    return to_hex(f * np.array(to_rgb(c)) + (1 - f) * np.array(to_rgb(bg)))


# deck colours (style.css :root / html.dark)
if DARK:
    TH = dict(bg="#1c1c1e", ink="#f2f2f7", muted="#a1a1a6", box="#48484a", ring="#6e6e73", shadow=(0.75, 0.75, 0.77),
              edge="#1c1c1e", ok="#3ddc84", bad="#ff5a52", mem="#B49AE0", nomem="#6b6b70")
    TH["bands"] = dict(fix="#3a3a3c", stim=_mix("#F5A23A", TH["bg"], 0.3), delay=_mix("#5aaeea", TH["bg"], 0.3),
                       resp=_mix("#4cd964", TH["bg"], 0.25))
else:
    TH = dict(bg="#ffffff", ink="#1d1d1f", muted="#6e6e73", box="#c7c7cc", ring="#8e8e93", shadow=(0.55, 0.55, 0.57),
              edge="#262626", ok="#199750", bad="#C62828", mem="#7B5EA7", nomem="#9a9a9a")
    TH["bands"] = dict(fix="#e5e5ea", stim="#fde0b8", delay="#d6e6f5", resp="#d9f0d3")


def load_components():
    z = np.load(NPZ)
    k50 = int(z["k50"][0])
    return dict(z=z, k50=k50, group=z["members"][0][:k50], n_e=int(z["n_e"]), tasks=list(z["tasks"]),
                memset=str(z["with_tasks"][0]).split(","))


class RNG:
    """Deterministic stand-in for config["rng"]: NDIR evenly spaced directions, fixed epochs (as lesion_ring.FixedRNG,
    plus the uniform() draws of fdgo/fdanti and the DM tasks: stronger stimulus at the shown direction, weaker one
    opposite, middle coherence of the band, stimulus period 800 ms)."""
    def rand(self, n):
        return np.arange(n) / n

    def uniform(self, lo, hi, size=None):
        if size is None:
            return {(300, 700): 500.0, (500, 1500): 1000.0, (100, 400): 250.0}[(int(lo), int(hi))]
        if np.isclose(lo, 0) and np.isclose(hi, 2 * np.pi):
            return 2 * np.pi * np.arange(size[0] if np.ndim(size) else size) / NDIR
        return np.full(size, (lo + hi) / 2)

    def choice(self, opts, size=None):
        from lesion_ring import FixedRNG
        o = np.atleast_1d(opts)
        if size is None:
            key = tuple(int(v) for v in o)
            return FixedRNG.PICK[key] if key in FixedRNG.PICK else {(400, 800, 1600): 800}[key]
        if set(np.round(o, 6).tolist()) == {-1, 1}:
            return np.ones(size)
        return np.full(size, np.sort(o)[len(o) // 2])


def simulate(task, C):
    """Intact and clamped runs of the 16 fixed trials, PCA projection, decoded answers."""
    import torch
    from cmc.train_cog import trial_to_tensors
    from cmc.task import generate_trials
    from front_all import networks, fast_model
    from lesion_taskgroups import run
    torch.set_num_threads(4)
    nets = networks()
    row = nets[(nets.point == POINT) & (nets.seed == SEED)].iloc[0]
    with contextlib.redirect_stdout(io.StringIO()):
        model, cfg, _ = fast_model(row["path"])
    c = dict(cfg); c["rng"] = RNG()
    tr = generate_trials(task, c, NDIR, noise_on=False)
    x = trial_to_tensors(tr, "cpu")[0]
    with torch.no_grad():
        y0, h0 = run(model, x)
        y1, h1 = run(model, x, C["group"], "mean", h0.mean(0))
    H0, H1 = h0.numpy(), h1.numpy()
    flat = H0.reshape(-1, H0.shape[-1])
    mu = flat.mean(0)
    _, S, Vt = np.linalg.svd(flat - mu, full_matrices=False)
    ev = S ** 2 / (S ** 2).sum()
    P0, P1 = (H0 - mu) @ Vt[:3].T, (H1 - mu) @ Vt[:3].T                    # (dir, T, 3)
    for k in range(3):                                                    # sign convention
        if np.abs(P0[..., k].min()) > np.abs(P0[..., k].max()):
            P0[..., k] *= -1; P1[..., k] *= -1
    th = 2 * np.pi * np.arange(NDIR) / NDIR
    target = (th + np.pi) % (2 * np.pi) if "anti" in task else th

    def decode(y):                                                        # population vector of the output ring
        r = y[..., 1:].numpy(); n = r.shape[-1]; pref = 2 * np.pi * np.arange(n) / n
        return np.arctan2((r * np.sin(pref)).sum(-1), (r * np.cos(pref)).sum(-1))

    a0, a1 = decode(y0), decode(y1)
    err = lambda a: np.abs((a[:, -1] - target + np.pi) % (2 * np.pi) - np.pi)
    ok0, ok1 = int((err(a0) < np.pi / 5).sum()), int((err(a1) < np.pi / 5).sum())
    z, ti = C["z"], C["tasks"].index(task)
    S_ = dict(task=task, ev3=ev[:3].round(4).tolist(), ev3_cum=float(ev[:3].sum().round(4)), ok_intact=ok0,
              ok_clamped=ok1, acc_intact=float(z["acc0"][ti]), acc_clamped=float(z["acc0"][ti] - z["D_group"][0][ti]),
              group=C["group"].tolist(), n_E=int((C["group"] < C["n_e"]).sum()),
              group_mean_rate=float(H0[:, :, C["group"]].mean()), epochs={k: list(v) for k, v in tr.epochs.items()},
              max_abs_dh=float(np.abs(H1 - H0).max()))
    print(json.dumps(S_))
    return dict(P0=P0, P1=P1, a0=a0, a1=a1, ok0=ok0, ok1=ok1, target=target, ep=tr.epochs, T=H0.shape[1], S=S_)


def make_gif(task, C):
    R = simulate(task, C)
    P0, P1, T, ep, S = R["P0"], R["P1"], R["T"], R["ep"], R["S"]
    needs_mem = task in C["memset"]
    ink, muted = TH["ink"], TH["muted"]
    cols = plt.get_cmap("hsv")(np.arange(NDIR) / NDIR)

    # drawn at its size on the slide (830 x 470 px at 100 dpi), saved at 125 dpi for big screens. The task name is
    # not in the GIF: the slide writes it above (it changes when the slide swaps GIFs).
    fig = plt.figure(figsize=(8.3, 4.7), dpi=100)
    fig.patch.set_facecolor(TH["bg"])
    ax3 = [fig.add_axes([0.0, 0.10, 0.39, 0.80], projection="3d"),
           fig.add_axes([0.5, 0.10, 0.39, 0.80], projection="3d")]
    rings = [fig.add_axes([0.395, 0.37, 0.095, 0.2]), fig.add_axes([0.895, 0.37, 0.095, 0.2])]
    tl = fig.add_axes([0.02, 0.02, 0.96, 0.07])

    titles = ["intact", f"{C['k50']} memory neurons clamped"]
    subs = [f"test trials: {100 * S['acc_intact']:.0f}% correct", f"test trials: {100 * S['acc_clamped']:.0f}% correct"]

    allP = np.concatenate([P0, P1]).reshape(-1, 3)
    lo, hi = np.percentile(allP, 0.2, 0), np.percentile(allP, 99.8, 0)
    pad = 0.06 * (hi - lo); lo, hi = lo - pad, hi + pad
    TAIL = 14
    art = []
    for k, ax in enumerate(ax3):
        ax.set_facecolor(TH["bg"])
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
        ax.set_box_aspect(hi - lo, zoom=0.9)
        for lab, setl in zip(("PC1", "PC2", "PC3"), (ax.set_xlabel, ax.set_ylabel, ax.set_zlabel)):
            setl(lab, fontsize=9.5, labelpad=-15, color=muted)
        ax.grid(False)                                                     # plain box: grid lines bloat the GIF
        for a in (ax.xaxis, ax.yaxis, ax.zaxis):
            a.set_pane_color((1, 1, 1, 0)); a.line.set_color((0, 0, 0, 0)); a.set_ticks([])
        for c0, c1 in itertools.combinations(itertools.product(*zip(lo, hi)), 2):
            if np.sum(np.array(c0) != np.array(c1)) == 1:
                ax.plot(*zip(c0, c1), color=TH["box"], lw=0.8)
        ax.text2D(0.6, 1.06, titles[k], transform=ax.transAxes, ha="center", fontsize=14, fontweight="bold",
                  color=ink if k == 0 else TH["mem"])
        ax.text2D(0.6, 0.995, subs[k], transform=ax.transAxes, ha="center", fontsize=11.5, color=muted)
        lc = Line3DCollection([np.zeros((2, 3))], linewidths=1.3); ax.add_collection3d(lc, autolim=False)
        shad = ax.scatter(*np.zeros((3, NDIR)), s=12, color=TH["shadow"], alpha=0.35, depthshade=False, linewidths=0)
        dots = ax.scatter(*np.zeros((3, NDIR)), s=36, c=cols, edgecolors=TH["edge"], linewidths=0.5, depthshade=False)
        art.append(dict(lc=lc, dots=dots, shad=shad))

    target = R["target"]
    for k, r in enumerate(rings):
        r.set_xlim(-1.45, 1.45); r.set_ylim(-1.45, 1.45); r.set_aspect("equal"); r.axis("off")
        r.add_patch(plt.Circle((0, 0), 1, fill=False, lw=0.9, color=TH["ring"]))
        r.text(0, 1.8, "output", ha="center", fontsize=10.5, color=muted)
        tg = r.scatter(np.cos(target), np.sin(target), s=30, facecolors="none", edgecolors=cols, linewidths=1.3, alpha=0)
        ans = r.scatter(np.cos(target), np.sin(target), s=22, edgecolors=TH["edge"], linewidths=0.4, c=cols, alpha=0,
                        zorder=3)
        lab = r.text(0, -1.75, "", ha="center", va="top", fontsize=12.5, fontweight="bold", linespacing=1.1)
        art[k].update(tg=tg, ans=ans, lab=lab)

    go_on = ep["go1"][0]
    B = TH["bands"]
    bands = [("fixation", 0, ep["stim1"][0], B["fix"]), ("stimulus", *ep["stim1"], B["stim"])]
    if "delay1" in ep:
        bands += [("delay (memory)", *ep["delay1"], B["delay"])]
    bands += [("response (anti)" if "anti" in task else "response", go_on, T, B["resp"])]
    for nm, a, b, cc in bands:
        tl.axvspan(a, b, color=cc)
        tl.text((a + b) / 2, 0.5, nm, ha="center", va="center", fontsize=11.5, color=ink)
    tl.set_xlim(0, T); tl.set_ylim(0, 1); tl.set_yticks([]); tl.set_xticks([])
    for s_ in tl.spines.values():
        s_.set_visible(False)
    cur = tl.axvline(0, color=ink, lw=2.5)

    STEP, HOLD = 2, 20
    tsteps = list(range(0, T, STEP)) + [T - 1] * HOLD
    NF = len(tsteps)
    AZ0, AZSPAN, EL0, ELSPAN = -118, 80, 42, -14

    def segs(P, t):
        s, c = [], []
        for i in range(NDIR):
            p = P[i, :t + 1]
            if len(p) < 2:
                continue
            seg = np.stack([p[:-1], p[1:]], 1)
            age = t - np.arange(1, t + 1)
            al = np.where(age < TAIL, 0.25 + 0.65 * (1 - age / TAIL), 0.13)
            cc = np.tile(cols[i], (len(seg), 1)); cc[:, 3] = al
            s.append(seg); c.append(cc)
        return (np.concatenate(s), np.concatenate(c)) if s else ([], np.zeros((0, 4)))

    def frame(f):
        t = tsteps[f]
        for k, (P, a, ok) in enumerate(((P0, R["a0"], R["ok0"]), (P1, R["a1"], R["ok1"]))):
            A = art[k]
            sg, cc = segs(P, t)
            A["lc"].set_segments(sg); A["lc"].set_color(cc)
            A["dots"]._offsets3d = (P[:, t, 0], P[:, t, 1], P[:, t, 2])
            A["shad"]._offsets3d = (P[:, t, 0], P[:, t, 1], np.full(NDIR, lo[2]))
            ax3[k].view_init(elev=EL0 + ELSPAN * f / (NF - 1), azim=AZ0 + AZSPAN * f / (NF - 1))
            A["tg"].set_alpha(1.0 if t >= go_on else 0.0)
            A["ans"].set_offsets(0.68 * np.c_[np.cos(a[:, t]), np.sin(a[:, t])])
            A["ans"].set_alpha(1.0 if t >= go_on + 4 else 0.0)
            if t >= T - 1:
                A["lab"].set_text(f"{ok}/{NDIR}\ncorrect"); A["lab"].set_color(TH["ok"] if ok >= 14 else TH["bad"])
            else:
                A["lab"].set_text("")
        cur.set_xdata([t, t])
        return []

    out = ASSETS / f"k50_pca_{task}{SUF}{'_dark' if DARK else ''}.gif"
    if os.environ.get("STILLS"):                                          # e.g. STILLS=60,150 -> PNG frames to cwd
        for t_ in [int(v) for v in os.environ["STILLS"].split(",")]:
            frame(tsteps.index(min(t_, T - 1)) if t_ < T - 1 else NF - 1)
            fig.savefig(f"{out.stem}_t{t_}.png", dpi=125, facecolor=TH["bg"])
        return
    FuncAnimation(fig, frame, frames=NF).save(out, writer=PillowWriter(fps=10), dpi=125,
                                              savefig_kwargs=dict(facecolor=TH["bg"]))
    plt.close(fig)
    print("->", out, "frames", NF, f"{out.stat().st_size / 1e6:.1f} MB")


def make_strip(C):
    z, tasks, mem = C["z"], C["tasks"], set(C["memset"])
    d = -100 * z["D_group"][0]
    order = [t for t in tasks if t in mem] + [t for t in tasks if t not in mem]
    v = np.array([d[tasks.index(t)] for t in order])
    is_mem = np.array([t in mem for t in order])
    ink, muted = ("#1d1d1f", "#6e6e73")                                   # darken() converts the greys
    mem_col = "#7B5EA7" if not DARK else "#B49AE0"                        # --u-memory (light / dark)
    fig, ax = plt.subplots(figsize=(3.6, 6.0))
    y = np.arange(len(order))
    ax.barh(y[is_mem], v[is_mem], height=0.68, color=mem_col, zorder=2)
    ax.scatter(np.zeros((~is_mem).sum()), y[~is_mem], s=22, color="#9a9a9a", zorder=3, linewidths=0)
    for yi, vi in zip(y, v):
        if vi < -55:                              # bar reaches the task names (g0_31 DMS): value inside the bar
            ax.text(vi + 1.5, yi, f"{vi:.0f}", ha="left", va="center", fontsize=11, color="white")
            continue
        ax.text(vi - 1.5 if vi < -1 else 2.0, yi, f"{vi:.0f}" if abs(vi) >= 0.5 else "0", ha="right" if vi < -1 else
                "left", va="center", fontsize=11, color=muted)
    ax.axvline(0, color="#4a4a4a", lw=0.8, zorder=3)
    ax.axhline(is_mem.sum() - 0.5, color="#d1d1d6", lw=0.8, zorder=1)
    ax.set_yticks(y); ax.set_yticklabels([rule_name[t] for t in order], fontsize=12.5)
    for lab, t in zip(ax.get_yticklabels(), order):
        lab.set_color(mem_col if t in mem else ink)
        if t in ("delayanti", "dm1"):
            lab.set_fontweight("bold")
    ax.tick_params(axis="y", length=0, pad=4)
    ax.invert_yaxis()
    ax.set_xlim(-62, 9); ax.set_xticks([-50, -25, 0]); ax.tick_params(axis="x", labelsize=11)
    ax.set_xlabel("accuracy change (points)", fontsize=12)
    ax.spines["left"].set_visible(False)
    # group labels in the empty space left of the short Dly Go bar and of the 0-change rows
    y_mem = 0                                  # beside the Dly Go bar when it is short (f63); above it otherwise (g3_35)
    if v[0] < -20:
        ax.set_ylim(len(order) - 0.5, -1.6)
        y_mem = -1.05
    ax.text(-61, y_mem, "needs memory", ha="left", va="center", fontsize=12, color=mem_col, fontweight="bold")
    ax.text(-61, is_mem.sum() + (~is_mem).sum() / 2 - 0.5, "no memory needed", ha="left", va="center", fontsize=12,
            color=muted, fontweight="bold")
    ax.set_title("all 20 tasks, same clamp", fontsize=13, color=ink, loc="left", x=-0.45)
    ts.save(fig, f"k50_strip_{POINT}")
    print({rule_name[t]: round(float(x), 1) for t, x in zip(order, v)})


if __name__ == "__main__":
    C = load_components()
    for what in sys.argv[1:] or ["delayanti", "dm1", "strip"]:
        make_strip(C) if what == "strip" else make_gif(what, C)
