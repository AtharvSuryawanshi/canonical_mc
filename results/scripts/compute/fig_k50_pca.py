"""k50 memory group of one network, shown in state space and on all 20 tasks (deck slide after "The smallest group
that breaks one computation: k50").

Network: L1 front point f63, seed 0 (networks via front_all with CMC_FRONT=l1, the default here); with CMC_FRONT=f66
front66 point g3_35, seed 0 (outputs k50_pca_TASK_f66.gif, k50_strip_g3_35.svg). k50 group of the memory
computation: the first k50 = 7 neurons of members[0] in results/cache/front_all_l1/l1front/f63_s0_components.npz
(lesion_components_k50.py). "Clamped" = rates held at the intact trial-averaged time course (mean-clamping, as
lesion_taskgroups.run mode "mean"), not silenced.

  python results/scripts/compute/fig_k50_pca.py delayanti dm1 strip          (any task name of the battery also works)
  CMC_THEME=dark python results/scripts/compute/fig_k50_pca.py delayanti dm1 strip      -> the dark-mode twins
  CMC_FRONT=f66 CMC_K50_POINT=g0_31 CMC_K50_SEED=3 python results/scripts/compute/fig_k50_pca.py delayanti strip
      -> k50_pca_delayanti_g0_31.gif, k50_strip_g0_31.svg (loose-rate example, slide "Same computation, more neurons")

TASK -> presentation/html/assets/k50_pca_TASK.gif (dark: k50_pca_TASK_dark.gif). 16 noise-free trials of TASK with
fixed timing (directions evenly spaced, middle coherence / epoch lengths). Left: intact; right: the 7 neurons clamped.
State = population rates minus the global intact mean (one vector over trials and times), projected on the top 3 PCs
of the intact rates of that task; same PCs and axes for both panels. Rotating camera, epoch timeline, output-ring
inset (circle = correct answer, dot = the network's answer, population-vector readout; correct = within 36 deg at
the last step). Panel subtitles: accuracy on all held-out test trials from the npz (acc0, acc0 - D_group[0]).

strip -> presentation/html/assets/k50_strip_f63.svg (talk_style.save; dark: k50_strip_f63_dark.svg): accuracy change
(points) on all 20 tasks with the same 7 neurons clamped (-100 * D_group[0]), memory tasks first.

Step-by-step version (deck slide "Clamping the 9 memory neurons breaks only memory tasks", one GIF per click):
  CMC_FRONT=f66 python results/scripts/compute/fig_k50_pca.py steps:delayanti steps:dm1 bars     (+ CMC_THEME=dark: twins)
steps:TASK -> k50_pca_TASK[_f66]_intact.gif (left panel runs, right empty) and k50_pca_TASK[_f66]_clamped.gif (left
  frozen at its last frame, right panel runs): the two halves of the TASK GIF above, bigger text, clamped in the
  lesion colour (--les). Shown one after the other, the second picks up where the first ends.
bars -> k50_bars_POINT.svg: accuracy change on all 20 tasks (same numbers as strip), tasks on x grouped by family
  (lesion_taskgroups.FAMILY), bars down from 0, red by size of the loss; memory tasks marked by a dot under the name.
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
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
# which computation's group to clamp: CMC_K50_COMP (default memory; e.g. anti: g3_35 seed 0 also has an 11-neuron anti
# group). Not memory: "_COMP" is added to every output name (k50_pca_TASK_f66_anti_intact.gif, k50_bars_g3_35_anti.svg).
COMP = os.environ.get("CMC_K50_COMP", "memory")
CSUF = "" if COMP == "memory" else f"_{COMP}"
SUF += CSUF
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
    ci = list(z["comps"]).index(COMP)
    k50 = int(z["k50"][ci])
    return dict(z=z, ci=ci, k50=k50, group=z["members"][ci][:k50], n_e=int(z["n_e"]), tasks=list(z["tasks"]),
                memset=str(z["with_tasks"][ci]).split(","))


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
              ok_clamped=ok1, acc_intact=float(z["acc0"][ti]), acc_clamped=float(z["acc0"][ti] - z["D_group"][C["ci"]][ti]),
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

    titles = ["intact", f"{C['k50']} {COMP} neurons clamped"]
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


def save_gif(fig, frame, NF, out, fps=10, dpi=100, colors=int(os.environ.get("CMC_GIF_COLORS", 112)), keep=()):
    """Small GIF of an animation: frames drawn at the slide size (dpi), one adaptive palette for all frames (median cut
    over a sample of frames, no dithering: flat colours stay flat and compress well), Pillow optimize=True (it also
    stores only the changed part of each frame). keep: colours put in the palette exactly (background, trial hues)."""
    from PIL import Image
    fig.set_dpi(dpi)
    ims = []
    for f in range(NF):
        frame(f)
        fig.canvas.draw()
        ims.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
    samp = ims[::max(1, NF // 10)]
    mosaic = Image.new("RGB", (samp[0].width, samp[0].height * len(samp)))
    for i, im in enumerate(samp):
        mosaic.paste(im, (0, i * im.height))
    K = np.unique(np.round(255 * np.array([to_rgb(c) for c in (TH["bg"], *keep)])).astype(int), axis=0)
    n = colors - len(K)
    pal = mosaic.quantize(colors=n, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    P = np.concatenate([K, np.array(pal.getpalette()[:3 * n]).reshape(-1, 3)]).astype(int)
    q = []
    for im in ims:                                     # exact nearest colour (Pillow's palette lookup is coarser)
        a = np.asarray(im).reshape(-1, 3).astype(np.int32)
        u, inv = np.unique((a[:, 0] << 16) | (a[:, 1] << 8) | a[:, 2], return_inverse=True)
        uc = np.stack([u >> 16, (u >> 8) & 255, u & 255], 1)
        idx = np.argmin(((uc[:, None, :] - P[None]) ** 2).sum(-1), 1).astype(np.uint8)
        pim = Image.fromarray(idx[inv.ravel()].reshape(im.height, im.width), "P")
        pim.putpalette(P.ravel().tolist())
        q.append(pim)
    q[0].save(out, save_all=True, append_images=q[1:], duration=round(1000 / fps), loop=0, optimize=True, disposal=1)


LES = "#F5A23A" if DARK else "#E8890C"                                   # --les (clamped neurons, previous slides)


def make_steps(task, C):
    """Two GIFs of TASK for the step-by-step slide: intact (left panel runs) and clamped (left frozen, right runs)."""
    R = simulate(task, C)
    P0, P1, T, ep, S = R["P0"], R["P1"], R["T"], R["ep"], R["S"]
    ink, muted = TH["ink"], TH["muted"]
    cols = plt.get_cmap("hsv")(np.arange(NDIR) / NDIR)
    allP = np.concatenate([P0, P1]).reshape(-1, 3)
    lo, hi = np.percentile(allP, 0.2, 0), np.percentile(allP, 99.8, 0)
    pad = 0.06 * (hi - lo); lo, hi = lo - pad, hi + pad
    TAIL, STEP, HOLD, FADE, FPS = 14, 3, 20, 4, 20 / 3                   # 20 time steps per second, 3 s hold
    tsteps = list(range(0, T, STEP)) + [T - 1] * HOLD
    NF = len(tsteps)
    AZ0, AZSPAN, EL0, ELSPAN = -118, 80, 42, -14
    go_on = ep["go1"][0]
    target = R["target"]
    runs = [(P0, R["a0"], R["ok0"]), (P1, R["a1"], R["ok1"])]
    titles = ["intact", f"{C['k50']} {COMP} neurons clamped"]
    pct = lambda a: f"{100 * a:.1f}" if 99.5 <= 100 * a < 99.95 else f"{100 * a:.0f}"     # 99.8 is not 100
    subs = [f"all test trials: {pct(S['acc_intact'])}% correct", f"all test trials: {pct(S['acc_clamped'])}% correct"]

    def build(show_right):
        # drawn at its size on the slide (1160 x 520 px at 100 dpi), saved at 110 dpi
        fig = plt.figure(figsize=(11.6, 5.2), dpi=100)
        fig.patch.set_facecolor(TH["bg"])
        X0 = (0.0, 0.5)
        art = []
        for k in range(2):
            if k == 1 and not show_right:
                break
            ax = fig.add_axes([X0[k], 0.115, 0.38, 0.73], projection="3d")
            ax.set_facecolor(TH["bg"])
            ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
            ax.set_box_aspect(hi - lo, zoom=1.03)
            for lab, setl in zip(("PC1", "PC2", "PC3"), (ax.set_xlabel, ax.set_ylabel, ax.set_zlabel)):
                setl(lab, fontsize=12, labelpad=-15, color=muted)
            ax.grid(False)
            for a in (ax.xaxis, ax.yaxis, ax.zaxis):
                a.set_pane_color((1, 1, 1, 0)); a.line.set_color((0, 0, 0, 0)); a.set_ticks([])
            for c0, c1 in itertools.combinations(itertools.product(*zip(lo, hi)), 2):
                if np.sum(np.array(c0) != np.array(c1)) == 1:
                    ax.plot(*zip(c0, c1), color=TH["box"], lw=0.8)
            xc = X0[k] + 0.245
            fig.text(xc, 0.935, titles[k], ha="center", fontsize=19, fontweight="bold", color=ink if k == 0 else LES)
            fig.text(xc, 0.87, subs[k], ha="center", fontsize=14.5, color=muted)
            lc = Line3DCollection([np.zeros((2, 3))], linewidths=1.5); ax.add_collection3d(lc, autolim=False)
            shad = ax.scatter(*np.zeros((3, NDIR)), s=14, color=TH["shadow"], alpha=0.35, depthshade=False,
                              linewidths=0)
            dots = ax.scatter(*np.zeros((3, NDIR)), s=46, c=cols, edgecolors=TH["edge"], linewidths=0.5,
                              depthshade=False)
            r = fig.add_axes([X0[k] + 0.385, 0.34, 0.112, 0.25])
            r.set_xlim(-1.45, 1.45); r.set_ylim(-1.45, 1.45); r.set_aspect("equal"); r.axis("off")
            r.add_patch(plt.Circle((0, 0), 1, fill=False, lw=1.0, color=TH["ring"]))
            r.text(0, 1.75, "output", ha="center", fontsize=13.5, color=muted)
            tg = r.scatter(np.cos(target), np.sin(target), s=36, facecolors="none", edgecolors=cols, linewidths=1.4,
                           alpha=0)
            ans = r.scatter(np.cos(target), np.sin(target), s=28, edgecolors=TH["edge"], linewidths=0.4, c=cols,
                            alpha=0, zorder=3)
            lab = r.text(0, -1.7, "", ha="center", va="top", fontsize=17, fontweight="bold", linespacing=1.1)
            art.append(dict(ax=ax, lc=lc, dots=dots, shad=shad, tg=tg, ans=ans, lab=lab))

        tl = fig.add_axes([0.02, 0.012, 0.96, 0.072])
        B = TH["bands"]
        bands = [("fixation", 0, ep["stim1"][0], B["fix"]), ("stimulus", *ep["stim1"], B["stim"])]
        if "delay1" in ep:
            bands += [("delay (memory)", *ep["delay1"], B["delay"])]
        bands += [("response (anti)" if "anti" in task else "response", go_on, T, B["resp"])]
        for nm, a, b, cc in bands:
            tl.axvspan(a, b, color=cc)
            tl.text((a + b) / 2, 0.5, nm, ha="center", va="center", fontsize=14.5, color=ink)
        tl.set_xlim(0, T); tl.set_ylim(0, 1); tl.set_yticks([]); tl.set_xticks([])
        for s_ in tl.spines.values():
            s_.set_visible(False)
        cur = tl.axvline(0, color=ink, lw=2.5)
        return fig, art, cur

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

    def draw(A, k, f):
        """Panel k (0 intact, 1 clamped) at frame f of its own run."""
        P, a, ok = runs[k]
        t = tsteps[f]
        sg, cc = segs(P, t)
        A["lc"].set_segments(sg); A["lc"].set_color(cc)
        A["dots"]._offsets3d = (P[:, t, 0], P[:, t, 1], P[:, t, 2])
        A["shad"]._offsets3d = (P[:, t, 0], P[:, t, 1], np.full(NDIR, lo[2]))
        A["ax"].view_init(elev=EL0 + ELSPAN * f / (NF - 1), azim=AZ0 + AZSPAN * f / (NF - 1))
        A["tg"].set_alpha(1.0 if t >= go_on else 0.0)
        A["ans"].set_offsets(0.68 * np.c_[np.cos(a[:, t]), np.sin(a[:, t])])
        A["ans"].set_alpha(1.0 if t >= go_on + 4 else 0.0)
        h = f - tsteps.index(T - 1)                                      # frames since the last time step
        if h >= 0:                                                         # the score fades in over FADE frames
            A["lab"].set_text(f"{ok}/{NDIR}\ncorrect")
            A["lab"].set_color(TH["ok"] if ok >= 14 else TH["bad"])
            A["lab"].set_alpha(min(1.0, (h + 1) / FADE))
        else:
            A["lab"].set_text("")

    for which in ("intact", "clamped"):
        fig, art, cur = build(which == "clamped")
        k_run = 0 if which == "intact" else 1
        if which == "clamped":
            draw(art[0], 0, NF - 1)                                        # left: the intact run's last frame

        def frame(f):
            draw(art[k_run], k_run, f)
            cur.set_xdata([tsteps[f], tsteps[f]])
            return []

        out = ASSETS / f"k50_pca_{task}{SUF}_{which}{'_dark' if DARK else ''}.gif"
        if os.environ.get("STILLS"):                                      # STILLS=1: last frame as PNG to cwd
            frame(NF - 1)
            fig.savefig(f"{out.stem}.png", dpi=110, facecolor=TH["bg"])
            plt.close(fig)
            continue
        save_gif(fig, frame, NF, out, fps=FPS, dpi=100,                  # 1160 x 520 px: its size on the slide
                 keep=[TH["ink"], TH["muted"], TH["box"], TH["ring"], TH["ok"], TH["bad"], LES, *TH["bands"].values(),
                       *[to_hex(c) for c in cols]])
        plt.close(fig)
        print("->", out, "frames", NF, f"{out.stat().st_size / 1e6:.1f} MB")


def make_bars(C):
    """Accuracy change on all 20 tasks with the group clamped: tasks on x by family, bars down from 0, red by loss."""
    from matplotlib.colors import Normalize
    from lesion_taskgroups import FAMILY
    z, tasks, mem = C["z"], C["tasks"], set(C["memset"])
    d = -100 * z["D_group"][C["ci"]]
    order = [t for ts_ in FAMILY.values() for t in ts_]
    v = np.array([d[tasks.index(t)] for t in order])
    loss = np.clip(-v, 0, None)
    ink, muted, grid = "#1d1d1f", "#6e6e73", "#d1d1d6"                     # greys: darken() converts them
    cmap = plt.get_cmap("Reds")
    norm = Normalize(0, 55)
    cbar = [cmap(0.06 + 0.82 * norm(x)) for x in loss]                     # 0 loss: nearly white
    fig, ax = plt.subplots(figsize=(11.6, 4.0))
    x = np.arange(len(order), dtype=float)
    gap = 0.55                                                             # extra space between families
    fam_of = [f for f, ts_ in FAMILY.items() for _ in ts_]
    for i in range(1, len(order)):
        if fam_of[i] != fam_of[i - 1]:
            x[i:] += gap
    ax.bar(x, v, width=0.72, color=cbar, edgecolor="#8e8e93", linewidth=0.7, zorder=2)
    for xi, vi in zip(x, v):
        if vi <= -1:
            ax.text(xi, vi - 1.2, f"{vi:.0f}".replace("-", "\u2212"), ha="center", va="top", fontsize=13, color=muted)
    ax.axhline(0, color="#4a4a4a", lw=1.1, zorder=3)
    for yv in (-20, -40):
        ax.axhline(yv, color=grid, lw=0.6, zorder=0)
    lo = -60 if v.min() > -55 else 5 * np.floor((v.min() - 9) / 5)        # -60 unless a bar goes further (anti)
    ax.set_ylim(lo, 0.8)
    yt = [0, -20, -40] + ([-60] if lo < -70 else [])
    ax.set_yticks(yt); ax.tick_params(axis="y", labelsize=14, colors=muted, length=0)
    ax.set_ylabel("accuracy change (% points)", fontsize=15, color=ink)
    for s_ in ("left", "bottom", "top", "right"):
        ax.spines[s_].set_visible(False)
    # task names along the 0 line (the x-axis), above the bars; memory tasks bold
    ax.xaxis.set_ticks_position("top")
    ax.set_xticks(x)
    ax.set_xticklabels([rule_name[t] for t in order], fontsize=14.5, rotation=40, ha="left", rotation_mode="anchor")
    ax.tick_params(axis="x", length=0, pad=6)
    for lab, t in zip(ax.get_xticklabels(), order):
        lab.set_color(ink if t in mem else muted)
        lab.set_fontweight("bold" if t in mem else "normal")
    ax.set_xlim(x[0] - 0.6, x[-1] + 0.6)
    # families under the bars: a thin bracket and the family name
    for f in FAMILY:
        xs = x[[fo == f for fo in fam_of]]
        ax.plot([xs[0] - 0.36, xs[-1] + 0.36], [lo + 1.5, lo + 1.5], color=muted, lw=1.0, clip_on=False)
        ax.text(xs.mean(), lo, f, ha="center", va="top", fontsize=15, color=ink)
    ax.text(x[0] - 0.5, -50, "bold: needs memory" if COMP == "memory" else f"bold: {COMP} tasks", ha="left",
            va="center", fontsize=13.5, color=muted)
    ts.save(fig, f"k50_bars_{POINT}{CSUF}")
    print({rule_name[t]: round(float(x_), 1) for t, x_ in zip(order, v)})


# bars2: the bars of two f66 networks, stacked on one slide ("Same computation, more neurons"): same x positions, y range
# and colour scale. Top = tight rate budget (task names on the 0 line), bottom = loose rate budget (family names below).
BARS2 = [("g3_35", 0, "tight rate budget", "top"), ("g0_31", 3, "loose rate budget", "bottom")]


def make_bars2():
    """k50_bars2_g3_35.svg (top) and k50_bars2_g0_31.svg (bottom): fixed figure layout (no tight bbox), so the two
    SVGs line up task by task when shown at the same width."""
    from matplotlib.colors import Normalize
    from lesion_taskgroups import FAMILY
    ink, muted, grid = "#1d1d1f", "#6e6e73", "#d1d1d6"                     # greys: darken() converts them
    cmap = plt.get_cmap("Reds")
    norm = Normalize(0, 60)
    order = [t for ts_ in FAMILY.values() for t in ts_]
    fam_of = [f for f, ts_ in FAMILY.items() for _ in ts_]
    x = np.arange(len(order), dtype=float)
    for i in range(1, len(order)):
        if fam_of[i] != fam_of[i - 1]:
            x[i:] += 0.55
    W, L, R, YLO, AH = 11.6, 1.2, 0.6, -72, 2.0                           # inches; axes height AH
    for point, seed, lab, pos in BARS2:
        z = np.load(ts.REPO / f"results/cache/{_RUN}/{point}_s{seed}_components.npz")
        tasks, mem = list(z["tasks"]), set(str(z["with_tasks"][0]).split(","))
        k50 = int(z["k50"][0])
        v = np.array([-100 * z["D_group"][0][tasks.index(t)] for t in order])
        H, B = (3.65, 0.08) if pos == "top" else (2.55, 0.5)               # figure height, axes bottom (inches)
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes([L / W, B / H, (W - L - R) / W, AH / H])
        cbar = [cmap(0.06 + 0.82 * norm(max(-vi, 0))) for vi in v]
        ax.bar(x, v, width=0.72, color=cbar, edgecolor="#8e8e93", linewidth=0.7, zorder=2)
        for xi, vi in zip(x, v):
            if vi <= -1:
                ax.text(xi, vi - 1.5, f"{vi:.0f}".replace("-", "−"), ha="center", va="top", fontsize=13.5,
                        color=muted)
        ax.axhline(0, color="#4a4a4a", lw=1.1, zorder=3)
        for yv in (-20, -40, -60):
            ax.axhline(yv, color=grid, lw=0.6, zorder=0)
        ax.set_ylim(YLO, 0.8)
        ax.set_yticks([0, -20, -40, -60]); ax.set_yticklabels(["0", "−20", "−40", "−60"])
        ax.tick_params(axis="y", labelsize=14, colors=muted, length=0)
        ax.set_ylabel("accuracy change\n(% points)", fontsize=14, color=ink, linespacing=1.15)
        for s_ in ("left", "bottom", "top", "right"):
            ax.spines[s_].set_visible(False)
        ax.set_xlim(x[0] - 0.6, x[-1] + 0.6)
        if pos == "top":                                                   # task names on the 0 line; memory bold
            ax.xaxis.set_ticks_position("top")
            ax.set_xticks(x)
            ax.set_xticklabels([rule_name[t] for t in order], fontsize=14.5, rotation=40, ha="left",
                               rotation_mode="anchor")
            ax.tick_params(axis="x", length=0, pad=6)
            for tl_, t in zip(ax.get_xticklabels(), order):
                tl_.set_color(ink if t in mem else muted)
                tl_.set_fontweight("bold" if t in mem else "normal")
            ax.text(x[0] - 0.4, -52, "bold: needs memory", ha="left", va="center", fontsize=13.5, color=muted)
        else:                                                              # family names under the bars
            ax.set_xticks([])
            for f in FAMILY:
                xs = x[[fo == f for fo in fam_of]]
                ax.plot([xs[0] - 0.36, xs[-1] + 0.36], [YLO - 1.5, YLO - 1.5], color=muted, lw=1.0, clip_on=False)
                ax.text(xs.mean(), YLO - 3.5, f, ha="center", va="top", fontsize=15, color=ink)
        # which network: in the empty space under the DM family (no memory, ~0 loss in both networks)
        xdm = x[[fo == "DM" for fo in fam_of]].mean()
        ax.text(xdm, -27, lab, ha="center", va="center", fontsize=16, color=ink)
        ax.text(xdm, -40, f"{k50} neurons", ha="center", va="center", fontsize=16, color=ink,
                fontweight="bold")
        stem = f"k50_bars2_{point}"
        if DARK:
            ts.darken(fig)
        fig.savefig(ASSETS / f"{stem}{'_dark' if DARK else ''}.svg", facecolor=ts.BG if DARK else "white")
        if os.environ.get("STILLS"):                                      # PNG check copy to cwd
            fig.savefig(f"{stem}{'_dark' if DARK else ''}.png", dpi=110, facecolor=ts.BG if DARK else "white")
        plt.close(fig)
        print("->", ASSETS / f"{stem}{'_dark' if DARK else ''}.svg", lab, k50,
              {rule_name[t]: round(float(x_), 1) for t, x_ in zip(order, v)})


if __name__ == "__main__":
    if sys.argv[1:] == ["bars2"]:                                          # both networks, no components of POINT needed
        make_bars2()
        sys.exit()
    C = load_components()
    for what in sys.argv[1:] or ["delayanti", "dm1", "strip"]:
        if what == "strip":
            make_strip(C)
        elif what == "bars":
            make_bars(C)
        elif what.startswith("steps:"):
            make_steps(what.split(":", 1)[1], C)
        else:
            make_gif(what, C)
