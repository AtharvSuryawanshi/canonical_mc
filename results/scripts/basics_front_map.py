"""How to read the maps across the front (slide 15): two sanity-check maps, the front from above (log rate cost x log
synaptic cost), one circle per budget point (mean of its 5 networks), interpolated between them (front_map_style).

  left   total weight of the kept synapses (sum of |W|/c over synapses with |W|/c > 0.01): the synaptic budget itself,
         so the colour bands are horizontal
  right  mean firing rate over all neurons, tasks, trials and time after fixation (from the stored per-task rates):
         set by the rate budget, so the bands are vertical

Slide 16 (structure_activity): fraction of synapses kept per connection type (E->E, E->I, I->E, I->I) and fraction of
E and of I neurons active at each moment. Slide 17 (ei_drive): recurrent I/E drive onto E and onto I neurons.

Data: results/cache/front_all/metrics_points.csv (front_all.py parts weights, popsparse; rates from the checkpoints).

    python basics_front_map.py            (from results/scripts) -> presentation/html/assets/basics_sanity_front.svg,
                                             basics_structure_activity_front.svg
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

from front_map_style import front_panel
from talk_style import REPO, save

XLIM, YLIM = (-3.25, 0.1), (-2.75, -1.2)


def main():
    p = pd.read_csv(REPO / "results/cache/front_all/metrics_points.csv")
    x, y = np.log10(p.metabolic_cost), np.log10(p.wiring_cost)
    n_e, n_i = 204, 52
    rate = (n_e * p.rate_E + n_i * p.rate_I) / (n_e + n_i)
    panels = [(np.log10(p.S_kept_ALL), "total synaptic weight (log$_{10}$)", "viridis"),
              (np.log10(rate), "mean firing rate (log$_{10}$)", "magma")]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.2), sharey=True, gridspec_kw=dict(wspace=0.45))
    for ax, (v, label, cmap) in zip(axes, panels):
        lo, hi = np.nanpercentile(v, [2, 98])
        sc = front_panel(ax, x, y, v, cmap, Normalize(lo, hi), s=24, xlim=XLIM, ylim=YLIM,
                         levels=np.linspace(lo, hi, 15))
        ax.set_xlim(*XLIM)
        ax.set_ylim(*YLIM)
        ax.set_xticks([-3, -2, -1])
        ax.set_yticks([-2.5, -2.0, -1.5])
        ax.set_xlabel("rate cost (log$_{10}$)")
        cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label(label)
        cb.outline.set_visible(False)
    axes[0].set_ylabel("synaptic cost (log$_{10}$)")
    save(fig, "basics_sanity", run="front")


def structure_activity():
    """Slide 16: top row, fraction of synapses kept (counted, |W|/c > 0.01) per connection type, one shared log scale;
    bottom row, fraction of E and of I neurons active at each moment (front_all.py part popsparse), one shared scale."""
    from scipy.stats import spearmanr
    p = pd.read_csv(REPO / "results/cache/front_all/metrics_points.csv")
    x, y = np.log10(p.metabolic_cost), np.log10(p.wiring_cost)
    fig = plt.figure(figsize=(8.4, 4.6))
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 0.08], hspace=0.38, wspace=0.12,
                          left=0.07, right=0.93, bottom=0.1, top=0.94)
    conn = [("EE", "E → E"), ("EI", "E → I"), ("IE", "I → E"), ("II", "I → I")]
    vals = np.log10(np.r_[[p[f"p_{k}"] for k, _ in conn]].ravel())
    nc = Normalize(*np.nanpercentile(vals, [2, 98]))
    for c, (k, lab) in enumerate(conn):
        ax = fig.add_subplot(gs[0, c])
        sc = front_panel(ax, x, y, np.log10(p[f"p_{k}"]), "viridis", nc, s=12, lw=0.25, xlim=XLIM, ylim=YLIM,
                         levels=np.linspace(nc.vmin, nc.vmax, 15))
        _axes(ax, c == 0, f"synapses kept, {lab}")
        print(f"p_{k}: {p[f'p_{k}'].min():.3f}-{p[f'p_{k}'].max():.3f}; Spearman with log rate {spearmanr(p[f'p_{k}'], x)[0]:+.2f}, "
              f"log syn {spearmanr(p[f'p_{k}'], y)[0]:+.2f}")
    cb = fig.colorbar(sc, cax=fig.add_subplot(gs[0, 4]))
    t = np.arange(np.ceil(nc.vmin * 2) / 2, nc.vmax + 1e-9, 0.5)
    cb.set_ticks(t)
    cb.set_ticklabels([f"{100 * 10 ** v:.2g}%" for v in t])
    cb.outline.set_visible(False)
    na = Normalize(*np.nanpercentile(np.r_[p.frac_active_t_E, p.frac_active_t_I], [2, 98]))
    for c, pop in enumerate("EI"):
        ax = fig.add_subplot(gs[1, c + 1])
        sc = front_panel(ax, x, y, p[f"frac_active_t_{pop}"], "magma", na, s=12, lw=0.25, xlim=XLIM, ylim=YLIM,
                         levels=np.linspace(na.vmin, na.vmax, 15))
        _axes(ax, c == 0, f"{pop} active at a moment", xlabel=True)
        v = p[f"frac_active_t_{pop}"]
        print(f"frac_active_t_{pop}: {v.min():.2f}-{v.max():.2f}; Spearman with log rate {spearmanr(v, x)[0]:+.2f}, "
              f"log syn {spearmanr(v, y)[0]:+.2f}")
    cb = fig.colorbar(sc, cax=fig.add_subplot(gs[1, 4]))
    cb.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    cb.outline.set_visible(False)
    save(fig, "basics_structure_activity", run="front")


def ei_drive():
    """Slide 17: recurrent I/E drive onto E and onto I neurons (front_all.py part weights): per target j,
    D_E = sum_{i in E} |W_ij| rbar_i, D_I = the same over I senders (raw |W|, rates averaged over time and trials per
    task, then over tasks), median of D_I / D_E over the population. Log colour scale centred on 1."""
    from matplotlib.colors import TwoSlopeNorm
    from scipy.stats import spearmanr
    p = pd.read_csv(REPO / "results/cache/front_all/metrics_points.csv")
    x, y = np.log10(p.metabolic_cost), np.log10(p.wiring_cost)
    v = {pop: np.log10(p[f"drive_ratio_med_{pop}"]) for pop in "EI"}
    m = np.nanpercentile(np.abs(np.r_[v["E"], v["I"]]), 98)
    norm = TwoSlopeNorm(vmin=-m, vcenter=0, vmax=m)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.2), sharey=True, gridspec_kw=dict(wspace=0.12))
    for c, (ax, pop) in enumerate(zip(axes, "EI")):
        sc = front_panel(ax, x, y, v[pop], "PuOr_r", norm, s=24, xlim=XLIM, ylim=YLIM, levels=np.linspace(-m, m, 21))
        _axes(ax, c == 0, f"I / E drive onto {pop} neurons")
        r = p[f"drive_ratio_med_{pop}"]
        print(f"I/E onto {pop}: {r.min():.2f}-{r.max():.2f} (median {r.median():.2f}); Spearman with log rate "
              f"{spearmanr(r, x)[0]:+.2f}, log syn {spearmanr(r, y)[0]:+.2f}; points above 1: {(r > 1).sum()}/98")
    cb = fig.colorbar(sc, ax=axes.tolist(), fraction=0.03, pad=0.02)
    t = [tv for tv in (-1, -0.5, 0, 0.5, 1) if -m <= tv <= m]
    cb.set_ticks(t)
    cb.set_ticklabels([f"{10 ** tv:.2g}×" for tv in t])
    cb.set_label("inhibitory / excitatory drive")
    cb.outline.set_visible(False)
    save(fig, "basics_ei_drive", run="front")


def _axes(ax, first, title, xlabel=False):
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_xticks([-3, -2, -1])
    ax.set_yticks([-2.5, -2.0, -1.5])
    ax.tick_params(labelsize=7)
    ax.set_title(title, fontsize=8.5, pad=3)
    if first:
        ax.set_ylabel("synaptic cost (log$_{10}$)", fontsize=8)
    else:
        ax.tick_params(labelleft=False)                 # not set_yticklabels([]): that clears a shared axis too
    ax.set_xlabel("rate cost (log$_{10}$)", fontsize=8)


if __name__ == "__main__":
    main()
    structure_activity()
    ei_drive()
