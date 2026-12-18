"""How to read the maps across the front (slide 15): two sanity-check maps, the front from above (log rate cost x log
synaptic cost), one circle per budget point (mean of its 5 networks), interpolated between them (front_map_style).

  left   total weight of the kept synapses (sum of |W|/c over synapses with |W|/c > 0.01): the synaptic budget itself,
         so the colour bands are horizontal
  right  mean firing rate over all neurons, tasks, trials and time after fixation (from the stored per-task rates):
         set by the rate budget, so the bands are vertical

Slide 16 (structure_activity): fraction of synapses kept per connection type (E->E, E->I, I->E, I->I) and fraction of
E and of I neurons active at each moment. Slide 17 (ei_drive): I/E weights, I/E rate and I/E drive.

Data: results/cache/front_all[_l1]/metrics_points.csv (front_all.py parts weights, popsparse; rates from the checkpoints).

    python basics_front_map.py            (from results/scripts/figures) -> presentation/html/assets/basics_sanity_front.svg,
                                             basics_structure_activity_front.svg

CMC_FRONT=l1 (front_map_style): the L1 front, cache results/cache/front_all_l1, figures NAME_l1.svg instead of NAME_front.svg.
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

from front_map_style import CACHE, RUN, XLIM, XTICKS, YLIM, YTICKS, front_panel
from talk_style import REPO, cost_arrows, save



def main():
    p = pd.read_csv(CACHE / "metrics_points.csv")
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
        cost_arrows(ax, scale=0.8, y=ax is axes[0])
        cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label(label)
        cb.outline.set_visible(False)
    save(fig, "basics_sanity", run=RUN)


def structure_activity():
    """Slide 16: top row, fraction of synapses kept (counted, |W|/c > 0.01) per connection type, one shared log scale;
    bottom row, fraction of E and of I neurons active at each moment (front_all.py part popsparse), one shared scale."""
    from scipy.stats import spearmanr
    p = pd.read_csv(CACHE / "metrics_points.csv")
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
        _axes(ax, c == 0, f"$p_{{{k}}}$: synapses kept, {lab}")
        print(f"p_{k}: {p[f'p_{k}'].min():.3f}-{p[f'p_{k}'].max():.3f}; Spearman with log rate {spearmanr(p[f'p_{k}'], x)[0]:+.2f}, "
              f"log syn {spearmanr(p[f'p_{k}'], y)[0]:+.2f}")
    cb = fig.colorbar(sc, cax=fig.add_subplot(gs[0, 4]))
    t = np.arange(np.ceil(nc.vmin * 2) / 2, nc.vmax + 1e-9, 0.5)
    cb.set_ticks(t)
    cb.set_ticklabels([f"{100 * 10 ** v:.2g}%" for v in t])
    cb.set_label("$p_{XY}$", fontsize=13, rotation=0, labelpad=14, va="center")
    cb.outline.set_visible(False)
    na = Normalize(*np.nanpercentile(np.r_[p.frac_active_t_E, p.frac_active_t_I], [2, 98]))
    for c, pop in enumerate("EI"):
        ax = fig.add_subplot(gs[1, c + 1])
        sc = front_panel(ax, x, y, p[f"frac_active_t_{pop}"], "magma", na, s=12, lw=0.25, xlim=XLIM, ylim=YLIM,
                         levels=np.linspace(na.vmin, na.vmax, 15))
        _axes(ax, c == 0, f"$F_{pop}$: {pop} active at a moment", xlabel=True)
        v = p[f"frac_active_t_{pop}"]
        print(f"frac_active_t_{pop}: {v.min():.2f}-{v.max():.2f}; Spearman with log rate {spearmanr(v, x)[0]:+.2f}, "
              f"log syn {spearmanr(v, y)[0]:+.2f}")
    cb = fig.colorbar(sc, cax=fig.add_subplot(gs[1, 4]))
    cb.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    cb.set_label("$F_P$", fontsize=13, rotation=0, labelpad=14, va="center")
    cb.outline.set_visible(False)
    save(fig, "basics_structure_activity", run=RUN)


def ei_drive():
    """Slide 17: I/E weights, rates and drive (front_all.py part weights), one log colour scale centred on 1.
    Top: median over targets j of W_I(j) / W_E(j), W_P(j) = sum_{i in P} |W_ij| (raw), onto E and onto I neurons;
    network I/E mean firing rate. Bottom: median of D_I(j) / D_E(j), D_P(j) = sum_{i in P} |W_ij| rbar_i."""
    from matplotlib.colors import TwoSlopeNorm
    from scipy.stats import spearmanr
    p = pd.read_csv(CACHE / "metrics_points.csv")
    x, y = np.log10(p.metabolic_cost), np.log10(p.wiring_cost)
    panels = [(0, 0, "w_ratio_IE_med_E", "I/E weights onto E"), (0, 1, "w_ratio_IE_med_I", "I/E weights onto I"),
              (0, 2, "rate_ratio_IE", "I/E firing rate"),
              (1, 0, "drive_ratio_med_E", "I/E drive onto E"), (1, 1, "drive_ratio_med_I", "I/E drive onto I")]
    m = np.nanpercentile(np.abs(np.r_[[np.log10(p[c]) for _, _, c, _ in panels]].ravel()), 98)
    norm = TwoSlopeNorm(vmin=-m, vcenter=0, vmax=m)
    fig = plt.figure(figsize=(7.4, 5.0))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.07], hspace=0.38, wspace=0.14,
                          left=0.08, right=0.92, bottom=0.09, top=0.94)
    for r, c, col, title in panels:
        ax = fig.add_subplot(gs[r, c])
        sc = front_panel(ax, x, y, np.log10(p[col]), "PuOr_r", norm, s=14, lw=0.25, xlim=XLIM, ylim=YLIM,
                         levels=np.linspace(-m, m, 21))
        _axes(ax, c == 0, title)
        v = p[col]
        print(f"{col}: {v.min():.2f}-{v.max():.2f} (median {v.median():.2f}); Spearman with log rate "
              f"{spearmanr(v, x)[0]:+.2f}, log syn {spearmanr(v, y)[0]:+.2f}; above 1: {(v > 1).sum()}/{len(v)}")
    cb = fig.colorbar(sc, cax=fig.add_subplot(gs[:, 3]))
    t = [tv for tv in (-1, -0.5, 0, 0.5, 1) if -m <= tv <= m]
    cb.set_ticks(t)
    cb.set_ticklabels([f"{10 ** tv:.2g}×" for tv in t])
    cb.set_label("inhibitory / excitatory")
    cb.outline.set_visible(False)
    save(fig, "basics_ei_drive", run=RUN)


def ei_row():
    """Slide 20 build-up: I/E weights onto E x I/E rate = I/E drive onto E, three equal panels as separate SVGs plus a
    separate colour bar; same colour norm as ei_drive (98th percentile of |log10| over all five ratios)."""
    from matplotlib.colors import TwoSlopeNorm
    p = pd.read_csv(CACHE / "metrics_points.csv")
    x, y = np.log10(p.metabolic_cost), np.log10(p.wiring_cost)
    allc = ["w_ratio_IE_med_E", "w_ratio_IE_med_I", "rate_ratio_IE", "drive_ratio_med_E", "drive_ratio_med_I"]
    m = np.nanpercentile(np.abs(np.r_[[np.log10(p[c]) for c in allc]].ravel()), 98)
    norm = TwoSlopeNorm(vmin=-m, vcenter=0, vmax=m)
    for col, title, name in [("w_ratio_IE_med_E", "I/E weights", "basics_ei_w"),
                             ("rate_ratio_IE", "I/E rate", "basics_ei_rate"),
                             ("drive_ratio_med_E", "I/E drive", "basics_ei_drive_e")]:
        fig, ax = plt.subplots(figsize=(2.6, 2.6))
        sc = front_panel(ax, x, y, np.log10(p[col]), "PuOr_r", norm, s=18, lw=0.3, xlim=XLIM, ylim=YLIM,
                         levels=np.linspace(-m, m, 21))
        ax.set_xlim(*XLIM)
        ax.set_ylim(*YLIM)
        ax.set_title(title, fontsize=14, pad=5)
        cost_arrows(ax, scale=0.75, short=True)
        save(fig, name, run=RUN)
    fig = plt.figure(figsize=(1.3, 2.6))
    cax = fig.add_axes([0.25, 0.08, 0.14, 0.84])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm, "PuOr_r"), cax=cax)
    t = [tv for tv in (-1, -0.5, 0, 0.5, 1) if -m <= tv <= m]
    cb.set_ticks(t)
    cb.set_ticklabels([f"{10 ** tv:.2g}×" for tv in t])
    cb.ax.tick_params(labelsize=10)
    cb.outline.set_visible(False)
    cax.text(0.5, 1.02, "inhibition\ndominates", transform=cax.transAxes, ha="center", va="bottom", fontsize=9)
    cax.text(0.5, -0.02, "excitation\ndominates", transform=cax.transAxes, ha="center", va="top", fontsize=9)
    cax.set_title("I / E", fontsize=12, pad=36)
    save(fig, "basics_ei_cbar", run=RUN)


def _axes(ax, first, title, xlabel=False):
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_title(title, fontsize=8.5, pad=3)
    cost_arrows(ax, scale=0.55, y=first, short=True)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["ei_row"]:
        ei_row()
        sys.exit()
    main()
    structure_activity()
    ei_drive()
