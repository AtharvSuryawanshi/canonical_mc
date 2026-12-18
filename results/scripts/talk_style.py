"""Shared style of the deck figures: drawn at the size they appear on a 16:9 slide (text width ~5.6 in), large labels,
little text. save() writes presentation/html/assets/<name>[_<run>].svg (and its _dark twin with CMC_THEME=dark).
Imported by most scripts in results/scripts/compute/ and results/scripts/figures/ (they put this folder on sys.path)."""
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "presentation/figs/talk"                          # PDFs for main.tex (git-ignored) and GIF frames
SVG_OUT = REPO / "presentation/html/assets"                    # the HTML deck's figures (save() writes them here)

NAMES = {"control": "Control", "A3": "Rate constraint", "B0": "Synaptic constraint", "C0": "Both constraints"}
# labels of every point name (old 4-point runs first, so list(LABEL).index of an old point is unchanged)
LABEL = {**NAMES, "firing": "Rate constraint", "wiring": "Synaptic constraint", "both": "Both constraints",
         "loose": "Loose budgets"}
# default points per run (fig_tv_ei_fanin.RUNS keys); runs not listed: the old four
RUN_POINTS = {"front": ["control", "firing", "wiring", "both"]}


def run_points(run):
    return RUN_POINTS.get(run, list(NAMES))


E_COL, I_COL, UNCONN = "#1F8AD0", "#E0393E", "#b0b0b0"
W = 5.6                                                       # Beamer 16:9 text width, inches

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})


# ---------------------------------------------------------------- dark mode (the deck's key D)
# CMC_THEME=dark python <script>.py  -> every save() writes <name>[_<run>]_dark.svg next to the light one (no PDF);
# presentation/html/dark_figs.lua shows it in dark mode. The figure is drawn as usual and converted at save time:
# greys / black / white are inverted onto the deck's dark background, the deck's palette colours swap to their dark
# partners (style.css html.dark), colour maps that start or centre at white get their white end turned dark (so
# "nothing" stays the background colour); maps that already work on dark (viridis, RdYlGn, ...) are kept.
DARK = os.environ.get("CMC_THEME", "").lower() == "dark"
BG = "#1c1c1e"
PARTNER = {"#1f8ad0": "#5aaeea", "#e0393e": "#ff6b6e", "#d62728": "#ff5c5c", "#1f77b4": "#5aa9e6",
           "#2ca02c": "#4cd964", "#4a4a4a": "#b0b0b5", "#444444": "#b0b0b5", "#e8890c": "#f5a23a"}


def _dark_rgba(c):
    """One colour, light theme -> dark theme (RGBA tuple in, RGBA tuple out)."""
    import numpy as np
    from matplotlib.colors import to_hex, to_rgba
    r = np.array(to_rgba(c), float)
    hexc = to_hex(r[:3]).lower()
    if hexc in PARTNER:
        return (*to_rgba(PARTNER[hexc])[:3], r[3])
    bg = np.array(to_rgba(BG)[:3])
    lo, hi = r[:3].min(), r[:3].max()
    if hi - lo < 0.08:                                         # grey: invert its lightness onto the dark background
        g = 1 - (lo + hi) / 2
        return (*(bg + g * (0.95 - bg)), r[3])
    return tuple(r)                                            # a real colour: keep


def _dark_cmap(cm):
    """White-anchored colour map (white at an end or in the middle): swap whiteness and blackness of every entry,
    so white -> the background and saturated colours stay saturated. Other maps unchanged."""
    import numpy as np
    from matplotlib.colors import ListedColormap
    x = cm(np.linspace(0, 1, 256))
    if (x[:, :3].max(1) - x[:, :3].min(1)).max() < 0.08:          # an all-grey map (e.g. a grey fill): invert it
        return ListedColormap([_dark_rgba(c) for c in x], name=cm.name + "_dark")
    if not any(x[i, :3].min() > 0.9 for i in (0, 128, 255)):
        return cm
    bg = np.array([0x1c, 0x1c, 0x1e]) / 255
    lo, hi = x[:, :3].min(1, keepdims=True), x[:, :3].max(1, keepdims=True)
    y = x.copy()
    y[:, :3] = bg + (x[:, :3] - lo + (1 - hi)) * (1 - bg)
    return ListedColormap(y, name=cm.name + "_dark")


def darken(fig):
    """Convert a finished light figure in place (see DARK above)."""
    import numpy as np
    from matplotlib.collections import Collection
    from matplotlib.image import AxesImage
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.text import Text
    # set_cmap below redraws each colour bar and resets its ticks to the default (matplotlib 3.11): keep them
    ticks = [(ax, [(getattr(ax, n), getattr(ax, n).get_major_locator(), getattr(ax, n).get_major_formatter(),
                    getattr(ax, n).get_minor_locator(), getattr(ax, n).get_minor_formatter()) for n in ("xaxis", "yaxis")])
             for ax in fig.axes if getattr(ax, "_colorbar", None) is not None]
    conv = lambda cs: [_dark_rgba(c) for c in cs]
    for a in fig.findobj():
        if isinstance(a, Text):
            a.set_color(_dark_rgba(a.get_color()))
            if a.get_bbox_patch() is not None:
                bp = a.get_bbox_patch()
                bp.set_facecolor(_dark_rgba(bp.get_facecolor())); bp.set_edgecolor(_dark_rgba(bp.get_edgecolor()))
            for pe in a.get_path_effects():
                if hasattr(pe, "_gc") and "foreground" in pe._gc:
                    pe._gc["foreground"] = _dark_rgba(pe._gc["foreground"])
        elif isinstance(a, Line2D):
            a.set_color(_dark_rgba(a.get_color()))
            for get, put in ((a.get_markerfacecolor, a.set_markerfacecolor), (a.get_markeredgecolor, a.set_markeredgecolor)):
                c = get()
                if c is not None and not (isinstance(c, str) and c == "none"):
                    put(_dark_rgba(c))
        elif isinstance(a, Patch):
            a.set_facecolor(_dark_rgba(a.get_facecolor())); a.set_edgecolor(_dark_rgba(a.get_edgecolor()))
        elif isinstance(a, Collection):
            if a.get_array() is not None:
                a.set_cmap(_dark_cmap(a.get_cmap()))
            else:
                fc = a.get_facecolor()
                if len(fc):
                    a.set_facecolor(conv(fc))
            ec = a.get_edgecolor()
            if len(ec) and not (isinstance(ec, str)):
                a.set_edgecolor(conv(ec))
        elif isinstance(a, AxesImage):
            a.set_cmap(_dark_cmap(a.get_cmap()))
    for ax, axes in ticks:
        for axis, ml, mf, nl, nf in axes:
            axis.set_major_locator(ml); axis.set_major_formatter(mf)
            axis.set_minor_locator(nl); axis.set_minor_formatter(nf)
    fig.patch.set_facecolor(BG)


def save(fig, name, run=None):
    """The HTML deck's figure: presentation/html/assets/<name>[_<run>].svg (tracked in git), written directly, no PDF
    conversion. Also presentation/figs/talk/<name>[_<run>].pdf for the old LaTeX deck (main.tex, not maintained):
    an intermediate, git-ignored. With CMC_THEME=dark: only <name>[_<run>]_dark.svg, the dark-mode twin."""
    stem = f"{name}_{run}" if run else name
    SVG_OUT.mkdir(exist_ok=True)
    if DARK:
        darken(fig)
        fig.savefig(SVG_OUT / f"{stem}_dark.svg", bbox_inches="tight", pad_inches=0.02, facecolor=BG)
        plt.close(fig)
        print("->", SVG_OUT / f"{stem}_dark.svg")
        return
    fig.savefig(SVG_OUT / f"{stem}.svg", bbox_inches="tight", pad_inches=0.02)
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("->", SVG_OUT / f"{stem}.svg")


# ---------------------------------------------------------------- cost axes as direction arrows (main-deck maps)
RATE_LAB = r"Rate cost ($C_\mathrm{rate}$)"
SYN_LAB = r"Synaptic cost ($C_\mathrm{syn}$)"


RATE_SYM = r"$C_\mathrm{rate}$"
SYN_SYM = r"$C_\mathrm{syn}$"


def cost_arrows(ax, xlab=RATE_LAB, ylab=SYN_LAB, scale=1.0, x=True, y=True, short=False):
    """Replace the numeric ticks of a (log rate cost x log synaptic cost) panel by arrows pointing to higher cost,
    'low' / 'high' at their ends and the axis label in the middle. Offsets in points, so small panels work with
    scale < 1. short: just the symbols C_rate / C_syn. x / y False: that axis gets no ticks and nothing else (inner panels of a grid)."""
    from matplotlib.patches import FancyArrowPatch
    from matplotlib.transforms import offset_copy
    if short:                                                           # symbols only (small trend panels)
        xlab, ylab = xlab.replace(RATE_LAB, RATE_SYM), ylab.replace(SYN_LAB, SYN_SYM)
    fig = ax.figure
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
    d, t = 6 * scale, 11 * scale                                      # arrow / text distance from the axes, points
    akw = dict(arrowstyle="-|>", lw=1.6 * scale, color="0.15", mutation_scale=16 * scale, clip_on=False,
               shrinkA=0, shrinkB=0)
    tk = dict(fontsize=12 * scale, color="0.3", clip_on=False)
    lk = dict(fontsize=14 * scale, color="0.0", clip_on=False)
    ax.apply_aspect()
    bb = ax.get_position()                                              # axes size in points (figure layout as set)
    W, H = bb.width * fig.get_figwidth() * 72, bb.height * fig.get_figheight() * 72

    def fits(lab, L):                                                   # label + 'low' + 'high' side by side?
        n = len(lab) - 11 if "$" in lab else len(lab)                   # mathtext markup is not printed
        return 0.55 * 14 * scale * n + 0.5 * 12 * scale * 9 + 12 * scale < L
    if x:
        xl_off = t if fits(xlab, W) else t + 13 * scale                 # too short: the label goes below low / high
        tr = offset_copy(ax.transAxes, fig=fig, y=-d, units="points")
        ax.add_patch(FancyArrowPatch((0, 0), (1, 0), transform=tr, **akw))
        tt = offset_copy(ax.transAxes, fig=fig, y=-t, units="points")
        ax.text(0.0, 0, "low", ha="left", va="top", transform=tt, **tk)
        ax.text(1.0, 0, "high", ha="right", va="top", transform=tt, **tk)
        ax.text(0.5, 0, xlab, ha="center", va="top", transform=offset_copy(ax.transAxes, fig=fig, y=-xl_off,
                units="points"), **lk)
    if y:
        tr = offset_copy(ax.transAxes, fig=fig, x=-d, units="points")
        ax.add_patch(FancyArrowPatch((0, 0), (0, 1), transform=tr, **akw))
        tt = offset_copy(ax.transAxes, fig=fig, x=-t, units="points")
        ax.text(0, 0.0, "low", ha="right", va="bottom", rotation=90, transform=tt, **tk)
        ax.text(0, 1.0, "high", ha="right", va="top", rotation=90, transform=tt, **tk)
        yl_off = t if fits(ylab.split("\n")[-1], H) else t + 13 * scale    # too short: label left of low / high
        ax.text(0, 0.5, ylab, ha="right", va="center", rotation=90, transform=offset_copy(ax.transAxes, fig=fig,
                x=-yl_off, units="points"), **lk)
