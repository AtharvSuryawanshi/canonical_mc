"""Shared style of the talk figures (presentation/figs/talk/*.pdf): drawn at the size they appear on a 16:9 Beamer
slide (text width ~5.6 in), large labels, little text. Imported by presentation/figs/talk_figs.py, like2like.py and
silhouette_seeds.py."""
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


def save(fig, name, run=None):
    """The HTML deck's figure: presentation/html/assets/<name>[_<run>].svg (tracked in git), written directly, no PDF
    conversion. Also presentation/figs/talk/<name>[_<run>].pdf for the old LaTeX deck (main.tex, not maintained):
    an intermediate, git-ignored."""
    stem = f"{name}_{run}" if run else name
    SVG_OUT.mkdir(exist_ok=True)
    fig.savefig(SVG_OUT / f"{stem}.svg", bbox_inches="tight", pad_inches=0.02)
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("->", SVG_OUT / f"{stem}.svg")
