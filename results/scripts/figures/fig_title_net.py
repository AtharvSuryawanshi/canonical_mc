"""Decoration for the title slide: a small E/I network sketch (not data). 40 neurons, 80% E (triangles) / 20% I
(circles), sparse recurrent connections drawn as faint curved lines in the presynaptic colour.

    python fig_title_net.py          -> presentation/html/assets/title_net.svg
    CMC_THEME=dark python fig_title_net.py   -> title_net_dark.svg
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

from talk_style import E_COL, I_COL, save

rng = np.random.default_rng(3)
N, NE = 40, 32
# points spread in a soft disc (Poisson-like: reject too-close draws)
P = []
while len(P) < N:
    p = rng.uniform(-1, 1, 2)
    if np.hypot(*p) < 1 and all(np.hypot(*(p - q)) > 0.22 for q in P):
        P.append(p)
P = np.array(P)
isE = np.zeros(N, bool); isE[rng.permutation(N)[:NE]] = True
fig, ax = plt.subplots(figsize=(4.2, 4.2))
ax.set_xlim(-1.12, 1.12); ax.set_ylim(-1.12, 1.12); ax.set_aspect("equal"); ax.axis("off")
D = np.hypot(*(P[:, None] - P[None]).transpose(2, 0, 1))
for i in range(N):
    for j in np.argsort(D[i])[1:4]:                              # each neuron projects to some of its neighbours
        if rng.random() < 0.75:
            ax.add_patch(FancyArrowPatch(P[i], P[j], connectionstyle="arc3,rad=0.18", arrowstyle="-|>",
                                         mutation_scale=7, lw=0.9, color=E_COL if isE[i] else I_COL, alpha=0.45,
                                         shrinkA=6, shrinkB=7))
ax.scatter(*P[isE].T, marker="^", s=70, color=E_COL, zorder=3, edgecolors="none")
ax.scatter(*P[~isE].T, marker="o", s=58, color=I_COL, zorder=3, edgecolors="none")
save(fig, "title_net")
