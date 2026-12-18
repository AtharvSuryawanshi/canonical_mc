"""Small "like Yang et al. 2019 Fig. 2, but ours" inset for the deck slide "Groups of neurons: ...": clustered
task-variance maps, E and I separately, of ONE front66 network: g5_31 (the point of the slide's bar-strip sketch and of
the Task variance slide), at its representative seed: the seed whose chosen k is closest to the mean chosen k over its 5
seeds, E and I jointly (tv_ei_front_data.py, read from its cache tv_ei_front.npz, so the static inset is the hover
inset's g5_31 network). Rows = the 20 tasks, columns = active neurons sorted by k-means group,
value = task variance divided by the neuron's largest (0-1, "hot"); a thin grey strip under each map marks the groups.

Method from fig_tv_ei_fanin.py (analyse / cluster_pop, imported, not copied): active = total task variance > 1% of
the max, E and I clustered separately, k by the local-max silhouette rule, k up to 20 for both (as the slide's
silhouette, k = 3-20). The task variance is the one stored in the checkpoint: nothing is re-simulated.

    python results/scripts/compute/fig_tv_ei_inset.py                   # -> presentation/html/assets/tv_ei_inset_f66.svg
    CMC_THEME=dark python results/scripts/compute/fig_tv_ei_inset.py    # -> ..._dark.svg ("hot" kept: it starts at black)
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import talk_style as ts
from fig_tv_ei_fanin import RUNS, analyse

POINT = "g5_31"
_z = np.load(Path(__file__).resolve().parents[2] / "cache/front_all_f66/tv_ei_front.npz")
SEED = int(_z["seed"][list(_z["point"]).index(POINT)])          # representative seed (tv_ei_front_data.py)

# "hot" ends at white, so talk_style's dark conversion would flip it (white end -> background); it already reads on
# a dark background (0 = black), so keep it in the dark twin.
_orig_dark_cmap = ts._dark_cmap
ts._dark_cmap = lambda cm: cm if cm.name.startswith("hot") else _orig_dark_cmap(cm)


def main():
    R = analyse(RUNS["front66"] / POINT / f"seed_{SEED:02d}.pt", k_max_I=20)
    nE, nI = len(R["E"]["units"]), len(R["I"]["units"])
    print(f"{POINT} seed {SEED} (representative; mean k over seeds E {_z['kEmean'][list(_z['point']).index(POINT)]:.1f}, "
          f"I {_z['kImean'][list(_z['point']).index(POINT)]:.1f}): E {nE} active, k = {R['E']['K']} (sil {R['E']['sil']:.2f}); "
          f"I {nI} active, k = {R['I']['K']} (sil {R['I']['sil']:.2f})")
    wI = max(nI, 0.32 * nE)                                     # I panel not narrower than ~1/3 of E
    fig = plt.figure(figsize=(2.5, 1.12))
    gs = fig.add_gridspec(2, 2, width_ratios=[nE, wI], height_ratios=[20, 1.6], left=0.08, right=0.995,
                          top=0.84, bottom=0.12, wspace=0.07, hspace=0.12)
    for j, (pop, col) in enumerate((("E", ts.E_COL), ("I", ts.I_COL))):
        P = R[pop]
        o = np.argsort(P["lab"], kind="stable")
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(R["norm"][:, P["units"][o]], cmap="hot", aspect="auto", interpolation="nearest", vmin=0, vmax=1)
        ax.set_xticks([]); ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.set_title(pop, color=col, fontsize=9, fontweight="bold", pad=2)
        if j == 0:
            ax.set_ylabel("tasks", fontsize=7.5, color="#6e6e73", labelpad=2)
        sx = fig.add_subplot(gs[1, j], sharex=ax)               # group membership: alternating greys
        sx.imshow((P["lab"][o] % 2)[None, :], cmap=matplotlib.colors.ListedColormap(["#8e8e93", "#d1d1d6"]),
                  aspect="auto", interpolation="nearest")
        sx.set_xticks([]); sx.set_yticks([])
        sx.spines[:].set_visible(False)
        if j == 0:
            sx.set_xlabel("neurons, by cluster", fontsize=7.5, color="#6e6e73", labelpad=1.5)
    ts.save(fig, "tv_ei_inset_f66")


if __name__ == "__main__":
    main()
