"""On the 4 networks of weight_swap4.py (docs/HANDOFF.md 18.29):
(A) task similarity from W_in's rule rows: Pearson over the 256 neurons between the rule-input weights of two tasks
    (20 x 20), compared with the shared functional units of lesion_components.COMPONENTS (Spearman over task pairs);
(B) partial reset of one matrix, W = W0 + a (W - W0), a = 0, 0.1, ..., 1, the other two trained; accuracy per task
    (3 eval seeds x BATCH, noise-free) and the smallest a with accuracy >= 0.6.

    python results/scripts/compute/weight_reset_rule4.py     (~3 min)
        -> results/cache/front_all_f66/weight_tests/partial_reset4.csv; figures (not git) in results/front_all_f66/

Run on 2026-12-29 from a scratch copy that was later wiped; this file is that script with the output paths changed.
"""
import os, sys
from pathlib import Path
os.environ["CMC_FRONT"] = "f66"
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import numpy as np, pandas as pd, torch, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import front_all as fa
from fig_tv_period import BATCH
from lesion_taskgroups import FAMILY
from lesion_components import COMPONENTS
from talk_style import LABEL
from cmc.task import generate_trials, get_rule_index
from cmc.train_cog import batch_accuracy, eval_config_from, response_mask, ring_prefs, trial_to_tensors
torch.set_num_threads(6)
OUT, FIGS = fa.CACHE / "weight_tests", fa.FIGS
PICK = [("l1front", "control", 0, "unconstrained"), ("front66", "g0_41", 0, "synaptic budget"),
        ("front66", "g0_14", 3, "rate budget"), ("front66", "g4_06", 0, "both budgets")]
ORDER = [t for ts in FAMILY.values() for t in ts]
FAMCOL = dict(zip(FAMILY, ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]))
fam = {t: f for f, ts in FAMILY.items() for t in ts}
ALPHAS = np.linspace(0, 1, 11)
S_units = np.array([[len(COMPONENTS[a] & COMPONENTS[b]) for b in ORDER] for a in ORDER])
off = ~np.eye(len(ORDER), dtype=bool)
mem = np.array(["memory" in COMPONENTS[t] for t in ORDER])


@torch.no_grad()
def run(model, x, Win, Wrec, Wout):
    x = model._normalize_input(x)
    h = x.new_zeros(x.shape[0], model.n_rnn); ys = []
    for t in range(x.shape[2]):
        h = (1 - model.alpha) * h + model.alpha * model._cell_act(x[:, :, t] @ Win + h @ Wrec + model.bias)
        ys.append(torch.sigmoid(h[:, :model.n_e] @ Wout + model.b_out))
    return torch.stack(ys, 1)


def main():
    nets = {r.run + r.point + str(r.seed): r for r in fa.networks().itertuples()}
    figA, axA = plt.subplots(1, 6, figsize=(24, 4.4), gridspec_kw=dict(width_ratios=[1] * 5 + [0.05]))
    figB, axB = plt.subplots(4, 3, figsize=(13, 13), sharex=True, sharey=True)
    need = []
    for i, (run_, point, seed, lab) in enumerate(PICK):
        r = nets[run_ + point + str(seed)]
        model, cfg, ck = fa.fast_model(r.path); init = fa._init_model(ck)
        idx = [get_rule_index(t, ck["config"]) for t in ORDER]
        V, V0 = model.w_in.detach().numpy()[idx], init.w_in.detach().numpy()[idx]
        C, C0 = np.corrcoef(V), np.corrcoef(V0)
        rho = spearmanr(C[off], S_units[off])[0]
        within = C[np.outer(mem, mem) & off].mean(); cross = C[np.outer(mem, ~mem)].mean(); nonm = C[np.outer(~mem, ~mem) & off].mean()
        print(f"[A] {lab:16s} rule-row similarity vs shared units: Spearman {rho:+.2f} | mean r memory-memory {within:+.2f}, "
              f"non-memory pairs {nonm:+.2f}, memory-non {cross:+.2f} | init: off-diag |r| {np.abs(C0[off]).mean():.2f}", flush=True)
        im = axA[i].imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
        axA[i].set_title(f"{lab}\nrho with shared units {rho:+.2f}", fontsize=10)
        T = dict(win=model.w_in.detach(), wrec=model.effective_w_rec().detach(), wout=model.w_out.detach())
        I = dict(win=init.w_in.detach(), wrec=init.effective_w_rec().detach(), wout=init.w_out.detach())
        acc = {(k, a): {} for k in T for a in ALPHAS}
        for t in ORDER:
            res = {key: [] for key in acc}
            for s in list(ck["eval_seeds"])[:3]:
                cf = eval_config_from(cfg, s, easy_task=True); tr = generate_trials(t, cf, BATCH, noise_on=False)
                x, _, _, yl = trial_to_tensors(tr, "cpu"); m, pr = response_mask(tr, "cpu"), ring_prefs(cf, "cpu", torch.float32)
                for (k, a) in acc:
                    W = {**T, k: I[k] + a * (T[k] - I[k])}
                    res[(k, a)].append(batch_accuracy(run(model, x, W["win"], W["wrec"], W["wout"]), yl, pr, resp_mask=m)["acc"])
            for key in acc: acc[key][t] = np.mean(res[key])
        for j, k in enumerate(("win", "wrec", "wout")):
            ax = axB[i, j]
            for t in ORDER:
                y = [acc[(k, a)][t] for a in ALPHAS]
                ax.plot(ALPHAS, y, color=FAMCOL[fam[t]], lw=1.2, alpha=0.8)
                ok = np.flatnonzero(np.array(y) >= 0.6)
                need.append(dict(net=lab, matrix=k, task=t, family=fam[t], alpha_needed=ALPHAS[ok[0]] if len(ok) else np.nan,
                                 acc_at_half=acc[(k, 0.5)][t], **{f"acc_a{a:.1f}": acc[(k, a)][t] for a in ALPHAS}))
            ax.axhline(0.6, color="0.5", ls="--", lw=0.8)
            if i == 0: ax.set_title({"win": "W_in", "wrec": "W_rec", "wout": "W_out"}[k] + " = W0 + a (W - W0)")
            if j == 0: ax.set_ylabel(f"{lab}\naccuracy")
            if i == 3: ax.set_xlabel("a (0 = initial, 1 = trained)")
        print(f"[B] {lab} done", flush=True)
    for ax in axA[:4]:
        ax.set_xticks(range(20), [LABEL.get(t, t) for t in ORDER], rotation=90, fontsize=7)
        ax.set_yticks(range(20), [LABEL.get(t, t) for t in ORDER], fontsize=7)
    axA[4].imshow(S_units, cmap="Greys"); axA[4].set_title("shared functional units\n(task table, for comparison)", fontsize=10)
    axA[4].set_xticks(range(20), [LABEL.get(t, t) for t in ORDER], rotation=90, fontsize=7); axA[4].set_yticks([])
    figA.colorbar(im, cax=axA[5], label="Pearson r of the two tasks' rule weights")
    FIGS.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    figA.savefig(FIGS / "rule_similarity4.png", dpi=110, bbox_inches="tight")
    for f, c in FAMCOL.items(): axB[0, 0].plot([], [], color=c, label=f)
    axB[0, 0].legend(fontsize=8, loc="upper left")
    figB.savefig(FIGS / "partial_reset4.png", dpi=100, bbox_inches="tight")
    n = pd.DataFrame(need); n.to_csv(OUT / "partial_reset4.csv", index=False)
    print(n.pivot_table(index=["matrix", "family"], columns="net", values="alpha_needed", aggfunc="median").round(1).to_string())


if __name__ == "__main__":
    main()
