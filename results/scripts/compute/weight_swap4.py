"""Swap test on 4 networks (docs/HANDOFF.md 18.29): put one trained matrix (W_in, W_rec or W_out) back to its initial
value, the other two trained; accuracy on all 20 tasks. 'init' = the initial matrix as it was; 'init@norm' = the
initial pattern rescaled to the trained matrix's Frobenius norm (only the pattern differs, not the size). Noise-free
eval trials as part lesion (5 eval seeds x BATCH per task). Initial network: front_all._init_model (exact).

    python results/scripts/compute/weight_swap4.py     (~80 s)  -> results/cache/front_all_f66/weight_tests/swap4.csv

Run on 2026-12-29 from a scratch copy that was later wiped; this file is that script with the output path changed.
"""
import os, sys
from pathlib import Path
os.environ["CMC_FRONT"] = "f66"
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import numpy as np, pandas as pd, torch
import front_all as fa
from fig_tv_period import BATCH
from cmc.task import generate_trials
from cmc.train_cog import batch_accuracy, eval_config_from, response_mask, ring_prefs, trial_to_tensors
torch.set_num_threads(4)
OUT = fa.CACHE / "weight_tests"

PICK = [("l1front", "control", "unconstrained"), ("front66", "g0_41", "synaptic"), ("front66", "g0_14", "rate"),
        ("front66", "g4_06", "both")]


@torch.no_grad()
def run(model, x, Win, Wrec, Wout):
    x = model._normalize_input(x)
    h = x.new_zeros(x.shape[0], model.n_rnn); ys = []
    for t in range(x.shape[2]):
        h = (1 - model.alpha) * h + model.alpha * model._cell_act(x[:, :, t] @ Win + h @ Wrec + model.bias)
        ys.append(torch.sigmoid(h[:, :model.n_e] @ Wout + model.b_out))
    return torch.stack(ys, 1)


def main():
    d = fa.networks(); d = d[d.min_task_acc >= 0.6]
    rows = []
    for run_, point, lab in PICK:
        g = d[(d.run == run_) & (d.point == point)]
        r = g.iloc[(g.min_task_acc - g.min_task_acc.median()).abs().argsort().iloc[0]]   # the typical feasible seed
        model, cfg, ck = fa.fast_model(r.path); init = fa._init_model(ck)
        T = dict(win=model.w_in.detach(), wrec=model.effective_w_rec().detach(), wout=model.w_out.detach())
        I = dict(win=init.w_in.detach(), wrec=init.effective_w_rec().detach(), wout=init.w_out.detach())
        conds = {"trained": T}
        for k in ("win", "wrec", "wout"):
            conds[f"{k}=init"] = {**T, k: I[k]}
            conds[f"{k}=init@norm"] = {**T, k: I[k] * (T[k].norm() / I[k].norm())}
        acc = {c: [] for c in conds}
        for rule in ck["active_tasks"]:
            a = {c: [] for c in conds}
            for s in list(ck["eval_seeds"])[:5]:
                cf = eval_config_from(cfg, s, easy_task=True); tr = generate_trials(rule, cf, BATCH, noise_on=False)
                x, _, _, yl = trial_to_tensors(tr, "cpu"); m, pr = response_mask(tr, "cpu"), ring_prefs(cf, "cpu", torch.float32)
                for c, W in conds.items():
                    a[c].append(batch_accuracy(run(model, x, W["win"], W["wrec"], W["wout"]), yl, pr, resp_mask=m)["acc"])
            for c in conds: acc[c].append(np.mean(a[c]))
        for c in conds:
            rows.append(dict(net=f"{lab} ({point}/s{r.seed})", cond=c, **dict(zip(ck["active_tasks"], acc[c]))))
        print("done", lab, point, r.seed, flush=True)
    df = pd.DataFrame(rows).set_index(["net", "cond"])
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "swap4.csv")
    print(pd.DataFrame({"mean": df.mean(1), "min": df.min(1), "tasks>=0.6": (df >= 0.6).sum(1)}).round(2).to_string())


if __name__ == "__main__":
    main()
