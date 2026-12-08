"""Rate and synaptic-weight histograms for every network of the front (slide "Rates and synaptic weights across the
front", dist_front_anim.js).

Per network (front_all.networks(); CMC_FRONT selects the set, as front_all.py): no simulation, everything from the
network file.
  rates    each neuron's mean rate over the 20 tasks (ck["mean_rate"]: post-fixation mean per task, as part sparse),
           E and I separately; histogram of log10 rate over RATE_BINS, rates below 10^RATE_BINS[0] counted apart
           (bin 0, "silent"), rates above the last edge in the last bin.
  weights  w = |W| / c (as the synaptic cost and the 0.01 threshold, front_all._base), kept synapses (w > THRESH)
           per type E->E, E->I, I->E, I->I (pre -> post); histogram of log10 w over W_BINS (left edge = the threshold),
           larger weights in the last bin.
Counts, not fractions, so seeds pool by summing. Also per network: the Gini coefficient of the E and I rates (all
neurons) and the number of kept synapses per type.

    CMC_FRONT=l1 python results/scripts/dist_hist_front.py [--jobs 6]   -> <front_all CACHE>/dist_hist.npz
"""
import argparse

import numpy as np

from front_all import CACHE, QUADS, THRESH, _base, fast_model, networks

RATE_BINS = np.round(np.arange(-3.0, 0.5001, 0.1), 2)       # log10 mean rate; below -3 counted apart
W_BINS = np.round(np.arange(-2.0, 1.0001, 0.1), 2)          # log10 |W| / c of kept synapses; -2 = THRESH


def gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum())) if x.sum() > 0 else np.nan


def one(path):
    import torch
    torch.set_num_threads(1)
    model, _, ck = fast_model(path)
    _, _, Wn = _base(model, ck)
    m = np.asarray(ck["mean_rate"], float).mean(0)                           # (N,)
    isE = np.arange(len(m)) < model.n_e
    R = np.zeros((2, len(RATE_BINS)), int)                                    # [E, I] x (1 silent + bins)
    G = np.zeros(2)
    for k, sel in enumerate((isE, ~isE)):
        lr = np.log10(np.maximum(m[sel], 1e-12))
        R[k, 0] = (lr < RATE_BINS[0]).sum()
        R[k, 1:] = np.histogram(np.clip(lr[lr >= RATE_BINS[0]], None, RATE_BINS[-1] - 1e-9), RATE_BINS)[0]
        G[k] = gini(m[sel])
    W = np.zeros((4, len(W_BINS) - 1), int)
    N = np.zeros(4, int)
    pop = {"E": isE, "I": ~isE}
    for k, q in enumerate(QUADS):
        w = Wn[np.ix_(pop[q[0]], pop[q[1]])]
        w = w[w > THRESH]
        N[k] = w.size
        W[k] = np.histogram(np.clip(np.log10(w), W_BINS[0], W_BINS[-1] - 1e-9), W_BINS)[0]
    return R, G, W, N


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    d = networks()
    from multiprocessing import Pool
    with Pool(a.jobs) as pool:
        res = pool.map(one, list(d.path), chunksize=4)
    R, G, W, N = (np.array([r[k] for r in res]) for k in range(4))
    out = CACHE / "dist_hist.npz"
    np.savez_compressed(out, run=np.array([str(v) for v in d.run]), point=np.array([str(v) for v in d.point]),
                        seed=d.seed.values, rate_bins=RATE_BINS, w_bins=W_BINS, rate=R, gini=G, w=W, n_syn=N,
                        quads=np.array(QUADS))
    print(f"-> {out}: {len(d)} networks; silent (rate < 1e-3) E {R[:, 0, 0].sum()}, I {R[:, 1, 0].sum()} neurons; "
          f"kept synapses {N.sum()}")


if __name__ == "__main__":
    main()
