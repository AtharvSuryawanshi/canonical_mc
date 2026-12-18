"""Like-to-like histograms for every network of the front (slide "Like-to-like histograms across the front").

Per network (front_all.networks(), all 490): the similarity r of two neurons' task-variance profiles and
connected = |W| / c_pre > 0.01, exactly as front_all.py part l2l (slide 20; active neurons only, per type
E->E, E->I, I->E, I->I). Histogram of r over [-1, 1] in 40 bins, separately for connected and unconnected pairs, each
as a fraction of its pairs. No simulation: task variance and weights come from the network files. Check: the AUC of
the same r and masks equals the cached part-l2l AUC.

    python results/scripts/compute/l2l_hist_front.py   -> results/cache/front_all/l2l_hist.npz
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import json

import numpy as np

from front_all import CACHE, QUADS, THRESH, _auc, _base, fast_model, networks

BINS = np.linspace(-1, 1, 41)


def one(path):
    model, _, ck = fast_model(path)
    tv, active, Wn = _base(model, ck)
    units = np.flatnonzero(active)
    F = tv[:, units] / tv[:, units].max(0, keepdims=True)
    S = np.corrcoef(F.T)
    C = Wn[np.ix_(units, units)] > THRESH
    isE = units < model.n_e
    off = ~np.eye(len(units), dtype=bool)
    pop = lambda c: isE if c == "E" else ~isE
    H, N, A = np.zeros((4, 2, 40)), np.zeros((4, 2), int), np.zeros(4)
    for k, q in enumerate(QUADS):
        mk = off & np.outer(pop(q[0]), pop(q[1]))
        s, c = S[mk], C[mk]
        for j, m in enumerate((c, ~c)):                       # 0 connected, 1 unconnected
            N[k, j] = m.sum()
            if m.sum():
                H[k, j] = np.histogram(np.clip(s[m], -1, 1), BINS)[0] / m.sum()
        A[k] = _auc(s, c)
    return H, N, A


def main():
    d = networks()
    H, N, A, dev = [], [], [], 0.0
    for i, r in enumerate(d.itertuples()):
        h, n, a = one(r.path)
        ref = json.loads((CACHE / r.run / f"{r.point}_s{r.seed}_l2l.json").read_text())
        ra = np.array([ref[f"auc_{q}"] if ref[f"auc_{q}"] is not None else np.nan for q in QUADS], float)
        dev = max(dev, np.nanmax(np.abs(a - ra)) if np.isfinite(ra).any() else 0.0)
        H.append(h), N.append(n), A.append(a)
        if i % 50 == 0:
            print(i, r.run, r.point, r.seed, flush=True)
    out = CACHE / "l2l_hist.npz"
    np.savez_compressed(out, run=np.array([str(v) for v in d.run]), point=np.array([str(v) for v in d.point]), seed=d.seed.values,
                        bins=BINS, hist=np.array(H, np.float32), n=np.array(N), auc=np.array(A), quads=np.array(QUADS))
    print(f"-> {out}: {len(d)} networks; max |AUC - cached part l2l AUC| = {dev:.2e}")


if __name__ == "__main__":
    main()
