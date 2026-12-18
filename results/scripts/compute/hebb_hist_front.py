"""Activity-correlation histograms for every network of the front (part hebb of front_all.py).

Per network (front_all.networks()): the matrices sig_within and noise that part hebb saved in
runs/hebb_mats/<run>/<point>_s<seed>.npz (float16, active neurons `units`) and connected = |W| / c_pre > 0.01 as
part l2l, per type E->E, E->I, I->E, I->I (pre -> post). Histogram of the correlation over [-1, 1] in 40 bins,
separately for connected and unconnected pairs (pairs with a finite correlation), each as a fraction of its pairs; the
AUC of the same values and masks. Layout as l2l_hist.npz, once per measure (hist_<C>, n_<C>, auc_<C>). Check: the
active neurons equal those of _base, and the AUC from the float16 matrices vs the cached part-hebb AUC (float64).

    CMC_FRONT=l1 python results/scripts/compute/hebb_hist_front.py   -> results/cache/front_all_l1/hebb_hist.npz
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import json

import numpy as np

from front_all import CACHE, HEBB_MATS, QUADS, THRESH, _auc, _base, fast_model, networks

BINS = np.linspace(-1, 1, 41)
MEASURES = ("sig_within", "noise")


def one(path, mats):
    model, _, ck = fast_model(path)
    _, active, Wn = _base(model, ck)
    z = np.load(mats)
    units = z["units"].astype(int)
    assert np.array_equal(units, np.flatnonzero(active)), "active neurons differ from part hebb's"
    C = Wn[np.ix_(units, units)] > THRESH
    isE = units < model.n_e
    off = ~np.eye(len(units), dtype=bool)
    pop = lambda c: isE if c == "E" else ~isE
    H, N, A = {}, {}, {}
    for m in MEASURES:
        S = z[m].astype(np.float64)
        H[m], N[m], A[m] = np.zeros((4, 2, 40)), np.zeros((4, 2), int), np.full(4, np.nan)
        for k, q in enumerate(QUADS):
            mk = off & np.outer(pop(q[0]), pop(q[1]))
            s, c = S[mk], C[mk]
            f = np.isfinite(s)
            s, c = s[f], c[f]
            for j, sel in enumerate((c, ~c)):                     # 0 connected, 1 unconnected
                N[m][k, j] = sel.sum()
                if sel.sum():
                    H[m][k, j] = np.histogram(np.clip(s[sel], -1, 1), BINS)[0] / sel.sum()
            A[m][k] = _auc(s, c)
    return H, N, A


def main():
    d = networks()
    H, N, A = {m: [] for m in MEASURES}, {m: [] for m in MEASURES}, {m: [] for m in MEASURES}
    dev = dict.fromkeys(MEASURES, 0.0)
    for i, r in enumerate(d.itertuples()):
        h, n, a = one(r.path, HEBB_MATS / r.run / f"{r.point}_s{r.seed}.npz")
        ref = json.loads((CACHE / r.run / f"{r.point}_s{r.seed}_hebb.json").read_text())
        for m in MEASURES:
            ra = np.array([np.nan if ref[f"auc_{m}_{q}"] is None else ref[f"auc_{m}_{q}"] for q in QUADS], float)
            both = np.isfinite(ra) & np.isfinite(a[m])
            if both.any():
                dev[m] = max(dev[m], float(np.abs(a[m] - ra)[both].max()))
            H[m].append(h[m]), N[m].append(n[m]), A[m].append(a[m])
        if i % 50 == 0:
            print(i, r.run, r.point, r.seed, flush=True)
    out = CACHE / "hebb_hist.npz"
    np.savez_compressed(out, run=np.array([str(v) for v in d.run]), point=np.array([str(v) for v in d.point]),
                        seed=d.seed.values, bins=BINS, quads=np.array(QUADS), measures=np.array(MEASURES),
                        **{f"hist_{m}": np.array(H[m], np.float32) for m in MEASURES},
                        **{f"n_{m}": np.array(N[m]) for m in MEASURES},
                        **{f"auc_{m}": np.array(A[m]) for m in MEASURES})
    print(f"-> {out}: {len(d)} networks; max |AUC (float16 matrices) - cached part hebb AUC (float64)|: "
          + ", ".join(f"{m} {v:.1e}" for m, v in dev.items()))


if __name__ == "__main__":
    main()
