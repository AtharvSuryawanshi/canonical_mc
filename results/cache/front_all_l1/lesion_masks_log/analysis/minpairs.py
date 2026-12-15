"""Minimal-pair dissociations from the saved lesion-mask sweeps (no new simulation).

A minimal pair (A, B) is two Yang tasks that differ by one computational component (memory, anti mapping, context
gating, modality, integration, match rule, go/no-go, timing). For every probe set in a network's sweep (target task t,
lam, top-k by gate; held-out accuracy on all 20 tasks) we ask:

  s(A|B) = the largest normalised damage on A, drop_A / (acc0_A - chance_A), over all probe sets that keep B within
           TOL (5 pp) of intact. Any probe set counts, whatever its target (every set was optimised to spare all
           non-target tasks, B included, so this is conservative).
  A > B dissociation: s(A|B) >= 0.5 (the brief's "break" level).  Double dissociation: both directions.
  breakable(A): some probe set reaches drop_A >= 0.5 margin at all (ignoring B). A one-way failure where A is not
           breakable is "A unbreakable", not "no dissociation".

Reference: the same test over all non-minimal task pairs (pairs differing in several components), and among those the
pairs from different families. Tasks with margin < 0.1 are left out (undefined).
"""
import itertools
import os
import socket
import time

import numpy as np

D = os.path.expanduser("~/canonical_mc/results/cache/front_all_l1")
TOL, BREAK, MIN_MARGIN = 0.05, 0.5, 0.1
ORDER = ["control", "f60", "f46", "f35", "f25", "f19", "f63", "f42", "f10"]
FAMILY = {"Go": ["fdgo", "reactgo", "delaygo"], "Anti": ["fdanti", "reactanti", "delayanti"],
          "DM": ["dm1", "dm2", "contextdm1", "contextdm2", "multidm"],
          "DlyDM": ["delaydm1", "delaydm2", "contextdelaydm1", "contextdelaydm2", "multidelaydm"],
          "Match": ["dmsgo", "dmsnogo", "dmcgo", "dmcnogo"]}
PAIRS = {  # component: [(task without, task with)]  (direction only for reading; both directions are tested)
    "memory": [("fdgo", "delaygo"), ("fdanti", "delayanti"), ("dm1", "delaydm1"), ("dm2", "delaydm2"),
               ("contextdm1", "contextdelaydm1"), ("contextdm2", "contextdelaydm2"), ("multidm", "multidelaydm")],
    "anti": [("fdgo", "fdanti"), ("reactgo", "reactanti"), ("delaygo", "delayanti")],
    "context": [("dm1", "contextdm1"), ("dm2", "contextdm2"), ("delaydm1", "contextdelaydm1"),
                ("delaydm2", "contextdelaydm2")],
    "modality": [("dm1", "dm2"), ("contextdm1", "contextdm2"), ("delaydm1", "delaydm2"),
                 ("contextdelaydm1", "contextdelaydm2")],
    "integrate": [("contextdm1", "multidm"), ("contextdm2", "multidm"), ("contextdelaydm1", "multidelaydm"),
                  ("contextdelaydm2", "multidelaydm")],
    "match rule": [("dmsgo", "dmcgo"), ("dmsnogo", "dmcnogo")],
    "go/no-go": [("dmsgo", "dmsnogo"), ("dmcgo", "dmcnogo")],
    "timing": [("fdgo", "reactgo"), ("fdanti", "reactanti")],
}
MINIMAL = {frozenset(p) for ps in PAIRS.values() for p in ps}


def load(p, s):
    f = f"{D}/l1front/{p}_s{s}_masks.npz"
    if not os.path.exists(f):
        return None
    z = np.load(f)
    T = list(z["tasks"])
    acc0, ch = z["acc0"], z["chance"]
    S = z["sweep_acc"].reshape(-1, len(T))                     # (lam*target*k, 20) probe sets
    S = S[~np.isnan(S).any(1)]
    drop = acc0[None] - S                                        # accuracy drop per probe set and task
    marg = acc0 - ch
    return T, drop, marg


def s_score(drop, marg, a, b):
    keep = drop[:, b] <= TOL
    if not keep.any():
        return 0.0
    return float(np.clip(drop[keep, a] / marg[a], 0, 1).max())


def main():
    print(f"{socket.gethostname()}  {time.strftime('%Y-%m-%d %H:%M')}")
    print(__doc__.strip().splitlines()[0])
    print(f"TOL {TOL}, BREAK {BREAK}, MIN_MARGIN {MIN_MARGIN}\n")
    fam = {t: f for f, ts in FAMILY.items() for t in ts}
    comp_tab = {c: {} for c in PAIRS}                           # component -> point -> list of (double, one-way)
    ref = {}                                                      # point -> (minimal rate, nonminimal rate, cross-family)
    detail = []
    for p in ORDER:
        for s in range(3):
            r = load(p, s)
            if r is None:
                continue
            T, drop, marg = r
            ix = {t: i for i, t in enumerate(T)}
            ok = marg >= MIN_MARGIN
            brk = np.array([(drop[:, i] / marg[i] >= BREAK).any() if ok[i] else False for i in range(20)])
            for c, ps in PAIRS.items():
                for A, B in ps:
                    a, b = ix[A], ix[B]
                    if not (ok[a] and ok[b]):
                        detail.append((p, s, c, A, B, None, None, "undefined (margin < 0.1)"))
                        continue
                    sab, sba = s_score(drop, marg, a, b), s_score(drop, marg, b, a)
                    da, db = sab >= BREAK, sba >= BREAK
                    kind = ("double" if da and db else f"{A} only" if da else f"{B} only" if db else "none")
                    if kind == "none" and not (brk[a] and brk[b]):
                        kind += " (" + ",".join(t for t, i in ((A, a), (B, b)) if not brk[i]) + " unbreakable)"
                    detail.append((p, s, c, A, B, sab, sba, kind))
                    comp_tab[c].setdefault(p, []).append((da and db, da or db))
            # reference over all task pairs
            rates = {"minimal": [], "non-minimal": [], "cross-family": []}
            for a, b in itertools.combinations(range(20), 2):
                if not (ok[a] and ok[b]):
                    continue
                dd = s_score(drop, marg, a, b) >= BREAK and s_score(drop, marg, b, a) >= BREAK
                key = "minimal" if frozenset((T[a], T[b])) in MINIMAL else "non-minimal"
                rates[key].append(dd)
                if fam[T[a]] != fam[T[b]]:
                    rates["cross-family"].append(dd)
            ref.setdefault(p, []).append({k: (np.mean(v) if v else np.nan, len(v)) for k, v in rates.items()})

    print("=== per component: fraction of (pair x seed) with a DOUBLE dissociation [one-way or double], per point")
    hdr = "component    " + "".join(f"{p:>12s}" for p in ORDER) + "      all"
    print(hdr)
    for c in PAIRS:
        row, allv = f"{c:12s} ", []
        for p in ORDER:
            v = comp_tab[c].get(p, [])
            allv += v
            row += f"{'':>12s}" if not v else f"  {np.mean([x[0] for x in v]):.2f} [{np.mean([x[1] for x in v]):.2f}]"
        row += f"  {np.mean([x[0] for x in allv]):.2f} [{np.mean([x[1] for x in allv]):.2f}] n={len(allv)}"
        print(row)

    print("\n=== reference: double-dissociation rate over task pairs (mean over seeds; n pairs per network)")
    print("point    n_seeds   minimal      non-minimal   cross-family")
    for p in ORDER:
        v = ref.get(p)
        if not v:
            continue
        m = {k: np.nanmean([x[k][0] for x in v]) for k in v[0]}
        n = {k: v[0][k][1] for k in v[0]}
        print(f"{p:8s} {len(v):3d}      {m['minimal']:.2f} ({n['minimal']:2d})   {m['non-minimal']:.2f} ({n['non-minimal']:3d})"
              f"    {m['cross-family']:.2f} ({n['cross-family']:3d})")

    print("\n=== every pair: s(A|B) = max normalised damage on A with B within 5 pp, and the reverse")
    print("point   s  component    A                B                s(A|B) s(B|A)  result")
    for p, s, c, A, B, sab, sba, kind in detail:
        if sab is None:
            print(f"{p:7s} {s}  {c:11s}  {A:16s} {B:16s}   --     --    {kind}")
        else:
            print(f"{p:7s} {s}  {c:11s}  {A:16s} {B:16s}  {sab:.2f}   {sba:.2f}   {kind}")


if __name__ == "__main__":
    main()
