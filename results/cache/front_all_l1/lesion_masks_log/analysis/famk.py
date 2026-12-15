import numpy as np, os
D = os.path.expanduser("~/canonical_mc/results/cache/front_all_l1")
FAMILY = {"Go": ["fdgo", "reactgo", "delaygo"], "Anti": ["fdanti", "reactanti", "delayanti"],
          "DM": ["dm1", "dm2", "contextdm1", "contextdm2", "multidm"],
          "DlyDM": ["delaydm1", "delaydm2", "contextdelaydm1", "contextdelaydm2", "multidelaydm"],
          "Match": ["dmsgo", "dmsnogo", "dmcgo", "dmcnogo"]}
order = ["control", "f60", "f46", "f35", "f25", "f19", "f63", "f42", "f10"]
print("fixed k; per target the lam with the best own - other-family damage; tasks with margin < 0.1 skipped; mean over targets")
print("point s |  k=8: own  same  other  ratio |  k=16: own  same  other  ratio | k=16 per family: own-family dmg / other dmg")
agg = {}
for p in order:
    for s in range(3):
        f = f"{D}/l1front/{p}_s{s}_masks.npz"
        if not os.path.exists(f): continue
        z = np.load(f); T = list(z["tasks"]); kg = list(z["k_grid"])
        fam = np.array([next(F for F, ts in FAMILY.items() if t in ts) for t in T]); n = np.arange(20)
        acc0, ch = z["acc0"], z["chance"]; S = z["sweep_acc"]
        out = []; perfam = {}
        for k in (8, 16):
            ki = kg.index(k); O = []; Sm = []; Ot = []
            for a in n:
                marg = acc0[a] - ch[a]
                if marg < 0.1: continue
                same = (fam == fam[a]) & (n != a); other = fam != fam[a]
                best = None
                for li in range(3):
                    d = np.clip(acc0 - S[li, a, ki], 0, None)
                    own = d[a] / marg; sc = own - d[other].mean()
                    if best is None or sc > best[0]: best = (sc, own, d[same].mean(), d[other].mean())
                O.append(best[1]); Sm.append(best[2]); Ot.append(best[3])
                if k == 16: perfam.setdefault(fam[a], []).append((best[2], best[3]))
            O, Sm, Ot = map(np.mean, (O, Sm, Ot)); out += [O, Sm, Ot, Sm / Ot]
        pf = "  ".join(f"{F}:{np.mean([x[0] for x in v]):.2f}/{np.mean([x[1] for x in v]):.2f}" for F, v in perfam.items())
        agg.setdefault(p, []).append(out)
        print(f"{p:7s} {s} | {out[0]:.2f}  {out[1]:.2f}  {out[2]:.2f}  {out[3]:4.1f} | {out[4]:.2f}  {out[5]:.2f}  {out[6]:.2f}  {out[7]:4.1f} | {pf}")
print("\nseed means (k=16): own same other ratio")
for p, v in agg.items():
    v = np.array(v); print(f"{p:7s} n={len(v)}  {v[:,4].mean():.2f}  {v[:,5].mean():.2f}  {v[:,6].mean():.2f}  {v[:,7].mean():.1f}" + (f"  (ratio sd {v[:,7].std():.2f})" if len(v) > 1 else ""))
