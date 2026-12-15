import numpy as np, re, glob, os
D = os.path.expanduser("~/canonical_mc/results/cache/front_all_l1")
FAMILY = {"Go": ["fdgo", "reactgo", "delaygo"], "Anti": ["fdanti", "reactanti", "delayanti"],
          "DM": ["dm1", "dm2", "contextdm1", "contextdm2", "multidm"],
          "DlyDM": ["delaydm1", "delaydm2", "contextdelaydm1", "contextdelaydm2", "multidelaydm"],
          "Match": ["dmsgo", "dmsnogo", "dmcgo", "dmcnogo"]}
hdr = {}
for l in open(f"{D}/lesion_masks_summary.txt"):
    m = re.match(r"=== (\S+) seed (\d) +\(rate_budget (\S+), conn_budget (\S+), min_task_acc (\S+)\); (\d+) active", l)
    if m: hdr[(m[1], int(m[2]))] = (float(m[3]), float(m[4]), float(m[5]), int(m[6]))
order = ["control", "f60", "f46", "f35", "f25", "f19", "f63", "f42", "f10"]
nan_note = 0
rows = []
for p in order:
    for s in range(3):
        f = f"{D}/l1front/{p}_s{s}_masks.npz"
        if not os.path.exists(f): continue
        z = np.load(f); T = list(z["tasks"]); kg = z["k_grid"]
        fam = np.array([next(F for F, ts in FAMILY.items() if t in ts) for t in T])
        acc0, ch = z["acc0"], z["chance"]; S = z["sweep_acc"]          # (lam, target, k, measured)
        dmg = acc0[None, None, None, :] - S                              # accuracy drop
        nan_note += np.isnan(S).any(axis=-1).sum()
        res = {}
        for tol in (0.05, 0.10):
            ok_task = ok_fam = undefined = 0; ks_t = []; ks_f = []; fam_broken = []
            for a in range(20):
                marg = acc0[a] - ch[a]
                if marg < 0.1: undefined += 1; continue
                same = (fam == fam[a]) & (np.arange(20) != a); other = fam != fam[a]
                best_t = best_f = None
                for ki, k in enumerate(kg):
                    for li in range(3):
                        d = dmg[li, a, ki]
                        if np.isnan(d).any(): continue
                        if d[a] < 0.5 * marg: continue
                        if best_t is None and np.delete(d, a).max() <= tol: best_t = k
                        if best_f is None and d[other].max() <= tol: best_f = (k, d[same].mean() if same.any() else np.nan)
                    if best_t is not None and best_f is not None: break
                if best_t is not None: ok_task += 1; ks_t.append(best_t)
                if best_f is not None: ok_fam += 1; ks_f.append(best_f[0]); fam_broken.append(best_f[1])
            res[tol] = (ok_task, ok_fam, undefined, np.median(ks_f) if ks_f else np.nan, np.nanmean(fam_broken) if fam_broken else np.nan)
        # family specificity of the chosen groups (D_set): mean same-family vs other-family damage
        Dm = np.clip(z["D_set"], 0, None); n = np.arange(20)
        same_m = np.mean([Dm[a][(fam == fam[a]) & (n != a)].mean() for a in n])
        oth_m = np.mean([Dm[a][fam != fam[a]].mean() for a in n])
        rb, cb, mta, nact = hdr[(p, s)]
        rows.append((p, s, rb, cb, mta, nact, res, same_m, oth_m))
print(f"(NaN sweep cells skipped: {nan_note}; stage B ks only exist for tasks without a 5-pp task group)\n")
print("point s  rate_b  conn_b  minacc act | 5pp: task fam undef medk famdmg | 10pp: task fam medk | D_set same/other fam dmg")
for p, s, rb, cb, mta, nact, res, sm, om in rows:
    a, b = res[0.05], res[0.10]
    print(f"{p:7s} {s} {rb:7.4f} {cb:7.4f}  {mta:.2f} {nact:4d} | {a[0]:2d}  {a[1]:2d}  {a[2]:2d}  {a[3]:4.0f}  {a[4]:.2f} | {b[0]:2d}  {b[1]:2d} {b[3]:4.0f} | {sm:.2f} / {om:.2f} = {sm/max(om,1e-9):.2f}")
