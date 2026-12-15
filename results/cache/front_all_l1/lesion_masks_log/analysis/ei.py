import numpy as np, os
D = os.path.expanduser("~/canonical_mc/results/cache/front_all_l1")
order = ["control", "f60", "f46", "f35", "f25", "f19", "f63", "f42", "f10"]
print("I fraction: active | chosen groups | single-lesion top-k (same sizes) | optimised top-16 (all lams) ; group_members/units index check")
for p in order:
    for s in range(3):
        f = f"{D}/l1front/{p}_s{s}_masks.npz"
        if not os.path.exists(f): continue
        z = np.load(f); ne = int(z["n_e"]); u = z["units"]
        act_I = (u >= ne).mean()
        gm = z["group_members"]; gm = gm[gm >= 0]; sm = z["single_members"]; sm = sm[sm >= 0]
        G = z["gates"]                                    # (lam, task, N) keep values over all N? check shape
        N = G.shape[-1]
        idx = u if N == len(u) else np.arange(N)
        top = []
        for li in range(3):
            for a in range(20):
                g = G[li, a]
                order_ = np.argsort(g)[:16]               # most clamped
                top.append(idx[order_])
        top = np.concatenate(top)
        ok = np.isin(gm, u).all() and np.isin(sm, u).all()
        print(f"{p:7s} {s}  {act_I:.2f} | {(gm>=ne).mean():.2f} | {(sm>=ne).mean():.2f} | {(top>=ne).mean():.2f} ; in-units {ok} N_gate {N} n_units {len(u)}")
