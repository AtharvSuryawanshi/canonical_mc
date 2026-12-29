"""Tables and figure from runs/memgroup_motifs/*.pkl (memgroup_motifs.py; docs/HANDOFF.md 18.29)."""
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

import memgroup_motifs as mw

pd.set_option("display.width", 250, "display.max_columns", 40, "display.precision", 3)
SEL = [("l1front", "control", 0), ("l1front", "control", 2), ("front66", "g0_41", 2), ("front66", "g0_41", 1),
       ("front66", "g0_14", 2), ("front66", "g0_14", 0), ("front66", "g4_06", 0), ("front66", "g3_35", 0)]
allres = mw.load_all()
byk = {(r["run"], r["point"], r["seed"]): r for r in allres}
print(len(allres), "networks analysed")

# ---- selected networks
print("\n=== selected networks")
for key in SEL:
    r = byk[key]
    g = r["groups"]["memory"]
    print(f"\n{key[1]} s{key[2]}  log10 rate {r['lm']:.2f}  log10 wiring {r['lw']:.2f}  memory k50 {g['nE'] + g['nI']} "
          f"({g['nE']} E, {g['nI']} I), active E {r['n_actE']}")
    if "dens_obs" in r:
        do, dn = r["dens_obs"], r["dens_null"]
        print("  p(conn) obs/null: " + "  ".join(f"{k} {do[k]:.3f}/{dn[k]:.3f}" for k in ("mm", "mr", "rm", "rr")))
        dg = r["deg"]
        print(f"  EE degree in/out: memory {dg['in_mem']:.1f}/{dg['out_mem']:.1f}, other active E "
              f"{dg['in_rest']:.1f}/{dg['out_rest']:.1f}")
    for kind in ("count", "weighted"):
        lines = []
        for m in mw.MOTIFS:
            rat, touch, core, p, idx, obs, nm = mw.ratios(r, kind, m, "memory")
            gi = idx["group"][0]
            tr, td = touch[idx["rand"]], touch[idx["deg"]]
            cls = " ".join(f"{c}:{obs[gi, c]:.0f}/{nm[gi, c]:.1f}={rat[gi, c]:.2f}(p{p[gi, c]:.2f})"
                           for c in range(3 if m == "ee_recip" else 4)) if kind == "count" else \
                " ".join(f"{c}:{rat[gi, c]:.2f}(p{p[gi, c]:.2f})" for c in range(3 if m == "ee_recip" else 4))
            lines.append(f"  {kind[:5]} {m:8s} total {obs[gi].sum() / nm[gi].sum():.2f} | touch {touch[gi]:.2f} "
                         f"rand {np.nanmedian(tr):.2f} [{np.nanpercentile(tr, 5):.2f},{np.nanpercentile(tr, 95):.2f}] "
                         f"pct {np.mean(tr < touch[gi]):.2f} deg {np.nanmedian(td):.2f} pct {np.mean(td < touch[gi]):.2f}"
                         f" | classes(members:obs/null=ratio) {cls}")
        print("\n".join(lines))

# ---- population
for kind in ("count", "weighted"):
    for comp in ("memory", "anti"):
        d = mw.summarise(allres, kind, comp)
        print(f"\n=== population {kind} {comp}: {d[['run', 'point', 'seed']].drop_duplicates().shape[0]} networks "
              f"(group E part >= 3)")
        rows = []
        for m, x in d.groupby("motif", sort=False):
            dl = np.log(x.touch) - np.log(x.touch_deg)
            rows.append(dict(motif=m, total=x.total.median(), class0=x.r0.median(), touch=x.touch.median(),
                             touch_rand=x.touch_rand.median(), touch_deg=x.touch_deg.median(),
                             frac_above_deg=(dl > 0).mean(), wilcox_p=wilcoxon(dl.dropna()).pvalue,
                             pct_deg=x.pct_deg.median(), frac_pct95=(x.pct_deg >= 0.95).mean(),
                             core=x.core.median(), core_deg=x.core_deg.median(),
                             share_null=x.share_null.median(), share_exc=x.share_exc.median()))
        print(pd.DataFrame(rows).to_string(index=False))
        if kind == "count" and comp == "memory":
            dm = d
        if kind == "count" and comp == "anti":
            da = d

# correlation of the memory enrichment with the front position
x = dm[dm.motif == "e_clust"]
print("\nmemory e_clust log(touch/touch_deg) vs log costs: corr rate %.2f, wiring %.2f, nE %.2f" % (
    np.corrcoef(np.log(x.touch / x.touch_deg), x.lm)[0, 1], np.corrcoef(np.log(x.touch / x.touch_deg), x.lw)[0, 1],
    np.corrcoef(np.log(x.touch / x.touch_deg), x.nE)[0, 1]))

# ---- figure
names = {"ee_recip": "E↔E reciprocal", "e_fftri": "E feedforward triangle", "e_cycle": "E cycle",
         "e_clust": "clustered E triad"}
fig, ax = plt.subplots(2, 4, figsize=(15, 7.2))
for j, m in enumerate(mw.MOTIFS):
    a = ax[0, j]
    for d, col, lab in ((da, "0.6", "anti group"), (dm, "C3", "memory group")):
        x = d[d.motif == m]
        a.scatter(x.touch_deg, x.touch, s=9, c=col, alpha=0.6, lw=0, label=f"{lab} (n={len(x)})")
    x = dm[dm.motif == m]
    sel = x[[(r, p, s) in SEL for r, p, s in zip(x.run, x.point, x.seed)]]
    a.scatter(sel.touch_deg, sel.touch, s=40, facecolor="none", edgecolor="k", lw=1, label="selected networks")
    lo = min(x.touch_deg.min(), x.touch.min(), 0.9); hi = max(x.touch_deg.max(), x.touch.max())
    a.plot([lo, hi], [lo, hi], "k:", lw=1)
    a.axhline(1, c="0.8", lw=0.8); a.axvline(1, c="0.8", lw=0.8)
    a.set_xscale("log"); a.set_yscale("log")
    a.set_title(names[m], fontsize=11)
    a.set_xlabel("degree-matched random E sets\n(median obs/null, instances touching the set)")
    if j == 0:
        a.set_ylabel("group E neurons\n(obs/null, instances touching the group)")
        a.legend(fontsize=7, loc="upper left")
    b = ax[1, j]
    b.scatter(x.share_null, x.share_exc, s=9, c="C3", alpha=0.6, lw=0)
    hi = np.nanmax([x.share_null.max(), x.share_exc.clip(upper=1).max()])
    b.plot([0, hi], [0, hi], "k:", lw=1)
    b.set_ylim(-0.05, min(1.0, np.nanmax(x.share_exc) * 1.05))
    b.set_xlabel("share of null instances touching memory E")
    if j == 0:
        b.set_ylabel("share of motif excess (obs - null)\ncarried by instances touching memory E")
fig.suptitle("Counted E→E motifs vs the degree-preserving null, split by membership of the memory group", fontsize=12)
fig.tight_layout()
FIG = Path(mw.REPO) / "results/front_all_f66/memgroup_motifs_summary.png"   # analysis figure, not git
FIG.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(FIG, dpi=150)
print("saved", FIG)
