# results/cache/front_all_f66 — front66 (`CMC_FRONT=f66`)

The deck's main network set since 2026-12-15.

- **Networks (333):** front66 = `runs/moo_zoom/dale_all_front66_ratel1_fanin_150k_yang_seeds0to4` (the 66 front points
  of Filippo's L1 rate-cost NSGA-III search `runs/moo/dale_all_nsga3_budget_p48g6_150k_fanin_yang_ratel1`, seeds 0-4,
  330 networks, 150k steps, fanin) plus the 3 unconstrained seeds (`control`) of the L1 front
  `runs/moo_zoom/dale_all_l1front_fanin_150k_yang_3seed`. Weights are not in git (RULES.md section 2); the run tables are.
- **Per network** (`front66/<point>_s<seed>_<part>`, `l1front/control_s<seed>_<part>`): the `front_all.py` parts
  (`l2l`, `l2ltop`, `tv`, `sparse`, `weights`, `popsparse`, `motifs9`, `motifs9d`, `lesion`, `lesionw`, `hebb` as
  `.json`), clamping fingerprints (`lesion_fingerprint.py`, `_fingerprint.npz`) and the k50 smallest groups
  (`lesion_components_k50.py`, `_components.npz`).
- **Aggregates:** `metrics.csv` / `metrics_points.csv` (`front_all.py --aggregate`; generated, never merge by hand),
  `dist_hist.npz` / `dist_gini.npz`, `l2l_hist.npz`, `hebb_hist.npz`, `triads_dense.csv`, `tv_ei_front.npz`,
  `lesion_components.csv`, `lesion_units_col.csv`, `takeaway_*`, `sil_fixed_n/`, the k50 summary
  `lesion_components_f66_summary.txt`; `PLAN.md` (the plan of the run), `CHECK.txt` / `DONE.txt` (`front66_check.py`).
- **Made by:** commit `b08fdac3` (2026-12-16, lab cluster, `slurm/f66/`), later additions in `85cddd51` and `d5ad8968`.
- **Rebuild** (needs the weights; on a cluster see `slurm/f66/`):

```bash
CMC_FRONT=f66 python results/scripts/compute/front_all.py --parts l2l,tv,sparse,weights,popsparse,motifs9,motifs9d,l2ltop,hebb --jobs 4
CMC_FRONT=f66 python results/scripts/compute/front_all.py --parts lesion,lesionw --device cuda --jobs 2
CMC_FRONT=f66 python results/scripts/compute/lesion_fingerprint.py      # then lesion_components_k50.py (GPU, slurm/f66/gpu_worker.sh)
CMC_FRONT=f66 python results/scripts/compute/front_all.py --aggregate --no-figs
CMC_FRONT=f66 python results/scripts/compute/dist_hist_front.py --jobs 8   # and l2l_hist_front.py, hebb_hist_front.py,
                                                                           # triads_dense.py, tv_ei_front_data.py, ...
CMC_FRONT=f66 python results/scripts/compute/lesion_components_f66_summary.py
CMC_FRONT=f66 python results/scripts/compute/front66_check.py
```

Which figure uses which file: `results/INDEX.md`.
