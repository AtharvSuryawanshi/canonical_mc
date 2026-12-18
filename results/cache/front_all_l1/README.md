# results/cache/front_all_l1 — the 3-seed L1 front (`CMC_FRONT=l1`)

The deck's network set from 2026-12-07 to 12-14 (before front66); still read for the L1-vs-L2 comparison, the
memory-ring clamping slide (`lesion_ring.py`) and some appendix figures.

- **Networks (210):** `runs/moo_zoom/dale_all_l1front_fanin_150k_yang_3seed`: the unconstrained network (`control`) + the
  69 points f00-f68 of the pooled front of three L1 NSGA-III searches (`runs/moo/dale_all_nsga3_budget_p24g4_fanin_150k_yang_l1_ms1..3`),
  3 seeds each; `cmc.moo_zoom --rate-kind l1 --batched`, 150k steps, fanin. Rate cost = mean rate (L1); `metrics.csv`
  has `rate_kind = "l1"`. Weights (132 MB) are not in git; `runs.csv` is.
- **Per network** (`l1front/<point>_s<seed>_<part>`): the `front_all.py` parts as `.json`, `_fingerprint.npz`
  (`lesion_fingerprint.py`), `_masks.npz` (17, `lesion_masks.py`), `_components.npz` (88, `lesion_components_k50.py`).
- **Aggregates:** `metrics.csv` / `metrics_points.csv`, `dist_hist.npz`, `l2l_hist.npz`, `hebb_hist.npz`,
  `triads_dense.csv`, `lesion_components.csv` (+ `_summary.txt`, `_log/`), `lesion_fingerprint_classes.csv`,
  `lesion_masks_*`, `lesion_units_col.csv`.
- **Made by:** commit `7f01d879` (2026-12-07, LRZ AI Systems), extended up to `4a31f6d1` (2026-12-15).
- **Rebuild** (needs the weights): as front_all_f66 with `CMC_FRONT=l1`, e.g.

```bash
CMC_FRONT=l1 python results/scripts/compute/front_all.py --parts l2l --jobs 4
sbatch --array=0-3 slurm/front_all_lrz_cpu.sjob --front=l1 --n-shards 4 --parts weights
CMC_FRONT=l1 python results/scripts/compute/front_all.py --aggregate --no-figs
```
