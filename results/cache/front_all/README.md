# results/cache/front_all — the L2 rate-cost front (`CMC_FRONT=l2`, the default of `front_all.py`)

The deck's network set until 2026-12-04 (rate cost = mean squared rate). Superseded by the L1 fronts but kept: the
older appendix figures and the L1-vs-L2 comparison read it.

- **Networks (490, 98 budget points):** Filippo's 90 front points x 5 seeds
  (`front90/`, `runs/moo_zoom/dale_all_front90_fanin_150k_yang_seeds1to4`, 4.5 GB, weights not in git), our 5 points x 5
  seeds (`front4/`, `runs/moo_zoom/dale_all_woutfree_fanin_front4_5seed_150k_yang`: control, loose, firing, wiring,
  both) and the older 4 points x 5 seeds (`4pt/`, `runs/moo_zoom/dale_all_woutfree_fanin_4pt_5seed_150k_yang`: A3, B0, C0).
- **Per network** (`<run>/<point>_s<seed>_<part>.json`): the `front_all.py` parts `l2l`, `l2ltop`, `tv`, `motifs`,
  `motifs9`, `sparse`, `weights`, `popsparse`, `lesion`, `lesionw`.
- **Aggregates:** `metrics.csv` / `metrics_points.csv` (generated, never merge by hand), `l2l_hist.npz`.
- **Made by:** commit `0a1db2d4` (2026-12-02), parts added up to `15c770c4` (2026-12-04, LRZ AI Systems).
- **Rebuild** (needs the weights): `python results/scripts/compute/front_all.py --parts l2l,tv,motifs --jobs 4`, ...,
  then `python results/scripts/compute/front_all.py --aggregate` (also redraws the overview figures in `results/front_all/`).
