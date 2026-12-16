# Final analysis on front66 (plan, 2026-12-15)

Goal: every cache the deck needs, plus the final k50 component-lesion result, computed for Filippo's L1 rate-cost
front (66 points x 5 seeds). Everything runs on the lab cluster as Slurm jobs. **Analysis only:** this plan never touches
`presentation/` or any figure script, because the deck is being edited on the laptop at the same time. Figures are
made on the laptop from the committed caches.

## Decisions (agreed 2026-12-15)

| Question | Decision |
|---|---|
| Network set | front66, 330 networks. Control = the 3 control seeds of l1front (no budgets, so the rate kind does not matter; same settings apart from the batch size, 70 vs 66). 333 networks in total. |
| Old 70-point front | Kept, untouched. front66 gets its own `CMC_FRONT=f66` and cache `results/cache/front_all_f66/`. |
| k50 method | Frozen: the same code and criterion as the 70-point run, so the results are comparable. All 5 seeds at every point, plus readouts computed from the saved data. |
| Infeasible networks | 55 of 330 (min task acc < 0.6; 4 points have no feasible seed at all). k50 is computed for all of them, the fits use only feasible networks, and the infeasible ones get a separate table. |

## Data

- Source: `/scratch/ga48kuh/canonical_mc_share_2026-12-14/canonical_mc_snapshot/`, which is Filippo's and could be
  deleted at any time.
- Copy into the repo with rsync, then check with `sha256sum -c` (3.3 GB; the root disk has 73 GB free):
  - `runs/moo_zoom/dale_all_front66_ratel1_fanin_150k_yang_seeds0to4/`, without `runs.csv.appended`;
  - `runs/moo/dale_all_nsga3_budget_p48g6_150k_fanin_yang_ratel1/` (search metrics, for the NSGA animation).
- **Never `git add runs/`** (`*.pt` is not gitignored).
- The control already sits in `runs/moo_zoom/dale_all_l1front_fanin_150k_yang_3seed/control/`.

## Code changes (analysis code only)

1. `front_all.py`:
   - add `CMC_FRONT=f66`, with `RUNS_ALL = {"front66": ..., "l1front": ...}`;
   - `SKIP` = every l1front point except `control`;
   - `CACHE` = `results/cache/front_all_f66`;
   - `rate_kind = "l1"` as for l1.
   - `--check` stays refused.
2. `lesion_components_k50_summary.py`: read the run names from `front_all` instead of the hard-coded `l1front`, and add
   the final readouts below.
3. `lesion_components_k50.py` and `lesion_fingerprint.py` already take the network set from `front_all.networks()`.
   Check this in the smoke test; leave the method untouched.
4. `slurm/`: one driver per stage (below), each with `--front=f66`.
5. **Not touched:**
   - `front_map_style.py` (it needs f66 axis limits for the maps: a laptop job);
   - all `fig_*` and `*_front_map.py` scripts;
   - `lesion_ring.py` (it writes into `presentation/`);
   - `cmc/`.

## What the deck needs, and the job that makes it

| Deck slide(s) | Needs | Job |
|---|---|---|
| The front, top view, 3 → 5 seeds | `runs.csv` only | none |
| NSGA-III animation | search `runs.csv` | none (copy) |
| Trends: how to read, synapses kept / neurons active, E vs I drive | parts `weights`, `sparse`, `popsparse`, `tv` | CPU |
| Trends: rates and synaptic weights | `dist_hist.npz` (`dist_hist_front.py`) | CPU, after the parts |
| Connected neurons fire together (4 slides, origin, strong synapses) | part `hebb` + `hebb_hist.npz` (`hebb_hist_front.py`, from `runs/hebb_mats/`) | CPU (simulation) |
| Motifs across the front (2 n, 3 n with inh, 3 E, all) | parts `motifs9d` (+ `motifs9` for the shuffle null) | CPU |
| Like-to-like map, histograms, strongest synapses | parts `l2l`, `l2ltop` + `l2l_hist.npz` | CPU |
| Groups of neurons: how distinct (silhouette) | part `tv` | CPU |
| Lesion matrices, specific loss, shared units → damage | parts `lesion` (+ `lesionw`) | GPU |
| A wiring budget removes redundancy (fingerprints) | `lesion_fingerprint.py` → `*_fingerprint.npz` | GPU |
| **k50 components (new result)** | `lesion_components_k50.py` → `*_components.npz` + summary | GPU, after fingerprints |
| Lesions teach us what a unit does (ring) | `lesion_ring.py` on 4 example networks | **laptop** (writes to `presentation/`) |
| Explainers (trial, task variance, like-to-like, lesion demo) | one example network, picked from front66 | laptop |

## What we do not run

- `lesion_masks.py` (per-task masks): replaced by k50.
- NMF, minimal pairs, family re-scoring: exploratory steps on 17 networks; k50 answers the same question across the front.
- `triads_dense.py`, part `motifs` (old triad census): no slide uses them. Run them only if a slide comes back.
- L2 appendix slides, `selectivity`, the like-to-like example, `--check`, the probe and pilot networks (not on the
  front).

## Stages (Slurm, chained with `--dependency=afterok`)

| Stage | Where | What | Estimate |
|---|---|---|---|
| 0 | login node | copy + checksums; code changes; smoke test of every part on control:0 and one front point, with timings; fix the estimates below | ~30 min |
| 1a | cpu-parallel array, 16 shards | `front_all.py --parts l2l,tv,motifs9,motifs9d,weights,sparse,l2ltop,popsparse,hebb` | ~2-4 h (hebb dominates; measured in stage 0) |
| 1b | gpu, 2 jobs x 1 A40, 2 workers each | `front_all.py --parts lesion,lesionw --device cuda`, then `lesion_fingerprint.py` (~80 s per network) | ~3 h |
| 2 | gpu, same 2 jobs, after 1b | `lesion_components_k50.py` on all 333 networks (5-7 min each), seed 0 of every point first, then seeds 1-4 | ~9 h |
| 3 | cpu, after 1a + 2 | `front_all.py --aggregate --no-figs`; `dist_hist_front.py`, `l2l_hist_front.py`, `hebb_hist_front.py`; k50 summary; DONE.txt | ~30 min |

Total about 12-14 h wall time if both A40s are free. Each part is cached per network, so any stage can be resubmitted
and skips what is done.

**Stage 0 results (2026-12-15, smoke jobs 41053 CPU / 41054 GPU, control:0 and g0_00:0):**
- **Copy:** 330 networks + search, all 334 files pass `sha256sum -c`.
- **Times per network:**
  - weights, sparse < 1 s; tv, l2l, l2ltop, motifs9d 4 s; motifs9 2 s; popsparse 14 s; hebb 60 s (8 threads);
  - lesion 25 s + lesionw 12 s (A40);
  - fingerprint 30 s (A40);
  - k50 380 s (A40, one worker).
- **Revised estimates:** CPU stage ~1.5 h on 8 array tasks; GPU stage ~1 h lesion + fingerprints, then k50
  333 x ~6.5 min / 4 workers ≈ 9 h.
- **Check against the 70-point caches** (control:0 is the same network under the same run name):
  - weights, sparse, l2l, l2ltop, lesion, lesionw identical;
  - motifs9 / motifs9d / tv / popsparse within 1e-7 relative (float32 order);
  - hebb within 2e-5 (noise repeats);
  - fingerprint bit-identical;
  - k50 memory = 36 as before.

**Jobs (`slurm/f66/`, submitted by `submit.sh`):**
- `cpu.sjob`: array of 8, the CPU parts.
- `gpu.sjob` x 2: lesion and lesionw for its shard, then 2 work-stealing workers (`gpu_worker.sh`: fingerprint, then
  k50, per network from `~/f66/queue.txt`; control first, then seed 0 of every point, then seeds 1-4).
- `gpu.sjob` retry round: runs after both GPU jobs (`afterany`) with fresh claims, and redoes every network still
  missing an output.
- `final.sjob`: runs after everything (`afterany`):
  - fills any gap on CPU, then `--aggregate --no-figs`;
  - the three histogram tables;
  - `lesion_components_f66_summary.py`;
  - `front66_check.py` (`CHECK.txt`);
  - `DONE.txt`.

State (queue, claims, logs) lives in `~/f66/` and stays out of git.

**Rule detail fixed before any front66 k50 result:** the seed-SD rule ("seed SD < 0.5 x front SD") applies to the size
slopes. For separability, the cluster bootstrap over points is the seed-aware test: a point's seeds are resampled
together, so disagreement between seeds widens the CI.

## k50 on front66: pre-registered readouts

These stay as in section 10 of `lesion_masks_REPORT.md`:
- the criterion (≥ 50% of the margin over the with-tasks, ≤ 5 points off-target);
- the 8 computations, the 3 lambdas, the k grid;
- the controls (random sets with the same E/I mix, single-lesion top-k).

The only change is that the fits use every feasible seed, not seed 0 only.

1. **Separability map:** a Firth logistic of separable ~ log10 rate budget + log10 wiring budget, over feasible networks,
   with CIs from a bootstrap over points (seeds of a point stay together).
2. **Size map:** OLS of log10 k50 on the same predictors, with the same point bootstrap, for every C separable in ≥ 20
   networks. The same fit for k50 / active neurons, which was exploratory before and is pre-registered now.
3. **Seed reproducibility,** per C:
   - the fraction of points where all feasible seeds agree on separable;
   - within-point SD of log10 k50 against the spread across the front.
   - A budget effect counts only if its CI excludes 0 **and** the within-point SD is below half the front spread.
4. **Evenness** (new, from the saved sweeps): at k50, the min and median normalised drop over the with-tasks, so a group
   that breaks one with-task fully and spares the rest becomes visible.
5. **Comparison with the 70-point front:** the slopes and separability rates side by side. The two fronts have
   different points, so only fitted quantities are compared.
6. **Infeasible networks:** a separate table with k50 and the undefined tasks.

Outcomes A-D as in section 10.1, decided by the rules above. The result goes to a new section 11 of the report,
`lesion_components_f66_summary.txt` and `front_all_f66/DONE.txt`.

## Deliverables (committed from amygdala; pulled to the laptop with a git bundle and scp)

- `results/cache/front_all_f66/`:
  - `front66/*.json|*.npz` (per-network caches);
  - `metrics.csv`, `metrics_points.csv`;
  - `dist_hist.npz`, `l2l_hist.npz`, `hebb_hist.npz`;
  - the k50 summary, `DONE.txt`, this plan.
- `front_all.py` with `CMC_FRONT=f66`, the k50 summary script, the slurm drivers.
- **Not committed:** networks, `runs/hebb_mats/`, Slurm logs.

## Then, on the laptop

- add `f66` to `front_map_style.py` (CACHE, axis limits, `N_POINTS = 66`, plus the control);
- rerun the figure scripts with `CMC_FRONT=f66`, light and dark;
- pick the example networks for the explainers and `lesion_ring.py`;
- rebuild the `.js` assets.
