# k50 component lesions across the L1 front (2026-12-14)

The question: across the L1 front, do the rate and wiring budgets change **which** computations get their own
recurrent neurons, or only **how many** neurons carry each one?

The measurement: per network and per computation C, **k50(C)** is the smallest group of active neurons whose joint
mean-clamp removes at least 50% of the margin on the tasks that need C, while every other task stays within 5 accuracy
points of intact. If no such group exists up to all active neurons, C is not separable (k50 = inf).

## Read in this order

1. `../lesion_masks_REPORT.md`, **section 10**: question, method, pre-registered outcomes, results, limits, and what it
   changes in section 9. Sections 1-9 are the earlier work this builds on (per-task masks, minimal pairs, NMF).
2. `../lesion_components_summary.txt`: every table behind section 10. This includes k50 per network and computation,
   the separability map, the Firth logistic and OLS fits with CIs, seed variability and controls.
3. `DONE.txt`: the one-paragraph result and the list of files.
4. `masks2/PROMPT.md`: the brief the agent ran under. It has the pre-registered outcomes A-D, the decision rules and
   the order of work.
5. `tuwzc1n-amygdala_2026-12-14.log`: the agent's decision log, with timestamps. Every choice made before seeing data
   is here with its reason, and so are the pilot (cuda vs cpu, choice of lambda) and the one analysis change (Firth
   logistic).
6. `analysis/explore.out.txt`: exploratory tables that were not pre-registered: active-neuron counts, and k50 as a
   fraction of active neurons.

## Code (`results/scripts/`)

- `lesion_components_k50.py` computes one network. Its docstring gives the full definition. It imports helpers from
  `lesion_masks.py`, which is unchanged. The design table (which task needs which computation) is `DESIGN` in
  `../lesion_masks_log/analysis/nmf_components.py`.
  ```
  CMC_FRONT=l1 python results/scripts/lesion_components_k50.py --only f63:0 --device cuda --threads 4 --chunk 256
  ```
- `lesion_components_k50_summary.py` writes `lesion_components_summary.txt`.
- `lesion_components_k50_explore.py` writes `analysis/explore.out.txt`.

The networks are `runs/moo_zoom/dale_all_l1front_fanin_150k_yang_3seed` (not in git).

## Data: `../l1front/<point>_s<seed>_components.npz` (88 networks)

- seed 0 of all 70 points;
- seeds 1 and 2 of the 9 core points: control, f19, f63, f10, f60, f46, f35, f25, f42.

`*_components_pilot1{cuda,cpu}.npz` hold the pilot for control:0 and f63:0 with 5 lambdas, as the cuda vs cpu check.

Main keys, with C indexed in the order of `comps`: memory, anti, decision, nogo, match, context, modality, integrate.

| key | shape | meaning |
|---|---|---|
| `k50`, `separable`, `k50_lam` | (8,) | k50 (inf = not separable, nan = undefined), and which lambda gave it |
| `with_tasks`, `without_tasks`, `comp_defined` | (8,) | task lists per C after dropping undefined tasks |
| `members`, `n_E`, `n_I` | (8, n_active) | neuron indices of the k50 group (padded with -1), and its E/I count (index < `n_e` = E) |
| `D_group` | (8, 20) | accuracy drop per task at k50 |
| `ctrl_{group,rand,single}_{on,off,maxoff}` | (8,) | on/off-target damage of the group, of 20 random same-E/I sets, and of the top-k by single-lesion damage |
| `best_on_feasible`, `best_on_feasible_k` | (8,) | best on-target score among k that respect the off-target limit, and its k (for near misses) |
| `gates`, `gate_score` | (3, 8, ...) | optimised gates per lambda and C |
| `sweep_acc` | (3, 8, len(k_grid), 20) | held-out accuracy per lambda, C, k and task (nan = not evaluated after early stop) |
| `acc0`, `chance`, `margin`, `task_defined` | (20,) | intact accuracy, all-clamped accuracy, their difference, margin >= 0.1 |
| `rate_budget`, `conn_budget`, `min_task_acc` | () | the network's budgets (nan for control) and its feasibility |
| `null_flips_max`, `binarised_frac` | | sanity checks: 0 flipped trials with nothing clamped; gates at < 0.1 or > 0.9 |
| `hp`, `timing`, `device`, `host`, `wall_s` | | settings and run info |

## How it was run

A headless agent ran it, 14:50-17:33 on 2026-12-14. It used two `gpu` jobs (40995, 40996), each with 2 workers on one
A40 of tuwzc1n-hypothalamus, at 281-447 s per network. `masks2/` holds the launcher, the job driver and worker, the
config, the work queue and the claims. Only the decision log is in git. These stay on amygdala in this folder:
- the per-network logs `tuwzc1n-hypothalamus_<p>_s<s>.log` and the `worker_gpu*.log` files (`*.log` is gitignored);
- the Slurm `.out` files;
- the agent's raw stream.
