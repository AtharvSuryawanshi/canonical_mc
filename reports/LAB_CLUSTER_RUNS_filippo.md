# Lab-cluster runs on branch `filippo` (started 2026-11-20)

What was run on the lab cluster, what was added to the repo for it, and how to pick the
work up from the stored networks. Nothing in `cmc/` was edited. The scripts, this document and
the result tables are committed; the networks are not (see "Git state").

## 1. Cluster and environment

- Login node `tuwzc1n-amygdala` (172.25.3.237). Slurm. GPU partition `gpu`: `tuwzc1n-hypothalamus`
  and `tuwzc1n-thalamus`, 2 x NVIDIA A40 (46 GB) each. Max 7 days, max 2 GPUs per user, one node per job.
- `/home`, `/opt/software` and `/scratch` are shared with the compute nodes. The repo is `~/canonical_mc`.
- Environment `cmc_env` (Python 3.12, torch 2.15.0+cu132, pymoo 0.6.2), created as in the README:
  `module load miniconda3; conda create -n cmc_env python=3.12; pip install -r requirements.txt; pip install -e .`
  It lives in `/opt/software/conda/userenvs/miniconda/<user>/cmc_env`.
- In a non-login shell `module` and `git` are missing. Use
  `source /opt/software/lmod/lmod/init/bash; module use /opt/software/modulefiles; module load miniconda3 git`.

## 2. Files added

| File | Purpose |
|---|---|
| `slurm/moo_cluster.sjob` | `cmc.moo` on one A40 of the lab cluster. Counterpart of `slurm/moo.sjob` (LRZ), which is unchanged. |
| `slurm/moo_zoom_cluster.sjob` | The same for `cmc.moo_zoom`. Counterpart of `slurm/moo_zoom.sjob`. |
| `reports/LAB_CLUSTER_RUNS.md` | This file. |
| `results/scripts/rebuild_zoom_runs_csv.py` | Regenerates `runs.csv` of a `cmc.moo_zoom` run from its saved networks (section 4). |
| `runs/moo/dale_all_nsga3_budget_p48g6_150k_fanin_yang/` | The search (section 3). Metrics only. |
| `runs/moo_zoom/dale_all_front90_fanin_150k_yang_seeds1to4/` | Seeds 0-4 (not 1-4, see the naming warning in section 4) at the 90 front points; every network saved. |
| `runs/moo/test_smoke_lab/` | 200-step smoke test of the job script. Can be deleted. |

Differences of the two lab job scripts from the LRZ ones:

- partition `gpu`, `--gres=gpu:a40:1`, no `--qos`;
- no `--get-user-env` and no `--export=NONE`: either one leaves the job held here ("user env retrieval failed");
- Lmod is sourced from `/opt/software/lmod/lmod/init/bash` and the environment is activated with
  `module load miniconda3` (there is no `~/miniconda3`).

More GPUs or time are requested on the command line, e.g. `sbatch --gres=gpu:a40:2 --time=4-00:00:00 ...`.

Helper scripts outside the repo, in `/scratch/ga48kuh/cmc_bench/`: `make_points.py` (front of a `cmc.moo`
run -> `--points` string for `cmc.moo_zoom`), `submit_seeds.sh` (the submission of section 4),
`front90_points.txt` (the 90 points), `p48g6_submit_command.txt` (the search command).

## 3. The search: `runs/moo/dale_all_nsga3_budget_p48g6_150k_fanin_yang`

cog20 NSGA-III budget search on the fixed (Yang) task battery. Job 38676, 2 x A40, 59.5 h,
finished 2026-11-23. 48 x 6 generations = 288 networks, training seed 0.

```
sbatch --gres=gpu:a40:2 --time=4-00:00:00 slurm/moo_cluster.sjob \
  --task-battery all --steps 150000 --w-out-init fanin --g 1.0 --seed 0 \
  --pop-size 48 --n-gen 6 --n-partitions 8 \
  --rate-budget-min 0.0003 --rate-budget-max 0.15 --conn-budget-min 0.0015 --conn-budget-max 0.06 \
  --batched --batch-pop 24 --workers 2 --devices cuda:0,cuda:1 \
  --output-dir runs/moo/dale_all_nsga3_budget_p48g6_150k_fanin_yang
```

Deliberate differences from the command in `HANDOFF.md` section 3 (pop 48 x 3, box 0.002-0.15 / 0.002-0.03):

- **6 generations instead of 3.** Generation 0 is a random scatter over the box; only later generations are
  placed by selection.
- **Wider budget box.** Rate minimum 0.002 -> 0.0003, because A3 (rate 0.0011, no wiring limit) is feasible
  on the fixed battery (4 of 5 seeds, worst-task accuracy 0.87-0.96), i.e. below the old box. Wiring maximum
  0.03 -> 0.06, because rate-limited networks with free wiring use 0.044-0.053. Wiring minimum 0.002 -> 0.0015
  as margin around the feasibility edge. Rate maximum unchanged.
  Consequence: this run does not share a box with `runs/moo/dale_all_nsga3_budget_p48g3_50k`.

Result: 239 of 288 feasible, 90 on the front, best worst-task accuracy 0.991, no diverged network.
28 front points have a rate budget below 0.002 and 10 a wiring budget above 0.03. No front point lies
within 10% of a box edge, and every network sampled at the extremes failed (3 with rate budget below
0.00045, 6 with wiring budget below 0.002), so the box brackets the front.

| generation | feasible | best worst-task acc | front points from it |
|---|---|---|---|
| 0 | 36/48 | 0.988 | 10 |
| 1 | 44/48 | 0.991 | 13 |
| 2 | 44/48 | 0.984 | 16 |
| 3 | 40/48 | 0.989 | 16 |
| 4 | 38/48 | 0.988 | 18 |
| 5 | 37/48 | 0.984 | 17 |

**No weights were saved for these networks** (`cmc.moo` stores metrics only): `runs.csv` (one row per
network), `summary.json` (arguments and the front).

Measured cost on an A40, cog20, 150k steps, batched: about 8.4-8.9 ms per network-step for batches of 48 or
more (9.7 ms at 24), i.e. about 0.35-0.4 GPU-hours per network. A batch of 24 took 9.9 h including evaluation.
GPU memory is not a limit (about 45 MB per network during training).

## 4. Seeds at the front: `runs/moo_zoom/dale_all_front90_fanin_150k_yang_seeds1to4`

All 90 front points of the search, re-trained with training seeds 0-4 (450 networks), every network
saved. Submitted 2026-11-25, one job per seed, 34.2 h each. **Complete since 2026-11-29 22:36**: all six
jobs finished without error, 450 networks, 4.5 GB.

**Naming warning: the directory name is misleading.**

- `..._seeds1to4` holds **seeds 0, 1, 2, 3 and 4**. Seed 0 was added after the first jobs were already
  writing to the directory, and the directory was deliberately not renamed. Do not infer the seeds from the
  name; use the `seed` column of `runs.csv` or the `seeds` entry of `summary.json`.
- `front90` means the 90 front points of the search of section 3, a front selected from single seed-0 runs.
  It does not mean these 450 networks lie on a front (see "Results").
- The `checkpoint` column of `runs.csv` is relative to the run directory (`g0_00/seed_00.pt`), so a later
  rename would not invalidate the table; only this document and the stored `output_dir` argument in
  `summary.json` would be out of date.
- The Slurm job names `cmc_zoom_seeds` / `cmc_zoom_seedsB` are the two lanes below, not seed groups.

**Job layout.** Seed 0 was added and the jobs were split into two lanes of one A40
each, so two seeds train at the same time, all into this same directory (`<point>/seed_00.pt` ... `seed_04.pt`):

| lane | Slurm job name | jobs |
|---|---|---|
| A | `cmc_zoom_seeds` | 39145 (seed 1) -> 39147 (seed 3) -> 39156 (seed 0) |
| B | `cmc_zoom_seedsB` | 39174 (seed 2) -> 39175 (seed 4) |
| final | `cmc_zoom_final` | 39189, after all five: `summary.json` for seeds 0-4, then `runs.csv` rebuilt |

Jobs 39146, 39148, 39149 and 39157 of the first layout were cancelled before they started.

- **`runs.csv` and the two lanes.** `cmc.moo_zoom` appends to `runs.csv` without a lock, and the lanes run on
  different nodes over NFS, so two appends at the same moment could lose or garble rows. Every checkpoint
  stores its own row, so the final job regenerates the table from the 450 checkpoints with
  `results/scripts/rebuild_zoom_runs_csv.py <run> --expect 450` (the appended file is kept as
  `runs.csv.appended`). Job 39189 has done this: `runs.csv` has 450 rows and no duplicates. The appended
  file also had all 450 rows (same size, different row order), so no row was lost to the concurrent writes. The script can be run by hand at any time. The network files themselves cannot collide (one file per point and seed).
- **The saved seed-0 networks are a re-training, and they do not reproduce the search.** For seed 0 the
  search's `runs.csv` and this run's `runs.csv` give two different sets of metrics (numbers under "Results").
  The cause was not isolated; the batch size differed (45 here, 24 in the search) and GPU training is not
  bit-reproducible.
- The final job script and the submission scripts are in `/scratch/ga48kuh/cmc_bench/` (`finalize_seeds.sh`,
  `submit_seeds.sh`, `submit_seed0.sh`, `two_lanes.sh`).

Per seed (k = 0..4; lane B used `-J cmc_zoom_seedsB`), with `POINTS` the content of `/scratch/ga48kuh/cmc_bench/front90_points.txt`:

```
sbatch -J cmc_zoom_seeds --dependency=singleton --time=2-12:00:00 slurm/moo_zoom_cluster.sjob \
  --task-battery all --steps 150000 --w-out-init fanin --g 1.0 --points "$POINTS" \
  --batched --batch-pop 45 --workers 1 \
  --output-dir runs/moo_zoom/dale_all_front90_fanin_150k_yang_seeds1to4 --seed k --n-seeds 1
```

### Layout

```
<run>/<point>/seed_00.pt ... seed_04.pt   one file per network
<run>/runs.csv                            one row per network: point, seed, budgets, metrics, feasibility
<run>/summary.json                        arguments, the points, feasible count per point
```

- **Point names** are `g<generation>_<index>`: the row of the search's `runs.csv` with that `generation`
  and `index`. `rate_budget` / `conn_budget` are identical in both files, so the two can be joined on
  the budgets or on the name. The search row is the original seed-0 result (metrics only); the saved `seed_00.pt` is a separate re-training (see above).
- **Each file** (about 10.7 MB, of which 0.6 MB weights and about 10 MB per-step training history) holds
  the weights, config, budgets, training history including the learned rate multiplier, eval metrics,
  feasibility, and per-neuron task variance and mean rate. Total 4.5 GB.

Load a network:

```python
from cmc.train_cog import load_checkpoint
model, config, ck = load_checkpoint("runs/moo_zoom/dale_all_front90_fanin_150k_yang_seeds1to4/g0_00/seed_02.pt")
ck["metrics"], ck["rate_budget"], ck["conn_budget"], ck["task_variance"], ck["history"]["budget"]
```

### Results

408 of 450 networks are feasible (worst-task accuracy >= 0.6, the `feasible_min_task_acc` of `summary.json`).

| seed | feasible | best worst-task acc | median | metabolic cost | wiring cost |
|---|---|---|---|---|---|
| 0 | 83/90 | 0.989 | 0.903 | 0.00093-0.056 | 0.0023-0.046 |
| 1 | 78/90 | 0.973 | 0.869 | 0.00092-0.060 | 0.0023-0.054 |
| 2 | 84/90 | 0.988 | 0.869 | 0.00086-0.056 | 0.0023-0.051 |
| 3 | 85/90 | 0.981 | 0.872 | 0.00088-0.057 | 0.0023-0.045 |
| 4 | 78/90 | 0.981 | 0.881 | 0.00096-0.055 | 0.0023-0.046 |

Cost ranges are over all 90 networks of the seed, feasible or not.

Feasible seeds per point: 68 points 5/5, 11 points 4/5, 5 points 3/5, 4 points 2/5, 1 point 1/5 (`g4_00`),
1 point 0/5 (`g5_34`). The per-point list is in `summary.json` and in `cmc_zoom_final.39189.*.out`.

**Seed 0 here versus seed 0 in the search.** All 90 points were feasible in the search. Re-trained with the
same seed, 83 are. The absolute difference in worst-task accuracy between the search row and the re-trained
network of the same point has median 0.035, mean 0.061 and maximum 0.28. Consequences:

- The front was selected from single runs that carry this much run-to-run variation, so the search rows of
  the front points are favourably selected. Use the five saved networks per point, not the search row, to
  characterise a point.
- Whether the 90 points still form a front after averaging over seeds has not been checked.

### What a seed means here

- Seed k fixes the initial weights and, because each job trains one seed, also the training trials: the
  shared trial stream of a batch is seeded with the seed of its first network. So within a seed all 90
  points start from the same weights and see the same trials (only the budgets differ), and different
  seeds differ in both. This is the same structure as seed 0 in the search.
- Batched networks are not bit-identical to single-network runs with the same seed, and GPU training is
  not bit-reproducible. Do not mix these with unbatched runs in one comparison.
- The front was selected on seed 0 alone. A front point is not guaranteed to be on the front, or even
  feasible, with another seed; `runs.csv` has `is_feasible` per network.

### If a job fails or hits its time limit

Nothing already saved is affected: each network is its own file, written when its batch (45 networks,
about 17 h) has finished. A failed job only loses the batch it was training.

1. The final job (39189) runs whether or not the seed jobs succeeded. It first rebuilds `runs.csv` from
   the networks that exist, so the table is always consistent and has one row per saved network. It prints
   the number of networks per seed. If fewer than 450 are there it stops with `NOT COMPLETE` and leaves
   `summary.json` as the last seed job wrote it (i.e. describing one seed only).
2. Resubmit the failed seed with its original command and the same `--output-dir` (section 4, `--seed k
   --n-seeds 1`): saved networks are skipped, the missing ones are trained. Keep `--batch-pop 45` and one
   seed per job, otherwise the trial streams change. Note that a resumed second batch contains the same
   networks as before, so the result is equivalent to an uninterrupted job.
3. Then `sbatch /scratch/ga48kuh/cmc_bench/finalize_seeds.sh` again.

A job killed while it was saving can leave a truncated file. The rebuild script lists it as `UNREADABLE`
and leaves it out of the table; delete that file before resubmitting, because `cmc.moo_zoom` treats any
existing file as finished and would fail trying to load it.

Do not run `cmc.moo_zoom` with `--n-seeds 5` on an incomplete directory unless you mean to train the missing
networks: it trains whatever is not saved.

Monitoring: `squeue --me`, `tail -f cmc_zoom_seeds*.out` (one line per network, printed when its batch
finishes; nothing is printed while a batch trains).

## 5. Open points

- Not analysed yet: which of the 90 points remain non-dominated across seeds, and why the seed-0 re-training differs from the search (section 4, "Results").
- On the CPU partitions `module` does not work (Lmod cannot run there); put `/opt/software/conda/userenvs/miniconda/<user>/cmc_env/bin` on `PATH` instead.
- Extending the search by more generations (`--n-gen 7`, same `--output-dir`) should replay generations
  0-5 from `runs.csv`; this was not tested.
- The analyses in `HANDOFF.md` (tuning breadth, like-to-like AUC, E/I modularity, per-period task variance,
  lesions) have not been run on these networks.

## 6. Git state

Branch `filippo`, one commit on top of `main` (793d75c), not pushed. It contains:

- `reports/LAB_CLUSTER_RUNS.md`, `slurm/moo_cluster.sjob`, `slurm/moo_zoom_cluster.sjob`,
  `results/scripts/rebuild_zoom_runs_csv.py`;
- `runs/moo/dale_all_nsga3_budget_p48g6_150k_fanin_yang/{runs.csv,summary.json}`;
- `runs/moo_zoom/dale_all_front90_fanin_150k_yang_seeds1to4/{runs.csv,summary.json}`.

Not committed, present only in `~/canonical_mc` on the lab cluster:

- **the 450 networks** (`runs/moo_zoom/dale_all_front90_fanin_150k_yang_seeds1to4/*/seed_0*.pt`, 4.5 GB).
  `.git` is already about 0.8 GB and the repo has no large-file storage. There is no second copy of them.
- `runs.csv.appended` in the same directory (the table before the rebuild, same rows in another order) and
  `runs/moo/test_smoke_lab/` (smoke test, can be deleted).

**Careful with `git add`:** `.gitignore` does not exclude `*.pt`, so `git add -A` or `git add runs/` in this
checkout would stage the 4.5 GB of networks. Add files by name. The `cmc_*.out/.err` logs are gitignored.

## 7. L1 rate cost (2026-12-05 onward)

Same pipeline as sections 3 and 4, with the rate cost changed from mean(r^2) to mean(|r|) = mean rate:
`--rate-kind l1` on every command. No code was changed; the wiring cost was already L1. Everything in this
section is uncommitted, and section 6 does not cover it.

**Rate budgets are in different units than in sections 3-4** (mean rate, not mean squared rate). Do not
compare `rate_budget` or `metabolic_cost` across the L2 and the L1 runs.

### 7.1 L1 scale of the L2 networks (read-only check)

All 450 networks of section 4 were re-evaluated with both rate costs (jobs 39895, 39896; table in
`/scratch/ga48kuh/cmc_bench/l1_scale_merged.csv`, script `l1_scale.py` there). The L2 re-evaluation
reproduces the stored `metabolic_cost` exactly. Mean rate of the 408 feasible networks: 0.0057-0.10, median
0.023; rank correlation between L1 and L2 cost 0.995.

### 7.2 Pilot: `runs/moo_zoom/pilot_l1_rate_150k_yang`

Job 39897, one A40, 9.8 h, 2026-12-05/06. 24 networks, seed 0, saved: 12 rate budgets log-spaced
0.001-0.5 (`r00`..`r11`) x wiring budget 0.03 (`wloose`) and 0.004 (`wtight`). Submission:
`/scratch/ga48kuh/cmc_bench/submit_pilot_l1.sh run`.

- The budget mechanism works with L1: where the budget binds, the training cost sits at the budget (within
  0.3%); the evaluated mean rate ends 1.1-1.7 times above the budget.
- Nothing is feasible at a rate budget of 0.0054 or below. First feasible budget: 0.0096 (loose wiring),
  0.030 (tight wiring).
- At 0.5 the budget no longer binds (mean rate 0.35 loose, 0.47 tight).
- With tight wiring the worst-task accuracy keeps rising with the rate budget (0.80 at 0.030, 0.95 at 0.5).

### 7.3 Search: `runs/moo/dale_all_nsga3_budget_p48g6_150k_fanin_yang_ratel1`

Job 40027, 2 x A40, 59.3 h, finished 2026-12-09. The command of section 3 with `--rate-kind l1`,
`--rate-budget-min 0.004 --rate-budget-max 0.5` (from the pilot) and this output directory; wiring range
unchanged (0.0015-0.06). Submission: `/scratch/ga48kuh/cmc_bench/submit_search_l1.sh`. Metrics only.

Result: 229 of 288 feasible, 66 on the front, best worst-task accuracy 0.995, no diverged network. Front:
mean rate 0.011-0.20, wiring cost 0.0017-0.040.

| generation | feasible | best worst-task acc | front points from it |
|---|---|---|---|
| 0 | 37/48 | 0.995 | 10 |
| 1 | 42/48 | 0.989 | 10 |
| 2 | 39/48 | 0.991 | 4 |
| 3 | 39/48 | 0.986 | 11 |
| 4 | 37/48 | 0.988 | 18 |
| 5 | 35/48 | 0.980 | 13 |

Does the box bracket the front?

- Rate: yes at both ends (front budgets 0.0066-0.16; 1 of 14 networks with a rate budget below 0.008 is
  feasible).
- Wiring, top: yes. Eight front points have budgets above 0.041, but their wiring cost stays at 0.035-0.040.
- **Wiring, bottom: not clearly.** Four front points have wiring budgets of 0.0017-0.0019, the lowest
  feasible one (0.00167) is 10% above the box minimum, and 6 of 24 networks below 0.002 are feasible (none
  were under L2). The front may continue below 0.0015. The probe of 7.5 tests this.

### 7.4 Seeds at the front: `runs/moo_zoom/dale_all_front66_ratel1_fanin_150k_yang_seeds0to4`

The 66 front points with training seeds 0-4 (330 networks, about 3.5 GB), every network saved. Submitted
2026-12-10 with `/scratch/ga48kuh/cmc_bench/submit_seeds_l1.sh`; points in `front66_l1_points.txt` there
(made with `make_points.py`). One job per seed, all 66 points of a seed in **one batch**
(`--batch-pop 66`; the L2 seed runs used two batches of 45), about 24 h per seed expected.

| lane | Slurm job name | jobs |
|---|---|---|
| A | `cmc_l1_seedsA` | 40526 (seed 1) -> 40528 (seed 3) -> 40530 (seed 0) |
| B | `cmc_l1_seedsB` | 40527 (probe, 7.5) -> 40529 (seed 2) -> 40531 (seed 4) |
| final | `cmc_l1_final` | 40532, after all five seed jobs: `finalize_seeds_l1.sh` |

Per seed k:

```
sbatch -J cmc_l1_seedsA --dependency=singleton --time=1-12:00:00 slurm/moo_zoom_cluster.sjob \
  --task-battery all --steps 150000 --w-out-init fanin --g 1.0 --rate-kind l1 --batched --workers 1 \
  --points "$POINTS" --batch-pop 66 \
  --output-dir runs/moo_zoom/dale_all_front66_ratel1_fanin_150k_yang_seeds0to4 --n-seeds 1 --seed k
```

Layout, point names, loading, the meaning of a seed and the recovery procedure are as in section 4, with
330 instead of 450 networks, `finalize_seeds_l1.sh` instead of `finalize_seeds.sh`, and `--rate-kind l1`
and `--batch-pop 66` in every resubmitted command. Until job 40532 has succeeded, `runs.csv` is provisional
and `summary.json` describes one seed only. This directory name states its seeds correctly.

### 7.5 Probe below the wiring range: `runs/moo_zoom/probe_l1_lowwiring_150k_yang`

Job 40527. 12 networks, seed 0, saved: wiring budgets 0.0008, 0.001, 0.00125, 0.0015 x rate budgets 0.04,
0.08, 0.16 (names `w080_r04` = wiring 0.0008, rate 0.04). It shows whether networks remain feasible below
the wiring minimum of the search. It is not part of the front.

### 7.6 Open points

- Results of the seed runs and the probe are not in this document yet.
- If the probe finds feasible networks below wiring 0.0015, the L1 front is truncated at that end.
- `.gitignore` has no rule for the networks of 7.2, 7.4 and 7.5: add files by name.
