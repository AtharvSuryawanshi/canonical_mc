# How the budgets lay computations out in neurons: one lesion measurement across the whole L1 front

You are a headless Claude Code agent on the lab Slurm cluster: login node tuwzc1n-amygdala, user go23tan, repo
~/canonical_mc. **Nobody will answer questions.** Never ask; decide, and write the decision and its reason to the log.
Your process ends when you end your turn, so **do not end your turn until the deliverable is finished or the hard end
is reached.** Wait for jobs in the foreground: blocking bash loops (`while squeue ...; do sleep 60; done`), each under
10 minutes, repeated as needed. Read ~/canonical_mc/CLAUDE.md first (cluster rules), then
`results/cache/front_all_l1/lesion_masks_REPORT.md`, which is the full story so far; section 9 is the current
reading.

## The question, and the single measurement that answers it

**Question:** across the L1 front, do the metabolic (rate) and wiring budgets change *which* computations get their
own neurons, or only *how many* neurons carry each computation?

**The measurement, per network and per computation C:**

> **k50(C)** = the smallest number of active neurons whose joint mean-clamp removes at least 50% of the margin
> (intact accuracy − chance), averaged over the tasks that need C, while every task that does not need C stays within
> 5 accuracy points of intact.
>
> If no group up to all active neurons meets this, C is **not separable** in that network (k50 = ∞).

Computations C and their task lists come from the design table `DESIGN` in
`results/cache/front_all_l1/lesion_masks_log/analysis/nmf_components.py`:
- **memory**, **anti**, **decision**, **nogo**, **match**: "with C" = tasks needing C; "without C" = all other defined
  tasks.
- **context**: break contextdm1/2 and contextdelaydm1/2; protect dm1/2 and delaydm1/2 and all other tasks.
- **modality**: break the mod1 tasks (dm1, contextdm1, delaydm1, contextdelaydm1); protect their mod2 twins and all
  other tasks.
- **integrate**: break multidm and multidelaydm; protect contextdm1/2, contextdelaydm1/2 and all other tasks.

Tasks with margin < 0.1 are undefined and left out of both lists.

**Two outputs across the front:**
1. **Separability map:** which C are separable at each front point.
2. **Size map:** log10 k50(C) for each separable C against log10 rate budget and log10 wiring budget.

## Pre-registered outcomes (fixed now; the report must say which one the data support)

Fit, over the seed-0 networks of all 70 front points, for each C separable in ≥ 20 networks:
`log10 k50 ~ a + b_rate·log10(rate_budget) + b_wire·log10(conn_budget)`. Use OLS, and get 95% CIs from a bootstrap
over points.

Also use the 9 core points × 3 seeds to measure seed variability. If seed-to-seed SD exceeds the spread across the
front, say so.

Outcomes:
- **A. Budgets change redundancy, not architecture.** The separability map is the same across the front (each C is
  separable in ≥ 80% or ≤ 20% of networks, with no budget dependence: a logistic fit of separable vs the two budgets
  has both 95% CIs including 0), **and** b_rate or b_wire > 0 with a CI excluding 0 for most separable C. (Positive
  slope = a looser budget means more neurons per computation.) Section 9 predicts this, with the rate budget doing the
  work.
- **B. Budgets create modularity.** At least one C changes separability with the budget (logistic CI excludes 0).
  Report which C and which budget.
- **C. Wiring, not rate.** As A, but b_wire carries the effect and b_rate's CI includes 0.
- **D. No relation.** Neither A, B nor C.

More than one can hold, e.g. A for size and B for one computation. Report each C separately and state the headline
in one sentence. **Do not change these definitions after seeing data.** Anything else you look at is exploratory:
label it so.

## Method (fixed; change only under the reformulation rules)

Write a new script, `results/scripts/lesion_components.py`. Reuse `results/scripts/lesion_masks.py` by import; don't
modify it. Its `optimise`, `evaluate`, soft-accuracy objective, gates, annealing and null check are already validated
(REPORT sections 3–4).

1. **Gates and objective.** Gates over active neurons (`front_all._base`). Start at keep 0.5, sigmoid annealed s 1 →
   100, 200 Adam steps, lr 0.1. Optimisation trials: 32 per task, noise-free, seed 20000 (not an eval seed).
   - Objective: maximise the mean over "with C" tasks of min(normalised soft-accuracy drop, 1), plus 0.2 × capped
     loss damage.
   - Hinge with weight 2 on every "without C" task's soft-accuracy drop above 0.02.
   - Price: λ × the number of clamped neurons.
   - Choose 2–3 λ on the pilot so the resulting group sizes span the k range.
   - All 8 computations × λ are optimised as rows of one batch.
2. **Sweep on held-out trials** (the 10 `eval_seeds` × 64 trials, as in lesion_masks.py). Rank neurons by gate; for
   each (C, λ), hard-clamp the top k.
   - Grid: k = 1–16, step 2 to 32, step 4 to 64, step 8 to 128, then step 16 up to all active neurons.
   - k50(C) = the smallest k over all λ that meets the criterion.
   - To save time, a (C, λ) series may stop once the criterion has been met, or once every "without" task already
     loses more than 5 points at two consecutive k, since larger k only adds damage.
3. **Controls at k50:** 20 random sets with the same E/I mix, and the top-k neurons by summed single-lesion damage on
   the "with" tasks (from the fingerprints). Report on- and off-target damage for both.
4. **Null check:** clamping nothing reproduces the intact network exactly (0 flipped trials). Abort that network if
   not.
5. **Output per network:** `results/cache/front_all_l1/l1front/<point>_s<seed>_components.npz` with:
   - C names and their with/without task lists;
   - λ values and gates;
   - the full sweep (λ × C × k × 20 accuracies; NaN where skipped);
   - k50, members, separable flag and E/I counts per C;
   - the damage of each chosen group on all 20 tasks;
   - the controls;
   - acc0, chance, rate_budget, conn_budget, min_task_acc;
   - wall time, device, host, null-check values.

## Networks and order (so partial results are already useful)

`front_all.networks()` with `CMC_FRONT=l1`, run "l1front": 70 points × seeds 0–2. Budgets are in that run's
runs.csv. The control point has no budgets; leave it out of the fits and report it separately.
1. Pilot: control:0 and f63:0. Pick λ and check timing.
2. Seed 0 of the 9 core points: control, f19, f63, f10, f60, f46, f35, f25, f42.
3. Seed 0 of the remaining 61 front points, ordered so the budget plane fills evenly. For example, sort by
   (log rate, log wiring), then interleave from both ends.
4. Seeds 1 and 2 of the 9 core points (18 networks).

Stop submitting new networks at the 12 h mark, whatever is left.

## Compute

- **Python:** `/opt/software/conda/userenvs/miniconda/go23tan/cmc_env/bin/python`. Always set `CMC_FRONT=l1`.
- **git:** `bash -lc 'module add git && git ...'` (pull/status only).
- **GPUs:** at 14:40 today both A40 nodes (gpu partition, 2 per user max) were idle.
  - lesion_masks.py has a `--device cuda` path that was **never tested**. Test cuda on the pilot network; its null
    check and k50 must match the CPU run within eval noise.
  - Use up to 2 GPU jobs (`-p gpu --gres=gpu:1 -c 8 --mem 16G`) plus CPU workers.
- **CPU:** cpu-parallel jobs at most 16 cpus and 4800M each. On amygdala, nice 10 and at most half the cores.
- **Timing:** lesion_masks.py took 63–155 min per network at 8–16 CPU threads, for 60 rows. With 8 computations the
  row count is lower, but the sweep goes deeper.
- **Work queue:** reuse the pattern in `~/masks/driver.sh` / `~/masks/worker.sh` (atomic `mkdir` claims, restartable,
  skip finished outputs). Copy them to ~/masks2/ and adapt; don't edit the originals.
- **Never cancel other users' jobs.**

## Deliverable (required; checkpoint after steps 2, 3 and 4 of the order)

1. **`results/cache/front_all_l1/lesion_components_summary.txt`**, a text table:
   - one row per network: point, seed, budgets, min_task_acc, n_active, k50 per C (∞ if not separable), I fraction
     per group, controls;
   - the separability map;
   - the fits with CIs;
   - seed variability.
2. **`results/cache/front_all_l1/lesion_masks_REPORT.md`, new section 10.** Append only; don't rewrite sections 1–9.
   - the question and the measurement (as above);
   - exact commands and the networks done;
   - outcome A/B/C/D per C, with numbers, plus a one-sentence headline;
   - every reformulation with its reason;
   - limits;
   - how it changes section 9.
3. **`~/lesion_components_bundle.tar.gz`**, with paths relative to the repo:
   - lesion_components.py, all `*_components.npz`, the summary and the report;
   - `results/cache/front_all_l1/lesion_components_log/`, holding all logs and the scripts from ~/masks2.
4. **`results/cache/front_all_l1/lesion_components_log/DONE.txt`**, with the headline, the networks done, and this scp
   command for Windows PowerShell in `C:\Users\athar\Documents\Github\canonical_mc`:
   `scp labcluster:lesion_components_bundle.tar.gz .` then `tar -xzf lesion_components_bundle.tar.gz`.

## Hard rules

- **No git commit, no push, no `git add`.**
- **No figures.**
- Don't touch: cmc/, presentation/, HANDOFF.md, reports/, IDEAS.md, CLAUDE.md, results/scripts/front_all.py,
  results/scripts/lesion_fingerprint.py, results/scripts/lesion_masks.py.
- Don't touch the existing `*_masks.npz` or ~/masks/.
- Don't touch tmux sessions `fp`, `masks` or `comp_agent` (yours).
- **Log:** `results/cache/front_all_l1/lesion_components_log/<hostname>_<date>.log`, with `hostname` on the first
  line. Log every job, decision, timing and reformulation. Per-network logs go in the same folder and also start
  with hostname.
- **Hard end:** 14 h after you start. Stop new submissions at 12 h; use the last 2 h for the fits and the deliverable.

## Reformulation rules (to avoid going in circles)

You **may** change method settings and re-pilot only when a **technical** check fails:
- gates do not binarise (less than 95% below 0.1 or above 0.9);
- the null check fails;
- every λ clamps nothing, or everything;
- crash or out of memory;
- cuda disagrees with cpu;
- one network takes more than 3 h.

For each failure:
- log it and the change;
- re-pilot before scaling up;
- at most **3 reformulations in total**.

After that, run the last working configuration on everything, or, if nothing works, write up why.

**Never:**
- change the 50% / 5-point criterion, the computation definitions or the outcome rules;
- drop networks or computations because of their results;
- add new computations to the pre-registered fits. Extra computations may go in an exploratory section.

**Priority if time runs short:** finish seed 0 across all 70 points (the front-wide result) before seeds 1–2. A
complete front at seed 0 beats an incomplete front with more seeds.
