Prompt for the amygdala Claude session: optimised lesion masks, a minimal necessary group of neurons per task.

-------------------------------------------------------------------------------------------------------------------------
You are on the lab cluster (amygdala, ~/canonical_mc). Read CLAUDE.md first. **Spawn a subagent, give it this whole
prompt as its context, and let it do the work.** Run long work inside a named tmux session (`tmux new -s masks`). Write
every log, progress line and summary to files, not only to the tmux pane. Record `hostname` at the top of the log.

RULES
- `git pull` first, to get the code.
- **No git commit or push on amygdala.** Results come back to the laptop by scp; finish by printing the scp commands.
- No figures. Don't touch presentation/, HANDOFF.md, docs/, IDEAS.md, CLAUDE.md or cmc/. Never `git add runs/`.
- Total wall time: at most 12 h. Order the work so that partial results are already useful.

GOAL
Single-neuron lesions miss groups of neurons that back each other up: removing one does nothing. For every task, find
the smallest group of neurons whose joint lesion breaks that task and spares the other 19. Then ask how these groups
change across the L1 front: are they small or large, shared between tasks or private, E or I?

LESION = MEAN-CLAMP. A lesioned neuron's rate is held at the intact batch-mean time course r_i(t) of the same trials.
It is never silenced. Reuse `results/scripts/compute/lesion_fingerprint.py`:
- `sim(model, drive, W, K, mean)` already takes a continuous keep-matrix K (G, N): 1 = free, 0 = clamped.
- Also reuse `trial_scores`, the trial generation in `fingerprint()`, and `front_all.networks / fast_model / _base`
  (the active neurons).
Run everything with `CMC_FRONT=l1`.

NEW SCRIPT `results/scripts/compute/lesion_masks.py`. Per network, per target task a (20 tasks):
1. Gates, active neurons only (inactive neurons stay free): keep_i = sigmoid(theta_i), init so keep ≈ 0.95.
   Optimise theta with Adam, the network frozen. A hard-concrete or straight-through variant is fine if plain
   sigmoid gates don't binarise.
2. Objective, on OPTIMISATION trials (noise-free, generated with seeds NOT in ck["eval_seeds"]):
   - Raise the task loss on task a, capped so it saturates once a is broken.
   - Keep the loss on every other task b within a small margin of intact: a hinge on loss_b - loss0_b.
   - Add lam * sum(1 - keep_i).
   Use 3 values of lam for a size/specificity trade-off. Pick them on a pilot network.
3. Binarise. Rank neurons by 1 - keep. For k = 1..K_max (K_max = 64 or the number of active neurons), hard-clamp the top
   k on HELD-OUT trials (ck["eval_seeds"], as in fingerprint(), n_eval 10).
   - Record accuracy on all 20 tasks.
   - The task-a group is the smallest k where task a loses at least half of its (intact - chance) accuracy margin and no
     other task loses more than 5 percentage points.
   - If no k meets this, record the k with the best on-target minus mean off-target damage, and flag the task
     "not separable".
4. Controls, both on held-out trials:
   - 20 random sets of the same size and E/I mix from the active neurons.
   - The top-k neurons by single-lesion damage on task a, from the existing `<point>_s<seed>_fingerprint.npz` in
     results/cache/front_all_l1/l1front/.
   The second control tells us whether optimisation finds something the single lesions miss.

NETWORKS. Seed 0 first, in this order:
1. control, f19, f63, f10 (the 4 standard points)
2. the synaptic axis at a loose rate budget: f60, f46, f35, f25
3. f42

If time is left, run seeds 1 and 2 of control, f19, f63 and f10.

PILOT FIRST
- Run control:0 and f10:0 on 2 tasks each. Check:
  - the gates binarise;
  - a hard-clamp with all keep = 1 reproduces intact accuracy exactly (a null check like fingerprint's row 0);
  - the timing.
- Write the pilot numbers and the chosen lam values to the log.
- Then launch the full run. Use the GPU nodes through Slurm the same way the fingerprint job did, if available;
  otherwise CPU.

OUTPUT, per network: `results/cache/front_all_l1/l1front/<point>_s<seed>_masks.npz` with:
- tasks, units (active), n_e;
- for each lam: the gates (20, N);
- the chosen sets: per task, k and member indices, padded;
- `D_set` (20 target × 20 measured): held-out accuracy damage of each task's group on every task;
- the random-control damage (20 × 20 reps, on target and mean off-target);
- the single-lesion-top-k damage, the separable flag, intact accuracy;
- wall time and device.

SUMMARY → `results/cache/front_all_l1/lesion_masks_summary.txt`, plain text, one block per network:
- group size per task and how many tasks are separable;
- on-target vs off-target damage of the groups, and the same for random and single-lesion top-k sets of equal size;
- E/I composition;
- Jaccard overlap between the task groups: the mean, plus the 3 most-overlapping task pairs;
- the neurons that appear in 3 or more task groups ("shared hubs").

Log: `results/cache/front_all_l1/lesion_masks_log/<hostname>_<date>.log`.

AT THE END, print scp commands for the laptop, which runs in Windows PowerShell from C:\Users\athar\Documents\Github\canonical_mc.
Use go23tan@172.25.3.237 and cover:
- results/scripts/compute/lesion_masks.py
- the *_masks.npz files
- the summary txt
- the log folder
-------------------------------------------------------------------------------------------------------------------------
