# Optimised lesion masks on the L1 front: what we did and what we can claim

**Update 2026-12-14 afternoon: section 9 re-reads everything in terms of computational components rather than task families, using minimal task pairs and a factorisation of damage patterns. Where section 9 and sections 5–6 disagree, section 9 is the current reading.**

Written 2026-12-14 on tuwzc1n-amygdala. Data: 17 networks of `runs/moo_zoom/dale_all_l1front_fanin_150k_yang_3seed`
(`CMC_FRONT=l1`), run 2026-12-11 by a headless agent. The family re-scoring (section 5) was done 2026-12-14 from the
saved sweeps, with no new simulation. Nothing is committed. All the numbers below are in the files listed in section 8.

---

## 1. Premise

The networks are Dale's-law RNNs trained on the 20 Yang et al. (2019) tasks. Each sits somewhere on the L1 front:
firing-rate (metabolic) budget against recurrent-wiring (synaptic) budget. The project's question is how
circuit organisation changes when these budgets bind.

Single-neuron lesions (the fingerprint job, `*_fingerprint.npz`) have a blind spot. If several neurons back each other
up, removing any one of them does nothing, so single lesions call all of them unimportant. **Groups** of neurons can
carry a task that no single neuron does.

## 2. Question

For every task, find the **smallest group of neurons whose joint lesion breaks that task and spares the other 19.**
Then ask how these groups change across the front:
- are they small or large?
- private to one task, or shared between tasks?
- excitatory (E) or inhibitory (I)?

## 3. Method

**Lesion = mean-clamp.** A lesioned neuron's rate is held at its intact trial-averaged time course on the same trials.
It is never silenced: the network keeps the neuron's typical drive and loses only the information it carries.
Implemented with `lesion_fingerprint.sim` and a keep-matrix (1 = free, 0 = clamped). Only active neurons (task
variance > 1% of the maximum, `front_all._base`) can be clamped.

**Chance level** of a task = its accuracy with every active neuron clamped.

**Breaks task a** = task a loses at least half of its margin (intact accuracy minus chance).

**Optimisation.** Each active neuron gets a gate (keep between 0 and 1), and Adam tunes the gates with the network
frozen. The objective, on optimisation trials (noise-free, seed 20000, never used for evaluation):
- **damage task a:** a smooth version of the accuracy rule, normalised by a's margin and capped at 1, plus 0.2 × the
  capped loss damage;
- **protect the other 19 tasks:** a hinge on any drop of more than 2 points in soft accuracy;
- **price per clamped neuron:** λ ∈ {0.002, 0.005, 0.02}.

All 60 rows (20 targets × 3 λ) are optimised in one batch.

**Binarise and evaluate.** For each (target, λ), neurons are ranked by how clamped their gate is. The top k are
hard-clamped on held-out trials (the 10 `eval_seeds` × 64 trials, as in the fingerprint job), for k = 1…16, 18…32
(step 2) and 36…64 (step 4). Accuracy is recorded on all 20 tasks.

**Group of task a** = the smallest k, over the 3 λ, that breaks a while no other task loses more than 5 points. If none
exists up to 64 neurons, the task is flagged "not separable", and the brief's fallback (best on-target minus mean
off-target damage) is recorded instead.

**Controls at equal group size:**
- 20 random sets with the same E/I mix;
- the top-k neurons by single-lesion damage on task a, from `*_fingerprint.npz`.

**Null check:** clamping nothing reproduces the intact network exactly in all 17 networks (0 flipped trials, loss
difference ≤ 2e-9).

**Networks:**
- seed 0 of control, f19, f63, f10, f60, f46, f35, f25, f42;
- seeds 1 and 2 of control, f19, f63, f10.

| Point | Rate budget | Wiring budget | Role |
|---|---|---|---|
| control | none | none | unconstrained |
| f60, f46, f35, f25 | loose (0.08–0.16) | 0.028 → 0.0067 | wiring axis at a loose rate budget |
| f19 | 0.113 | 0.0044 | tight wiring |
| f63 | 0.011 | 0.030 | tight rate |
| f42 | 0.020 | 0.012 | both moderate |
| f10 | 0.016 | 0.0028 | both tight; ~110 active neurons; min task accuracy 0.75–0.90 |

## 4. What was tried, and why

There was no GPU before Dec 19, so everything ran on CPU: amygdala plus 6 cpu-parallel jobs on habenula. Five pilots
ran on control:0 and f10:0 (targets fdgo, dmsgo):

| # | Method | Outcome | Reason |
|---|---|---|---|
| 1 | The brief's setup: sigmoid gates starting at keep 0.95, objective = raise task a's loss | ❌ Gates did not settle to 0/1; keeping only the top k did no damage. The straight-through variant broke the off-target limit. | Many partial clamps achieve the loss damage, so the optimiser has no reason to pick a few neurons. |
| 2 | Hard-concrete (L0) gates | ❌ Every gate went to "free" within ~40 steps and learning stopped | The per-neuron price and the off-target hinge outweighed the damage term. |
| 3 | Gates gradually sharpened to 0/1 (continuous sparsification) | Gates settled to 0/1, but loss damage did not become accuracy damage | The loss can rise a lot while the answers stay correct. |
| 4 | Smooth-accuracy objective, starting at keep 0.95 | ❌ Stuck near zero damage | **Redundancy itself:** in the intact network no single neuron matters, so the gradient has nothing to follow. |
| 5 | Same objective, starting **half clamped** (keep 0.5) | ✅ Gates settle to 0/1; λ = 0.002 / 0.005 / 0.02 give ~60 / ~28 / ~5–9 clamped neurons on control:0 | Starting from the broken side avoids the redundancy plateau; the optimiser frees what the other tasks need. |

Pilot 5's settings were used for the full run. Two of them differ from the brief:
- the starting value is 0.5, not 0.95;
- the objective is the smooth accuracy rule, not the loss alone.

The full run took 3 h 07 min (18:11–21:18), and each network took 63–155 min.

## 5. Results

### 5.1 Task-private groups are rare

Only **6 of 340 network-tasks (1.8%)** have a group of at most 64 neurons that breaks the task and keeps every other
task within 5 points:

| Network | Task | Group size |
|---|---|---|
| f60:0 | delayanti | 9 |
| f60:0 | dmsgo | 7 |
| f60:0 | dmsnogo | 16 |
| f63:0 | dmcgo | 6 |
| f63:1 | dmcgo | 4 |
| control:2 | dmsgo | 12 |

Fourteen of the 17 networks have none. Allowing 10 or 20 points of off-target damage adds only 0–4 per network.

### 5.2 Allowing own-family damage helps only a little

Breaking the other tasks of the target's own family is expected: they share computations such as holding a stimulus
across a delay or comparing two stimuli. Families are Yang's five: Go, Anti, DM, Dly DM, Matching
(`lesion_taskgroups.FAMILY`).

Family criterion: the group breaks task a, its own family may suffer any amount, and no task in another family loses
more than 5 (or 10) points.

| | Groups found |
|---|---|
| Family test, 5 points | **27 of 332** defined network-tasks (8%); 0–3 per network |
| Family test, 10 points | **44 of 332** (13%); 1–4 per network |

8 network-tasks are undefined: in f10 and f19:2, some tasks have a margin below 0.1 (section 5.6).

Most groups therefore also damage tasks in other families.

### 5.3 Family structure is real but weak, and present in every network

Groups were compared at a fixed size of **16 neurons**: per target, the λ with the best own-task minus other-family
damage.

- In **all 17 networks**, groups damage their own family more than other families. The mean own-family /
  other-family damage ratio is **1.4–2.9** per network.
- The effect comes mostly from **Dly DM and Matching**. Go and DM tasks barely notice 16 clamped neurons, except in f10.

### 5.4 Breaking a task specifically takes many neurons

At 16 neurons chosen for specificity, the target task loses only **13–23% of its margin** (seed means per point), except
f10 (52%). Most groups that meet the criterion, or the fallback, are large: median 26–62 neurons outside f10, many at
the 64 cap.

This does **not** mean tasks are hard to damage. Single-lesion top-k sets of the same size do more on-target damage
(0.45–0.67 against 0.31–0.54, mean over tasks) but much more off-target damage. Damage that hits one task specifically
needs many neurons; damage in general does not.

### 5.5 Single-lesion rankings pick broadly important, often inhibitory neurons; specific groups are excitatory

Mean over tasks at equal size:

| | Off-target damage | I fraction |
|---|---|---|
| Single-lesion top-k sets | 0.28–0.42 | **31–43%** (active: 20–25%) |
| Optimised groups | 0.07–0.25 | **0–15%** (only 0–6% among the top 16 by gate) |
| Random sets (same E/I mix) | — | — (on-target 0.12–0.37) |

In f10 the single-lesion sets are not I-enriched: 17–20% I against 14–16% active.

So, outside f10, the neurons whose single lesion hurts a task most are disproportionately **inhibitory**, and they hurt
all tasks. The neurons that carry task-**specific** information are almost all **excitatory**. This statement is about
where specificity lives; it does not say inhibitory neurons are unimportant. The I-poor groups are partly a direct
result of the off-target constraint excluding broadly acting I neurons.

### 5.6 Across the front

1. **f10 (both budgets tight) differs from the rest**, consistently in 3 seeds:
   - Tasks are fragile: 16 neurons cost 52% of the margin.
   - The damage is unspecific: other-family damage 0.14, against ≤ 0.04 elsewhere.
   - Groups are small (median 14–25 neurons), in a network of only ~110 active neurons.
   - Some simple tasks (fdgo, reactgo, fdanti, reactanti) keep 0.8–0.9 accuracy with every active neuron clamped, so no
     group can be defined for them. The same happens in f19 for fdgo and reactgo.
2. **Tight rate vs tight wiring.** Family specificity at 16 neurons (3 seeds each):

   | Point | Ratio |
   |---|---|
   | f63 (tight rate) | 2.5 ± 0.2 |
   | control | 2.1 ± 0.2 |
   | f19 (tight wiring) | 1.6 ± 0.1 |

   f19 is also more fragile than control: 16 neurons cost 0.23 of the margin, against 0.13.
3. **Wiring axis at a loose rate budget** (f60 → f46 → f35 → f25, one seed each): ratio 1.6, 1.7, 1.8, 2.6. There is no
   clear trend.
4. **Correction:** I said earlier that f60 was the most modular network: 3 separable tasks, lowest group overlap. That
   came from the groups chosen by the criterion, whose sizes differ between networks. At an equal size of 16, f60 is
   ordinary (ratio 1.6), and it has only one seed.

## 6. What we can claim

**Supported:**
1. Mean-clamp lesions of up to 64 neurons rarely break one task while sparing all others (1.8% of network-tasks), and
   only 8–13% even when own-family damage is allowed. This holds across the front. (It is a statement about what this
   optimiser found, see section 7.)
2. Lesion damage is organised by task family, but only weakly: about 2× more damage within the family than outside
   it, in every network.
3. Task-specific damage needs large groups: most tasks need tens of neurons. Single neurons, and the neurons that
   single lesions rank highest, damage broadly rather than specifically.
4. The single-lesion ranking is biased towards inhibitory neurons, which hurt all tasks. Task-specific groups are
   almost purely excitatory. This holds at every front point except f10.
5. The network with both budgets tight (f10) loses redundancy: few neurons do a lot of damage, and the damage is not
   task-specific.

**Suggestive only:** tight rate (f63) gives slightly more family-specific organisation than tight wiring (f19):
ratio 2.5 against 1.6, 3 seeds each, at one group size.

**Not supported:**
- **That task-private groups do not exist.** One optimiser, a 64-neuron cap, and a criterion tuned to the brief.
- **That f60 is more modular.** Retracted, see section 5.6.
- **Trends along the wiring axis at a loose rate budget.** One seed per point and no visible trend.
- **The overlap and "shared hub" numbers** (mean Jaccard 0.10–0.33; 70–108 neurons in ≥ 3 groups). With groups of
  ~40–64 neurons out of ~200–256, two random groups already overlap by Jaccard ~0.1–0.15, and many neurons land in 3 or
  more groups by chance. Identical 1-neuron fallback groups also produce Jaccard = 1.00 pairs. These numbers need a
  size-matched null before they mean anything.
- **Anything about inhibitory neurons being unimportant.** See section 5.5.

## 7. Limits

- **The optimisation protected all 19 other tasks, not just other families.** The family-level results (5.2, 5.3)
  therefore probably underestimate how well family-level groups could separate. The proper test is a rerun with
  family targets: break family F, protect the other 4 (ETA ~1.5–2 h on CPU).
- **The 64-neuron cap.** Many tasks reach it, so "not separable" may mean "needs more than 64".
- **Missing sweep values.** Stage B (k > 16) was only run for tasks without a 5-point group in stage A, so the family
  re-scoring skips 288 sweep cells (k, λ, target).
- **One group size.** The fixed-size comparison uses k = 16 (k = 8 gives a similar but noisier picture, ratios 1.1–4.6; see `famk.out.txt`).
- **Evaluation noise.** 640 held-out trials per task: the 5-point tolerance is about 2–3 standard errors for tasks
  near 50% accuracy, and wider for tasks near ceiling.
- **Seeds.** Only control, f19, f63 and f10 have 3 seeds.
- **Starting point.** The groups depend on starting from keep 0.5 (section 4). From the brief's 0.95, the optimiser
  found nothing.

## 8. Files (all in the bundle; paths relative to the repo)

| File | Contents |
|---|---|
| `results/scripts/lesion_masks.py` | the script (optimise, sweep, controls, `--summary`) |
| `results/cache/front_all_l1/l1front/<point>_s<seed>_masks.npz` (17) | gates, the full sweep `sweep_acc` (λ × target × k × task), groups, `D_set`, random and single-lesion controls, `acc0`, `chance`, timing |
| `results/cache/front_all_l1/lesion_masks_summary.txt` | per-network tables (task-level criterion) |
| `results/cache/front_all_l1/lesion_masks_REPORT.md` | this file |
| `results/cache/front_all_l1/lesion_masks_log/` | main log (all decisions), per-network logs, worker logs, `DONE.txt` |
| `results/cache/front_all_l1/lesion_masks_log/analysis/` | the family re-scoring and E/I scripts with their outputs (`famsep`, `famk`, `ei`; `.py` + `.out.txt`) |
| `results/cache/front_all_l1/lesion_masks_log/cluster_extras/` | the original brief, the agent's execution notes, pilot script and logs (pilots 1–5), driver/worker scripts |

---

## 9. Components instead of families (2026-12-14, from the saved sweeps, no new simulation)

**Why.** Families are a labelling by the people who designed the battery. Each task combines computations: holding a
stimulus across a delay, mapping to the opposite direction, comparing evidence, ignoring one modality, matching two
stimuli, withholding a response, and so on. Families are just tasks that share most of theirs. A lesion should
therefore remove a **component**, and its damage should appear on every task that needs that component, across
families. (This is the picture of Yang et al. 2019, compositional rule representations, and Driscoll et al. 2024,
shared dynamical motifs.) So the two questions are which components can be lesioned apart, and whether the components
can be found from the data without labels.

The probe sets are every set the agent already evaluated on held-out trials: about 1,900 top-k sets from the sweep plus
400 random sets per network. Each gives a damage pattern on 20 tasks, measured as a fraction of each task's margin.
Tasks with a margin below 0.1 are undefined.

### 9.1 Minimal pairs (`analysis/minpairs.py`, `minpairs.out.txt`, `minpairs_seeds.out.txt`)

Task pairs that differ by one component, e.g. dm1 / delaydm1 (memory) or fdgo / fdanti (anti mapping).

s(A|B) = the largest normalised damage on A over all probe sets that keep B within 5 points. "A breaks while B is
spared" when s(A|B) ≥ 0.5; a double dissociation is both directions.

Counts are pair × network over the 17 networks:

| Component that differs | Double | Break the task **with** it, spare the one without | The reverse | None (both breakable) | None (one task unbreakable) |
|---|---|---|---|---|---|
| memory (7 pairs) | 14 | **71** | 6 | 15 | 8 |
| anti mapping (3) | 13 | **28** | 0 | 2 | 1 |
| go / no-go (2) | **13** | 7 | 6 | 8 | 0 |
| match rule, dms vs dmc (2) | 3 | 1 | **14** (break dms, spare dmc) | 16 | 0 |
| timing, fd vs react (2) | 0 | 0 | 6 (break fd, spare react) | 18 | 5 |
| context gating (4) | 0 | 0 | 0 | **52** | 16 |
| modality 1 vs 2 (4) | 0 | 0 | 0 | **50** | 18 |
| integration, multi vs context (4) | 0 | 0 | 0 | **51** | 17 |

Undefined: memory 5, anti 7, timing 5.

### 9.2 Lesion components by factorisation (`analysis/nmf_components.py`, `nmf_components.out.txt`)

Method:
- Probe sets that break something (peak normalised damage ≥ 0.3) are kept, and each pattern is scaled to its peak, so
  only *which tasks go down together* counts, not how much.
- Non-negative matrix factorisation, with the number of components K chosen by masked cross-validation. Whole
  (series, task) blocks are hidden, because the top-k sets of one series are near-duplicates.
- Two earlier variants were discarded, because both always choose K = 1: holding out whole tasks, and using unscaled
  patterns (one "damages everything" factor dominates).
- Each component is labelled with the column of the task × computation table it matches best (cosine).
- The same factorisation runs on the single-neuron fingerprints (relative loss increase), and each group component is
  matched to its nearest fingerprint component.

Results:
- **K = 1–4 components per network.** Variance explained is 0.83–0.98.
- **Labels that appear** (best match, cosine ≥ 0.6):

  | Label | Networks | Notes |
  |---|---|---|
  | memory | **14/17** | delayed DM + matching tasks; 7–13 effective tasks |
  | decision | **11/17** | perceptual DM tasks, delayed or not; ~12–15 effective tasks |
  | anti | 8/17 | fdanti, reactanti, sometimes delayanti |
  | no-go | 5/17 | dmsnogo, dmcnogo |
  | match | 4/17 | dmcgo, alone |

- **Labels that never appear:** modality, context, integration, react (timing), category.
- Small components (anti, match, often no-go) are often **invisible in single-neuron fingerprints** (match cosine
  0.15–0.66). The large memory and decision components are visible there (0.8–0.99).

### 9.3 Across the front (`unbreakable.out.txt`, `minpairs_seeds.out.txt`)

| | Loose rate budget: control ×3, f60, f46, f35, f25 | Tight wiring: f19 ×3 | Tight rate or both: f63 ×3, f42, f10 ×3 |
|---|---|---|---|
| Tasks no set of ≤ 64 neurons can break | **4–7**: dm1, dm2, contextdm1/2, multidm, plus reactgo / delaygo | 2, 7, 2 | **0–2** (fdgo / reactgo only) |
| Components K | 4, 1, 4, 1, 1, 1, 1 (wiring axis: **all 1**, memory only) | 3, 3, 3 | 3, 2, 3, 2, 3, 4, 3 |
| Separate "decision" component | control 0 and 2 only | 2 of 3 | **all 7** |
| Smallest group expressing a component (median k) | 18–40 | 6–32 | 16–30; **f10: 2–4** |
| Double dissociations among breakable non-minimal pairs | 0.12–0.49 | 0.25–0.40 | 0.20–0.49 |

### 9.4 What this tells us (current reading)

1. **Lesions remove computational components, not tasks or families.** Every component that shows up corresponds to a
   computation the tasks share (delay memory, perceptual decision, anti mapping, no-go, matching), and its damage
   crosses family lines. For example, the memory component takes down the delayed DM tasks *and* the matching tasks.
2. **Some components sit in separable neurons; others do not.**
   - *Separable:* delay memory, anti mapping and no-go. Breaking the task that has the component while sparing the one
     without is common: memory 71 vs 6 in the reverse, anti 28 vs 0. Go / no-go gives the most double dissociations.
   - *Never separable* by recurrent lesions, in 0 of ~190 pair × network tests: modality, context gating and
     integration. Whatever distinguishes dm1 from dm2, or contextdm from dm, is not in a distinct group of recurrent
     neurons. A likely place is the input and rule-input weights, which are not lesioned. Lesioning those, or testing
     input gating directly, would check this.
3. **The one-way pattern is what composition predicts.** If delaydm1 = dm1 + memory, removing memory breaks delaydm1
   and spares dm1, while removing the shared decision machinery breaks both, so the reverse dissociation should not
   exist. That is what we see for memory and anti. **Caveat:** a task that is simply more fragile would give the same
   one-way pattern under nonspecific damage. The 0 dissociations for context and modality pairs, and the few reverse
   cases, argue against fragility alone, but don't rule it out.
4. **Across the front, the clearest effect is redundancy, and it follows the rate budget.**
   - With a loose rate budget, the perceptual decision tasks (dm1, dm2, contextdm, multidm) cannot be broken by any
     set of ≤ 64 neurons. Their computation is spread too widely, so it does not appear as a component, and the
     factorisation finds mainly one memory component.
   - With a tight rate budget (f63, f42, f10), and in 2 of 3 tight-wiring seeds, every DM task can be broken, and a
     separate decision component appears.
   - In f10 a component can be expressed by 2–4 neurons.
   - So tight budgets make the existing components lesion-visible and compact, rather than creating new kinds of
     components.
5. **Group lesions add the small components.** Large components are already visible in single-neuron fingerprints.
   Anti, match and often no-go mostly are not: they show up only when groups are lesioned.

**Limits specific to section 9:**
- The 64-neuron cap decides what counts as "unbreakable": a decision component may well exist in loose-rate networks
  at more than 64 neurons.
- K varies between seeds: control gives 4, 1, 4. The per-point differences in K are suggestive, and the breakability
  difference is the robust result.
- The design table is my coding of the Yang tasks, and cosine labels are approximate. "decision" and "memory" overlap
  in the delayed DM tasks.
- The probe sets were optimised per task to spare all other tasks, not per component.

**Next step, if wanted:** a component-targeted rerun. Targets would be columns of the design table (break every task
needing the delay memory, spare every task that doesn't, and so on), with the cap raised above 64 for the loose-rate
networks. Also: lesion the input / rule weights to locate modality and context gating.

---

## 10. One lesion measurement across the whole L1 front (2026-12-14 evening, tuwzc1n-amygdala + 2 A40s)

**Headline (pre-registered outcome B, with A's size effect for memory).** The budgets mostly change *how many* neurons
carry a computation, but the **wiring** budget also changes *which* computations get their own neurons: delay memory has
a separable group at 64 of 69 budgeted points, and loses it only at the tightest wiring budgets; anti mapping (26/69) and
matching (10/69) are separable at some points, with opposite wiring dependence; decision, context, modality and
integration are separable **nowhere** on the front. Where memory is separable, its group grows about 3× per decade of
rate budget and about 1.8× per decade of wiring budget.

### 10.1 Question and measurement

**Question.** Across the L1 front, do the metabolic (rate) and wiring budgets change *which* computations get their own
neurons, or only *how many* neurons carry each computation?

**Measurement, per network and computation C.** k50(C) is the smallest number of active neurons whose joint mean-clamp
meets both conditions:
- it removes at least 50% of the margin (intact accuracy minus chance), averaged over the tasks that need C;
- every task that does not need C stays within 5 accuracy points of intact.

If no group up to all active neurons meets this, C is **not separable** (k50 = ∞).
- **Computations** come from `DESIGN` in `lesion_masks_log/analysis/nmf_components.py`: memory, anti, decision, nogo and
  match ("with" = the tasks needing C, "without" = every other defined task), plus context, modality (mod1 tasks against
  their mod2 twins and the rest) and integrate.
- Tasks with a margin below 0.1 are undefined and left out of both lists. A C with no defined "with" task would be undefined
  (–); this never happened (every C is defined in all 88 networks).
- **Groups.** Gates over the active neurons start at keep 0.5, with the sigmoid annealed from s = 1 to 100, 200 Adam
  steps, lr 0.1, and 32 noise-free optimisation trials per task (seed 20000). All 8 C × 3 λ rows are optimised in one
  batch.
- **Objective.** The mean over "with" tasks of the capped normalised soft-accuracy drop, plus 0.2 × the capped loss
  damage; a hinge of weight 2 on each "without" task's drop above 0.02; and λ × the number of clamped neurons.
- **Sweep.** Neurons are ranked by gate, and the top k are hard-clamped on the held-out eval trials (10 eval seeds × 64)
  for k = 1–16, then step 2 to 32, step 4 to 64, step 8 to 128, step 16 up to all active neurons. k50 is the minimum
  over λ.
- **Controls at k50:** 20 random sets with the same E/I mix, and the top-k neurons by summed single-lesion damage on the
  "with" tasks.

**Pre-registered outcomes** are exactly as in the brief: A (redundancy only), B (separability changes with budget),
C (as A, but carried by wiring), D (none). The fits use seed 0 of the 69 budgeted points:
- a logistic fit of separable ~ log10 rate budget + log10 wiring budget;
- OLS of log10 k50 on the same two predictors, for every C separable in ≥ 20 networks, with bootstrap CIs over points.

### 10.2 What was run

- **Script:** `results/scripts/lesion_components_k50.py`. It imports `task_batch`, `sim_grad`, `soft_acc`, `mse`,
  `evaluate` and `_scatter` from `lesion_masks.py`, which is unmodified.
  - The brief named the script `lesion_components.py`, but that file already exists in git (commit c1d56ed, the cached
    shared-unit scoring, imported by other scripts), so I left it untouched and used the `_k50` name.
  - Fits and tables: `lesion_components_k50_summary.py`. Exploratory tables: `lesion_components_k50_explore.py`.
- **Production command, per network:**
  ```
  CMC_FRONT=l1 python results/scripts/lesion_components_k50.py --only <point>:<seed> --device cuda --threads 4 --chunk 256
  ```
  - Defaults: λ = 0.0005, 0.008, 0.03; the other settings as in 10.1.
  - Work queue: `~/masks2/driver.sh` / `worker.sh`, copied into `lesion_components_log/masks2/`. Two `gpu` jobs (40995,
    40996), each running 2 workers on one A40 of tuwzc1n-hypothalamus.
- **Summaries:**
  ```
  CMC_FRONT=l1 python results/scripts/lesion_components_k50_summary.py
  CMC_FRONT=l1 python results/scripts/lesion_components_k50_explore.py
  ```
- **Networks: all 88 requested, all done.**
  - All 70 points at seed 0, the control included.
  - Seeds 1 and 2 of the 9 core points: control, f19, f63, f10, f60, f46, f35, f25, f42.
  - Timeline: 15:02–17:30, 281–447 s per network, 9.3 GPU-worker-hours in total.
  - Every network: exit 0, null check 0 flipped trials, gates binarised (fraction at < 0.1 or > 0.9 at least 0.971 in
    every row).
- **Pilot (control:0, f63:0, 5 λ, GPU and CPU).**
  - λ choice: λ = 0.0002 duplicated 0.0005. The 3 chosen λ give clamped groups from about 100+ neurons down to 0–12.
  - Timing: GPU 7 min per network, CPU (16 threads) 25–27 min.
  - **cuda vs cpu:**
    - The held-out evaluation is bit-identical (acc0 and chance differ by 0).
    - The optimised gates differ at the float-order level: 95–96% of gates fall on the same side, and the Spearman
      correlation of gate scores has a median of 0.97.
    - k50: 40 vs 40 (control memory) and 5 vs 7 (f63 memory); separability agrees in 16/16 (network, C).
    - The same GPU code with a different row count gives the same spread (40 vs 36, 5 vs 7), while an identical GPU rerun
      reproduces exactly (36 and 7). The check passed; the spread is optimiser noise of about one to two k-grid steps.

### 10.3 Results (`lesion_components_summary.txt`)

**Separability map** (seed 0, 69 budgeted points):

| C | Separable | Firth logistic, c_rate [95% profile CI] | c_wire [95% CI] | Size fit (OLS), b_rate [95% bootstrap CI] | b_wire | Outcome for this C |
|---|---|---|---|---|---|---|
| memory | **64/69 (93%)** | +0.95 [−3.60, +7.13] | **+4.83 [+1.59, +11.85]** | **+0.48 [+0.34, +0.64]** | **+0.27 [+0.10, +0.45]** | **B** (wiring); size grows with both budgets (A-type) |
| anti | 26/69 (38%) | −1.45 [−3.13, +0.04] | **+1.57 [+0.32, +2.96]** | +0.14 [−0.16, +0.40] | **+0.47 [+0.10, +0.66]** | **B** (wiring); size grows with wiring only (C-type), seed-unstable (below) |
| match | 10/69 (14%) | −1.88 [−4.97, +0.48] | **−1.80 [−3.67, −0.19]** | not fitted (< 20) | | **B** (separable more often at *tight* wiring) |
| nogo | 12/69 (17%) | −1.39 [−3.67, +0.49] | +0.35 [−1.10, +1.88] | not fitted | | rare everywhere, no budget dependence |
| decision | 0/69 | — | — | — | | never separable |
| context | 0/69 | — | — | — | | never separable |
| modality | 0/69 | — | — | — | | never separable |
| integrate | 0/69 | — | — | — | | never separable |

**Overall verdict by the rules:**
- **A is not met**: the map is not stable. Memory, anti and match depend on the budget, and anti sits at 38%.
- **B holds** for memory, anti and match, and in all three the **wiring** budget is the one whose CI excludes 0.
- **C is not met**: A is not met, and memory's b_rate is significant.
- **D does not apply.**
- The size half of A holds for both fitted C: positive slopes with CIs excluding 0 (memory: rate and wiring; anti:
  wiring).

Details:
1. **Memory.**
   - Separable at every point except the 5 with the tightest wiring budgets (≤ 0.0029: f00, f04, f06, f09, f11), and also
     not at f10 (wiring 0.0028) for seeds 1 and 2.
   - The median k50 is 12. log10 k50 ranges over SD 0.30 across the front, R² = 0.40.
   - The slope for the rate budget is larger than for wiring: 10× looser rate gives about 3× more neurons, 10× looser
     wiring about 1.8×.
   - Example: k50 = 5–9 at the tight-rate points (f63: 7/6/7; f42: 9/22/8), against 24–56 at the loose-rate points
     (f60: 32/48/48; f46: 28/56/48).
   - **Caveat:** 3 of the 5 non-separable points are infeasible (min task acc ≈ 0.5, with 4–5 undefined tasks). On the
     60 feasible points alone (exploratory), c_wire = +3.6 [−0.00, +13.0], which only just touches 0, while the size
     slopes are unchanged (+0.56 / +0.33). The rarity of the separability loss is the weak point; the size effect is
     robust.
2. **Anti.**
   - Separable more often with looser wiring and, marginally, tighter rate.
   - **Separability is not reproducible across seeds:** seed 0 is separable at 0 of the 9 core points, seed 1 at 4/9,
     seed 2 at 6/9, and the three seeds agree at only 2/9 points.
   - The seed-to-seed SD of log10 k50 (0.20) is close to its spread across the front (0.24).
   - So the B result for anti rests on seed 0 alone and should not be taken at face value.
3. **Match and nogo** are separable rarely, with small groups (median k50 8 and 9), and mostly in tight-rate or
   tight-wiring networks (f10: nogo k50 = 1–2, match 5–13). Their separability also varies between seeds: agreement at
   7/9 (match) and 4/9 (nogo) core points.
4. **Decision, context, modality and integrate are separable in none of the 88 networks**, all seeds and the control included (69 + 1 + 18).
   Exploratory: these computations *can* be broken, and decision with few neurons (median k at which the "with" tasks
   lose 50%, ignoring the off-target limit: 15). But at that point some other task already loses a median of 44 points.
   Context, modality and integrate need about 44–52 neurons and then take the other tasks down too (max off-target drop
   0.55–0.59).
5. **Seed variability:**

   | C | Within-point SD of log10 k50 (core points) | Spread across the front | Separability agrees across 3 seeds |
   |---|---|---|---|
   | memory | 0.105 | 0.300 | 8/9 points |
   | anti | 0.20 | 0.24 | 2/9 |
   | match | — | — | 7/9 |
   | nogo | — | — | 4/9 |
   | decision, context, modality, integrate | — | — | 9/9 (never separable) |

   For memory the front spread is 3× the seed noise. **For anti, seed noise is about as large as the front spread.**
6. **Control point** (no budgets, not in the fits):
   - memory k50 = 36 / 24 / 32 over seeds 0–2, at the loose end like the loose-rate points;
   - anti and nogo separable only at seed 1 (13 and 3);
   - everything else ∞.
7. **Controls.**
   - Memory groups at k50 reach on-target 0.52 against 0.25 for random sets of the same E/I mix (max off-target 0.08).
   - Single-lesion top-k sets do more on-target damage (0.76) but break the "without" tasks too (max off-target 0.49).
   - The same holds for anti (group 0.56, random 0.03, single 0.31 with max off-target 0.52), match and nogo.
   - E/I: anti and match groups are almost purely excitatory (I fraction 0.02 and 0.09, against 0.21 active), as in
     section 5.5.
   - Memory groups are not I-poor: mean I fraction 0.25 against 0.22 active. Exploratory: in memory groups the I fraction
     rises with the wiring budget (Spearman +0.53).

**Exploratory** (`lesion_components_log/analysis/explore.out.txt`, not pre-registered):
- The number of active neurons itself grows with both budgets (Spearman +0.51 with rate, +0.71 with wiring).
- As a fraction of active neurons, memory k50 still rises with the rate budget (+0.38) but not with wiring (−0.14). So
  the wiring part of the memory size slope is mostly "more active neurons", and the rate part is real redundancy.

### 10.4 Reformulations and other decisions

- **Reformulations: none.** No technical check failed: binarisation ≥ 0.971, null flips 0, no crash or out-of-memory, no
  network over 8 min, cuda agreed with cpu, and no λ clamped nothing or everything for every C.
- Decisions made before the data, all logged with reasons in `lesion_components_log/tuwzc1n-amygdala_2026-12-14.log`:
  - the on-target score caps each task's normalised drop at 1, as in the objective;
  - the early stop uses the literal "every without-task > 5 points at two consecutive k";
  - a C with no defined "with" task is "undefined", not "not separable";
  - controls are run only for separable C;
  - one optimisation batch per task;
  - the 3 λ, and GPU-only production.
- **Analysis fix after seeing 14 networks:**
  - The brief did not fix the CI method for the logistic fit.
  - With rare outcomes, the plain MLE diverges, and the bootstrap that drops single-class resamples gave a spurious
    "CI excludes 0" (nogo, driven by one point).
  - So I switched, still at 14 networks, to a Firth logistic with profile penalised-likelihood CIs. The bootstrap CIs
    are printed next to them, and both agree on the B calls in 10.3.
- **Bug, mine, fixed at 15:23:** `--suffix` made the CPU pilots overwrite the production files of control:0 and f63:0.
  Both were rerun and reproduced the lost values exactly (36, 7).

### 10.5 Limits

- **"Not separable" means not found** by this optimiser: 3 λ rankings, nested top-k sets, 200 steps. A different search
  might find groups for decision or context. The cuda/cpu comparison shows that k50 carries about one to two grid steps
  of optimiser noise.
- **The criterion averages over the "with" tasks.** A group can meet it by breaking some "with" tasks fully and others
  not at all; 10.3 does not check how evenly the damage is spread.
- **Separability decisions sit close to the threshold** in many networks (e.g. memory at f06: best 0.49 against 0.50).
  Together with the seed results, the per-network separable/not calls for anti, match and nogo are noisy, so the
  logistic fits rest on single seeds.
- **Infeasible networks are included** (9 of 69, as the brief says). Their undefined tasks change the with/without lists,
  and 3 of the 5 memory failures are among them.
- **Evaluation noise and the design table.**
  - 640 held-out trials per task, so the 5-point tolerance is about 2–3 standard errors near 50% accuracy.
  - The design table is my coding of the tasks (section 9 limits). "Decision" shares all its delayed tasks with
    "memory", so protecting all non-decision tasks includes protecting the memory-only tasks (delaygo, the dms/dmc
    tasks), which a group that breaks the delayed DM tasks tends to hit.
- **The fits use seed 0 only**; seeds 1 and 2 exist only for the 9 core points.

### 10.6 How this changes section 9

1. **9.4 point 4, "redundancy follows the rate budget": confirmed for memory, now with numbers.** Memory k50 grows about
   3× per decade of rate budget, which is significant and robust to dropping infeasible networks. Wiring adds a smaller
   slope that is mostly explained by more active neurons.
2. **9.4 point 4, "tight budgets make a separate decision component appear": not supported** as separability. Even at
   tight rate, a group that breaks the decision tasks also breaks other tasks: decision is separable in 0 of 88
   networks. The decision component of 9.2 is therefore lesion-*visible* (breakable with ~15 neurons) but not
   lesion-*separable* from the memory/matching tasks.
3. **9.4 point 2 is confirmed and extended:** context, modality and integration are never separable at any front point,
   including when targeted directly as components. Lesioning the input and rule weights remains the test for where they
   live.
4. **New:**
   - **the wiring budget, not the rate budget, is the one that changes *which* computations are separable**: memory is
     lost at the tightest wiring, anti appears with looser wiring, match with tighter wiring;
   - but only memory's pattern is consistent across seeds, so the wiring–architecture claim is suggestive for anti and
     match.
5. **Revised one-line reading:** tight rate budgets compress each computation into fewer neurons. The wiring budget
   decides at the margins which small computations (memory at the extreme, anti, match) get their own group. Perceptual
   decision, context gating, modality and integration never get their own recurrent neurons anywhere on the front.
