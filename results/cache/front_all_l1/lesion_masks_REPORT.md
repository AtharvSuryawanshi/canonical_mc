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
