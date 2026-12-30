# Session handoff, updated 2026-12-04 (Windows) — read §0 first, then §16 (newest: basic properties, like-to-like on the strongest synapses, data-flow rules), §15 (Filippo's front, analyses across it), §12 (HTML deck), §11

Read this first in a new Claude Code session, together with `CLAUDE.md`. **Section 8 is the newest**: the
Driscoll-style analysis (task variance per period, fixed points) and the clustering-free like-to-like wiring test,
which is currently the strongest result. Both are now in the deck as a draft **Experimental** section (§7).
§8.5 records the open "how does it work locally?" question and what was ruled out. Section 7 is the talk in
`presentation/`. Sections 1–6 are the project state.

## 0. BIG FIX, 2026-11-19 (Windows): task generators and loss now match Yang. All earlier runs are "v1".

A line-by-line audit against `gyyang/multitask` (subagent + bit-exact comparison on the same seeds) found
that 6 of 20 tasks differed from Yang since the first commit, and that the loss mask entered linearly:
- **Go/Anti/RT/Dly Go/Dly Anti never used ring 2** (no `mods`; `Trial.add` defaulted to ring 1).
- **RT Go/Anti switched the fixation input off at stimulus onset** (Yang keeps it on: the stimulus is the go signal).
- **Go/Anti switched the stimulus off at go** (Yang keeps it on through the response).
- **Loss mask linear (1/2/5/10) instead of Yang's squared (1/4/25/100).**

Fixed in `cmc/task.py`, `cmc/train_cog.py`, `cmc/batched.py`; details, checks and remaining deliberate
differences (easy coherence band, 16-unit rings, mixed batches of 32) in `docs/FIXED_ISSUES.md` #15-#18.
`config["task_version"]`: `"yang"` for new runs, old checkpoints restore as `"v1"` (same accuracy as before,
checked). All six fixed tasks are bit-identical to Yang now. `tests/test_tasks.py` (21 tests incl.
`test_batched.py`, all pass; pytest installed in cmc_env).

**Consequence:** every run and result below (fronts, 4pt and grid runs, modularity, AUC, lesions, deck numbers)
is on the v1 battery. Comparisons between budget points stay internally consistent, but nothing is "the Yang
battery"; modality-related results are the most affected. The NSGA-III cluster run (§3) is also v1.

Smoke test (`results/scripts/compute/smoke_task_fix.py`, 1k steps, the 6 changed tasks, 256 Dale units, fanin, no budget,
yang vs v1, same seed): both train. Go/Anti learn faster with the fix (stimulus visible during the response), RT
the same, Dly Go/Anti slower (0.47/0.45 vs 1.00/0.69 at 1k: memory for two rings). Figures
`results/front/smoke_task_fix_curves.png`, `smoke_task_fix_trials.png`.

**Status 2026-11-26:** the retraining is done (§10): the 4-point Yang run, the Yang NSGA-III front (4 searches,
573 networks) and 5 new points chosen on that front. The analyses are not yet rerun on the new points.

**Next (agreed 2026-11-19):** retrain on the fixed battery, bigger runs after the smoke test: first 4 points x 5 seeds, 150k,
fanin (+ one save-at seed), then the front. Then rerun the analyses (tuning breadth, like-to-like AUC, E/I
modularity, per-period TV, lesions) and compare with v1.

Lesion work from 2026-11-19 (v1 networks, seed 4, `results/scripts/compute/fig_lesion_period.py`,
`fig_lesion_contrast_grid.py`): per-period clusters, Driscoll Fig. 5 module contrasts. Results depend on k,
not on k-means vs Ward; Driscoll's own k rule picks 3 for control/A3/B0 and 39 for C0 (E+I together), 3-5 for
everything when E and I are separate. At a shared k (Ward 14 E / 5 I) A3 lesions do the least damage and are the
most specific; control and C0 differ only modestly. Eval trials: Go/Anti matching-task rings drawn once per batch
(as in Yang); task-variance profiles are reliable (split-half r ≈ 0.97).

## 1. Working rules

- **Plan first, edit only after "execute" / "go".** Read-only exploration is fine.
- **Answer only what is asked.** No unrequested suggestions, next steps, offers or commands. If something
  looks urgent, state the fact in one line without proposing an action.
- **Python env:** everything runs in `cmc_env` (`conda run -n cmc_env ...`), never system Python.
- **g stays 1.0** (init gain). The g = 0.3 runs were exploratory (low-rank-RNN regime, out of scope).
- **Scope:** E and I only, no interneuron subtypes, no canonical microcircuit, no spatial wiring.
- **Baseline** = the Dale network with no budget (`control`). Non-Dale `LeakyRNN` is out of scope.
- **Task names in figures:** Yang 2019 display names (`cmc.task.rule_name`); internal names only as data keys.
- **The `agent-course` branch is a side project** (an agentic-workshop demo on this project). The main work
  is `main`, and right now the presentation.
- The user works on Linux and Windows on the same repo; **presents on Windows**. gh CLI is not on Windows.
- Supervisor focus (since 2026-10-07): task-variance clusters along the front (20 tasks), and E→E, E→I,
  I→E, I→I weights under the constraints.
- **How the user wants explanations:** slowly, step by step, little text, no walls of text. A GIF over *time*
  (one dot = one trial, colour = stimulus angle) worked very well; the GIF over the interpolation α did not.
  Side-by-side unconstrained vs constrained comparisons are wanted. The user likes the
  "two distributions + ROC/AUC" figure style (`wiring_roc_all_*`).
- Temporary GIFs go in the scratchpad; the user asked to keep the useful ones in `results/front/dynamics_gifs/`.
- **Figures and slides (2026-11-20):** accuracy is always RdYlGn on 0–1 (red 0, green 1) and called "worst-task
  accuracy"; on slides the points are control / firing constraint / wiring constraint / both constraints; talk
  figures are separate from analysis figures (§9), crisp, big normal-weight text; never delete the originals; no
  AI-sounding phrasing on slides.

## 2. Where the project is

Direction: **how E and I organise into task modules** under metabolic (rate) and wiring budgets. cog20 (all
20 Yang tasks), 150k steps, W_in and W_out trained, W_out `fanin` init, g = 1. **These are fixed decisions.**

Main result (5 seeds, `runs/moo_zoom/dale_all_woutfree_fanin_4pt_5seed_150k`, write-up
`docs/archive/ei_modularity/ei_modularity.pdf`, numbers `docs/archive/ei_modularity/fig/summary.csv`):

| point | rate budget | wiring budget | closest type |
|---|---|---|---|
| control | none | none | 3: inhibition between modules (I→E ρ < 0 in all 5 seeds) |
| A3 | 0.0011 | none | 1: sharp E tuning, wiring ignores tasks |
| B0 | none | 0.0054 | weak, seed-dependent 2 |
| C0 | 0.0115 | 0.0044 | 2: E+I modules (E→I ρ +0.36 to +0.62, E→E within/between 2.8–7.8) |

Caveats found today:
- **C0's rate budget barely binds:** the rate multiplier is at its floor (1e-6) in 3/5 seeds. C0's narrow tuning
  likely comes from low firing caused by the wiring budget, not an active rate limit (from the `agent-course`
  reviewer pass). Affects how "both budgets" is phrased.
- The firing limit is soft: networks end ~1.7× above their rate budget (A3, C0).
- **Rate cost is L2** (`rate_kind="l2"`, inherited from Yang, no dead-unit pressure); L1 = mean rate is the literal
  ATP cost but was never run. Wiring L1 is principled (convex surrogate for connection count).
- The `agent-course` branch has the robust version of the breadth result: E tasks/neuron control 4.70,
  A3 2.90, B0 5.15, C0 3.52; all 5 A3 below all 5 control at thresholds 0.3/0.5/0.7; accuracy and active-unit
  count ruled out. `notes/idea.md`, `notes/progress.md`, `archives/results/selectivity/` on that branch.

## 3. Runs that matter (all cog20, 150k, nothing frozen)

| run | init | points × seeds | per-step accuracy? | checkpoints in git? |
|---|---|---|---|---|
| `runs/moo/dale_all_grid29_fanin_150k_s{0,1,2}_{A,B}` | fanin | 29 × 3 (budget grid via `cmc.moo --points`, no search) | no | no |
| `runs/moo_zoom/dale_all_woutfree_fanin_4pt_5seed_150k` | fanin | 4 × 5 (Oct 25) | no | yes (final) |
| `runs/moo_zoom/dale_all_woutfree_fanin_4pt_1seed_150k_saveat` | fanin | 4 × 1 (Nov 17) | yes (1k…150k) | yes (all steps) |

- Combined fanin front: 111 networks, 89 feasible, 38 Pareto. Wiring −2.75 (log10) infeasible everywhere.
- The 150k front is a **point scan**, not NSGA-III: a log-spaced grid over the region the earlier cog20 NSGA-III
  run (`runs/moo/dale_all_nsga3_budget_p48g3_50k`, pop 48 × 3 gen) found. (v1. The real NSGA-III front, on the
  Yang battery, is in §10.) Same command without `--points`:
  `python -m cmc.moo --task-battery all --steps 150000 --w-out-init fanin --g 1.0 --seed 0 --pop-size 48 --n-gen 3
  --n-partitions 8 --rate-budget-min 0.002 --rate-budget-max 0.15 --conn-budget-min 0.002 --conn-budget-max 0.03
  --batched --batch-pop 24 --workers 2`.
- **Same seed ≠ same network across these two zoom runs:** batched networks share one trial stream, and the
  runs batched 20 vs 4 networks. Within the 5-seed run, the same seed at different points = same initial weights
  and same trials, only the budget differs (a matched comparison).
- Save-at curves: control worst task ~0.96 from 75k; **A3 not converged** (0.50 at 100k → 0.73); B0 → 0.91; C0 ~0.87.

### Example network: seed 4 of the 5-seed run (chosen 2026-11-18)

Chosen as the **clearest constrained-vs-unconstrained contrast of the 5 seeds**, on all three measures; to be
labelled as such on the slides, with 5-seed ranges next to it. Numbers (`fig_tv_ei_fanin.wiring`):

| seed 4 | worst / mean acc | ρ I→E | ρ E→I | E→E w/b | I→I w/b | k E / I |
|---|---|---|---|---|---|---|
| control | 0.95 / 0.99 | −0.69 | −0.13 | 1.07 | 0.94 | 4 / 3 |
| A3 | 0.78 / 0.96 | +0.09 | 0.00 | 1.04 | 1.08 | 16 / 9 |
| B0 | 0.89 / 0.99 | +0.17 | +0.33 | 1.22 | 2.55 | 4 / 5 |
| C0 | 0.89 / 0.98 | +0.16 | +0.59 | 7.77 | 2.05 | 13 / 5 |

Other findings from today's checks: the report method (`make_figures.py`) and `fig_tv_ei_fanin.py` agree to
~0.05 on the same network. The report's displayed seeds (`best_seed.json`: control 1, A3 3, B0 0, C0 2) are
**not** typical (C0 seed 2 is the least typical). Most typical seeds: control 3, A3 1, B0 4, C0 3. Yesterday's
save-at network is weaker only in B0 I→E (≈ 0) and C0 E→E w/b (2.45). I→E in C0 is weak in every seed.

## 4. Scripts (run from repo root, in cmc_env)

| script | output (in `results/front/` unless stated) |
|---|---|
| `results/scripts/figures/fig_front_top_fanin150k.py` | `cog20_150k_fanin_front_top.png` (filled contours of worst-task accuracy since 2026-11-20: thin-plate fit of per-budget seed means, inside their hull; rings the example network, `EXAMPLE = (run, seed)`), `cog20_150k_fanin_front.gif`, `front_networks_150k_fanin.csv` |
| `results/scripts/compute/fig_tv_ei_fanin.py [step] [--run saveat\|5seed] [--seed N]` | `tv_ei_fanin_<tag>.png`, `_sil.png`, `_wiring.png`; default tag `150k` (save-at, seed 0); `--run 5seed --seed 4` → `tv_ei_fanin_5seed_s4_150k*` |
| `results/scripts/figures/fig_acc_vs_steps_grid.py` (new) | `acc_vs_steps_fanin_grid.pdf`: 2 × 2 learning curves, one shared legend (save-at run) |
| `results/scripts/figures/fig_acc_vs_steps.py <point> [rays3\|fanin]` | `acc_vs_steps_<point>[_fanin].png` |
| `results/scripts/figures/fig_grid_proposal_150k.py` | `cog20_150k_grid_proposal.png`, `grid_proposal_150k.csv` |
| `archives/presentation/make_frames.py` | `archives/presentation/frames/front_000…059.png` (rotating fanin-only front for `animate`) |
| `archives/presentation/figs/crop_tv_rows.py [tag]` | `archives/presentation/figs/tv_ei_<point>.png`, `wiring_<point>.png` (default tag `5seed_s4_150k`) |
| `archives/presentation/figs/{yang2019,song2016}_crops.tex` | vector crops of paper figures (`pdflatex` in `archives/presentation/figs/`; PDFs in `papers/`) |
| `results/scripts/compute/like2like.py [--run R] [--plot-only\|--recompute]` (§11) | cached like-to-like + matched sparsity: `results/cache/<R>/`, `archives/presentation/figs/talk/like2like_{example_s<seed>,seeds,matched}_<R>.pdf` |
| `results/scripts/compute/silhouette_seeds.py [--run R] [--basis task\|period] [--plot-only\|--recompute]` (§11) | cached silhouette vs k over seeds: `results/cache/<R>/silhouette_<basis>.csv`, `archives/presentation/figs/talk/silhouette_seeds_<basis>_<R>.pdf`, `results/front/silhouette_k_<basis>_<R>.png` |

Group wiring math (`fig_tv_ei_fanin.wiring`): w̃_ij = |W_ij| / c_i (i presynaptic = row; c = 1 E, n_E/n_I I);
block mean B_gh over pairs without self-pairs; z vs 500 label shuffles within E and within I; groups < 4 greyed;
r_gh = Pearson of mean group task profiles; ρ = Spearman(r, z) over different-group pairs per quadrant;
within/between = mean diagonal B / mean off-diagonal B (raw, not z). **Open points:** strength vs presence
(pruned synapses count as 0; in C0 it mostly measures connection count), z vs raw inconsistency, small-group noise.
**Superseded by the clustering-free like-to-like AUC (§8.3)**, which the user prefers; slides 16–19 still use this.

## 5. Docs

- `docs/theory.md`, `docs/MOO_BUDGETS.md` (budget enforcement, open issues), `docs/FIXED_ISSUES.md`.
- `docs/archive/PRESENTATION_old.md`: the old outline (renamed by the user); the new one is `archives/presentation/presentation.md`.
- `docs/archive/Pymoo_and_the_front.pdf`: one-page note on NSGA-III and budget enforcement.
- `papers/yang2019.pdf`, `papers/song2016.pdf`.

## 6. Figma

File **Dale-RNNs** (`https://www.figma.com/design/X0MquCTzak5plVGUsZgnDq/Dale-RNNs`), user's student team.
- Page 1: the user's original setup schematic (untouched by Claude).
- Page "Talk figures": `Fig1_intro` (detailed: 20 tasks / 5 families, kept for later), `Fig1_intro_question`
  (slide 1: Task A–D → many neurons → Shared? / Separate?), `Fig_setup` (copy of Page 1 in a frame, exported for
  the setup slide; the user has since edited small things in Figma, re-export if needed).
- Dark twins (deck dark palette, made by duplicate + colour map, exported as SVG next to the light figure):
  `Fig_motifs_question_dark` (slide 3) and `Fig1_intro_question_dark` (slide 2, below its light frame;
  Okabe-Ito task colours lightened 25% toward white, greys inverted, E/I to their `--E`/`--I` dark partners)
  -> `assets/fig1_intro_question_dark.svg`. Edit the light frame, then redo the twin.
- Export: Figma MCP `download_assets` with `defaultFormat: pdf` → `archives/presentation/figs/*.pdf`.
- Style: Inter, neuron circles #D9D9D9 with black outline, Okabe–Ito colours for tasks/families.

## 7. The talk (`presentation/`)

Built in Beamer, `archives/presentation/main.tex`; outline with talking points, sources and code mapping per slide:
**`archives/presentation/presentation.md`** (keep it in sync with main.tex). Build: `cd presentation && pdflatex main.tex`
twice (needs `animate`; Okular is installed on Linux; on Windows present with Acrobat Reader or Okular).

Current deck (30 pages), outline numbering. **Since 2026-11-20:** slides 10–18 use *talk figures*
(`archives/presentation/figs/talk/`, made by `archives/presentation/figs/talk_figs.py`, drawn at slide size with big labels and
little text); the detailed analysis figures in `results/front/` are unchanged and stay the reference. Points are
named *control / firing constraint / wiring constraint / both constraints* on slides (codes A3/B0/C0 only in notes
and analysis figures, which now read e.g. "Firing constraint (A3)"). Like-to-like slides are no longer tagged
experimental. Two experimental lesion slides (math + `lesion_period_s4_ward_contrast_grid.png`) sit before
"Thank you". Wording was de-AI'd ("X, not Y" phrasing removed).

| # | slide | made from |
|---|---|---|
| 0 | title | Beamer |
| 1 | One circuit, many tasks | Figma `fig1_intro_question.pdf` |
| 2 | Yang et al. 2019 | vector crops Fig 1b, 2a–c |
| 3 | Song, Yang & Wang 2016 + Dale math (W = W⁺D) | vector crop Fig 1 |
| 4 | Real neurons pay for firing and wiring | 3 bullets, small grey citations, no math |
| 5 | Setup | Figma `fig_setup.pdf` |
| 6 | The network (math from `DaleRNN`) | Beamer |
| 7 | Three objectives (L_task, C_fire, C_wire) | Beamer |
| 8 | Holding the network to a budget (L1 projection; self-tuning λ) | Beamer |
| 9 | Mapping the front: NSGA-III (pymoo) | Beamer |
| 10 | The front (**placeholder: point scan**, animated) | `frames/` |
| 11 | Four points on the front (5-seed means + seed-4 row, seed 4 ringed) | front top + table |
| 12 | Do they converge? (separate save-at run, labelled) | `acc_vs_steps_fanin_grid.pdf` |
| 12a | Like-to-like wiring (math: s_ij, connected, AUC, ROC, shuffle p), tagged experimental | Beamer |
| 12b | Like-to-like, seed 4 | `wiring_roc_all_s4.png` |
| 12c | Like-to-like, all 20 networks + sparsity caveat | `wiring_roc_all_5seed.png` |
| 13 | Task variance and the number of groups (TV + silhouette math) | seed-4 `_sil.png` |
| 14–15 | E and I groups (2 points per slide) | seed-4 crops |
| 16–19 | Task similarity and wiring, one per point | seed-4 crops, captions with 5-seed ranges |
| – | **Experimental** divider (draft section, user decides later what stays; like-to-like moved up to 12a–c on 2026-11-19) | Beamer |
| E1 | Task variance per task period (math) + Driscoll Fig 3a crop | `figs/driscoll2024_crops.pdf` |
| E2–E3 | Task periods, Driscoll style: control/A3, B0/C0 | `tv_period_driscoll_<p>_s4.png` |
| L1–L2 | Lesions on task-period groups (math; contrast grid as is), experimental | `lesion_period_s4_ward_contrast_grid.png` |
| – | Thank you | |

User's style preferences for the slides:
- Professional audience: **state findings as the papers do, no pop-science lines** (no "2% body mass, 20% energy").
- Little text, mostly visual; talking points go in `presentation.md`, not on slides. Math only where it is the
  setup (slides 6–8, 13); intro slides stay math-free and don't give away the setup.
- **No animations unless they add information.** Plan: replace the rotating front by a static 3D view + top view
  when the NSGA-III run arrives.
- Prior work builds up one constraint at a time: Yang (many tasks) → Song (E/I) → costs. Khona/Achterberg dropped
  from the main line (spatial; our wiring cost is not).

### Still to do

1. **Wiring method slide**: the user is writing the math; then check it against `fig_tv_ei_fanin.wiring` and
   settle the open points in §4.
2. Replace slide 10 with the NSGA-III front when the cluster run is done (re-render; static, not animated).
3. "Tasks per neuron" slide (rate budget sharpens tuning; `agent-course` robustness checks) — missing.
4. Summary, limitations (L2 rate cost, L1 ≠ wire length, 5 seeds, soft clusters, A3 not converged, C0 rate budget
   barely binds), open questions, thank you.
5. **One E/I colour convention**: Figma setup figure = red E / blue I; Beamer (Song colours) = blue E / red I.
6. Figma `Fig_setup` says "Connectivity cost (L1)"; slides say "wiring". The talk figures now say "wiring cost";
   the analysis figures (`results/front/`) and Figma still say "Connectivity cost". Unify.
7. Commits: HEAD `fee34bf` (task-battery fix + lesions, Windows). Everything in §9 is uncommitted until the
   user commits it. `presentation/html/sources/driscoll2024_crops.pdf` is untracked and 12.8 MB (the crop embeds the whole
   page's images); building it needs `papers/driscoll2024.pdf`, which is gitignored, so commit the PDF if the deck
   must build on Windows. LaTeX aux files and the frame PNGs could go in `.gitignore`.
8. Experimental section now = Driscoll per-period TV (E1–E3) + lesions (L1–L2). Like-to-like (§8.3) moved into
   the main line after "Do they converge?" and is no longer tagged experimental. Not in the deck: fixed points
   (§8.2), the E→E direction chain. The old group-wiring slides (task similarity and wiring, one per point) and
   the like-to-like slides overlap: pick one. Cosmetic: the Driscoll Fig 3a figures are small; the grey
   "experimental" tag sits mid-title.
9. Like-to-like results are not cached: `fig_wiring_like2like.network` (20 networks × 500 shuffles, ~3 min) is
   recomputed by `fig_wiring_like2like_seeds.py`, `fig_wiring_matched_sparsity.py`, `fig_wiring_roc_all.py` and
   `talk_figs.py like2like`. Offered to cache per network (`results/front/like2like_<point>_s<seed>.npz`, own
   shuffle seed per network: AUCs identical, p-values move slightly); the user said fine for now, not done.
10. Talk versions still missing for: the task-similarity/wiring slides, the Driscoll slides, the lesion grid
   (user: later).

## 8. Driscoll et al. 2024 and like-to-like wiring (2026-11-18, evening)

Paper: `papers/driscoll2024.pdf`, Driscoll, Shenoy & Sussillo, *Flexible multitask computation in recurrent
networks utilizes shared dynamical motifs*, Nat Neurosci 27:1349 (2024). Code: `github.com/lauradriscoll/flexible_multitask`
(their variance code: `stepnet/analysis/variance_lnd.py`, `clustering.py`, `tools_lnd.py::make_dendro`);
fixed points: `github.com/mattgolub/fixed-point-finder` (has a PyTorch version); tasks: `github.com/gyyang/multitask`.
Key ideas: task variance **per task period** (not per task); clusters = computations ("dynamical motifs") shared
across tasks; fixed points + input interpolation show which motifs are shared; cluster lesions are modular;
transfer learning by learning only a new rule input. Clusters align with single units only with non-negative rates
+ activity regularisation (their tanh nets have the same structure, rotated off the unit axes).
Their setup: 15 tasks, softplus, no Dale, L2 on activity and weights at only 1e-6.

### 8.1 Task variance per period (all networks, seed 4 in detail)

- `cmc/runner.py::period_variance` (new, next to the unchanged `activity_summary`): same quantity (variance across
  trials per time step, noise-free, same trials), averaged per non-fixation epoch (stim1, delay1, stim2, delay2,
  go1) → 59 (task, period) rows for cog20. **Exact check:** the length-weighted mean of a task's periods reproduces
  the stored per-task task variance to 3e-7.
- `results/scripts/compute/fig_tv_period.py [--point P] [--seed S]`: per task vs per period heatmaps, k-means E and I
  (same `cluster_pop`), crosstab + ARI; caches `results/front/tv_period_<point>_s<seed>.npz` (all 20 exist now).
- `results/scripts/compute/fig_tv_period_driscoll.py [--points ...] [--seed S]`: Driscoll Fig 3a replica (Ward on units
  and on task periods, k by global silhouette 3..39, one population + E/I strip) → `tv_period_driscoll_<p>_s<s>.png`
  (all four points, seed 4, in the deck as E2–E3; k units/periods: control 3/4, A3 3/5, B0 3/3, C0 39/20). C0 unit k hits the upper bound 39 (no natural k there).
- Seed 4 findings: control = groups follow **task families**; A3 and C0 = groups follow **computations** shared
  across tasks (stimulus per modality, memory, shared response, memory-guided response separate). B0 ≈ control.
  Driscoll sparsity (fraction of entries < 15% of unit max), E / I: control 0.43/0.39, A3 0.79/0.62, B0 0.48/0.48,
  C0 0.69/0.63. I groups stay task-family-like and broad everywhere. One seed only for these; k weakly determined.

### 8.2 Fixed points (C0 seed 4; control only in the GIFs)

- `cmc/fixed_points.py` (new): speed minimisation (Adam) + **exact ReLU solve** (fixed point of the active set,
  self-consistency check) + exact Jacobian `(1-a)I + a diag(on) W^T`; `relax` returns one fixed or slow point
  per start (slow = speed < 1e-3/step).
- `results/scripts/compute/fig_fp_delaygo.py --point C0`: Dly Go, delay → response input interpolation (Driscoll Fig 1) →
  `fp_delaygo_C0_s4.png/.npz`. C0: memory sits on a **slow region**, not on exact fixed points (13–23 exact points,
  max|eig| 1.002–1.02, ~6 stored angles); state slows 60× by end of delay; correct after +0/+2/+5/+10 s extra
  delay 1.00/0.92/0.84/0.80; fixed points rotate into readout space (fixation output 0.8 → 0.05, bump amplitude
  0.2 → 0.9), one reorganisation at α ≈ 0.5.
- `results/scripts/compute/fig_fp_task_pair.py --point C0`: Dly Go vs Dly Anti (matched inputs, only the rule swapped),
  per period, + control pair Dly Anti vs RT Go → `fp_pair_C0_s4.png/.npz` (~9 min). Subspace overlap (B's
  variance in A's top-2 PCs vs own): stimulus 0.07 vs 0.54 (different motifs), delay 0.33 vs 0.49 and response
  0.46 vs 0.58 (shared); control pair 0.06 vs 0.44 (different, stability 1.00 → 0.80). Delay/response relevant
  points are slow points (≤ 2% exact), so their tracking is noisy; the overlap is the robust measure.
- Go vs Anti over time (64 trials): Dly Anti flips the angle during the stimulus and then stores the flipped angle
  on Dly Go's memory ring (nearest Go trial at end of delay 174–180° away), in **both** control and C0.
- Control vs C0 at end of delay: active neurons/trial 124 vs 61; ring angle order 0.91 vs 0.65; correct after
  +10 s 0.91 vs 0.78. The unconstrained ring is better but spread over more neurons/dimensions; **don't judge
  rings by eye in 3D**.
- GIFs + scripts + README: `results/front/dynamics_gifs/` (time GIFs C0, Go vs Anti, control vs C0 side by side,
  α GIF, ROC threshold GIF).

### 8.3 Like-to-like wiring without clusters (the strongest result so far)

Replaces the old group wiring analysis (§4, which the user found sloppy and hard to follow).
- Per network: fingerprint = each active neuron's per-period task variance / its max; similarity s_ij = Pearson
  of fingerprints for every ordered pair pre→post; connected = |W_ij|/c_i > 0.01 (the `connection_fraction`
  threshold; softplus weights are never exactly 0). Per type E→E, E→I, I→E, I→I:
  **AUC = P(a connected pair is more similar than an unconnected pair)** = Mann–Whitney U / (n1 n0), via ranks;
  0.5 = no relation, > 0.5 like-to-like, < 0.5 like-to-unlike; independent of connection density (control 67%
  connected, C0 0.7–0.9%). p from 500 shuffles of fingerprints within E and within I (wiring fixed), because
  pairs are not independent. Direction: each neuron's main period type (stimulus/memory/response), E→E
  P(connected) type→type, observed / shuffled.
- Scripts: `fig_wiring_like2like.py` (one seed; network() has `keep_frac` for matched sparsity),
  `fig_wiring_like2like_seeds.py` (all 20 → `wiring_like2like_5seed.png/.csv`), `fig_wiring_matched_sparsity.py`,
  `fig_wiring_roc.py`, **`fig_wiring_roc_all.py` → `wiring_roc_all_s4.png` (4 types × 4 points, 20-bin histograms,
  no KDE since 2026-11-20: it blurred C0's few connected pairs; ROC panel beside each) and `wiring_roc_all_5seed.png` (mean ROC per point + AUC per network)**: the
  figures the user liked.
- Results, mean AUC (sd) over 5 seeds:

| | control | A3 | B0 | C0 |
|---|---|---|---|---|
| E→E | 0.53 (0.01) | 0.52 (0.00) | 0.52 (0.01) | **0.68 (0.02)** |
| E→I | 0.54 (0.00) | 0.54 (0.01) | 0.56 (0.01) | **0.73 (0.02)** |
| I→E | **0.45 (0.01)** | 0.49 (0.01) | 0.51 (0.01) | **0.72 (0.02)** |
| I→I | 0.48 (0.01) | 0.49 (0.01) | 0.56 (0.02) | 0.71 (0.08) |

  Only C0 has strong like-to-like wiring (all seeds). **Inhibition flips:** control I→E < 0.5 in all 5 seeds
  (I targets E doing other computations = competition/switching), C0 I→E 0.72 (I targets E doing the same
  computation = co-tuned/balance). Seed 4 is typical for C0 except I→I (lowest).
- C0 E→E direction chain (obs/shuffled, mean (min–max) over 5 seeds): stimulus→memory 2.05 (1.46–2.47),
  memory→memory 2.69 (2.00–3.49), memory→response 1.53 (0.81–2.23, one seed < 1), response→stimulus 0.32
  (0.26–0.39). Control flat (0.94–1.04). No p-values per cell yet; C0 has few synapses (≈150 E→E, ≈55 I→E, ≈20 I→I).
- **Sparsity caveat:** C0 is also ~9× sparser than B0 (0.7% vs 6% connected). Post-hoc test (keep each network's
  strongest synapses at the same-seed C0 sparsity): B0 E→E stays 0.52 (C0 0.68) → E→E like-to-like is not just
  sparsity; for I-involving types B0 rises to 0.57–0.65, still below C0. Control/A3 strongest synapses are
  like-to-*unlike* (control I→E 0.35, I→I 0.26). Post-hoc ≠ trained under the budget. **Clean test still open:**
  wiring-only grid networks at C0's sparsity exist in `dale_all_grid29_fanin_150k` (rate budget 10, conn budget
  0.0032, ~0.4–0.5% connected, worst task 0.81, 3 seeds) but **only `runs.csv` is in the repo, no weights**:
  pull them from LRZ if they were saved, or retrain those few (~6 h each).
- Theory to cite for "why": Whittington et al. 2023 (ICLR), *Disentanglement with biological constraints*:
  non-negative rates + energy cost → modular single-neuron codes for independent variables (task periods never
  overlap in time). Framing agreed with the user: constraints break the rotation symmetry of the solution.

### 8.4 Open next steps (none requested yet)

- Clean sparsity test (grid29 weights or retrain).
- Lesions on the per-period groups (Driscoll Fig 5), E vs I, across the four points.
- Transfer learning (freeze W_rec, learn one new rule vector) across the four points.
- Fixed-point/pair analysis and per-period clustering for the other points and seeds (only C0 seed 4 done for
  fixed points; GIFs for control and C0).
- p-values for the direction-table cells; the I→E question at the group level is answered by the AUC flip.

### 8.5 "How does it work locally?" (discussed 2026-11-18 night, nothing run)

The user's question: the AUC is a global statistic ("it's there"); they want the mechanism: how exactly the
wiring differs and how the constraints change the computation, i.e. the original compositionality vs clustering
question. What was discussed:
- **Reframe agreed as a hypothesis, not tested:** both control and C0 compose at the level of dynamics (Dly Anti
  stores its flipped angle on Dly Go's memory ring in both, §8.2). The open question is *where* the shared part
  lives: a shared activity subspace spread over many neurons (control?) vs shared neurons and synapses (C0?).
  The constraints may tie the same computation to single units (rotation symmetry broken; Whittington 2023).
- **Ruled out by the user: local wiring statistics in C0.** Plan was Dly Go vs Dly Anti, W_ij vs preferred-angle
  difference per wire class (memory→memory ring, Go-stim→memory at 0°, Anti-stim→memory at 180°,
  memory→response), plus wire-class lesions. The user tried it (`results/front/wiring_tuning_s4.png`): C0 keeps
  too few synapses (~0.8% of pairs; ≈150 E→E, ≈55 I→E, ≈20 I→I) for per-class, per-angle statistics.
- **Proposed, not run (activity / state space, Driscoll-like):** for every pair of the 59 task periods,
  (1) subspace overlap O(A→B) = tr(U_Aᵀ C_B U_A) / tr(U_Bᵀ C_B U_B) with U_A the top-k PCs of period A
  (invariant to rotating the neurons: measures shared computation) and (2) neuron overlap
  s(A,B) = corr(diag C_A, diag C_B) (basis-dependent: measures alignment to units). Same-computation period
  pairs vs different, distributions + ROC/AUC for O and s, control vs C0. Reading: control ≈ C0 on O but only C0
  high on s → same computation, constraints only align it to neurons; C0 > control on O → constraints change the
  computation (more reuse). Optional: varimax rotation of control activity to look for hidden modules.
- **The user said the analysis was "getting out of hand"** and switched to putting the existing results in the
  deck first. Don't push new analyses; wait for the user to pick one.

## 9. Deck polish, 2026-11-20 (Linux, after pulling `fee34bf`)

All in `presentation/` unless stated; deck builds (30 pages, no errors). Details per slide in
`archives/presentation/presentation.md`.

- **Slide order:** the three like-to-like slides moved up to right after "Do they converge?" (before the task
  variance slides) and lost the "experimental" tag.
- **Like-to-like histogram (seed-4 figure):** the Gaussian KDE was dropped. It widened C0's few connected pairs
  (22–146) 3–4× more than the unconnected ones and lost up to 4% of mass past +1, hiding the like-to-like spike near
  0.9. Now plain histograms, **20 bins of width 0.1**, same bins for both, each scaled to area 1 (chosen over 40
  bins and √n bins after comparing all three); ROC moved from an inset (which covered the right end) to its own
  panel. `fig_wiring_roc_all.py --bins {20,40,sqrt}` (20 default). AUC/ROC/medians were always on raw values.
- **Front, top view:** filled contours of worst-task accuracy instead of coloured points: thin-plate-spline fit
  (scipy `RBFInterpolator`, smoothing 1e-3) through the 33 per-budget seed means, only inside their convex hull;
  lines 0.7/0.8/0.9, dashed 0.6. `fig_front_top_fanin150k.py` (`budget_means`, `accuracy_surface`).
- **Accuracy colour rule (user, permanent):** RdYlGn on 0–1, red 0, green 1, every accuracy figure (also the 3D
  front, `fig_front_gif_150k.py`, vmin 0.5 → 0).
- **"Worst-task accuracy" everywhere** in user-visible labels (never "min task accuracy"); internal keys unchanged.
- **Point names on slides:** control / firing constraint / wiring constraint / both constraints. Analysis figures
  of the 4-point run: `POINTS` in `fig_tv_ei_fanin.py`, `fig_acc_vs_steps_grid.py`, `fig_lesion_contrast_grid.py`,
  `HIGHLIGHT_NAMES` in `fig_front_gif_150k.py` and the annotation in `fig_front_top_fanin150k.py` now read
  "Control", "Firing constraint (A3)", "Wiring constraint (B0)", "Both constraints (C0)". Regenerated: front top
  + GIF, `tv_ei_fanin_5seed_s4_150k*` and its crops, `tv_period_driscoll_*_s4`, the lesion contrast grid.
- **Wording:** AI-sounding phrases rewritten in the user's voice (no "X, not Y", no slogan colons, no dramatic
  "…"; "we" and full sentences). 15 changes, slides 4–13, 15 and E1.
- **Talk figures (new):** `archives/presentation/figs/talk_figs.py` → `archives/presentation/figs/talk/` (`frames/front_000–059.png`,
  `front_top.pdf`, `convergence.pdf`, `like2like_s4.pdf`, `like2like_5seed.pdf`, `silhouette.pdf`,
  `tv_control_A3.pdf`, `tv_B0_C0.pdf`). Drawn at slide size (text width 5.6 in), 7–9 pt normal-weight fonts,
  minimal text; slides 10–18 use them. Originals untouched (old frames still in `archives/presentation/frames/`, old crops
  in `archives/presentation/figs/`). User's rule: two kinds of figures, analysis (detailed) and talk (crisp), never delete
  the analysis ones; detail that does not fit goes in `presentation.md`.
- **Lesion slides (experimental, before "Thank you"):** math slide (Ward groups 14 E / 5 I on per-period TV;
  rates of the group set to 0 all trial; Δ = (acc_lesioned − acc_full)/acc_full; Driscoll module contrast
  C = ⟨Δ⟩_module − ⟨Δ⟩_reference, C < 0 = module hurt more) + the existing contrast grid as it is. Mean change per
  lesion control −0.16, firing −0.05, wiring −0.16, both −0.13; |C| ≥ 0.2 in 6/5/9/9 of 19 groups. Seed 4, v1.
- **Checked on request:** A3's wiring cost is really above control's, in all 5 seeds (0.047 vs 0.030 mean,
  1.4–1.7× per seed, same init and trials), though A3 keeps fewer synapses (61% vs 70%): fewer but stronger.
  Guess, not tested: with ~250× less firing it needs larger weights to drive its targets.
- Memory updated: `accuracy-colormap.md` (new), `talk-slide-style.md` (names, wording, two figure types, no bold).

## 10. Yang-battery front and 5 new points on it (2026-11-20 to 11-26)

Everything here is on the fixed battery (`task_version = "yang"`), cog20, 150k, fanin, nothing frozen, g = 1,
batched, eval as before. Trained on the remote cluster by a Claude session there (`CLUSTER_HANDOFF_NSGA.md` is its
instruction sheet); results come back through git.

### 10.1 Runs

| run | what | networks | weights? |
|---|---|---|---|
| `runs/moo_zoom/dale_all_woutfree_fanin_4pt_5seed_150k_yang` (`793d75c`) | old 4 points (control/A3/B0/C0, old budgets) x 5 seeds | 20 | yes |
| `runs/moo/..._p48g3_fanin_150k_yang_fullgpu_ms1`, `_ms2` (`26b20e5`) | NSGA-III, NSGA seeds 1, 2, training seed 0, rate budget 0.002-0.15, wiring 0.002-0.03 | 144 + 144 | no |
| `runs/moo/..._p48g3_fanin_150k_yang_fullgpu_ext_ms3`, `_ext_ms4` (`b427bed`) | same, **extended box**: rate 0.001-0.5, wiring 0.002-0.06, NSGA seeds 3, 4 | 142 + 143 | no |
| `runs/moo_zoom/dale_all_woutfree_fanin_front4_5seed_150k_yang` (`89a8ddd`) | **the new points**: control + loose / firing / wiring / both, 5 seeds each | 25 | yes |

`results/scripts/figures/fig_front_yang_ms12.py [ext]` pools ms1+ms2 -> `..._ms12/` or ext_ms3+ext_ms4 -> `..._ext_ms34/`
(runs.csv, front.csv, `front_all.csv` = front with no feasibility cut, front_top.png). **No committed script pools
all four searches yet**; the numbers below are from scratch analyses (pareto_mask over the 4 runs.csv, feasible =
worst-task accuracy >= 0.6).

### 10.2 The front (all four searches pooled)

- 573 networks, 532 feasible, 116 on the front; each search contributes 27-32, so the searches agree. Later
  generations never beat generation 0 (best ~0.99 from the start): most of the box is at ceiling.
- **Wiring sets accuracy, firing barely does:** a plateau at 0.93-0.99 with a cliff at wiring ~0.003
  (log -2.5). Spearman over feasible (first box): accuracy vs log wiring 0.63, vs log firing 0.14.
- **At the lowest wiring, firing buys accuracy:** at wiring 0.0023-0.0034, networks firing 0.38-0.50 still reach
  0.62-0.92, where low-firing ones fail. The feasibility edge bends down at high firing (only visible with the
  extended box).
- dmsnogo is the worst task in about half the networks, then contextdelaydm1/2 and dmsgo.
- The front is "thick": accuracy differences along the plateau (~0.01-0.02) are seed-noise size, so single-network
  Pareto membership is noisy; the cliff is the robust feature. Reached firing is ~1.5x the rate budget (IQR
  1.36-1.65); wiring lands on its budget (projection).
- **Old points vs this front:** control and B0 are dominated in all seeds (B0 fires 0.75-0.89; a front network
  reaches 0.958 at firing 0.27, wiring 0.0051). A3 seeds 1, 2 and two C0 seeds are not dominated. That is why
  new points were chosen on the front (user's narrative: map the front, then pick points on it).

### 10.3 The 5 new points (picked 2026-11-25 on a smoothed surface of the pooled front)

Budgets were read off a thin-plate fit of worst-task accuracy over (log rate budget, log wiring budget), smoothing
1.0: firing / wiring / both near the ~0.93 contour (equal competence, different binding cost), loose = best part
of the front, control = no budgets. Result (5 seeds each, all feasible):

| point | rate, wiring budget | worst-task acc mean (min-max) | firing | wiring | synapses kept | gap to front |
|---|---|---|---|---|---|---|
| control | none | 0.946 (0.894-0.984) | 0.47 | 0.029 | 70% | dominated (all seeds) |
| loose | 0.015, 0.028 | 0.979 (0.969-0.992) | 0.023 | 0.028 | 50% | 0.008 |
| firing | 0.0013, 0.05 | 0.921 (0.886-0.955) | 0.0023 | 0.046 | 61% | 0.042 |
| wiring | 0.18, 0.0043 | 0.944 (0.923-0.953) | 0.23 | 0.0043 | 2.6% | 0.010 |
| both | 0.010, 0.0057 | 0.925 (0.897-0.944) | 0.017 | 0.0057 | 1.7% | 0.004 |

- Gap to front = best accuracy of any NSGA network with no higher firing and wiring than the point's 5-seed mean,
  minus that mean. Seed sd: loose 0.010, wiring 0.012, both 0.019, firing 0.029. So loose, wiring and both are on
  the front within seed noise (their means are dominated by 1-8 of 532 networks, and some single seeds by none).
  Firing is 1.4 sd below; its region is sparsely sampled and the best network there (ext_ms3, budget 0.0013/0.053,
  0.963) is one lucky draw. Selection bias of ~0.01-0.02 was expected.
- Control's mean (0.946) is lower than in the old Yang 4-point run (0.976) because of seed 4 (0.894); same
  firing/wiring. Different batches = different trial streams, so seeds are not the same networks across runs.
- Worst tasks: dmsnogo in most constrained networks; contextdelaydm2 in control.
- Point names in the run folder: `control`, `loose`, `firing`, `wiring`, `both` (not A3/B0/C0).

### 10.4 To do

- **Rerun the analyses on the new run** (like-to-like, silhouette, per-period TV, lesions, E/I modularity).
  **Like-to-like and silhouette done (§11)**; per-period TV heatmaps, lesions and E/I modularity (group wiring) not yet.
- A committed script (or an `all` set in `fig_front_yang_ms12.py`) that pools all four searches and draws the new
  points on the front; then the front slides (top view, 3D GIF/frames) move to the Yang front.
- Decide whether `loose` or `control` is the reference on slides (control is off the front by construction).
- Deck numbers and the E/I report are all still v1 (§0).

## 11. Like-to-like and silhouette on the new front points (2026-11-26, Windows)

Run `runs/moo_zoom/dale_all_woutfree_fanin_front4_5seed_150k_yang` (§10.3), key `"front"` in
`fig_tv_ei_fanin.RUNS`. Points analysed: control, firing, wiring, both (5 seeds each). **`loose` not analysed yet.**
The run has **final checkpoints only** (no `step_*` folders, `save_at: []`); the only save-at run is the old v1
1-seed one.

### 11.1 Cached analysis scripts (built 2026-11-20, extended today)

Pattern: compute -> cache per network -> plot from cache. `--run R` (a `fig_tv_ei_fanin.RUNS` key), `--plot-only`
(figures from cache, ~15 s, mostly torch import), `--recompute`; otherwise only missing networks are computed.

- `results/scripts/compute/like2like.py`: like-to-like AUC (as `fig_wiring_like2like.network`, unchanged), two modes per
  network: `trained` (|W|/c > 0.01) and `matched` (strongest synapses, as many as the same-seed reference network:
  `C0` in old runs, `both` in the front run; `REF` is set from the points). rng seeded per network. Cache
  `results/cache/<R>/like2like_<point>_s<seed>.npz` + `like2like.csv`. Figures `archives/presentation/figs/talk/
  like2like_example_s<seed>_<R>.pdf` (slide 15 style), `like2like_seeds_<R>.pdf` (slide 16), `like2like_matched_<R>.pdf`.
  **Checked:** `--run 5seed` reproduces the old v1 numbers exactly (all AUCs, connected counts, p < 0.05 calls).
- `results/scripts/compute/silhouette_seeds.py`: silhouette vs k for every seed, E and I, `--basis task|period`, k-means via
  `fig_tv_ei_fanin.cluster_pop` (unchanged). Cache `results/cache/<R>/silhouette_<basis>.csv`. Figures: talk
  `silhouette_seeds_<basis>_<R>.pdf` (mean + seed band, dots = chosen k) and **`results/front/silhouette_k_<basis>_<R>.png`**
  (4 rows = points x 2 columns = E, I; light = seeds, dark = mean, dots = each seed's chosen k, dashed = k the same
  rule picks on the mean curve, with the reason and the other peaks in the title). **I now goes to k = 20**
  (`K_MAX`, was 10); only the front per-task cache is recomputed with it; other caches still have I <= 10 until
  `--recompute`. `fig_tv_ei_fanin.py` (slide-17 heatmaps) still uses I <= 10.
  **Checked:** v1 seed 4 gives the slide-17 k (E 4/16/4/13, I 3/9/5/5).
- `results/scripts/talk_style.py`: shared talk style (moved out of `talk_figs.py`); `LABEL` (old and new point
  names), `RUN_POINTS` (`front` -> control, firing, wiring, both), `run_points(run)`. `talk_figs.like2like` removed.
- `fig_tv_period.load(point, seed, run="5seed")`: 5seed caches stay in `results/front/`, other runs in
  `results/cache/<run>/tv_period_*.npz`.

### 11.2 Like-to-like on the new points (5 seeds, mean AUC)

| | control | firing | wiring | both |
|---|---|---|---|---|
| E→E | 0.53 | 0.52 | 0.55 | 0.62 |
| E→I | 0.54 | 0.54 | 0.61 | 0.65 |
| I→E | 0.45 | 0.49 | 0.57 | 0.60 |
| I→I | 0.46 | 0.48 | 0.61 | 0.61 |
| synapses kept | 70% | 61% | 2.7% | 1.8% |

- both: p < 0.05 in 5/5 seeds, every type, but weaker than old C0 (0.68-0.73). Wiring is now also clearly > 0.5
  (old B0: 0.51-0.56).
- Control I→E < 0.5 in 5/5 seeds (inhibition to other-computation neurons): holds.
- Matched sparsity (cut to both's 1.6-1.9%): control and firing stay <= 0.50; **wiring reaches 0.57-0.63, about
  equal to both** except E→E (0.57 vs 0.62).
- **Across the 20 wiring-budget networks (yang B0, C0 and front wiring, both) AUC follows sparsity:** Spearman(AUC,
  fraction kept) -0.89 to -0.97 per type; E→E: B0 (6.4%) 0.51, wiring (2.7%) 0.55, both (1.8%) 0.62, C0 (1.0%) 0.65.
- **Claim status:** "only both constraints wire like-to-like" is no longer supported: the old C0 vs B0 contrast
  confounded the firing budget with sparsity (0.8% vs 6.4%). What holds: like-to-like needs sparsity *reached in
  training under a wiring budget*; post-hoc pruning of dense networks does not produce it.
- Representative seed for the example figure: **seed 4** (largest both minus mean of the other three, 0.103; seed 1
  is marginally ahead against control + firing only).
- Slide-16 caption says "0.7% of synapses"; over active units the v1 C0 networks keep 0.84-1.01%.

### 11.3 Silhouette and k (decision: **per-task variance** is the profile to keep)

- Per task = 20 values per neuron (whole post-fixation trial per task, Yang 2019). Per period = 59 values (each
  non-fixation epoch of each task: RT tasks 1 row, Go/Anti/DM 2, Dly Go/Anti/DMS/DNMS/DMC/DNMC 3, delayed DM 5;
  Driscoll 2024). A task's per-task value is the length-weighted mean of its period rows.
- Per period gives **fewer** E groups (medians drop ~4-8) and lower, flatter silhouettes, because the extra rows are
  mostly copies (effective dimension 6.3 -> 7.7 for control, seed 4), "which task" explains 44-59% of a neuron's
  period profile and "which period type" only 14-21% (neurons are task, not period, specialists), and short-epoch
  variances are noisier. Per-task and per-period clusters agree poorly (ARI 0.16-0.49). Per period stays only for the
  Driscoll comparisons (heatmaps, lesions). Note: like-to-like similarity uses per-period profiles, slide 17 per task.
- k rule (unchanged): the highest local peak (higher than both neighbours) with k > 2; no peak -> overall maximum.
  The last k tested can't be a peak.
- Per task, front run, k on the mean curve (seeds' k): E control 9 (10,10,9,14,12), firing 11 (17,19,18,14,11),
  wiring 10 (9,11,11,9,10), both 18 (18,13,7,12,14); I (k <= 20) control 3 (3,3,6,5,3), firing 4 (4,7,4,5,6),
  wiring 14 (15,19,16,10,4), both 11 (14,10,11,13,11).
- **The curves are nearly flat past k ~ 6**; the winning peak usually beats the next by < 0.01, so k is a soft
  choice. Clear cases: E wiring, E control, I control, and I both (clear peak at 11, only visible with k up to 20).
  I wiring is flat (0.17-0.19), its k means little.
- **Robust result = the height of the curve:** firing highest (E 0.27, I 0.30 at chosen k), then both, control and
  wiring lowest, at almost every k. The old claim (highest under a firing budget, especially I; firing-constrained
  networks have more E groups) holds, with control now picking more E groups (median 10) than on the old points.

### 11.4 To do (from §10.4, still open)

- Per-period TV heatmaps, lesions and E/I modularity (group wiring) on the front points; `loose` not analysed.
- ~~Deck still shows v1 figures and numbers~~: done in §12 (slides 1–18 use the front run; the experimental
  slides after the divider are still v1).

## 12. Deck revision after supervisor feedback, and an HTML version (2026-11-26, Windows)

Commits `64ecc14`, `424492b` (+ the HTML deck commit). Beamer deck: `archives/presentation/main.tex` (29 slides). HTML deck:
`presentation/html/` (same slides, different look). **Keep both in sync by hand** (no shared source).

### 12.1 Supervisor feedback, as applied

- **Nomenclature (no ML terms):** rate cost / synaptic cost; points **Control, Rate constraint, Synaptic
  constraint, Both constraints** (never short names); "like-to-like connectivity" (not "wiring"); title "Multitask
  Dale's-law RNNs under rate and synaptic budgets". `talk_style.LABEL` carries the names for all talk figures.
  "Firing-rate homeostasis" and quoted paper captions keep their words.
- **Every content slide ends with a take-away** (`\takeaway{...}` in main.tex, `.take` in the HTML).
- **No bold in figure labels.** Bigger fonts: a global pass is still to do.
- Slide-by-slide (PDF page numbers):
  - 3 "256 RNN units" (no "vanilla");
  - 5 Fakhar & Astle 2026 Fig. 1 (Pareto trade-off landscape; vector crop `figs/fakhar2026_crops.tex`,
    `papers/Fakhar2026.pdf`);
  - 6 Figma `Fig_setup` recoloured (E blue, I red; bars "Synaptic cost" / "Rate cost"), re-exported;
  - 9 synaptic limit = subtractive normalisation (Miller & MacKay 1994; one budget for the whole network); rate
    limit = integral control of firing-rate homeostasis (Turrigiano 2008; O'Leary et al. 2014); the ρ/2 term is the
    augmented-Lagrangian push-back in `BudgetConstraint` (ρ = 1, acts only above budget); networks end ~1.5× above
    their rate budget (median 1.51, IQR 1.36–1.65 over the 4 searches);
  - 10 NSGA-III animation from the real ms1 search (`results/scripts/figures/anim_nsga3.py` → `figs/talk/frames_nsga/`,
    156 frames): initialise → train → check ≥ 0.6 → rank → breed, generations 0 and 1;
  - 11 rotating 3D front of the 4 pooled searches (`results/scripts/figures/front_yang.py frames` → `figs/talk/frames_yang/`);
  - 12 top view with the 4 points + per-point summary (accuracy dots red→green, log cost bars, % synapses kept);
  - 13 convergence on the front points (`talk_figs.py convergence_front` → `convergence_front.pdf`), from the save-at
    run `runs/moo_zoom/dale_all_woutfree_fanin_front4_1seed_150k_yang_saveat` (seed 0, same 5 budgets as the 5-seed
    run, batched; checkpoints at 1k, 5k, 10k, 25k, 50k, 75k, 100k, 125k + final 150k). Seed 0 final accuracies
    match the 5-seed run's seed 0 within GPU noise (not bit-identical). All four reach every task ≥ 0.6 by 100k
    (control 25k, synaptic 50k, both 50k, rate 100k); with the rate constraint DNMS (dmsnogo) sits at 0.5 from 25k
    to 75k. Mean accuracy is flat by ~75k; worst task still rising at 150k for rate (0.90 → 0.96) and both
    (0.85 → 0.95). The loose point is in the run but not on the slide;
  - 14 like-to-like schematic from real neurons (`results/scripts/compute/fig_like2like_schematic.py`: connected pair
    r = +0.76 (90th percentile, not the extreme), unconnected pair r = −0.10, histogram of all E→E pairs, ROC with
    AUC 0.63; both constraints, seed 0) + definitions;
  - 15–16 like-to-like on **per-task** profiles (`like2like.py --basis task`), example seed 0 (strongest contrast);
    axis labels, significance legend, point names on the AUC x axis;
  - 17 silhouette vs k from 3 to 20 (E and I), chosen k as dashed lines (highest peak of the 5-seed mean);
  - 18 one 2×2 figure of the 4 points' group heatmaps, seed 0 (most typical of the 5 by chosen k and silhouette;
    `talk_figs.py tv_front`); conclusion: rate-budget E neurons take part in 3.1 tasks each vs 5.0 (control),
    synaptic 4.7, both 3.4 (every seed);
  - the "Experimental" divider follows slide 18; the 4 group-synapse slides and the Driscoll/lesion slides (old
    points, v1) sit behind it.

### 12.2 New or changed scripts

| script | what |
|---|---|
| `results/scripts/figures/front_yang.py [frames top summary]` | pooled Yang front (ms1, ms2, ext_ms3, ext_ms4; 573 / 532 / 116): 3D frames, `front_top_front.pdf`, `points_summary_front.pdf` |
| `results/scripts/figures/anim_nsga3.py [--dpi]` | NSGA-III animation frames (slide 10) |
| `results/scripts/compute/fig_like2like_schematic.py` | slide-14 schematic |
| `results/scripts/figures/fig_nsga3_scheme.py` | static 4-panel NSGA-III draft (not in the deck) |
| `results/scripts/compute/like2like.py --basis task\|period` | per-task similarity (caches `like2like_task_*`, `like2like_task.csv`); period caches keep their names |
| `results/scripts/compute/silhouette_seeds.py` | I now k = 2–20; `plot_panels` → `results/front/silhouette_k_<basis>_<run>.png` (4 points × E/I) |
| `results/scripts/compute/fig_tv_ei_fanin.py` | `analyse(ckpt, k_max_I=10)`; `RUNS["front"]` |
| `archives/presentation/figs/talk_figs.py tv_front` | slide-18 figure |

### 12.3 HTML deck (`presentation/html/`)

- Quarto + reveal.js; one self-contained `slides.html` (~40 MB; MathJax, plotly, figures and GIFs inlined), works
  offline in any browser (F full screen, S notes, O overview). Light minimal style (`style.css`).
- **Faithful to main.pdf** (user's rule): same slide order, titles, text, equations, figures, captions, take-aways
  and nomenclature. Extras: a Summary slide before the Experimental divider (numbers from slides 11, 16, 18) and two
  optional appendix slides tagged "extra" (interactive plotly 3D front, like-to-like AUC table).
- Build (from the repo root, cmc_env; plotly was pip-installed into cmc_env, not in requirements.txt):
  `python presentation/html/build_assets.py` (PDF → SVG, paper crops → PNG because pdftocairo crashes on them,
  frames → GIFs), `python presentation/html/build_figs.py` (plotly extras, `assets/plotly.min.js`),
  `quarto render presentation/html/slides.qmd`.
- Gotchas found: `#` or `###` markdown headings inside a slide make reveal.js split slides (use HTML `<h1>`/`<h3>`,
  `slide-level: 2`); plotly in iframes fails in the one-file deck (Chrome refuses data-URL frames > 2 MB), so plots
  are inline divs resized on `slidechanged` (`_plotly.html`); `::: {}` makes no wrapper div (name it); the browser
  pane caches `slides.html` (add `?v=N`). Local preview: `.claude/launch.json` "html-deck" (port 8765).

### 12.3a HTML deck now ahead of main.tex (2026-11-26, Linux)

- **Work in the HTML deck from now on** (user's choice); main.tex is no longer kept in sync.
- Slide 9 ("Holding the network to a budget") split into **"Synaptic budget: a hard limit"** and **"Rate budget: a
  soft limit"**, each with an animation on the left (`presentation/html/budget_anim.js`, plain SVG + JS, restarts when
  the slide is shown) and a table defining every symbol on the right.
  - Synaptic: 16 synapses; each cycle a learning step grows some, the total gauge goes over budget, the same θ
    (orange slice) is cut from every bar (exact L1 projection), bars below θ are removed (×); 3 cycles, 16 → 12 kept.
  - Rate: toy model (one rate, task wants 3× budget) with the training rule (η 0.01, EMA 0.9, λ0 0.01): ρ = 1 vs
    ρ = 0. Without ρ, λ winds up late (~450 steps at 3×), overshoots (0.83 vs 0.6 needed) and the rate dips to 0.61×
    budget; with ρ the rate drops at once and settles on budget without undershoot.
- The old line "trained networks end about 1.5× above their rate budget" was wrong as stated: in training the rate
  cost sits on the budget (front run: within ±0.3% for firing/both; wiring and loose stay 7–15% under, λ → 0). The
  1.5–1.8× is the evaluation's metabolic cost (its own per-task trial batches). Slide now says it settles on budget.
- Slide 11 (NSGA-III): the GIF is replaced by a live canvas animation (`presentation/html/nsga_anim.js`, data
  `assets/nsga_data.js` from `build_figs.py nsga`, same ms1 generations 0 + 1 and the same story as
  `anim_nsga3.py`): sharp at any size, full frame rate, drop lines and floor shadows for depth, real tick values
  (rate 0.003–0.1, synaptic 0.002–0.02), step boxes as HTML. ~27 s loop. `assets/nsga.gif` is no longer used
  (deck 41 → 28 MB). Note: the Claude browser pane runs at ~11–15 fps, so it looks choppy only there.
- Slide 12 (the front): the rotating GIF is replaced by `front_anim.js` (data `assets/front_data.js`, `build_figs.py
  front`): square budget plane, the smoothed accuracy surface (same thin-plate fit as the slide-13 top view) as a
  translucent RdYlGn mesh, front networks coloured, other networks grey, failures as × on the floor, the 4 points as
  stars (5-seed means) with drop lines; slow swing between azimuth −72° and −18° (28 s period) instead of a full
  turn (full turns put an axis edge-on and the labels collide); drag to turn by hand. HTML legend + colour bar.
  Shared 3D code (projection, box, ticks, fit, slide-visibility loop) is in `presentation/html/plot3d.js`, used by
  `nsga_anim.js` and `front_anim.js`. `assets/front_yang.gif` is no longer used.
- Slide 13 (four points), `front_yang.py top summary` redone (matplotlib): top view with 3 ticks per axis, 0.05
  accuracy bands, networks as light marks (none removed), legend above, stars with white halo and short names.
  Right panel: one line per network (5 per point), its 20 tasks grey and its worst task coloured, vertical line +
  number = mean worst-task accuracy, plus the most common worst task (control Ctx Dly DM 2 3/5, rate DNMS 2/5 (tie
  with Ctx Dly DM 2), synaptic DNMS 3/5, both DNMS 4/5); rate and synaptic cost
  as bars (mean; log axis, bars start at the visible left axis) with each network as a dot, % synapses kept.
  main.tex still includes these PDFs, so its slide changes too.
- Slide 14 (convergence): `talk_figs.py convergence_front` now 8.4 × 2.1 in, one shared x label; full slide width.
- Slide 15 (like-to-like): the static schematic is replaced by `l2l_anim.js` (data `assets/l2l_data.js`,
  `build_figs.py l2l`, same network and pairs as `fig_like2like_schematic.py`: both constraints, seed 0, E→E,
  per-task profiles; 531 connected / 37,689 unconnected pairs, AUC 0.63). Four definition cards on top (task variance
  ⟨Var_trials r_i(t)⟩_t as in Yang 2019 and `runner.activity_summary`; normalized task variance = TV / max over tasks;
  r = corr; AUC). Animation in 5 steps (~34 s loop): connected pair (r +0.76), unconnected pair next to it (r −0.10),
  histograms of r, a threshold sweeping from +1 to −1 that traces the ROC, area = AUC.
- Slide 17 (like-to-like, all 20 networks): `like2like.plot_seeds` now 2 × 2 (E→x top, I→x bottom), 7.6 × 5.2 in,
  per connection type the mean ROC next to the AUC per network, larger fonts, E/I in the titles blue/red. Slide:
  figure left (490 px high, `.nostretch`, otherwise Quarto's auto-stretch overrides the size), caption text right.
- Slide 18 (number of groups): new `silhouette_seeds.plot_talk` → `figs/talk/silhouette_k_task_front.pdf`: a row
  per point, E and I columns, every seed light, mean dark, each seed's chosen k
  as a dot, dashed + label + big dot = k picked on the mean. k = 3–20 drawn (k is still picked with k = 2 included,
  so control I can sit at 3), each panel its own y range. Math reduced to a small reminder card (TV is on slide 15).
- Slide 19, renamed "Normalized task variance analysis at the four points": `talk_figs.tv_front` now 12.5 × 5.4 in
  with a coloured group strip under each heatmap (tab20, as Yang 2019 Fig. 2), colour bar "normalized task variance".
  Slide 17 figure: gap between the left and right pairs widened (outer wspace 0.34).
- Slides 18 and 19 swapped (heatmaps first as the observation, then silhouette vs k).
- New slide 20 "Does a rate budget make neurons more selective?": `results/scripts/compute/selectivity_rate.py` →
  `figs/talk/selectivity_front.pdf`; 25 networks (4 points + loose, loose silhouettes now in
  `results/cache/front/silhouette_task.csv`), x = rate cost, y = tasks per neuron (norm TV > 0.5) and silhouette
  mean over k = 3–20; E and I rows; lines join point means per synaptic level. Spearman with rate cost, E: tasks +0.91
  (unconstrained synapses) / +0.73 (sparse), silhouette −0.89 / −0.66; I: only with sparse synapses (+0.88 / −0.89),
  unconstrained +0.36 n.s. **Caveat:** with only strongly active neurons (total TV > 10% of max) E tasks per neuron
  becomes control 5.12, rate 4.43, loose 4.11 (unconstrained Spearman +0.58): part of the rate point's low breadth is
  weakly active neurons, and rate is no longer below loose.
- Quarto 1.9.38 installed on Linux in `~/opt/quarto-1.9.38`, linked as `~/.local/bin/quarto` (no sudo needed).
  Rebuilding the assets here changes the SVGs slightly (different pdftocairo); paper crops convert to SVG here but
  slides.qmd still uses the PNGs.

### 12.4 Still open

- Global font/label-size pass on the talk figures (supervisor).
- ~~Slide 13: new intermediate checkpoints of the 4 points~~ done (one seed, see 12.1).
- Slide 10/12 figures were drafts for discussion (NSGA-III animation, points summary).
- Experimental slides: still old points, v1 battery.
- §11.4: per-period TV, lesions, E/I group wiring on the front points; `loose` not analysed.

## 13. Lesions and connectivity-motif pilots on the front points (2026-11-27, Windows)

All on the front run `runs/moo_zoom/dale_all_woutfree_fanin_front4_5seed_150k_yang` (control / rate / synaptic /
both, 5 seeds). Candidate claims, literature and open questions: `docs/IDEAS.md` (A3, B1 lesions, B3 motifs).

### 13.1 Lesions (`results/scripts/compute/lesion_clusters.py`, `results/scripts/compute/lesion_taskgroups.py`)

- **Step 1, cluster lesions** (`lesion_clusters.py`, seed 0): silence each per-task TV cluster (k-means groups of slide
  19, E and I), accuracy change on the 20 tasks, 10 random groups of the same size. Rate network: half the lesions do
  nothing, the rest hit the group's own task; control / synaptic: broad damage, about as large as random groups.
  Cluster sizes differ per network, so the main analysis uses fixed-size groups instead. Silencing an I cluster does as
  much damage as a random I group (disinhibition).
- **Fixed-size task groups** (`lesion_taskgroups.py`): for each task, the m neurons with the largest raw task variance
  (E, or I with `--pop I`); lesion = silenced (`zero`, r = 0) or mean-clamped (`mean`, rates held at the intact
  network's trial-average per time step, same task and eval batch: removes the task information, keeps the mean
  drive); 20 random groups of m active neurons as control; 5 eval seeds x 64 noise-free trials. Damage
  d = max(0, -accuracy change). **Family specificity** = damage on the other tasks of the group's family / damage on
  the other families (Yang 2019's 5 families: Go, Anti, DM, Dly DM, Matching).
  - m = 10 E, both lesion types, seeds 0-4: own-task / other-task damage, silenced control 2.4+-0.3, rate 5.2+-1.0,
    synaptic 1.9+-0.2, both 2.4+-0.2; mean-clamped 2.1 / 4.7 / 2.2 / 2.6. Rate vs control p = 0.008 (Mann-Whitney,
    every rate network above every control network) for both lesion types. Family specificity silenced 1.7 / **4.4** /
    1.3 / 1.8, mean-clamped 1.6 / **4.3** / 1.4 / 1.9.
  - **E dose-response**, mean-clamped, m = 2/5/10/20/40 (1-20% of 204), seeds 0-4: family specificity control
    1.7/1.7/1.6/1.6/1.6, rate **3.7/3.8/4.3/4.2/3.3**, synaptic 1.4/1.4/1.4/1.4/1.3, both 2.0/2.0/1.9/1.7/1.6; rate vs
    control p = 0.008 at every m. Damage on the group's own family is the same for rate and control at every m (m = 40:
    0.29 vs 0.27); the difference is damage on other families (m = 40: rate 0.09, control 0.17, synaptic 0.20, both
    0.21). The seed-0 peak at m = 20 does not hold across seeds (no "unit size" claim).
  - **I dose-response**, mean-clamped, m = 1/2/5/10 (2-19% of 52), seeds 0-4: family specificity control
    1.8/1.8/1.4/1.2, rate 2.1/1.8/1.6/1.2, synaptic 1.1/1.2/1.2/1.2, both 1.9/1.6/1.4/1.2. No point above control
    (rate p >= 0.1); synaptic below control at m = 1, 2 (p = 0.008), equal at 10, flat while the others fall. Top-m I
    groups hurt more than random I groups (I neurons carry task information, unlike under silencing). The rate
    point's higher own-task damage on seeds 0-2 does not hold over 5 seeds (0.074 vs 0.054, p = 0.22). The rate
    budget's lesion specificity is an E-population property.
  - Both constraints is never more specific than control, though its E neurons are nearly as selective as the rate
    point's; its rate cost is 8x the rate point's (open: rate budget too loose, or sparse synapses coupling tasks).
  - Figures: `results/front/lesion_clusters_s0.png`, `lesion_taskgroups_s<seed>.png`, `lesion_taskgroups_seeds.png`,
    `lesion_dose_s<seed>[_I].png`, `lesion_dose_seeds_mean[_I].png` (+ CSVs in `results/cache/front/`); talk figure
    `presentation/figs/talk/lesion_dose_front.pdf` (`--talk`).
  - Commands (from `results/scripts`, cmc_env python):
    `lesion_taskgroups.py --point <p> --seed <s> [--pop I] --m 2,5,20,40 --modes mean --threads 3` (one network,
    cached), `--dose --seeds 0-4 [--pop I]` (summary + figure), `--seeds 0-4` (m = 10 summary), `--talk`.
  - Run time: ~2 min per group size per seed for the 4 points (4 jobs x 3 threads, laptop on mains power). On
    battery ~2.5x slower; 8 parallel jobs are no faster than 4.

### 13.2 Other analysis

- Like-to-like with Spearman instead of Pearson similarity (`like2like.py --sim spearman`, CSV
  `like2like_task_spearman.csv`): AUCs agree with Pearson (rank correlation 0.98 over 80 values). Deck unchanged.
- `selectivity_rate.py`: silhouette is now the best over k = 3-20 per network (slide 20).
- **Reciprocity pilot** (`results/scripts/compute/motif_reciprocity.py`, ~45 s): connected = |W|/c > 0.01; ratio =
  P(a<->b) / (P(a->b) P(b->a)); null (senders shuffled per target) ~1. E<->E control 1.02, rate 1.09, synaptic 3.5,
  both 5.0; I<->I 1.02 / 1.04 / 5.1 / 5.1; E<->I (back inhibition) 0.98 / 0.97 / 0.02 / 0.28. Control and rate are
  56-68% connected at this threshold, so binary ratios are ~1 by construction there.
- **Triad census pilot** (`results/scripts/compute/motif_triads.py`, ~90 s, needs networkx, added to requirements.txt): E->E,
  vs Song et al. 2005's pair null. Synaptic: feed-forward triangle 030T 1.8x (154 vs 85), cycle 030C 1.8x, 120x
  2.5-2.7x, 210 5.4x; both: 030T 2.9x, 120x 5-9x (tiny counts); open triads ~1. Untested: whether reciprocity and
  triangles are more than a by-product of like-to-like (compare within equal task similarity).
- The October motif results (`cmc/motifs.py`, `docs/archive/PRESENTATION_motifs_2026-10-07.md`) were core5 / v1
  battery and are not comparable.

### 13.3 HTML deck

- Slide 6 (Setup): interactive trial simulator (`presentation/html/trial_sim.js`, data `assets/trial_data.js` from
  `build_figs.py trials`): task buttons by family, the 4 points, play / pause / step, timeline slider; inputs, 16 E + 4
  I neurons filling blue / red with their rate, outputs with the read-out, cost bars.
- Slide 15 (like-to-like): neutral neurons, blue synapse / grey no synapse; three click steps (connected pair +
  histogram, unconnected pair + histogram, threshold sweep + ROC).
- Slide 20: loose point and the sparse / unconstrained lines removed; silhouette = best over k = 3-20.
- New slides 21-22 after slide 20: lesion method, then the E / I dose-response figure (4 points x 5 seeds).

## 14. Typed connectivity motifs on the front points; slide 22 axes (2026-11-28, Linux)

### 14.1 Typed 2- and 3-neuron motifs (`results/scripts/compute/motif_typed.py`, ~60 s, CSV `results/cache/front/motif_typed.csv`)

Generalises the §13.2 pilots (`motif_reciprocity.py`, `motif_triads.py`) to E/I-typed motifs, 4 points x 5 seeds.
- M[a, b] = 1 if a -> b (rows of W_rec are presynaptic, `h @ W`). Counting: |W|/c > 0.01 (as like-to-like);
  weighted: |W|/c, so each motif instance counts with the product of its weights.
- Each count is a sum of edge products = a matrix product: E<->E 1/2 sum(EE * EE^T), E<->I sum(EI * IE^T), lateral
  E1->I->E2 off-diagonal sum of EI @ IE, feedforward inhibition sum(EE * (EI @ IE)), disinhibition I1->I2->E
  sum(II @ IE), E cycle tr(EE^3)/3, E feedforward triangle sum((EE @ EE) * EE), inhibition onto the sender
  E1->E2->I->E1 tr(EE @ EI @ IE). Counting only: "pure" lateral (no I->E1) and disinhibition (no I1->E), printed.
- Null: per target, its E senders shuffled among E and its I senders among I (keeps every neuron's E / I in-degree
  and in-weights; out-degree not kept), 100x. Ratio = observed / mean shuffled; significant = outside 95% of shuffles.

Ratios, mean over 5 seeds (control / rate / synaptic / both):

| motif | counting | weighted |
|---|---|---|
| E<->E reciprocal | 1.02 / 1.09 / **3.5** / **4.8** | 1.09 / 1.15 / **8.0** / **6.3** |
| I<->I reciprocal | 1.02 / 1.04 / **5.2** / **5.4** | 1.14 / 1.29 / **5.3** / 3.4 (2/5 seeds) |
| E<->I reciprocal (feedback inhibition) | 0.98 / 0.97 / **0.02** / **0.29** | 0.91 / 0.94 / **0.00** / 0.73 |
| lateral inhibition E1->I->E2 | 1.00 / 1.01 / 1.06 / 1.22 | 1.00 / 1.05 / 1.03 / 1.08 |
| feedforward inhibition | 1.00 / 1.00 / **0.33** / **0.24** | 1.00 / 0.94 / **0.18** / **0.19** |
| disinhibition I1->I2->E | 1.00 / 0.99 / 1.10 / 1.14 | 1.03 / 0.99 / 1.13 / 1.01 |
| E cycle | 1.00 / 1.03 / **2.0** / **3.1** | 1.01 / 1.04 / **3.8** / 2.6 |
| E feedforward triangle | 1.01 / 1.04 / **2.0** / **3.0** | 1.15 / 1.19 / **3.8** / 2.7 |
| inhibition onto the sender | 1.00 / 1.00 / **0.21** / **0.43** | 0.99 / 1.01 / **0.05** / 0.46 |

- Synaptic budget: cortex-like E<->E reciprocity (Song 2005 ~4x), I<->I reciprocity and E triangles; every motif in
  which inhibition returns to an E neuron that drives it, or that it is fed by, is depleted (0.0-0.4x), which is
  *not* cortex-like (E<->PV reciprocal connections and feedforward inhibition are common in cortex). Lateral
  inhibition and disinhibition only 1.1-1.25x.
- Control / rate are 55-73% connected, so counted ratios are bounded by 1/p (~1.4); weighted shows the same
  direction, weakly but in all seeds (E<->E 1.09 / 1.15, I<->I 1.14 / 1.29, E triangles 1.15 / 1.19, feedback
  inhibition 0.91 / 0.94).
- Both constraints: same direction as synaptic, noisier (1-3% connected, a few strong synapses dominate the sums).
- Caveats: out-degree not preserved by the null; E reciprocity / triangles may partly follow from like-to-like;
  small 3-neuron counts at 2-3% density.
- Commands (from `results/scripts`): `motif_typed.py` (table; `--recompute` to redo the CSV), `--talk` (figure
  `presentation/figs/talk/motif_typed_front.pdf` + the 9 motif icons `presentation/html/assets/motif_<key>.svg`).

### 14.2 HTML deck

- Slide 22 (lesion dose-response): each panel has its own y range (I panels were unreadable on the E scale).
  `lesion_taskgroups.py --talk` now reads `results/cache/front/lesion_dose_seeds_mean[_I].csv`, so it no longer
  needs the per-network lesion caches (those were only on the Windows machine and are not in git).
- New slides 23-24 after slide 22: motif definitions (icon + formula per motif, counting / weighted / shuffle null),
  then the counting and weighted bar plots (log observed / shuffled, seed dots, icons under the axis).
  `build_assets.py` converts `motif_typed_front.pdf`.

## 15. Filippo's 90-point front and every analysis across it (2026-12-02, Windows)

### 15.1 Data

- Filippo's cog20 Yang-battery runs (lab cluster), write-up `docs/LAB_CLUSTER_RUNS_filippo.md`:
  search `runs/moo/dale_all_nsga3_budget_p48g6_150k_fanin_yang` (288 networks, training seed 0, metrics only; rate
  budget 0.0003-0.15, wiring 0.0015-0.06) and its 90 front points re-trained with seeds 0-4,
  `runs/moo_zoom/dale_all_front90_fanin_150k_yang_seeds1to4` (450 networks, every one saved; the name is wrong, it
  holds seeds 0-4). The 4.5 GB of `.pt` files are git-ignored (`.gitignore`); runs.csv / summary.json are committed.
- Same training settings as our front4 / 4pt runs: of 42 stored settings only the two budgets differ.
- Re-trained seed 0 is not the search's seed 0 (batched GPU training, other batch size): worst-task accuracy differs by
  a median 0.035. A point = its 5 networks.

### 15.2 His front vs ours (`results/front/front_compare_filippo.png`, scratch analysis)

- Same landscape: accuracy set by synaptic cost (Spearman 0.62 vs ours 0.68), cliff at 10^-2.4 to -2.6, best
  worst-task accuracy 0.991 in both, DMS No-Go the usual worst task. At matched costs his networks equal ours (thin-plate
  surface of ours evaluated at his 206 networks inside our hull: median +0.008, IQR -0.02 to +0.02).
- His search reaches lower rate costs (feasible down to 0.0009 vs 0.0018) and no high rates (front rate <= 0.056).
  Cross-dominance: 24/90 of his front dominated by ours, 34/116 of ours by his; pooled front 148 (82 ours, 66 his).
- 5-seed re-training: the selected search network is a median 0.05 above its point's 5-seed mean (selection bias);
  seed sd of worst-task accuracy median 0.07 (max 0.20); 68/90 points feasible in all 5 seeds. The front is a band.
- Our points vs his 5-seed means: only control is dominated; firing, wiring, both, loose are on the averaged front.

### 15.3 Pipeline `results/scripts/compute/front_all.py`

- 490 networks = front90 (450) + front4 (25) + 4pt (A3, B0, C0; 15). 4pt's control is left out: same budgets and
  seeds as front4's control, near-duplicate networks. A network is (run, point, seed); block = run x seed.
- Parts (definitions in the docstring), one json per network and part in `results/cache/front_all/<run>/`:
  `l2l` (AUC E->E, E->I, I->E, I->I, per-task profiles, 500 shuffles), `tv` (tasks per neuron, k-means k = 2-20,
  chosen k, best silhouette k = 3-20, E and I), `motifs` (binary reciprocity E<->E, I<->I, E<->I vs senders-shuffled
  null; E->E triad census vs Song's pair null), `lesion` (mean-clamped top-m groups, E m = 10 and 20, I m = 2, 20
  random groups per size; sizes picked where the 4 points differed most, §13.1).
- Lesions use the new batched `lesion_taskgroups.lesion_changes` (all lesions of a trial batch at once, CPU or GPU):
  identical to `compute` (0 of 400 values differ), ~3x faster on CPU.
- Checks (`--check`): like-to-like equals `like2like_task.csv` (max diff 6e-17, 20 networks); lesion same / other
  family damage equals the 4-point caches (0.00, 20 networks x 3 sizes); tasks per E neuron 5.0 / 3.1 / 4.7 / 3.4.
- `--aggregate`: `results/cache/front_all/metrics.csv` (per network), `metrics_points.csv` (per point, mean and sd),
  figures `results/front_all/{liketolike,task_variance,motifs,lesions}.png` (each metric vs each cost) and
  `front_maps.png` (`--maps`: the front from above, log rate x log synaptic cost, 12 metrics as colour; point means
  as dots, thin-plate fit as background shown only within 0.3 log10 of a point; the high-rate side holds only our
  points, control / wiring / B0, so it shows as separate islands).
- Where it ran: l2l / tv / motifs on the laptop (38 min, 4 workers x 2 threads, ~26 s per network); lesions on the
  lab cluster as a CPU array (`slurm/front_all_cluster_cpu.sjob`, partition cpu-big; the A40s were booked until the
  next day). `--slim OUT` writes weights-only copies (no training history, 0.7 MB instead of 10.7 MB, 307 MB for all
  490, with their runs.csv), used as `--runs-root`. GPU scripts `slurm/front_all.sjob` (LRZ, MIG slice) and
  `slurm/front_all_cluster.sjob` (lab A40) exist but the `--device cuda` path has **never run**.

### 15.4 Results (98 point means; standardized OLS: metric ~ log rate + log syn + interaction + worst-task acc)

| metric | R2 | rate | synaptic | rate x syn | accuracy |
|---|---|---|---|---|---|
| like-to-like E->E | 0.89 | -0.08 | **-0.75** | +0.01 | -0.32 |
| like-to-like I->E | 0.89 | -0.10 | **-0.88** | -0.04 | -0.17 |
| tasks per E neuron | 0.79 | **+1.02** | +0.34 | +0.03 | -0.09 |
| tasks per I neuron | 0.81 | +0.58 | **+0.97** | +0.10 | +0.01 |
| best silhouette E | 0.83 | **-0.72** | -0.05 | -0.04 | -0.40 |
| E<->E reciprocity | 0.77 | +0.23 | -0.39 | -0.14 | **-0.56** |
| E<->I reciprocity | 0.62 | -0.40 | +0.52 | +0.42 | -0.30 |
| lesion family specificity E10 | 0.87 | -0.13 | **+0.81** | -0.16 | +0.04 |
| lesion family specificity E20 | 0.88 | -0.09 | **+0.87** | -0.22 | -0.04 |
| lesion damage, other families, E10 | 0.91 | -0.02 | **-0.63** | +0.06 | -0.45 |
| lesion family specificity I2 | 0.37 | -0.21 | +0.39 | +0.05 | +0.20 |
| lesion own-task damage I2 | 0.51 | **-0.77** | -0.27 | -0.25 | +0.31 |

- **Like-to-like follows the synaptic cost** (E->E 0.52 at 10^-1.4 to ~0.85 at 10^-2.6; I->E 0.46 to 0.84). But our two
  high-rate sparse points fall far below the curve at their synaptic cost: synaptic constraint (rate 0.23) 0.57 vs
  0.71, B0 (rate 0.81) 0.51 vs 0.67; both / C0 (rate ~0.02) are on it. **Like-to-like also needs a low rate**
  (2 points; the front has no other high-rate sparse points).
- **Tasks per E neuron follow the rate cost** (3.0 at 10^-3 to 4.2 at 10^-1.25, control 5.0), **tasks per I neuron the
  synaptic cost** (3.3 to 5.3).
- **E lesion specificity follows the synaptic cost**: sparse synapses (below ~10^-2.2) give 1.3-2.0 at any rate
  (damage leaks across families and own-family damage rises). Only dense synapses with a low rate give 3-4.5; at
  synaptic cost ~10^-1.55: control (rate 0.47) 1.6, loose (0.023) 2.9, front90 (~0.003) 3-4.5. This answers §13's
  open question: both constraints is not specific because its synapses are sparse, not because its rate budget is
  loose (front points with rate cost 0.001-0.003 and sparse synapses reach only ~2).
- Selectivity and lesion specificity dissociate: tasks per E neuron vs E10 specificity, Spearman -0.29 over networks.
- Reciprocity and triads grow with synaptic scarcity but are confounded with accuracy (cliff); I<->I and 030C ratios
  of 50-265x come from tiny counts.
- k (chosen number of groups) is noisy across the front, as expected; use best silhouette and tasks per neuron.

### 15.5 Caveats and open

- On the front the two costs are partly traded (Spearman -0.48 between log rate and log syn over points) and accuracy
  falls with synaptic cost (0.54): accuracy is in every fit; sparsity (conn_frac) not yet.
- Fits use point means; the version with run x seed blocks is not done (statsmodels is not installed).
- The dense-synapse / high-rate and sparse-synapse / high-rate corners hold only our points (control, loose, A3; wiring,
  B0): the two interactions rest on few networks. Training a few points there would test them.
- Not extended to the front: convergence (needs training history), full dose curves, the experimental slides.

### 15.6 Sparseness: silencing vs specialisation (`front_all.py --parts sparse`, no simulation, ~40 s)

- From the stored per-task mean rates (`ck["mean_rate"]`, post-fixation, same trials as task variance) and task
  variance, per population: fraction active (mean rate over tasks > 1 / 5 / 10% of the population max), lifetime
  sparseness (Treves-Rolls over the 20 tasks, active neurons), population sparseness per task, tasks per neuron among
  neurons with total TV > 1 / 5 / 10% of the network max (`tasks_tv1_E` == `tasks_E`), fraction with strong TV.
  Rates-only parts skip `load_checkpoint` (14 s per network) for a plain `torch.load` (0.6 s); identical results.
- Fits (point means), E: fraction active R2 0.79, set by accuracy (+0.83), not rate (-0.04): 85-90% of E stay active
  on the low-rate front, ~99% in control. Lifetime sparseness R2 0.91, rate -1.09: 0.35 (control) to 0.67 (lowest
  rates). Fraction with strong TV (> 10% of max): 75% (control) to 26%, rate +0.69 and synaptic +0.79. Tasks per
  neuron among strongly modulated neurons: 4.2-4.5 across the front, no rate trend (R2 0.07), control 5.1.
- So the rate budget does not silence neurons and does not narrow the strongly modulated ones: it makes firing sparse
  across tasks and concentrates strong task modulation in a smaller core. Slide 20's "3.1 vs 5.0 tasks per neuron"
  counts all active neurons and is carried by the weakly modulated ones; lifetime sparseness shows the rate effect
  cleanly. Caveats: time-averaged rates per task (not stimulus tuning); thresholds relative to each network's max.
- Figures `results/front_all/sparseness.png`, `front_maps_sparseness.png`.

## 16. Basic properties, data-flow rules, SVG deck figures, like-to-like on the strongest synapses (2026-12-02 to 12-04, Windows + LRZ)

Commits 2c1b371 .. 4e27da7 and the slide-21 change. Deck numbering below is the current one (45 slides).

### 16.1 New front_all.py parts (all 490 networks, appended to PARTS; definitions in the docstring)

- `motifs9` (2c1b371, 478db53; LRZ lrz-cpu, slim weights): the 9 typed 2- and 3-neuron motifs of §14 (counted and
  weighted, 100 shuffles), plus shared inhibition and clustered E triads (`motif_typed.counts`). `--check`: equals
  `motif_typed.csv` (360 values; weighted rel. diff 2e-7, float32 order).
- `weights` (1a107bf, LRZ lrz-cpu, ~6 min): per block EE/EI/IE/II/ALL fraction kept `p_` (|W|/c > 0.01), kept weight
  `S_kept_`, mean `w_mean_`, participation ratio PR = (sum w)^2 / sum w^2 (Kish effective number) as `pr_all_` = PR/N
  and `pr_kept_` = PR/n_kept = 1/(1+CV^2); rate_E, rate_I, rate ratio, inhibitory share; raw-|W| I/E weight and I/E
  drive (D_P(j) = sum_{i in P} |W_ij| rbar_i) per target, medians onto E and I; E-I drive correlation across neurons.
  Checks: p_ALL = conn_frac, w_mean_ALL = wiring_cost (float precision).
- `popsparse` (1a107bf): simulated per-time-step population sparseness and fraction active (r > 1% of the population
  max), E and I; time-averaged rates match the stored mean_rate (rel. diff 1e-6).
- `l2ltop` (4e27da7, LRZ CPU, git worktree on main): like-to-like AUC with "connected" = the top x% strongest |W|/c of
  each type among active pairs, x = 0.5/1/2/5%; NaN unless 20 <= k <= n_kept (never pruned synapses). Point tables
  carry `auctop_<x>_<type>_n` (valid networks per point). `--aggregate --no-figs` = tables only (clusters).
  Check: k = n_kept reproduces `auc_<type>` exactly in 490/490 networks. Previous metrics columns unchanged (verified).
- Fast model build from model_kwargs + state_dict for weights-only parts (identical effective_w_rec / ei_row_scale).

### 16.2 Results

- **Synaptic cost is not sparsity.** Synaptic cost ~ p x mean kept weight: at the same synaptic cost a lower rate keeps
  fewer, stronger synapses (within-cost-bin Spearman +0.76). Fraction kept: E->E 0.17%-74% across networks.
- **Like-to-like follows the fraction kept.** Point means: Spearman(AUC, log p_ALL) -0.98 / -0.96 / -0.99 / -0.91
  (EE/EI/IE/II), R2 0.90 from p alone (0.97 adding drive, rate, fraction active). §15.4's "like-to-like also needs a
  low rate" is mostly this: the rate term at fixed synaptic cost (-0.27) disappears when p replaces synaptic cost.
- **Not a counting effect (l2ltop).** Same top-x% set in every network: Spearman with log p_ALL at 1% -0.79 / -0.97 /
  -0.87 / -0.76 (0.5%: -0.93 / -0.96 / -0.81 / II none; 2% and 5% weaker, only the dense half qualifies). Strongest
  synapses are like-to-like at low synaptic cost (E->I up to 0.82 at 1%) and like-to-*unlike* in dense, high-rate
  networks (I->I down to 0.30), matching §11.2's matched-sparsity test on the 4 points. Valid points at 1%: 61/91/86/61
  of 98; I->I at 0.5% has <= 13 synapses (52 x 51 x 0.005) in every network, so none. Scratch maps for all four x in
  the session scratchpad only; deck uses 1% (slide 21).
- **Activity.** E neurons active at a moment follow the rate cost alone (8%-66%); I also depends on the synapses.
- **E/I.** I fire faster than E almost everywhere (rate ratio median 2.35, 95/98 points > 1). I/E weights start at 1
  (I rows x n_E/n_I ~ 3.9 at init, `ei_row_scale`); learned weights onto E 0.26-2.7, onto I 0.17-1.4. I/E drive onto E
  0.18-8.2 (median 1.74): inhibition-dominated with dense synapses, excitation-dominated with sparse ones; drive ~
  weights x rate (Spearman 0.97 with weight ratio, 0.86 with rate ratio, 0.85 with p). No detailed E/I balance:
  correlation of D_E and D_I across E neurons ~0 (-0.22 to 0.15). Drive uses raw |W| on purpose (the real current);
  only p and the cost measures divide by ei_row_scale.
- Drive adds little beyond sparsity for like-to-like; slide 17 kept as context, decision on it open.

### 16.3 Deck (HTML; main.tex not updated)

- 11: all 6 NSGA-III generations of one search, replayed from pymoo; failing networks stay at their accuracy (red x).
- 12: 5 searches pooled (861 networks); failing networks red x at their own accuracy under a transparent 0.6 plane;
  surface fitted over every network; z 0.2-1. 13 top view: square, box filled with the fit, thick 0.6 line, failing
  networks as crosses coloured by worst-task accuracy (`front_yang.surface(everyone=True)`).
- 15-17 (`basics_front_map.py`): 15 sanity maps (kept weight = synaptic budget, mean rate = rate budget, reading rule);
  16 synapses kept per type + E/I fraction active per moment, with formulas; 17 I/E weights onto E and I, I/E rate, I/E
  drive onto E and I, one diverging log scale, formulas incl. drive ~ weights x rate.
- 19 (example network) tagged "better results present, likely removed".
- 20 like-to-like across the front (threshold); **21 replaced**: was "all 20 networks" (4-point ROC/AUC), now the top-1%
  maps (`l2l_front_map.main("1")` -> `l2l_top1_front_map_front.svg`).
- 29-31: motifs across the front split in three (2 neurons; 3 with inhibition; 3 E), `motif9_front_map.py`.
- All 2D maps share `results/scripts/front_map_style.front_panel`: square panels, every point a circle, thin-plate RBF
  fill over the hull, grey area + x where too few (motifs: mean over networks of max(observed, expected) < 5;
  top-x% maps: < 3 valid networks).
- Figures go straight to SVG: `talk_style.save` writes `presentation/html/assets/<name>.svg` (+ a git-ignored PDF in
  `archives/presentation/figs/talk/` for the old main.tex); `build_assets.py` converts only hand-made source PDFs.

### 16.4 Machines and data flow

- Rules agreed 2026-12-03 are in CLAUDE.md ("Machines and data flow"): git = code, caches, tables, docs, deck;
  scp/rsync/USB = network files; clusters run jobs and push caches/code only, never figures or docs.
- Filippo's 450 networks: on the laptop (full), on LRZ and the lab cluster (slim, `--runs-root`), on the Dell Vostro
  via USB stick (Wi-Fi client isolation blocks scp between the laptop and the Vostro).
- A cluster busy on another branch runs main work in a `git worktree` (second folder on main, same .git), never by
  switching branches under a running job; `front_all_lrz_cpu.sjob` puts the submit directory first on PYTHONPATH.
- `.pt` files committed in the past should be purged from history eventually (not yet: needs filter-repo, a
  coordinated force-push and re-clones).

### 16.5 Open

- Network-level (run x seed block) refit of §15.4 and §16.2 fits; statsmodels not installed.
- Slide 16's four synapse panels look alike (collapse?); slide 17's role (drive) undecided; slide 19 likely removed.
- Slide 20's take still says high-rate points "have less" like-to-like: reword as sparsity (16.2).
- Weighted, threshold-free like-to-like (weight vs profile similarity among kept synapses) not done.

## 17. Deck restructure, dark mode, interactive front slides; lesions across the front with controls (2026-12-04, Windows + LRZ)

Commits 698b4da .. 6b874cd and the slide-29 change. Deck numbering below is the current one (39 slides).

### 17.1 Deck structure

- Main part 1-33, then Thank you (34), Appendix divider (35), Appendix 36-39 (like-to-like example network; does a rate
  budget make neurons more selective; lesion dose E and I at the 4 points; motifs all 20 networks). Removed: Summary,
  the "Experimental" section, the extra slides.
- New slides: 18 "What is task variance?" (animation, `tv_anim.js`, `assets/tv_data.js`); 21 like-to-like histograms
  across the front (interactive); 24 group structure via silhouette (`silhouette_front_map.py`); 25 lesion explainer
  (animation, `lesion_anim.js`: every graph with both axes, pills "1: pick / 2: clamp / 3: test / 4: repeat", key rules
  stay visible, losses negative and red, bars hang down); 26 family specificity front maps E10 and I2, own colour bars
  (`lesion_front_map.py` -> `lesion_fam_front.svg`); 27 lesion matrices across the front (interactive); 28 "Lesions:
  a synaptic budget shares neurons across task families" (`lesion_wmatch.py` -> `lesion_wmatch_front.svg`); 29
  "Lesions: a rate budget concentrates task information in fewer neurons" (`lesion_rate.py` -> `lesion_rate_front.svg`).
  Motifs now 30-33.
- Interactive front slides (hover or click a point; SVG, no libraries, data from `build_figs.py <name>`):
  - 21 `l2l_front_anim.js` + `assets/l2l_front_data.js` (`build_figs.py l2l_front`): per point the E->E, E->I, I->E,
    I->I histograms of profile similarity r, connected (line, sender colour) vs unconnected (grey bars), mean over 5
    networks, with AUC and % connected; front coloured by E->E AUC.
  - 27 `lesion_front_anim.js` + `assets/lesion_front_data.js` (`build_figs.py lesion_front`): per point the 20 x 20
    lesion matrices (E groups of 10, I groups of 2; losses only, mean over 5 networks), family labels only; front
    coloured by E family specificity. No point labels on the front (the head text names the 4 named points).

### 17.2 Dark mode (key D)

- One deck, light/dark switch on key D (`?theme=dark|light` overrides, remembered in localStorage). Rules in CLAUDE.md
  "Deck: one deck, light and dark": colours only via the `style.css` variable pairs (`:root` light, `html.dark` dark);
  animations use `var(--x)` / `cmcColor` (`_theme.html`, "themechange" event); `dark_figs.lua` shows
  `assets/NAME_dark.svg` when it exists, else the figure sits on a white tile.
- Dark twins: rerun the figure script with `CMC_THEME=dark` (`talk_style.save` writes only `NAME_dark.svg`;
  `talk_style.darken` inverts greys onto #1c1c1e, swaps palette colours, flips white-anchored colour maps). 25 twins
  made from caches only, plus `lesion_wmatch_front_dark.svg`. `like2like.py` draws ROC curves from 400 interpolated
  points (the dark twin was 13 MB).
- Still on the white tile: `tv_s0_front`, `selectivity_front` (need re-simulation; ask before doing it), the paper
  crops, `fig1_intro_question`.

### 17.3 New code and caches

- `results/scripts/compute/l2l_hist_front.py` -> `results/cache/front_all/l2l_hist.npz`: histograms (40 bins on [-1, 1]) of
  profile similarity for connected / unconnected pairs per type, all 490 networks, from the stored task variance and
  weights (no simulation, 3.5 min on the laptop). Definitions as part l2l; its AUCs equal the cached `auc_<type>`
  exactly (max diff 0).
- `front_all.py` part `lesionw` (LRZ AI Systems CPU, 490 networks, `<point>_s<seed>_lesionw.json`): weight-matched
  random control for part lesion, E10 and I2. Per task, each neuron of the top-m task-variance group is replaced by a
  random active neuron of the same population among the 5 nearest in log outgoing weight (sum |W|/c), targeted neurons
  excluded; one control group per task; same clamp and trials as part lesion, so the targeted changes are part
  lesion's `les_*_D` (checked identical, not recomputed). Matched / targeted weight: E median 0.997 (5-95% 0.92-1.03),
  I 0.994 (0.76-1.33). Laptop: ~280 s per network with 7 jobs in parallel (~5.5 h), hence LRZ.
- `results/scripts/figures/lesion_wmatch.py` (slide 28; `load()` = per-point damage table used by both lesion-control slides:
  picked / random / matched damage to other families, in_picked / in_matched on the other tasks of the picked task's
  family, excess and in_excess = picked minus matched), `lesion_rate.py` (slide 29), `lesion_front_map.py` (slide 26),
  `silhouette_front_map.py` (slide 24).
- Scratch only (session scratchpad, not in the repo): 2 x 2 lesion matrices at the 4 points; random-corrected and
  weight-matched excess maps for E10 and I2 (`les_excess.py`, `les_wexcess.py`).

### 17.4 Results

- **Silhouette (slide 24).** E groups more distinct the lower the rate cost (0.14 to 0.29, seeds agree), whatever the
  synaptic cost; I no clear trend; weak structure everywhere (< 0.3): soft groupings, not clusters.
- **Lesion family specificity (slide 26).** E10: high only where synapses are dense (up to 4.6x at low rate cost),
  ~1.2x in sparse networks; Spearman log syn +0.92, log rate -0.57. I2 weak (1.1-2.2x), same direction (+0.58,
  -0.35). Group sizes: E10 headline, E20 as a check, I2; I5 not computed across the front.
- **Every damage term rises as the synaptic budget tightens**, off-target ones most (E10, Spearman with log syn): own
  task -0.76, same family -0.80, other families -0.91, random groups -0.95. Random damage vs rate cost: Spearman +0.34 over the front (front trade-off), but within synaptic slices it rises at a lower rate (next points).
- **Hub share** (scratch, 490 networks): the top-10 task-variance E neurons carry 1.42x (median) the outgoing weight
  of random E neurons, up to 2.3x (3.1x of kept synapses) at low synaptic cost (rho -0.85 / -0.92 with log syn). It
  tracks the cross-family damage (rho +0.97), but the weight-matched control shows it is not the cause (next point).
- **Sharing, not wiring (slide 28).** Excess damage = task-picked minus control, per tested task, then averaged over
  the other tasks of the picked task's family (in) or over the other families (out). E10:
  - weight-matched groups hurt about as much as random ones (median 3.2 vs 2.3 points; 15 sparsest points 8.6 vs 8.4);
  - out-of-family excess over weight-matched: median 3.5 points (0.6-11.0), > 0 at 98/98 points, rho -0.84 with log
    syn (over random: median 4.0, rho -0.82); 15 densest points +1.3, 15 sparsest +8.3;
  - in-family excess unchanged (median 10.1); corrected specificity (in / out excess) median 2.8, rho +0.83 log syn,
    -0.51 log rate.
  - I2: out-of-family excess over weight-matched median 2.3, rho -0.73 log syn; weight-matched I damage itself rises
    under a rate budget (rho -0.56 with log rate), which the random control missed.
  - Reading: sparse networks are fragile in general (any 10 neurons hurt more), and on top of that the task-picked
    neurons work for several families (sharing).
- **What a rate budget does to lesions (slide 29): concentration, not specificity.** Fixed synaptic cost: points in
  tertiles of log synaptic cost (dense / middle / sparse), each split at its median log rate. E10, % points, lower vs
  higher rate:

  | slice | own-family excess over w-matched | other-family excess | random alone | w-matched alone |
  |---|---|---|---|---|
  | dense | 8.0 vs 5.8 | 1.8 vs 1.4 | 1.0 vs 1.0 | 1.0 vs 0.9 |
  | middle | 15.2 vs 8.4 | 5.6 vs 3.1 | 3.4 vs 2.0 | 4.5 vs 2.5 |
  | sparse | 15.2 vs 11.1 | 8.1 vs 5.0 | 6.9 vs 5.6 | 7.6 vs 5.9 |

  - At a lower rate, clamping a task's top 10 costs much more beyond equally wired neurons: own family +2 to +7
    points, other families +0.4 to +3. In / out excess ratio within slices barely moves (dense 4.5 -> 4.9, middle 2.7 ->
    2.8; sparse 2.4 -> 1.9).
  - Standardized fit over the 98 points (log rate + log syn + worst-task accuracy): in-family excess rate -0.56 / syn
    -0.84; out-of-family excess rate -0.09 / syn -0.63; specificity (log) raw rate -0.26 / syn +0.74, corrected rate
    -0.28 / syn +0.61. The raw Spearman with rate (-0.57) is mostly the front's rate-syn trade-off (rho -0.48).
  - Controls alone: no rate effect with dense synapses; with fewer synapses low-rate networks are also somewhat more
    fragile (+1.3 to +2.0 points).
  - Claim on the slide: under a rate budget, task information is concentrated in fewer neurons (fits §15.6: strong
    task modulation in a smaller core, most neurons stay active; slide 24: more distinct E groups at low rate).
    Whether the damage stays in the family is set by the synaptic budget. NOT supported: "a rate budget makes lesions
    family-specific" or "spares the other families"; single neurons are not narrower (§15.6, 4.2-4.5 tasks per
    strongly modulated neuron at every rate).
- **Like-to-like histograms (slide 21).** At low synaptic cost the connected histograms shift to higher similarity for
  E->E, E->I, I->E (AUC ~0.8 at one sparse point); I->I can go the other way (0.39 there).

### 17.5 Open

- Dark twins for `tv_s0_front` and `selectivity_front` need re-simulation (ask first).
- Unused assets kept for now (`driscoll2024_crops`, `fig_setup`, `front_yang.gif`, `nsga.gif`, `lesion_period*`,
  `tv_period_driscoll_*`, `wiring_*`, `like2like_schematic`, `like2like_seeds`, `motif9_front_map_front`,
  `silhouette_k_task`, `silhouette_seeds_task`, `plotly.min.js`; `_plotly.html`, `_front3d.qmd`, `_auc.qmd`).
- Appendix slide 38 (lesion dose, 4 points): its take ("Under a rate budget ...") conflicts with slide 26; reword or
  drop.
- Weight-matched control matches outgoing weight only (not incoming, not targets); dose-matched lesions (E2, E5)
  across the front not done.
- From §16.5, still open: slide 20's take ("high-rate points have less like-to-like") should be reworded as sparsity.

## 18. Rate cost: L2 is a choice, not Yang's; an L1 front is the test (2026-12-04 to 12-05, Windows + LRZ)

Commit ec498de has slide 29 and §17. This section: the rate-cost question and the L1 run.

### 18.1 What the code and the literature say

- **Our costs.** Rate cost = mean(r²) (`rate_reg`, `kind="l2"`, default). Synaptic cost = population-normalised
  L1 of W_rec (`connectivity_reg`). `--rate-kind l1` exists (mean |r| = mean rate; wired through `cmc.runner`,
  `cmc.moo`, `cmc.moo_zoom`, `cmc.batched`) but no run before 2026-12-05 used it.
- **Synaptic L1 is principled.** Wiring cost = how many connections exist (Chklovskii 2002); L0 is not
  differentiable, L1 is its convex surrogate (lasso, Tibshirani 1996) and prunes to zero; L2 shrinks and keeps all.
- **Rate L2 is inherited.** The first version of the code used mean(r²); `FIXED_ISSUES.md` #7 added L1 and kept L2
  "for continuity". Per-spike energy is roughly linear in rate (Attwell & Laughlin 2001), so L1 is the literal energy
  cost.
- **Yang et al. 2019 checked (Nature Neuroscience 22, 297-306, Methods read 2026-12-04):** reference networks are
  trained on the masked squared output error only (Adam, lr 0.001), no rate or weight penalty. The hyperparameter sweep
  (Fig. 3, 256 networks) used **L1** on rates (mean rate, λ = 0, 1e-5, 1e-4, 1e-3) and **L1** on all weights (input,
  recurrent, output; same λ); neither changed the number of clusters much (the activation function did). L2 on rates
  appears nowhere in the paper. `docs/theory.md` §4.1 said "L2 is what Yang used (`l2_h`)": wrong, fixed
  2026-12-04.
- **How to present our rate budget:** a homeostatic activity constraint, not a per-spike energy bill. L2 barely
  pushes weak firers (gradient vanishes at 0, never silences a neuron) and caps strong ones, like homeostatic
  plasticity holding neurons near a set point (Turrigiano). The user's argument "neurons fire spontaneously all the
  time" only holds in this form: cortical firing is sparse and skewed (many near-silent neurons; Barth & Poulet 2012,
  Shoham et al. 2006, Buzsáki & Mizuseki 2014), and baseline costs are paid at any rate.
- **Consequence:** every rate-side result (§15.6 most neurons stay active; slide 24 more distinct E groups; slide 29
  concentration) is an L2 result. Expected under L1, not tested: a sparser code with silent units, I neurons at risk
  (not read out), possibly stronger concentration / more specific or more fragile lesions under a rate budget. The
  synaptic side should hold in kind (already L1).

### 18.2 Numbers for planning an L1 run

- **L1 scale of the existing front:** from the stored per-task mean rates (`ck["mean_rate"]`, post-fixation) of the
  90 front90 points, seed 0: mean rate 0.007-0.11 (median 0.027), vs L2 cost 0.0009-0.056; Spearman 0.995 between
  the two. An L1 rate box of roughly 0.003-0.3 covers it; L2 rate budgets do not carry over. Synaptic budgets can.
- **Measured training cost (150k steps, cog20, batched):** ~0.35-0.4 GPU-hours per network on an A40 (Filippo, §15,
  `docs/LAB_CLUSTER_RUNS_filippo.md`); one NSGA-III generation of 48 took 10-12 h (all 4 of our searches and his).
  The 450 front90 networks: 34 h per seed per GPU, ~4.5 days wall on 2 GPUs. 450 networks ≈ 160-180 GPU-hours;
  in ~45 h: ~110 networks per GPU running at once.
- **Options discussed:** (A) full L1 NSGA-III search + 5-seed retraining of its front (~3.5 days with enough GPUs;
  searches save no weights); (B) "L1 twin" of the existing points: same synaptic budget, L1 rate budget = the mean
  rate the point's 5 L2 networks reached, 5 new networks per point trained from scratch with `--rate-kind l1`, all
  saved; (C) L1 grid over the box × 5 seeds. Under L2 networks fired ~1.5x their rate budget, so twins may not match
  the old firing exactly until the L1 overshoot is known.
- **Untested:** the rate-budget multiplier (`BudgetConstraint`) with L1; whether L1 silences the I population.

### 18.3 Status

- The L1 rate-cost search ran on LRZ (started 2026-12-05, back 2026-12-07). Results came by copy, not git, and were
  moved to `runs/moo/dale_all_nsga3_budget_p24g4_fanin_150k_yang_l1_ms{1,2,3}` (`runs.csv` + `summary.json` each;
  untracked). See 18.4. The 69 front points retrained with 3 seeds (weights): 18.5. Next search's box: 18.6. Front
  analyses on the L1 networks: done on LRZ (18.7, 18.9). Claims checked against them: 18.10. Deck: 18.8, 18.11
  (every front slide incl. lesions now L1).
- **This L1 front is preliminary** (4 generations × 24, 3 seeds): run to get a quick idea. A bigger L1 front is
  running and is expected on Wednesday 2026-12-09; all of 18.9-18.11 will be redone on it, plus more. Until then the
  user explores the rate side of the budget on the small front.

### 18.4 The L1 front (2026-12-07, Windows)

- **Design.** 3 NSGA-III searches, population 24 × 4 generations, NSGA seeds 1-3, 288 networks in all. Training
  seed 0 for all of them. **Metrics only: no weights saved.** Otherwise the same settings as the L2 front: 20 tasks,
  150k steps, fanin, g = 1, the same synaptic box (0.0015-0.06), `--rate-kind l1` with a rate box of 0.001-0.3 (mean
  rate). Wall time ~10.2 h per batch of 12.
- **Figure:** `results/scripts/figures/fig_front_l1.py` → `presentation/html/assets/front_l1_vs_l2.svg` (+ `_dark`; slide 13
  "The front from above: a rate wall"). Slide-13-style top views, L1 (pooled 3 searches) next to L2 (the 5 L2
  searches). The rate axes are different quantities (mean rate vs mean squared rate), so x positions are not comparable
  across the panels; the synaptic axes are.
- **Counts.** 219/288 feasible (76%; L2: 771/861, 90%). Pooled front: 69 points. Best worst-task accuracy 0.995 (as
  good as L2). Worst task: DMS No-Go in 148/288 networks.
- **Budgets are met as under L2.** Reached rate ÷ budget 1.44 (L2: 1.5-1.6); synaptic cost ÷ budget 1.00 (exact,
  projection).
- **Shape: a rate wall, not a trade-off curve.** Below a mean rate of ~0.016 (log10 ≈ -1.8) only 13% of networks are
  feasible at any synaptic cost; the 0.6 edge is nearly vertical in the rate × synaptic plane, bending only at the
  sparsest synaptic costs (log10 < -2.6). Under L2 the edge is a diagonal (rate × synaptic cost ≈ const; right panel of the figure).
- **What accuracy depends on** (standardised fit of worst-task accuracy on log rate + log synaptic cost):
  all networks: rate +0.67, synaptic +0.31 (L2: +0.47, +0.66); feasible networks only: rate +0.33, synaptic +0.66.
  I.e. under L1 the rate budget decides *whether* a network solves all tasks; among those that do, synaptic cost
  decides how well.
- **Synaptic side.** Feasible share by log synaptic cost (6 bins, sparse → dense): 0.45 / 0.59 / 0.73 / 0.79 / 0.88 /
  0.81. Sparse synapses with a high rate: 0.42 feasible (n = 12).
- **Search progress.** The best accuracy (0.994) was already in generation 0; the feasible count per generation rose
  43 → 60. Four generations of 24 is a coarse search: the front is less dense than the L2 one (69 vs 148 points).
- **Not known yet:** whether L1 silences neurons (especially I), whether the §15.6 / slide 24 / slide 29 rate-side
  results hold, and whether lesions under an L1 rate budget concentrate more. Weights now exist (18.5); the analyses
  run on LRZ (18.7).

### 18.5 The L1 front retrained with 3 seeds (2026-12-07, Windows)

- **Networks:** `runs/moo_zoom/dale_all_l1front_fanin_150k_yang_3seed` (untracked, 132 MB; came by scp as weight-only
  copies, no training history; the full files stay on LRZ). cmc.moo_zoom, `--rate-kind l1`, **`--batched`** (15 at a
  time), 150k steps, fanin, g = 1, seeds 0-2. 70 points = control + f00..f68, the 69 pooled-front points of the 3
  searches; 210 networks. Trained as 14 Slurm parts (part00..part13, 5 points each); merged here into the front90
  layout: one folder per point, one `runs.csv` (+ `part` column, `checkpoint` = point/seed_XX.pt), the per-part
  tables and summaries in `parts/`. The pooled search table is `runs/moo/..._yang_l1_pooled/runs.csv` (288 rows,
  `search` column).
- **Checked:** every checkpoint is `rate_kind: l1`, `conn_kind: l1` on W_rec, projection, task_version yang, 150k
  steps. Rate reached ÷ budget 1.45 (5-95%: 1.28-1.69), synaptic cost ÷ budget 1.000.
- **Results:** 188/207 front networks feasible (91%); controls 0.97-0.98. 56/69 points feasible with all 3 seeds, 7
  with 2, 6 with 1; the 13 not-all-feasible points sit at the rate wall (rate log10 -1.9 to -1.7) or at the sparsest
  synapses (log10 < -2.6). Median seed std of worst-task accuracy 0.026 (max 0.38, on the edge). Seed 0 vs the search
  network at the same budget: median |difference| 0.025 (both batched, different trial streams). Worst task: DMS No-Go
  132/207, DMS Go 23. ~6.1 h per network.
- **Figure:** `fig_front_l1.py zoom` → `assets/front_l1_seeds.svg` (+ `_dark`; slide 14).

### 18.6 Budget box for the next L1 search (2026-12-07, Windows; proposed, not run)

- The L1 search's first generation was only 60% feasible: about a third of the rate box (0.001-0.3) lies left of the
  rate wall (rate *budget* ≈ 0.01, i.e. reached ≈ 0.016). Fit of worst-task accuracy on (log rate budget, log synaptic
  budget) over the 288 networks (thin-plate, smoothing 1), share feasible for uniform log sampling (= NSGA-III's first
  generation); the fit predicts 59% for the old box (actual 60%).
- Proposed: rate budget **0.006-0.5**, synaptic 0.0015-0.06 unchanged → ~86% predicted (the 288 networks inside it:
  83%). Filippo's pilot proposal 0.004-0.5 → ~79%. Lowest feasible rate budget seen anywhere: 0.0072, so 0.006 keeps the
  edge inside the box (~0.2 log below the wall). 0.5: where the pilot found the budget stops binding (networks settle at
  0.35-0.47); the fit is extrapolated above 0.3. Raising the synaptic minimum to 0.002 → ~90%, but cuts the
  wiring-limited end; not recommended. Flags: `--rate-kind l1 --rate-budget-min 0.006 --rate-budget-max 0.5
  --conn-budget-min 0.0015 --conn-budget-max 0.06`. Figures (scratch, not in the deck):
  `results/front/l1_box_proposal.png`, `l1_box_compare.png`.
- Filippo's pilot (lab cluster, 24 networks, 2 synaptic levels × 12 rate budgets, seed 0) agrees with the searches:
  nothing feasible at a rate budget ≤ 0.0054; lowest feasible mean rate 0.016; reached ÷ budget 1.1-1.7. His
  "L2 feasible down to a mean rate of 0.0057" is not checked: L2 runs.csv has no mean-rate column, so that number
  comes from a different average (probably the per-task post-fixation `mean_rate` of saved networks) than the L1
  `metabolic_cost`; compare like with like before concluding L1 needs more firing.
- `cmc/` has not changed since 2026-11-19 (fee34bf); `--rate-kind` exists since 2026-09. Any checkout that ran the L2
  Yang front can run the L1 search with the new flags only.

### 18.7 Re-running the front analyses on the L1 networks (LRZ, 2026-12-07; done, see 18.9)

- Prompt given to the LRZ agent: flatten the 14 parts on LRZ to the same layout as 18.5; add a set switch to
  `front_all.py` read at import from the environment variable `CMC_FRONT` = `l2` (default, unchanged) or `l1` (an env
  variable, not a CLI flag, so the spawn-started workers see it): `RUNS_ALL = {"l1front": ...}`, no SKIP,
  `CACHE = results/cache/front_all_l1`; aggregate adds `rate_kind = "l1"`; `--check` refused under l1. All 10 parts on
  all 210 networks, then `l2l_hist_front.py` (→ `front_all_l1/l2l_hist.npz`) and `--aggregate --no-figs`. Sanity checks:
  the 3 L1 controls (no rate cost, so L1/L2 does not apply) against front4/control; the default L2 path unchanged; a
  text summary of Spearman correlations with log rate / log synaptic cost. Push: code, sjobs,
  `results/cache/front_all_l1/**` only.
- Not in scope: training curves (batched networks log no per-task accuracy) and the four-point slides (the L1 front has
  no four points).
- Expected (guess, before any result): synaptic-driven results (synapses kept, like-to-like vs synaptic cost, motifs,
  lesion sharing under a synaptic budget) should hold in kind, but on the L1 front sparse synapses come with high rates,
  so magnitudes can move; rate-driven results (fraction active, tasks per neuron, group distinctness, lesion
  concentration) probably the same direction, possibly stronger (L1 silences weak units), over a narrower rate range;
  E/I balance (I faster than E, inhibition dominance) unknown and could flip.

### 18.8 Deck moved to the L1 rate cost (2026-12-07, Windows)

- **Slides 8-14 are L1 now:** "Three objectives" ($C_{\text{rate}}$ = mean rate, "every spike costs the same"); "Rate
  budget" (table: mean firing rate); "Mapping the front: NSGA-III" (the first L1 search, 4 × 24; "pick 24 parents");
  "The front" (3 L1 searches, 288 networks, 219 feasible, 69 on the front; no stars; new take: rate first, then
  synapses); **new slide 13** "The front from above: a rate wall" (front_l1_vs_l2); **new slide 14** "The front, 3
  seeds per point" (front_l1_seeds). Deck: 41 slides.
- **Every later slide (15 onwards, appendix included; 25 slides) carried an "L2 rate cost" tag (15 removed in 18.11)** (`[L2 rate cost]{.tag}`
  in the title): their results are from the L2 networks until the L1 analyses (18.7) come back. Remove the tag slide by
  slide when replaced. The "Setup" slide's trial simulator still shows an L2 network (its rate cost value is a mean
  squared rate); untagged.
- In-text slide references shifted by 2 (slides 20-30); "the search on slide 11" in the map captions now says "the L2
  search (Filippo, 6 × 48)".
- `build_figs.py`: `FRONT = "l1"` switch (`"l2"` rebuilds the old slides); `nsga_data` replays NSGA_RUN with the
  objectives and constraint stored in runs.csv (recomputing them breaks the L1 replay) and writes `NSGA_META` (pop, ngen)
  for `nsga_anim.js`, which no longer hard-codes 48 / 6. **The pymoo replay depends on Python's hash seed** (some set
  iteration inside NSGA-III): for the L1 search PYTHONHASHSEED = 0, 2, 3 replay it exactly (identical file), 1, 4, 5
  fail; run `PYTHONHASHSEED=0 python presentation/html/build_figs.py nsga`. `front_data` with FRONT = "l1": the pooled
  L1 searches, no points. Axis ranges of `nsga_anim.js` / `front_anim.js` widened for the L1 rate axis.
- Checked in light and dark (slides 8, 11-15): animations and figures render. The one console error on load
  (`MathJax.Hub` undefined) is in Quarto's own Reveal MathJax plugin code, not in the deck's scripts; the equations
  render.

### 18.9 Front analyses on the L1 networks (LRZ commit 7f01d87, 2026-12-07)

- `results/cache/front_all_l1/`: `l1front/*.json` (2100 = 210 networks × 10 parts), `l2l_hist.npz`, `metrics.csv`,
  `metrics_points.csv` (70 point means, `rate_kind = "l1"`). `front_all.py` reads `CMC_FRONT` (`l2` default, `l1`); the
  sjobs take `--front=l1`. Checked on LRZ: the L2 path is bit-identical to before; GPU and CPU lesions identical.
- New guards in `front_all.py` for networks with fewer than 4 active neurons of a type: part `tv` gives NaN clustering
  (silhouette) for that type; part `lesionw` gives NaN when no weight-matched control set exists. Needed because some
  sparse L1 networks keep only 2-3 active I neurons (18.10).
- Workstation side (this session, uncommitted until the user commits): `front_map_style.py` reads the same
  `CMC_FRONT` and sets `CACHE`, `RUN` (`front` / `l1`, the figure-name suffix), the axis limits / ticks and `N_POINTS`
  (98 / 70); `basics_front_map.py`, `l2l_front_map.py` (`MIN_NETS` 3 / 2 of the seeds), `silhouette_front_map.py`,
  `motif9_front_map.py` import them instead of hard-coded paths. `CMC_FRONT=l1 python results/scripts/X.py` writes
  `assets/NAME_l1.svg`; add `CMC_THEME=dark` for the twin. The default (L2) run is unchanged, but rewrites the L2 SVGs
  with new dates / ids: restore them with `git checkout -- presentation/html/assets/` if nothing changed.
- `build_figs.py l2l_front_data` follows `FRONT` (L1: `front_all_l1`, no named points) and writes the axis ranges
  (`xl`, `yl`, `xt`) into `assets/l2l_front_data.js`; `l2l_front_anim.js` reads them (L2 values as fallback). At the 2
  sparsest points no I→I synapse survives in any seed, so the I→I AUC is null; the slide shows "–" there.

### 18.10 Which deck claims hold on the L1 front (2026-12-07, Windows)

Method: each claim's statistic on the 98 L2 points vs the 70 L1 points (3-seed means), from `metrics_points.csv` of
`front_all` / `front_all_l1`. "rate" / "synaptic" = standardised fit of the metric on both log costs together;
ρ = Spearman. Recomputing the L2 numbers with the same code reproduces the current slide text. Script (scratch, outside
the repo): `scratchpad/l1claims/claims.py`, run with `PYTHONPATH=.` from `results/scripts`. Slide numbers: current deck.

- **The L1 front is a cleaner test of the rate cost.** On the L2 front rate and synaptic cost are correlated across
  points (ρ −0.48), so rate effects were partly confounded with synapses; on the L1 front they are independent
  (ρ −0.02). The price is range: L1 rate log −1.9 to −0.5 (the wall), L2 −3.0 to −0.1.

| Slide | Claim | L2 | L1 | Verdict |
|---|---|---|---|---|
| 18 | Synapses kept follow synaptic cost, every type | ρ +0.95 to +0.98 | +0.98 to +0.99 | Holds |
| 18 | …and a lower rate keeps fewer | rate +0.31 | +0.14 | Weaker (dropped from the slide) |
| 18 | E active at a moment follow the rate alone | ρ rate +0.98, syn −0.49 (8-66%) | +0.99, −0.02 (7-50%) | Holds, cleaner |
| 18 | I active also depend on synapses | syn +0.52 | +0.43 | Holds |
| 19 | I fire faster than E | median 2.35× | 2.18× (64/70 points) | Holds |
| 19 | Dense: inhibition dominates the drive onto E; sparse: excitation | 0.18-8.2× | 0.08-4.6× | Holds in kind, smaller at the dense end |
| 22 | Like-to-like grows as synaptic cost falls, every type | ρ −0.87 to −0.96 | −0.83 to −0.96 | Holds |
| 22 | Same synaptic cost, high rate → less like-to-like | rate −0.15 to −0.27 | −0.04 to −0.16 | Mostly gone |
| 24 | Strongest synapses like-to-like at low synaptic cost | ρ −0.65 to −0.94 | −0.72 to −0.91 | Holds (0.5/1/2/5%; E→E weaker at 5%, ρ −0.36) |
| 26 | Lower rate → fewer tasks per E neuron | ρ +0.89 | +0.64 (2.8-5.0) | Holds |
| 26 | Lower rate → more distinct E groups | ρ −0.85 | −0.81 | Holds |
| 26 | I groups: no clear trend | −0.42 | −0.57 | Now a weak trend |
| 28 | E lesions stay in the family only with dense synapses | syn +0.92, rate −0.57; peak 4.6× | +0.87, −0.21; peak 2.9× | Synaptic part holds; rate part and peak weaker |
| 28 | I lesions: same direction | +0.58 | +0.02 | Does not hold |
| 30 | Sharing under a synaptic budget (excess over the weight-matched control, sparsest vs densest) | +8.3 vs +1.3 | +10.5 vs +3.3 | Holds, stronger |
| 30 | Weight-matched groups do no more damage than random | +0.17 | −0.45 points | Holds |
| 31 | Lower rate concentrates task information (own / other families, low vs high rate per synaptic slice) | own +2 to +7, other +0.4 to +3 | own +5 to +11, other +2 to +5 | Holds, ~2× stronger |
| 33 | E↔E, I↔I more reciprocal with scarce synapses; E↔I rarer | sparsest slice 16×, 18×, 0× | 15×, 50×, 0× | Holds |
| 34 | Feedforward inhibition rarer with scarce synapses; lateral / disinhibition / shared change little | FFI 0.34×; others 1.3-1.4× | FFI 0.73×; others 1.2-1.3×, but rise to ~3-7× below log syn −2.4 | FFI holds; the others now rise at the sparse end |
| 35 | E feedforward triangles, clustered E triads common with scarce synapses | 4.5×, large | 4.4×, 44× | Holds |

- **New: inhibition goes silent at the sparsest synapses.** 13/70 L1 points have fewer than 20 of 52 I neurons
  active, down to 4 (L2: 3 points, never fewer than 14). Set by the synaptic budget (all below log syn −2.5), not the
  rate. The slide-34 rise of lateral inhibition, disinhibition and shared inhibition tracks this (ρ −0.9 with the
  number of active I): counted over very few I neurons, so read it as a consequence of I silencing, not as a motif
  preference.
- **New: rate concentration (slide 31) is the strongest rate effect on the L1 front**, and no longer confounded with
  synapses. The lower lesion-specificity peak (2.9× vs 4.6×) is because the L2 peak sat at dense synapses + very low
  rate, a corner the L1 wall makes unreachable.
- Not checkable: four-point slides (15, 16, 25) and the appendix four-network slides (the L1 front has no four points;
  batched networks log no per-task training accuracy).
- Caveats: slide motif numbers came from the colour-scale ranges, so slice medians were compared; some motif ratios
  explode (~10¹¹) where the null count is ~0. 70 vs 98 points, 3 vs 5 seeds.

### 18.11 Deck: the front slides moved to L1, lesions included (2026-12-07, Windows)

- **Moved to L1** (tag removed, `_l1` figures, captions and takes rewritten from 18.10): 17 how to read the maps, 18
  synapses kept / neurons active, 19 inhibition vs excitation, 22 like-to-like across the front, 23 like-to-like
  histograms (hover anim; data from `front_all_l1`), 24 strongest synapses only, 26 groups: how distinct, 28-31
  lesions across the front, 32-35 motifs (32 is the explainer; 33 2 neurons, 34 3 neurons with inhibition, 35 3 E
  neurons). Captions now say "70 budget points, 3 networks each" (grey × = "fewer than 2 of the 3"). Slide 34's take
  says the lateral / disinhibition / shared rise only happens below ~10^−2.4, "where few I neurons are still active".
- **Lesion slides (second pass, after the user's go-ahead):**
  - 28 family specificity (`lesion_fam_l1`): E up to 2.9× (densest third median 2.1×), sparse ≈ 1.4×; Spearman
    synaptic +0.87, rate −0.21. I 0.9-2.2×, no synaptic trend (+0.02), slightly more specific at a lower rate (−0.41).
    Colour scales kept as L2 (E 1-5×, I 1-2.4×).
  - 29 lesion matrices (hover anim): `build_figs.py lesion_front` follows `FRONT` (70 points, 3 seeds; axes `xl`,
    `yl`, `xt` in the data, read by `lesion_front_anim.js`; a NaN specificity shows "–", none at present).
  - 30 weight-matched (`lesion_wmatch_l1`): task-picked − weight-matched on other families +10.5 points sparse vs +3.3
    dense (15 points each end; picked / random / matched: sparse 25.2 / 17.9 / 14.7, dense 4.7 / 1.7 / 1.4).
    Weight-matched still no worse than random. Over the front the excess is 1.7-14.8, Spearman synaptic −0.67, **rate
    −0.51** (the rate part is slide 31). Map colour scale 0-15 for L1 (0-10 for L2). **The I-group remark changed:**
    L2 "same direction, weaker" (+3.3 sparse vs +1.3 dense) does not hold on L1 (+2.0 sparse vs +3.7 dense); caption
    now "I groups of 2: smaller extra damage (+2 to +4 points), not larger with fewer synapses" (scratch
    `scratchpad/l1claims/i_wmatch.py`).
  - 31 rate concentration (`lesion_rate_l1`): extra damage at lower vs higher rate, per synaptic tertile (23/23/24
    points): own family 10.7 vs 5.9, 16.6 vs 7.4, 23.5 vs 12.7 (+5 to +11); other families 4.5 vs 2.6, 8.8 vs 4.0,
    11.5 vs 6.2 (+2 to +5). Controls alone: < 1 point of rate effect with dense synapses, +2 to +5 with fewer.
  - `lesion_front_map.py`, `lesion_wmatch.py`, `lesion_rate.py` now take `CMC_FRONT` (via `front_map_style`).
- **Still tagged "L2 rate cost" (10):** 15 four points, 16 do they converge, 20 what is task variance, 21 like-to-like
  explainer, 25 task variance at the four points, 27 the lesion explainer (one four-point network; L2 networks, no L1
  equivalent); appendix 38-41.
- **Dark-mode colour-bar bug, fixed in `talk_style.darken`.** `set_cmap` on a mappable with a colour bar makes
  matplotlib 3.11 reset the bar's tick locator / formatter, so custom labels (1×, 32%, ...) came out as raw values
  (e.g. 0.4771) in every `_dark.svg` with custom colour-bar ticks. `darken` now saves and restores them. All `_l1_dark`
  figures were remade (plotting only) and now match their light twins in text. **Still wrong (L2, appendix, tagged):**
  `like2like_example_s0_front_task_dark`, `lesion_dose_front_dark`, `motif_typed_front_dark` (slides 38, 40, 41); their
  scripts (`like2like.py`, `lesion_taskgroups.py`, `motif_typed.py`) may recompute, so not rerun. The L2 `_front_dark`
  maps no longer in the deck have the same bug. Check: compare `<!-- text -->` comments of NAME.svg and NAME_dark.svg.
- **`slides.html` embeds the SVGs**: after remaking a figure, re-render (`quarto render presentation/html/slides.qmd`),
  or the deck keeps the old one.
- Checked in light and dark (17-19, 22-24, 26, 28-35): figures and colour bars right, slide 23 / 29 anims work, only
  console error the known MathJax one (18.8).

### 18.12 What the rate cost does on the front (2026-12-08, Windows)

**Naming from here on: "the front" = the L1 rate-cost front (`front_all_l1`); the old one is "the L2 front".** All
numbers from `results/cache/front_all_l1/metrics_points.csv` (69 points + control, 3-network means), no new
simulation. Scratch scripts (outside the repo): `scratchpad/l1claims/counts.py`, `ratewhat.py`, `sparse.py`,
`sparse2.py`. "rate / syn" = standardised fit on both log costs (independent on the front, ρ −0.02); "rate thirds" =
medians in the low / mid / high log-rate tertile. The mid rate third holds more sparse-synapse points (11 of 23), so for
lesion damage read the fit, not the thirds.

Definitions: 256 neurons (204 E, 52 I), 65,280 possible synapses; synapse = |W| / c > 0.01; **present** neuron = total
task variance > 1% of the network's max; **firing at a moment** = r > 1% of the population's largest time-averaged rate,
averaged over time steps, trials and tasks (`frac_active_t_*`).

**Counts, control vs front** (front: median, range, Spearman with log syn / log rate):

| | Control | Front | ρ syn | ρ rate |
|---|---|---|---|---|
| Synapses (all) | 46,955 (72%) | 3,003 (75-44,930) | +0.99 | +0.04 |
| E→E / E→I / I→E / I→I | 29,176 / 7,835 / 7,955 / 1,990 | 1,287 / 620 / 882 / 139 | +0.98-0.99 | ~0 |
| E present | 204 / 204 | 147 (42-204) | +0.74 | +0.51 |
| I present | 51 / 52 | 48 (4-52) | +0.77 | +0.48 |
| E firing at a moment | ~102 (50%) | 27 (15-82; 7-40%) | −0.06 | +0.99 |
| I firing at a moment | ~28 (53%) | 12 (1-27) | +0.47 | +0.77 |
| Mean rate E / I | 0.36 / 0.39 | 0.04 / 0.06 | | |

- The synaptic cost sets the wiring, the rate cost sets how many E neurons fire at once; neither touches the other.
- Neurons drop out only when both bind: E present, sparse-synapse third, low vs high rate 65 vs 122 (dense: 150-200).
  I: 8 of 52 present and ~2 firing at a moment at sparse synapses + low rate; 42-52 present elsewhere.
- Min task accuracy of the 3-network means runs 0.48-0.99 (some points have a network below 0.6, mostly at the sparse
  corner).

**Front vs L2 front at the same mean E rate** (overlap 0.013-0.355; fit on log rate_E, log syn, front): the front has
0.64× as many E firing at a moment, each 1.55× faster (both t ≈ 26); population sparseness per time step +0.04;
lifetime sparseness +0.01 (unchanged); I firing at a moment 0.56×. Per mean-E-rate third, E firing 17 → 10%, 21 → 13%,
30 → 26% (L2 front → front). The expected L1 vs L2 difference: the same activity in fewer, harder-firing neurons.

**What the rate cost does on the front** (control | rate thirds low / mid / high | fit rate, syn):

| | Control | Low | Mid | High | rate | syn |
|---|---|---|---|---|---|---|
| E firing at a moment | 0.50 | 0.10 | 0.13 | 0.26 | +0.98 | +0.04 |
| E active in a task (time-averaged, per task) | 0.94 | 0.48 | 0.52 | 0.78 | +0.88 | +0.41 |
| of those, firing at a moment | 0.53 | 0.20 | 0.28 | 0.37 | +0.88 | −0.44 |
| E used in any task | 1.00 | 0.88 | 0.92 | 1.00 | +0.65 | +0.56 |
| E lifetime sparseness | 0.36 | 0.69 | 0.67 | 0.56 | −0.92 | −0.30 |
| Tasks per E neuron (`tasks_E`, TV > 1%) | 5.0 | 3.3 | 3.4 | 3.7 | +0.75 | −0.01 |
| Tasks per E neuron, strong only (TV > 5%) | 5.0 | 4.0 | 3.8 | 4.1 | +0.09 | +0.24 |
| E clusters k / best silhouette | 7.3 / 0.20 | 12.3 / 0.28 | 12.3 / 0.26 | 10.7 / 0.21 | −0.39 / −0.82 | −0.12 / −0.39 |
| E10 lesion own-task damage | 0.11 | 0.30 | 0.39 | 0.15 | −0.56 | −0.75 |
| E10 other-family / random-group damage | 0.04 / 0.02 | | | | −0.39 / −0.28 | −0.86 / −0.85 |
| E10 family specificity | 1.70 | 1.74 | 1.49 | 1.54 | −0.25 | +0.82 |
| I2 lesion own-task damage | 0.10 | 0.18 | 0.12 | 0.11 | −0.65 | +0.47 |

- **Fewer E firing at a moment comes from two sparsenesses, both set by the rate:** per task only half the E neurons
  are on at all at low rate (78% at high, 94% control: task selectivity), and of those only 20% fire at a given moment
  (37% at high, 53% control: sparseness in time, within the trial). Across the whole battery almost every E neuron is
  still used (88-100%).
- **Lower rate means less mixing, not more:** fewer tasks per E neuron, higher lifetime sparseness, more and clearer E
  clusters (silhouette rate −0.82). Caveat: the drop in tasks per neuron is in the weakly participating neurons; the
  strong ones (TV > 5%) stay at ~4 tasks with no rate effect. "Tasks per neuron" is breadth across tasks, not
  nonlinear mixed selectivity (not measured).
- **Lesions: the rate cost removes redundancy, the synaptic cost makes it modular.** At lower rate a task's top 10 E
  neurons do more damage to their own task (rate −0.56) and somewhat more everywhere (other families −0.39, random
  groups −0.28): each task rests on fewer neurons with fewer backups. Family specificity is set by synapses (+0.82),
  barely by rate (−0.25). I groups of 2 also matter more at low rate (−0.65). Consistent with the rate concentration of
  18.10 / slide 31.
- Summary: the rate cost buys sparse, specialised, less redundant activity (in tasks and in time); the synaptic cost
  buys modular wiring (like-to-like, family-specific lesions). On the L2 front these were mixed because the two costs
  were correlated.

### 18.13 Rate and weight distributions; new slide 19 (2026-12-08, Windows)

**Slide numbers: a slide was inserted at 19, so every slide from the old 19 on moved down by one.** Numbers in
18.8-18.12 are the old ones (old 19 = now 20, ..., old 35 = now 36; tagged appendix now 39-42). The "slide N"
references inside `slides.qmd` were updated.

**New slide 19, "Trends across the front: rates and synaptic weights"** (`dist_front_anim.js`, data
`assets/dist_front_data.js` from `build_figs.py dist_front`). Left: the front, coloured by the Gini of the E rates. Hover
or click a point: six histograms, E and I mean rates (each neuron's mean over the 20 tasks; below 10⁻³ as a separate
"0" bar) and |W|/c of the kept synapses (> 0.01) for E→E, E→I, I→E, I→I, the 3 networks of the point pooled (counts
summed); grey bars = control. CSS variables only; checked in light and dark.
Cache: `results/scripts/compute/dist_hist_front.py` (`CMC_FRONT=l1`, no simulation, stored `mean_rate` + weights) →
`results/cache/front_all_l1/dist_hist.npz` (small, commit it). ~15-20 min on the laptop with 6 workers, almost all of
it loading the 210 networks.

**Results** (69 points + control, 3-network means; standardised fit on both log costs, as 18.12; scratch
`scratchpad/l1claims/dists.py`, `dists_sum.py`):
- **Rates: the rate cost turns a narrow, uniform distribution into a wide, skewed one with a silent tail.** E,
  control | high | low rate third: silent 0 | 0 | 12%; SD of log10 rate (active) 0.20 | 0.29 | 0.41; skew of log
  rate −0.3 | 0.0 (log-normal) | +0.5 (heavier than log-normal); top 10% of neurons carry 19 | 27 | 42% of the
  activity; Gini 0.24 | 0.37 | 0.57; (neuron, task) pairs near zero 9 | 30 | 60%. Sparse synapses push the same way
  (Gini 0.65 in the sparsest third; fit Gini rate −0.74, syn −0.61). I: same trends, silent fraction set by synapses
  (56% in the sparsest third; the I silencing of 18.10). Cortex: rates roughly log-normal over several orders of
  magnitude (Buzsáki & Mizuseki 2014); ours span ~1.5.
- **Weights are set by the synaptic cost alone** (fit syn ±0.8-1.0, rate ~0; exception: I→E weights more uneven at low
  rate, −0.6). Dense networks: many weak synapses piled at the 0.01 cut plus a long tail of strong ones (top 10% of
  E→E carry 42% of the weight; the cut hides the left side, so no log-normal claim). Sparse networks: few synapses,
  ~10× stronger (median log10 w −0.3 vs −1.3), even among themselves (top 10% carry 29%), left-skewed.
- **Rate vs synapses per neuron** (Spearman over present neurons): the energy-saving prediction (busy neurons have few
  outgoing synapses) holds only weakly at dense synapses (E rate vs out-degree −0.11, vs out-strength −0.26). At
  sparse synapses the opposite: busy E neurons have more outgoing (+0.43) and incoming (+0.61) synapses, hub-like.
  Set by the synaptic cost (fit −0.86), not the rate.

### 18.14 Fire together, wire together: part `hebb` (LRZ prompt, 2026-12-08; not run yet)

Question: like-to-like (slides 22-25) uses task-variance profiles, i.e. which tasks a neuron works in. Hebbian version:
do neurons whose activity is correlated in time get connected, and does training strengthen the synapses between
correlated neurons? Prompt given to the LRZ agent: a new `front_all.py` part `hebb` on the 210 front networks
(`CMC_FRONT=l1`), CPU, per network:
- **Correlations** (active neurons, rates after fixation, as part popsparse): signal correlation from noise-free
  evaluation trials, both pooled over all tasks (`sig_pool`, close to the task-profile similarity) and within task
  (mean over tasks of the per-task correlation over trials x time, `sig_within`: the timing-based, new measure); noise
  correlation (`noise`): the same trials K = 5 times with recurrent noise at the evaluation level, residuals around
  the mean over repeats, within task, mean over tasks.
- **Wiring vs correlation**, per type, as part l2l: AUC connected vs unconnected with the within-E / within-I shuffle
  null; Spearman of w with correlation among kept synapses; reciprocal / one-way / unconnected means; strongest 1 / 5%
  version (as l2ltop).
- **Weight change in training**: initial weights rebuilt from the seed (numpy RandomState in DaleRNN, as
  `runner.make_fresh_model`); Δ = w_final − w_init and log(w_final / w_init) of kept synapses against the correlations
  of the final network and of the initial network (same trials, noise-free).
- **Structural control**: like-to-like on input-weight similarity (cosine of `W_in` columns) and, for E→E, readout
  similarity (`W_out` rows): similarity of connected pairs that the dynamics cannot cause.
- Outputs: per-network json caches + `--aggregate --no-figs` columns; the full correlation matrices (float16) under
  `runs/hebb_mats/l1front/` (not in git; rsync), plus `results/cache/front_all_l1/hebb_hist.npz` (histograms for a
  possible hover slide).
- Caveat for interpretation: in an RNN a connection i→j makes j follow i, so connected pairs are partly correlated
  because they are connected; the weight-change test (initial correlations) and the W_in control are what go beyond
  that.

### 18.15 Slides 21-22 (task variance, like-to-like explainers) moved to L1 (2026-12-08, Windows)

- Example network, both slides: front point **f26, seed 0** (rate cost 0.031, synaptic cost 0.0067, 1.9% of synapses
  kept, min task accuracy 0.90, 40 of 52 I active, E→E like-to-like AUC 0.64): median rate cost, synaptic cost below
  the median, the analogue of the L2 "both constraints" example (AUC 0.63). Not the sparsest corner (I silencing).
- Task-variance neurons: **199** (Ctx DM 1 only: no other task above 0.3 of its peak, the next at 0.18; silent in Ctx DM
  2) and **136** (8 of 20 tasks above 0.5, clearly active in both Ctx DM tasks). First tries 196 (not specific: 4 tasks
  above 0.3) and 97 (nearly silent on the shown trials: L1 neurons fire sparsely in time) were dropped.
- Like-to-like example pairs (automatic, `pick_pairs`): connected r = +0.91, unconnected r = −0.10; 331 connected /
  16,181 unconnected E→E pairs.
- Code: `build_figs.py` `EXAMPLE` (by `FRONT`; L2 values kept), `l2l_data` / `tv_data` default to it;
  `fig_tv_ei_fanin.RUNS["l1front"]`. "[L2 rate cost]" tags removed from both slides; captions name the network.
  Checked all animation steps in light and dark.
- Still tagged "L2 rate cost": 15, 16 (four points), 26 (task variance at the four points), 28 (lesion explainer),
  39-42 (appendix).

### 18.16 Lesions: family specificity is the wrong measure (2026-12-08; to do, not started)

- **Keep:** targeted (a task's top-m neurons by task variance) vs random groups of the same size. That is the right
  causal test.
- **Drop or replace: family specificity.** Yang's 20 tasks are compositional and share parts: memory (Dly Go, Dly Anti,
  Dly DM, all of Matching), strength comparison (DM, Dly DM), attend-one-modality (Ctx tasks), reversal (Anti), reaction
  time (RT Go, RT Anti), matching. A task belongs to several "families" at once, so damage from DM's neurons on Dly DM
  can be reuse of a shared module (Driscoll et al. 2024: lesioning a motif's cluster removes it in every task that uses
  it), not non-specificity. The current score counts that reuse as "sharing across families".
- **Second confound: fragile tasks.** Matching (the hardest; dmsgo was the bottleneck on core5) loses points from almost
  every lesion row. Part shared memory, part closeness to threshold.
- **Proposed instead:**
  1. Per tested task, targeted damage / random-group damage on that task (removes fragility).
  2. A hand-written component table (tasks x parts, fixed before looking at data; judgement calls to review: RT tasks
     and memory, Ctx vs Multi). Regress each network's 20 x 20 damage matrix on the 20 x 20 shared-component matrix
     (one coefficient per network), and report **unrelated-task damage**: damage to tasks sharing no component with the
     lesioned task, over random-group damage. That replaces family specificity as "non-specific damage".
  3. Do not use a data-driven task similarity (task-variance overlap): the groups are picked by task variance, so it
     would be circular.
- **What it changes:** "a synaptic budget shares neurons across task families" (slides 29-32) splits into reuse (extra
  damage on component-sharing tasks: modular, compositional) vs entanglement (on unrelated tasks). The rate result
  (less redundancy, more own-task damage at low rate) does not depend on families and stands.
- **Cost:** targeted 20 x 20 matrices are cached (`les_*_D`); check whether random-group damage is stored per tested
  task or only averaged. If only averaged, the random groups need a lesion-part rerun on the cluster.

### 18.17 New slide 3: "Do cortical motifs emerge?" (2026-12-08, Windows)

- Motivation slide after "One circuit, many tasks": the slide-2 network (now with E/I neurons) → "?" → 8 motif cards
  (reciprocal pairs, feedforward loop, clustered triads, recurrent cycles, feedforward inhibition, E-I feedback,
  lateral inhibition, disinhibition). Excitatory edges are arrows, inhibitory edges end in a bar.
- Made in Figma (file Dale-RNNs, page "Talk figures"): frame `Fig_motifs_question` and its recoloured twin
  `Fig_motifs_question_dark` (deck dark palette), exported as SVG to `assets/fig_motifs_question{,_dark}.svg`.
  Edit the light frame, then redo the dark twin (duplicate + colour map) and export both.
- Every slide from 3 on moved up by one; the "slide N" references in `slides.qmd` were shifted. Slide numbers in
  §18.8-18.16 are from before this change: from 3 on add one.

### 18.18 Fire together, wire together: part `hebb` results (2026-12-08, from LRZ commit b74b1bc)

Part `hebb` of `front_all.py` on the 210 networks of the front (prompt: §18.14). AUC = connected (w = |W|/c > 0.01)
vs unconnected pairs by the activity correlation of the two neurons; 0.5 = no relation. Main measure `sig_within`
(correlation within a task over trials and time, noise-free, mean over tasks); `noise` = trial-to-trial residuals.
Sanity checks all pass (init rebuild = `make_fresh_model` exactly; rates match the checkpoints to 1e-6; L2 tables
unchanged).

- **Control already:** E->E 0.62, E->I 0.63 (connected pairs fire together); I->E 0.34, I->I 0.33 (inhibition lands on
  anti-correlated neurons). All p = 0.002 (500 within-E/I shuffles, the smallest possible).
- **Set by the synaptic cost, not the rate cost** (standardised fit, R^2 ~ 0.92, b_syn ~ -0.93, b_rate ~ -0.2): with
  the fewest synapses E->E 0.88, E->I 0.99, I->E 0.03, I->I 0.00. The share of I->E synapses onto positively
  correlated targets falls from 0.45 to 0: inhibition is opponent, not co-tuned (IDEAS A2: no). Noise correlations
  give the same, stronger (E->E up to 0.98).
- **Activity beats task profiles:** E->E activity AUC 0.74 vs like-to-like profile AUC 0.63 (rho 0.98 over networks).
  I->E is opposite: I connects to E active in the same tasks (profile AUC 0.56) but anti-correlated in time (0.27).
- **Not shared input:** connected E pairs have *less* similar input weights (W_in cosine AUC 0.53 control, down to
  0.25); the correlation comes through the recurrent wiring. W_out: ~0.5 or below.
- **Weight vs connection:** among connected E->E pairs the weight barely tracks correlation (rho ~0.2, front explains
  ~nothing); I->E: stronger synapse, more anti-correlated target (rho -0.37; noise -0.58).
- **Reciprocity:** E pairs connected both ways are the most correlated (mean r 0.07 control, up to 0.52), one-way up to
  0.36, unconnected ~0.
- **Training (cause or consequence):** at init the same pairs are uncorrelated (E->E AUC 0.52, 0.48-0.59 over the
  front). Synapses that grew most join pairs correlated after training (rho_dw 0.30) but not before (rho -0.04).
  Correlation and wiring emerge together; a synapse itself correlates its two neurons, so this cannot separate
  "fire together -> wire together" from the reverse. The test that would: cut single synapses in a trained network
  and re-measure the pair's correlation (not run).
- Deck: slides 26-27 (hover map + histograms via `l2l_front_anim.js` with `data-front="HEBB_FRONT"`, data from
  `build_figs.py hebb_front` <- `results/cache/front_all_l1/hebb_hist.npz`; a card slide with the four checks).

### 18.19 Deck reorganised into parts (2026-12-08, Windows)

Intro (1-6: incl. the motif question, slide 3) | Part 1 Model and costs (7-13) | Part 2 The front (14-19) | Part 3
Firing and wiring across the front (20-24) | Part 4 Who wires to whom: correlations and motifs (25-31: hebb, then
the motif slides moved up from the end) | Part 5 What each neuron does: task variance (32-39: TV, like-to-like,
groups) | Part 6 Lesions (40-45) | Thank you (46) | Appendix (47-). Each part opens with a divider slide. Only
order changed (plus the two hebb slides); the "slide N" references in `slides.qmd` were recomputed. All slide
numbers in §18.8-18.17 are from before this; go by title.

### 18.20 Hover maps, slide-2 dark twin, all four hebb types (2026-12-08, Ubuntu)

- **Slide 2 dark twin:** Figma frame `Fig1_intro_question_dark` -> `assets/fig1_intro_question_dark.svg` (see §6).
- **Hover maps select the nearest point** (`l2l_front_anim.js`, `dist_front_anim.js`, `lesion_front_anim.js`; slides
  "Trends across the front: rates and synaptic weights", "Fire together, wire together across the front", "Like-to-like
  histograms across the front", "Lesion matrices across the front"): one transparent rectangle over the map instead
  of a hit circle per dot; anywhere on it picks the nearest dot, off the map the choice stays.
- **New slide 27 "Fire together, wire together: all four connection types":** 2 x 2 map of the L1 front, activity-
  correlation AUC (`auc_sig_within_<type>`, mean of 3 networks) per type, `results/scripts/figures/hebb_front_map.py`
  (`CMC_FRONT=l1`, then again with `CMC_THEME=dark`) -> `assets/hebb_front_map_l1{,_dark}.svg`. Every later slide
  moved up by one; the "slide N" references in `slides.qmd` were shifted.
- **One diverging colour for AUC:** PuOr centred at 0.5 (no relation = background colour, also dark), purple above,
  orange below: the matplotlib maps and now also the hover map of `l2l_front_anim.js` (was viridis). There the
  range comes from the data (`amin` / `amax` / `aticks`): hebb 0-1 (build_figs.py `hebb_front`), like-to-like default
  0.4 / 0.5 / 0.85 as slide "Like-to-like connectivity across the front". Light and dark fill are carried per element
  (`--cl` / `--cd`, CSS class `.mapcol` in style.css); the dark colour is talk_style._dark_cmap's formula.
- **Hebb slides trimmed (2026-12-09):** slide 26 retitled "Connected E neurons fire together, more so under a synaptic
  constraint", slide 27 "Connected neurons fire together (E) or against each other (I): all four types"; the four-card
  slide "cause or consequence?" removed (slide refs shifted back). Two appendix slides at the end:
  "not shared input, not there at the start" (`hebb_origin_front.py`: per type, AUC of input-weight cosine, untrained
  correlation, trained correlation; one dot per front point) and "only the strong synapses?" (`hebb_top1_front.py`:
  AUC of all connected pairs vs only the strongest 1% (part hebb `auctop_sig_within_1_<type>`) against the share of
  pairs connected). Result: E->E strongest 1% of the control 0.67 vs ~0.85 in the sparsest networks (the constraint
  changes which pairs are wired); I->E strongest 1% ~0.2 at every density (the constraint removes the weak synapses).
  Open: in sparse networks each synapse is a larger share of its target's input, so it drives the correlation more;
  only cutting single synapses separates that.

### 18.20 Motifs against a degree-preserving null: part `motifs9d` (2026-12-09, from LRZ commit e03792c)

**Why.** The motif null of part `motifs9` (and of the motif slides until now) shuffles each neuron's senders, within E
and within I: it keeps every neuron's in-degree per type but not its out-degree. On the sparse front a few busy neurons
send to many others (§18.13), and any motif through such a hub then looks over-represented.

**The new null (part `motifs9d`, `front_all.ms_null`).** Notation: a_ij = 1 if j -> i (|W_ij| / c_j > 0.01), weighted
w_ij = |W_ij| / c_j. Directed Maslov-Sneppen swaps, separately in each block X -> Y (EE, EI, IE, II): pick two edges
a -> b and c -> d of the block and cross them,

    a_ba = a_dc = 1   ->   a_da = a_bc = 1,  a_ba = a_dc = 0,

rejected if a -> d or c -> b already exists or is a self-connection. Every neuron keeps, per block,
k_in^X(i) = sum_{j in X} a_ij and k_out^Y(j) = sum_{i in Y} a_ij. Weighted: the same swaps, each edge keeps its weight
with its sender (W is dense, so the sub-threshold value on a -> d moves to the vacated a -> b): each sender's weights
per block are permuted, out-strength kept exactly, in-strength not. Chain per block: burn-in 10 |E| attempts, then a
sample every |E| attempts, 100 samples. ratio = N_obs / <N_null>, p_up = P(N_null >= N_obs), p_down likewise.
Degrees / out-strengths asserted in every sample of all 210 networks; acceptance median EE 0.87, EI 0.80, IE 0.77,
II 0.70; mixing checked with 2x burn-in and 3x spacing (differences <= 0.3 null SD, one rare-event exception).

**Three motifs are fixed by the degrees** (u: I neuron; N_EI: reciprocal E<->I pairs):

    N_shared  = sum_u C(k_out^E(u), 2)                 (one I onto two E)
    N_disinh  = sum_u k_in^I(u) * k_out^E(u)           (I -> I -> E)
    N_lateral = sum_u k_in^E(u) * k_out^E(u) - N_EI    (E -> I -> E', E' != E)

so counted shared inhibition and disinhibition have ratio exactly 1 (null SD 0), lateral 1.00 (only via N_EI).
Weighted shared inhibition is also fixed (out-strength). Their 3-7x under the old shuffle (§18.8 maps) were hub
neurons, not wiring structure.

**Results** (point = geometric mean of 3 networks, ratio clipped 0.1-10x; points with < 5 observed and expected left out;
counted / weighted; control ~1x for every motif):

| motif | old shuffle, max | degree null: median, max | networks p < 0.05 | driven by |
|---|---|---|---|---|
| E<->E reciprocal | 10x (limit) | 1.6 / 2.4, 7.8 / 8.7 | 91% above | synaptic cost (rho -0.95) |
| I<->I reciprocal | ~6x | 1.5 / 1.7, 6.3 / 4.8 | 69% above | synaptic cost |
| E<->I reciprocal | 0.15x | 0.68 / 0.79, down to 0.1 | 63% below | synaptic cost (rho +0.88) |
| feedforward inhibition | 0.1x | 0.82 / 0.73, down to 0.1 | 70% below | synaptic cost |
| inhibition onto the sender (E1->E2->I->E1) | - | 0.91 / 0.96, down to 0.1 | 67% below | synaptic cost |
| lateral / disinh / shared inhibition | 3-7x | 1 (fixed by degrees) | - | - |
| E feedforward triangle | 6x / 8x | 1.3 / 1.6, 3.3 / 5.9 | 79% above | synaptic cost (weaker) |
| E cycle | - | 1.1 / 1.3, 4.8 / 7.6 | 74% above | synaptic cost |
| clustered E triad | 10x | 2.0 / 4.1, 10x (limit) | 77% above | synaptic cost |

- **Over-represented:** E<->E (and I<->I) reciprocity, E triads. The null does not keep reciprocal pairs, so part of
  the triad excess may follow from the extra E<->E pairs (a reciprocity-preserving null would separate them).
- **Under-represented:** inhibition back onto its own drive (E<->I reciprocity, feedforward inhibition, inhibition onto
  the sender). With the hebb result (I->E onto anti-correlated targets, §18.18): I neurons inhibit *other* E neurons,
  not the ones that drive them; opponent, not feedback / feedforward inhibition.
- The rate cost barely matters anywhere (|rho| mostly < 0.3).
- Known bug, pre-existing in motifs9 too: weighted shared_inh observed value wrong in f04/s1 and f02/s0 (float32
  sum - trace cancellation); kept so that m9d obs == m9 obs.

**Deck** (slides 28-32): motif explainer text now names the degree-preserving null; new slide 29 "Chance level: rewire
the network, keep every neuron's degrees" (swap, kept degrees, sampling, why not the old shuffle); the three map slides
use `motif9d_front_map_{2n,3n_inh,3n_e}_l1{,_dark}.svg` (`results/scripts/figures/motif9_front_map.py --degree`, CMC_FRONT=l1;
adds inhibition onto the sender and E cycle), with the degree identities on the inhibition slide. The old-null figures
(`motif9_front_map_*_l1.svg`) stay in assets, unused. Slide-number references recomputed (slides from 29 on +1).

### 18.21 Lesions scored by shared functional units (2026-12-09, Windows; carries out §18.16)

**Method** (`results/scripts/compute/lesion_components.py`, no new simulation, seconds on a laptop; output
`results/cache/front_all_l1/lesion_components.csv`, one row per network):
- **Unit table** `COMPONENTS`: 12 units, read off the generators in `cmc/task.py` before looking at any data:
  single, anti, rt, memory, dm, mod1, mod2, ctx, multi, match, category, nonmatch. Judgement call: the 4 matching tasks
  get `rt`, because they respond at stimulus-2 onset with no go cue.
- **Data:** the cached matrices of part lesion. `les_*_R` is stored per random group × tested task, so the random
  damage per tested task needed no cluster rerun (the open question in §18.16).
- **Score:** per network, over the off-diagonal pairs (A, B):
  - x = loss on B with A's group clamped − mean loss on B with random groups.
  - s = number of units A and B share.
  - AUC = P(x on a sharing pair > x on a non-sharing pair).
  - Also Spearman(x, s); on / off = mean x over pairs sharing ≥ 1 unit / none; own; on1-on3; `only_<unit>` (pairs
    whose single shared unit is that unit); the weight-matched variant `*_w_*`.
  - This replaces the regression proposed in §18.16; it is the same question, with no fit.

**Results** (L1 front, E groups of 10; front median, control in brackets):
- **The loss follows the units.**
  - AUC > 0.5 in all 207 front networks: median 0.70 (0.63).
  - Mean loss beyond random: tasks sharing a unit 9.2 points (4.5); tasks sharing none 1.3 (1.4).
  - The old "other families" damage was mostly reuse of shared units.
- **Graded:** 1 shared unit 7.6 points, 2 shared 11.9, 3+ 12.4.
- **By unit:** memory-only pairs +10 points, DM-only +6; RT-only and single-only ≈ 0.
- **Rate cost:**
  - Lower rate → more specific: AUC ρ −0.35 with log rate.
  - Lower rate → more own-task loss.
- **Synaptic cost:**
  - Fewer synapses → more loss on the sharing tasks: ρ −0.56 with log synaptic cost; fewest-synapse third ≈ 2× the
    most-synapse third.
  - Fewer synapses → a little off-target loss: up to 8 points, median 1.3.
  - Specificity slightly lower with the weight-matched control: w_auc ρ_syn +0.49.
- **I groups of 2:** AUC 0.65, less specific with sparse synapses (ρ +0.6).

**Deck:**
- **Slide 42** (lesion explainer) is now an **L1** network: f42 seed 1, the front's median rate and synaptic cost,
  typical AUC 0.72.
  - Demo task DMS: own −32 points, tasks sharing a unit −19, sharing none −0.7, random −3.5.
  - Task names on every bar and matrix row instead of family brackets; coloured unit dots on bars, rows and columns;
    a functional-unit legend.
  - Grey dot = the pair shares no unit; summary = sharing / none / random / AUC.
  - Unit colours are CSS variables `--u-<unit>` (light + dark).
  - Code: `build_figs.py lesion` (`lesion_data(front="l1", ...)`: groups rebuilt as in front_all, top 10 E by the
    checkpoint task variance; one 64-trial simulation for the traces); `lesion_anim.js` (viewBox 1240 × 485).
  - The L2 path is kept as `front="l2"`.
- **Slide 43 rewritten:** "Lesions across the front: does the damage follow the shared units?" with
  `lesion_units_l1{,_dark}.svg` (`results/scripts/figures/lesion_units_front_map.py`, CMC_FRONT=l1). Panels:
  - AUC map;
  - on map and off map (same 0-20 point scale);
  - loss against the number of shared units, control vs front thirds of synaptic cost.
- `lesion_fam_l1.svg` stays in assets, unused.
- Slide 45 lost its reference to the old slide 43.
- **Not yet changed:** slides 45-46 still say "families"; their numbers (task-picked vs weight-matched) do not depend
  on families.

### 18.22 Lesion slides rebuilt; what each budget does (2026-12-10 to 12-11, Windows)

**Words.** "Lesion" = mean-clamping (rates held at the intact network's trial average per time step), never silencing.
**Specific loss = top 10 − random 10:** loss on a tested task with a task's top 10 E (by task variance) clamped,
minus the mean loss on that task with 20 random groups of 10. Used everywhere instead of "beyond random"; defined
once in the slide-44 title.

**Deck (54 slides; lesion part = slides 42-46):**
- **42 explainer** (`lesion_anim.js`):
  - Matrix bigger (cs 16.6), task names under the columns, unit dots on the columns.
  - Shared-unit marks: × = none; frames 1 / 2 / 3+ px = 1 / 2 / 3+ shared units.
  - Random-groups mini-matrix, summary text and cite-line removed; a unit legend and a frame key on the right.
- **43 matrices across the front, absolute loss** and **44 the same with specific loss** (`lesion_front_anim.js`,
  `data-kind="specific"`):
  - Same marks as 42; hover map on the left.
  - Specific matrices use a diverging scale: red = more loss than random, blue (`--gain`, new CSS pair) = less.
  - Data `assets/lesion_front_data.js` from `build_figs.py lesion_front_data()`: per point, `Es` / `Is` plus `S` /
    units.
- **45 "more shared units, more damage"** (`results/scripts/figures/lesion_units_col_front_map.py` →
  `lesion_unitscol_l1{,_dark}.svg`, `results/cache/front_all_l1/lesion_units_col.csv`):
  - Four front maps of the specific loss on tasks sharing 0 / 1 / 2 / 3+ units with the clamped task.
  - Computed within each tested column, so how fragile a tested task is cancels.
  - Median 1.3 → 6.8 → 9.5 → 12.5 points (control 2.1 → 7.0). 0 < 1 < 2 at every front point.
- **46 "what each budget does"** (`results/scripts/figures/lesion_costs_front.py` → `lesion_costs_l1{,_dark}.svg`):
  - Both panels show two series:
    - orange (`--les`) = specific loss on the task itself;
    - grey = random-group loss (any 10 E, no subtraction).
  - Both are means over the 20 tasks. Left panel against rate cost, right panel against synaptic cost. Same y scale,
    least-squares line per series with Pearson r and p (69 front points).

    | Series | Rate cost | Synaptic cost |
    |---|---|---|
    | Specific | r −0.67 | r −0.51 |
    | Random | r −0.31 (p 0.01) | r −0.86 |

  - Take: the rate budget mostly raises specific loss: a task's own top 10 matter more (16 → 28 points). The synaptic
    budget mostly raises random loss: any 10 matter more (2 → 17 points), so the network loses its backup.
- **Cut:**
  - old slide 43 (AUC / on / off maps, `lesion_units_l1.svg`, kept in assets);
  - the weight-matched slide;
  - the family blocks and family colour bar of the old slide 44.

**Checks behind it** (scratch only, numbers here):
- **Own task:**
  - The own task is the row max in only 23% of rows. Clamping DM 1's group hurts Dly DM 1/2 more than DM 1.
  - Cause: tested tasks differ in fragility (random-group loss: Go 0, DM 4, Dly DM 11, Ctx Dly DM 13, DMS 9 points).
  - Within a column, the own group ranks 0.82 (front median).
  - Training is balanced (equal trials per task, per-trial loss normalisation), so it is not under-training.
- **"Share of the spill-over on tasks sharing a unit" (78 → 87% with more synapses) is an artifact.**
  - It counted only losses (max(B, 0)). Few-synapse networks swing both ways on unrelated tasks.
  - Random-group SD is 9.6 points in the fewest-synapse third vs 1.5 in the most-synapse third.
  - Unclipped: 93% vs 92%, no trend. Unrelated pairs > 2 SD above random: 9% vs 11%.
  - Dropped from the slide; still printed by `lesion_costs_front.py` (`on_share`).
- **Specific loss on tasks sharing no unit:** ≈ 0 everywhere (median 1.3, control 1.4; 2.5 → 1.3 from fewest to most
  synapses).
- **Absolute loss mixes in fragility:**
  - On tasks sharing no unit, absolute loss is 14.5 vs 1.9 (fewest vs most synapse third), but about 70% of it is the
    random part.
  - 0 vs 1 unit sets test different tasks (sturdy Go / Anti / RT / DM vs fragile delay tasks).
  - Hence specific + random, not absolute + random: absolute = specific + random, so absolute vs random would share
    the random part by construction.

### 18.23 Open: talk again 2026-12-12

- **Slide 46 fit lines.** Random vs synaptic cost is not linear: flat ≈ 2 points above log syn ≈ −2, steep below. The
  straight grey line leaves the axes below 0 near −1.6. Options: fit on log loss, or end the line at 0.
- **Slide 46 claim strength.** The split is "mostly", not clean:
  - specific also rises with fewer synapses (19 → 31 in the lower-rate half);
  - random rises with lower rate where synapses are scarce (5 → 13).
- **Small layout bug:** the cite-line on slides 45-46 loses its first letter on the left; on 46 it runs past the
  right edge.
- **Deferred lesion work:**
  - a summarised lesion result;
  - cheap checks: two-way decomposition, group overlap, direction / asymmetry, NMF, robustness (spawned session).
- **After the lesions:** the rate side, IDEAS.md §D R1-R7, plus second-order rate effects.
- **Big L1 front:** Filippo's run is due Monday 2026-12-14. Rerun the lesion scripts on it (`CMC_FRONT=l1`, after
  `front_all.py` part lesion on LRZ). Final talk Thursday 2026-12-17.

### 18.24 Optimised lesion masks: a minimal necessary group per task (amygdala, run 2026-12-11; scp'd 2026-12-14)

Full write-up: `results/cache/front_all_l1/lesion_masks_REPORT.md` (method, the 5 pilots, numbers, limits). Script
`results/scripts/compute/lesion_masks.py`. Per network: `results/cache/front_all_l1/l1front/<point>_s<seed>_masks.npz` (17).
Also `lesion_masks_summary.txt` and `lesion_masks_log/` (logs, `analysis/` family re-scoring + E/I scripts,
`cluster_extras/` with the brief, pilots and driver).

- **What it is.** Per task: learned mean-clamp gates on the active neurons (network frozen) find the smallest group
  that breaks the task (loses ≥ half of its intact-minus-chance margin) and keeps the other 19 within 5 points.
  Binarised and re-tested with hard clamps on the held-out `eval_seeds` trials; controls = random sets (same size and
  E/I mix) and the top-k single-lesion neurons. 17 networks: seed 0 of control, f19, f63, f10, f60, f46, f35, f25,
  f42; seeds 1-2 of control, f19, f63, f10. CPU only, 3 h.
- **Method change against the brief:** gates start half-clamped (keep 0.5), objective = smooth accuracy. From keep
  0.95 the optimiser finds nothing: in the intact network no single neuron matters (redundancy), so no gradient.
- **Results (supported):**
  - Task-private groups are rare: 6 of 340 network-tasks (1.8%); 8-13% if own-family damage is allowed.
  - Damage is organised by task family, but weakly: own / other family ≈ 1.4-2.9 at 16 neurons, in all 17 networks;
    mostly Dly DM and Matching.
  - Specific damage needs large groups (median 26-62 neurons, many at the 64 cap); single-lesion top-k sets do more
    on-target but much more off-target damage.
  - Single-lesion rankings are I-enriched (31-43% I vs 20-25% active) and hurt all tasks; task-specific groups are
    almost all E (0-15% I). Not in f10.
  - f10 (both tight) differs: 16 neurons cost 52% of the margin (13-23% elsewhere), unspecific; fits "wiring removes
    redundancy" (slide 42).
- **Suggestive only:** f63 (tight rate) more family-specific than f19 (tight wiring), 2.5 vs 1.6, 3 seeds, one size.
- **Not supported:** that private groups don't exist (one optimiser, 64 cap); trends along the loose-rate wiring
  axis (1 seed); the overlap / "shared hub" numbers (no size-matched null); f60 being most modular (retracted).
- **Open:** a rerun with family targets (break family F, protect the other 4; ~1.5-2 h CPU) is the proper test of
  family modules.
- The scp bundle (`lesion_masks_bundle.tar.gz`) was checked against the unpacked files and deleted 2026-12-15.

### 18.25 Filippo's L1 front (lab cluster, pulled 2026-12-15); slides 13, 15, 16 now show his search

- **What came.** Share `/scratch/ga48kuh/canonical_mc_share_2026-12-14` (code unchanged since `0f62e1f`), rsync'd into
  `runs/` (untracked, never `git add runs/`; all 374 checksums OK, share files then deleted). His notes, with the new
  section 7 on the L1 runs: `docs/LAB_CLUSTER_RUNS_filippo.md`. Same settings as the LRZ L1 front (`--rate-kind l1`,
  rate = mean |r|, L1 wiring with projection, 150k steps, fanin, g = 1, batched).
  - `runs/moo/dale_all_nsga3_budget_p48g6_150k_fanin_yang_ratel1`: the search, pop 48 x 6 generations, 288 networks,
    metrics only. 229 feasible, 66 on the front, best worst-task accuracy 0.995. Rate box 0.004-0.5 (from the pilot),
    wiring box 0.0015-0.06.
  - `runs/moo_zoom/dale_all_front66_ratel1_fanin_150k_yang_seeds0to4`: the 66 front points x seeds 0-4, 330 networks
    (3.3 GB), all 66 points of a seed in one batch (`--batch-pop 66`). 275/330 feasible. Ignore `runs.csv.appended`.
  - `runs/moo_zoom/pilot_l1_rate_150k_yang`: 24 networks, seed 0; 12 rate budgets 0.001-0.5 x wiring 0.03 / 0.004. Set
    the search's rate box: nothing feasible below a budget of ~0.01 (loose wiring) / 0.03 (tight).
  - `runs/moo_zoom/probe_l1_lowwiring_150k_yang`: 12 networks, seed 0, wiring budgets 0.0008-0.0015 x rate 0.04 /
    0.08 / 0.16. Only 2 feasible (wiring 0.00125 at rate 0.04: 0.65; 0.0015 at 0.08: 0.73); none at 0.001 or below. The
    front ends at the box's lower edge. Not part of the front.
- **Comparison with the LRZ L1 front** (`dale_all_l1front_fanin_150k_yang_3seed`, 69 points + control x 3 seeds):
  - Same front. Same region of the rate x synaptic plane (median distance to the nearest point of the other front
    0.08 log10); accuracy at matched cost differs by +0.005 (median). Same L shape from above: rate wall at a mean rate
    of ~0.014, synaptic floor at ~0.0018. Among feasible networks synaptic cost matters more than rate (standardised
    +0.66 vs +0.41; LRZ +0.71 vs +0.33). DMS No-Go is the worst task in ~60% of networks in both.
  - Differences: Filippo's seeds disagree ~2.5x more (median seed sd of worst-task accuracy 0.068 vs 0.026; 42 points
    feasible in every seed, 20 mixed, 4 in none vs LRZ 57 / 13 / 0). His points sit more on the edges (rate wall at
    dense synapses, the floor), which is most of it; one batch of 66 sharing one trial stream (LRZ: 15) may add to it
    (not tested). Median worst-task accuracy 0.916 vs 0.941; feasible 83% vs 91%. Seed-mean hypervolume 0.49 vs 0.55
    (pooled: 47 of the 79 non-dominated points are LRZ's). His points correlate rate vs synaptic cost (rho -0.43;
    LRZ ~0). Verdict: a replication with 5 seeds, not a better front.
  - Figure (workstation only): `results/front/front_l1_fil_vs_lrz.png` (top: the two searches; bottom: retrained points,
    colour = seed-mean accuracy, size = seed sd).
- **Deck (2026-12-15).** Slides 13 (NSGA-III animation), 15 (rotating front) and 16 (top view) now show Filippo's search:
  `fig_front_l1.load_l1("fil")` (default `"lrz"` unchanged, so `main` / `zoom` and everything else still use the LRZ
  searches); `build_figs.py`: `NSGA_RUN["l1"]` = his search (pymoo replay exact with PYTHONHASHSEED=0; front per
  generation 25, 39, 50, 62, 66, 66), `front_data` uses `load_l1("fil")`. `front_l1_top.svg` + `_dark` rebuilt. Text:
  48 parents, "6 generations of 48 networks (288)", 229 / 66, wall at ~0.014 (6 of 28 networks below it feasible;
  LRZ 0.016). Every later front slide (maps, lesions, motifs, like-to-like, seeds slide) still uses the LRZ networks.

### 18.26 k50 component lesions across the L1 front (amygdala run 2026-12-14, commit 4a31f6d); new slide 37 (2026-12-15)

- **Question.** Do the budgets change *which* computations get their own neurons, or only *how many* carry each?
- **Measurement.** Per network and computation C (memory, anti, decision, no-go, match, context, modality = ring-1
  tasks vs their ring-2 twins, integration; task tags = `DESIGN` in `lesion_masks_log/analysis/nmf_components.py`):
  k50(C) = the smallest group of active neurons whose joint mean-clamp removes ≥ 50% of the margin (intact − all
  clamped), averaged over the tasks that need C, while every other task loses ≤ 5 points. None up to all active
  neurons: not separable. Tasks with margin < 0.1 are left out.
  - Groups: one keep gate per active neuron (start 0.5, sigmoid annealed 1 → 100, 200 Adam steps, lr 0.1, network
    frozen, 32 noise-free trials per task), objective = break the "with" tasks + hinge on "without" drops > 2 points +
    λ × clamped count, λ ∈ {0.0005, 0.008, 0.03}. Neurons ranked by gate, top k hard-clamped on held-out trials
    (10 × 64), k = 1..16, then coarser to all active; k50 = min over λ.
  - Controls at k50: 20 random same-E/I sets; top-k by single-lesion damage. Null check (nothing clamped flips 0
    trials) passed everywhere.
  - Networks: the LRZ `l1front` (not Filippo's front66): seed 0 of all 70 points + seeds 1-2 of 9 core points (88).
    2 A40s, 281-447 s per network. Outcomes A-D and the fits were fixed before the data (`masks2/PROMPT.md`).
- **Files.** `results/scripts/compute/lesion_components_k50.py` (+ `_summary.py`, `_explore.py`);
  `results/cache/front_all_l1/l1front/<point>_s<seed>_components.npz` (88 + 4 pilot);
  `results/cache/front_all_l1/lesion_components_summary.txt`; `lesion_masks_REPORT.md` section 10;
  `lesion_components_log/` (README, DONE, decision log, launcher). `lesion_components.py` (older, cached shared-unit
  scoring) is a different script.
- **Results (outcome B).**
  - **Memory** separable at 64/69 budgeted points; lost only at the 5 tightest synaptic budgets (≤ 0.0029), 3 of which
    fail a task (feasible-only fit just touches 0: weak). Size is the robust part: median k50 12; ~3× more neurons per
    10× looser rate budget (b_rate +0.48 [0.34, 0.64]) and ~1.8× per 10× looser synaptic budget (+0.27 [0.10, 0.45]);
    5-9 neurons at tight rate (f63 7/6/7) vs 24-56 at loose rate (f46 28/56/48). Seed SD of log k50 0.105 vs front
    spread 0.30; separability agrees across seeds at 8/9 core points. Control 36/24/32.
  - **Anti** 26/69, more often with looser wiring, but **not reproducible**: 3 seeds agree at 2/9 core points; seed
    noise ≈ front spread. Do not claim.
  - **Match** 10/69 (more often at tight wiring), **no-go** 12/69, small groups (median 8.5, 9).
  - **Decision, context, modality, integration: separable in 0 of 88 networks.** They can be broken (decision with
    ~15 neurons) but only by breaking other tasks too (median 44 points off-target).
  - Controls: memory groups 0.52 on-target vs 0.25 for random same-E/I sets; single-lesion top-k 0.76 but breaks other
    tasks (max off-target 0.49). Anti and match groups almost all E (I 0.02, 0.09 vs 0.21 active); memory groups have
    the usual E/I mix (I 0.25).
- **Deck: new slide 37 "The smallest group that breaks one computation: k50"**, first slide after the Lesions divider
  (old 37-57 are now 38-58). Animation `k50_anim.js` + `assets/k50_data.js` (`build_figs.py k50`), 4 steps on f63 seed
  0: (1) memory's 11 tasks vs the other 9; (2) clamp the optimiser's neurons one by one, bars = share of each task's
  margin lost, two gauges = the two conditions, stops at k50 = 7 (2 E, 5 I); (3) decision (the λ that reaches half the
  margin first, k up to 18): another task loses > 5 points from k = 3, at 18 the decision tasks have lost half and the
  others 40 points: not separable; (4) across the front: separable count per computation and median k50. Details in
  the speaker notes. Checked in light and dark.

### 18.27 To explore after the final talk: meeting feedback (2026-12-29, Ubuntu)

From the meeting notes after the 2026-12-17 talk. Slide numbers are the talk deck's; titles given where they moved.
Status: all open. Settings for reference (front66 `summary.json`): W_in, W_rec and W_out all trained (`freeze` empty),
`sigma_rec` 0.05 in training, evaluation noise-free (`eval_noise_level` 0, no input noise).

**Main (from the meeting)**
1. **I->I motifs, especially I triplets** (slide 29, motifs): count I-I-I motifs against the degree-preserving null
   (as part `motifs9d`); what does I->I connectivity do for the tasks? New counts on the existing networks.
2. **Input/output vs recurrent weights**: how much do W_in and W_out change in training compared with W_rec, and what
   does the recurrent part contribute to the computation? Initial weights rebuilt from the seed (`front_all._init_model`,
   already used by part `hebb` for W_rec).
3. **Noise and the clamp mean** (slide 13, the network): say on the slide that the networks get noise (check in the code
   which: recurrent, input, both); the mean we clamp to is a mean over trials and time, not a constant within one trial.
   Does Driscoll et al. 2024 use noise?
4. **What the clamp averages over** (slide 40, "Clamping a task's top neurons"): over different conditions of one task
   (different stimuli = different computations) or over repeats of one condition with different noise? Pin down from
   the code, then state it on the slide.
5. **Why decision / context / modality / integration are not separable when memory is** (slide 43, smallest group):
   because of the recurrent network, or are they carried by W_in / W_out? Linked to 2.
6. **Overlap between the groups of separable computations across the budgets** (slide 49, "Do computational groups
   overlap in neurons?"): how big, and do the rate and synaptic budgets change it differently? Not done in previous
   work. Extends the k50 overlap maps.

**Future**
7. **A decorrelation cost as a third budget** (Barlow Twins style; check the method in the Welch Labs video). New training.
8. **Motif clamping**: clamp a motif's neurons to their mean (cutting connections creates new motifs), see which tasks
   break.
9. **Separability via task overlap**: across tasks and their periods, which neurons are active in the same way? An
   alternative to the current method (which may be more accurate already).

**Less important (maybe unnecessary)**
10. **Autapses** (slide 13): train with self-connections to link to Khona & Fiete; do recurrent E-E motifs go, what
    happens to memory neurons? New training.
11. **A sturdier choice of the number of clusters** than the silhouette score (clustering slide).
12. **Penalty vs hard budget** (slide 15, Matt): a weight penalty does not guarantee staying under a wiring budget, so we
    project onto the L1 ball. Wording only. (The note ends "therefore we should regularise the weights": probably a
    slip; check with the user.)
13. **Train on the Khona & Fiete task set** (Filippo can run it).
14. **Weight initialisation** (Matt, Joey): how are the networks initialised, and does it affect training success and
    modularity? Julijana unsure (none of the cited papers test it). Decide first.

### 18.28 I triplets and weight change from init: parts `imotifs`, `wchange` (2026-12-29, Ubuntu; §18.27 items 1-2)

Run locally on front66 + the L1 control (333 networks, `CMC_FRONT=f66 ... --parts imotifs,wchange --jobs 7`, ~4 min;
set `OMP_NUM_THREADS=1` etc., else numpy's BLAS threads oversubscribe the workers). Definitions in the `front_all.py`
docstring. Numbers: network medians per third of log synaptic cost (sparse / mid / dense), control in brackets,
Spearman over the 330 front networks. `--aggregate --no-figs` only added columns (all old values identical).

**I triplets (item 1), counted, vs the degree-preserving null (only networks with >= 5 observed and expected):**
- I<->I reciprocal pairs over-represented: 2.2x mid, 1.2x dense (1.0); 89% of networks p < 0.05 above.
- Closed I triangles under-represented: I cycle 0.63x mid (1.0), I feedforward triangle 0.43 / 0.62 / 0.97x; 83-92% of
  networks p < 0.05 below. More so with fewer synapses (rho syn +0.9), a little with lower rate (rho rate -0.4).
- Clustered I triads 1.1-1.2x (52% above), but they contain a reciprocal pair, so likely just the reciprocity.
- So the I->I network is built from reciprocal pairs and avoids closed triangles (unlike E, where triangles and cycles are
  over-represented, §18.20). Weighted ratios point the same way.
- Coverage: sparse third has a median of 12 I->I synapses and 24 active I; counted ratios are measurable there in few
  networks (166-188 of 330 networks pass the >= 5 cut).

**Weight change from init (item 2); r = Pearson with the initial matrix (scale-free), nratio = ||W|| / ||W0||:**
- Init rebuild exact (max diff 0 for W_in, W_rec, W_out).
- All three matrices are rewritten, not fine-tuned: W_in r 0.13 / 0.16 / 0.18 (0.24), W_out 0.12-0.14 (0.16).
- W_rec: in the control it keeps much of its random initial pattern (r 0.64), on the front far less: 0.12 / 0.24 /
  0.36 (rho syn +0.93). With a synaptic budget the recurrent weights are learned structure, not the initial random matrix.
- Which synapses survive is set by the initial weight: AUC (initial weight, kept vs pruned) 0.97 / 0.92 / 0.86 (0.94).
  How strong a survivor ends up is not: r over kept synapses 0.03 / 0.06 / 0.22 (0.54).
- The rate budget acts on the input and output weights: lower rate -> smaller W_in (nratio 2.1-3.0, rho rate +0.93) and
  a much larger readout (W_out 16-18x its initial norm vs 3.8x in the control, rho rate -0.77), i.e. the readout scales
  up to read sparse, low rates. The rule inputs are the least like their initial values (r 0.07-0.10).

### 18.29 Where the computation lives: W_in / W_rec / W_out, and the memory group (2026-12-29, Ubuntu)

**Main message: with W_in and W_out trainable, part of the computation (and part of the rate saving) sits in them,
not only in W_rec.** Memory is the computation that lives in the recurrent weights; decision / context / integration
are split between the input route and W_rec; Go / RT Go / Anti / RT Anti barely need learned recurrence. All tests below
are on a few networks (one seed per point) unless stated; noise-free evaluation trials as part lesion.

Networks ("4 corners"): unconstrained = l1front/control s0; synaptic budget = front66 g0_41 s0 (high rate, sparse
synapses); rate budget = g0_14 s3 (low rate, dense synapses); both = g4_06 s0. Initial weights rebuilt exactly
(`front_all._init_model`). Scripts `weight_swap4.py`, `weight_reset_rule4.py` (run from a scratch copy that was
later wiped; the repo files are those scripts with output paths changed, not rerun since; outputs go to
`results/cache/front_all_f66/weight_tests/` when rerun). Training settings: W_in, W_rec, W_out all trained, recurrent
noise sigma_rec 0.05 in training, evaluation noise-free.

**1. Swap test** (one trained matrix put back to its initial value, the other two trained; tasks >= 0.6 of 20,
unconstrained / synaptic / rate / both): W_in reset 0 / 0 / 0 / 0; W_out reset 4 / 0 / 0 / 0; W_rec reset 4 / 4 / 4 / 4,
always Go, RT Go, Anti, RT Anti (0.97-1.0). Same with the initial pattern rescaled to the trained norm ("@norm"), so not
a size effect. Matching tasks at ~0.5 = chance (binary), not counted.

**2. Partial reset W = W0 + a (W - W0)** (smallest a with accuracy >= 0.6; unconstrained / synaptic / rate / both):

| task | W_rec | W_in | W_out |
|---|---|---|---|
| Go, RT Go, Anti, RT Anti | 0 everywhere | 0.3-0.6 | 0.0-0.2 |
| DM 1 / Ctx DM 1 / Multi DM (integration) | 0.3 / 0.7 / 0.2-0.3 / 0.5-0.6 | 0.3-0.7 | 0.1-0.2 |
| Dly DM 1 / Multi Dly DM / Matching | 0.6 / 0.9 / 0.7 / 0.8-0.9 | 0.4-0.8 | 0.1-0.2 |

- Memory tasks need almost all of the learned W_rec, most strictly with sparse synapses (only a >= 0.9 works).
- Integration (Multi DM) behaves exactly like DM / Ctx DM; with a delay (Multi Dly DM) like the memory tasks. Consistent
  with k50: integration separable in 0 of 275 networks. Not a computation of its own; it runs on the decision machinery.
- The readout needs only 10-20% of its learned change (mostly a matter of size). In the rate-budget network the readout
  reads nothing at a = 0 and everything from a = 0.2.

**3. Task similarity from W_in's rule rows** (Pearson over neurons of two tasks' rule-input weights; init |r| ~0.05):
- DM 1, DM 2, Ctx DM 1/2, Multi DM form one block in every network (a shared decision input route); Ctx Dly DM 1/2 +
  Multi Dly DM a second; Go/RT Go and Anti/RT Anti merge under budgets.
- Memory tasks get no shared input route: memory-memory pairs r 0.02-0.27 vs non-memory pairs 0.21-0.44.
- Reading: the mixing of decision / context / modality starts at the input (fits their non-separability, meeting item 5);
  memory's separability comes from the recurrent network. Agreement with the task-unit table only moderate (Spearman
  +0.20 to +0.32). Budgets shift the whole matrix positive (a shared component under the rate budget).

**4. The rate budget is partly met by rescaling W_in and W_out** (from part `wchange`, 18.28; the loophole predicted in
docs/MOO_BUDGETS.md 6.1): lower rate -> smaller W_in (rho +0.93) and a 16-18x larger readout (control 3.8x, rho -0.77).
Part of every rate-side result may be this rescaling, not computation.

**5. Initialisation picks the candidate synapses** (part `wchange`; docs/MOO_BUDGETS.md 6.2): kept vs pruned by initial
weight AUC 0.97 sparse / 0.86 dense; the survivors' final strength is unrelated to their initial one (r 0.03-0.22).

**6. Memory group's motifs** (`memgroup_motifs.py`, subagent; all 298 networks with a separable memory or anti group,
E members only, >= 3 E members: 261 memory, 163 anti; degree-preserving null 100 samples, group fixed; instances split
by the number of members; controls 50 random and 50 degree-matched sets; report `front_all_f66/memgroup_motifs/report.txt`):
- Partly yes. Memory neurons sit in more over-represented E-E motifs than their degree explains: motifs touching the
  group beat degree-matched sets in 65-79% of networks (counted), 82-98% (weighted); touching ratio e.g. clustered triad
  1.56 vs 1.34 degree-matched (population medians, networks with >= 20 touching instances).
- Specific to memory: anti groups beat degree-matched sets in only 5-11% (depleted of motifs). Memory and anti groups
  barely overlap (0.2 shared E neurons).
- But not "motifs exist because of memory": instances with no memory neuron show nearly the full excess (1.27 vs 1.31);
  memory carries 20-40% of the excess. Memory E neurons are in-degree hubs (1.28x inputs, out-degree 1.03x);
  connections among them are at null level (0.99): the enrichment is memory neuron + non-members, not a clique.
- Strongest at intermediate wiring cost; ~chance in the densest third; too few instances in the sparsest third
  (g0_41, g4_06 have 0-20 instances in total).

**7. Reset only the memory group's recurrent synapses** (`memgroup_reset.py`, subagent; 5 networks; group = k50
memory group; controls 10 random E/I-matched sets and 3 weight-matched sets; `front_all_f66/memgroup_reset/`):

| network (k50 E/I) | trained mem / other | group in+out reset (a = 0) | random mean [min] | weight-matched | whole W_rec reset |
|---|---|---|---|---|---|
| g3_35 s0 (5/4) | .99 / 1.00 | **.71 / 1.00** | .93 [.83] / 1.00 | .93 / 1.00 | .30 / .55 |
| g0_14 s4, rate (4/5) | 1.00 / 1.00 | **.64 / .99** | .88 [.80] / 1.00 | .90 / 1.00 | .30 / .54 |
| g4_06 s0, both (7/1) | .97 / 1.00 | **.47 / .91** | .72 [.48] / .86 | .69 / .84 | .32 / .33 |
| g0_41 s2, synaptic (9/1) | .93 / .99 | .51 / .90 | .50 [.38] / .63 | .45 / .66 | .28 / .20 |
| control s1 (10/14) | 1.00 / 1.00 | .74 / .99 | .70 [.63] / .95 | .72 / .97 | .25 / .46 |

- In 3 of 5 networks (budget-constrained, W_rec dense enough) the memory group's learned synapses carry memory-specific
  function: below the worst random set on memory tasks, other tasks spared; size and total weight do not explain it.
- Inputs to and outputs from the group both matter (g3_35: in .79, out .72 vs random .95 / .94); synapses among group
  members almost nothing (only k^2 entries). Resetting only the kept synapses gives the same: learned values, not
  re-added connections. Graded in a.
- Not in the control (memory distributed) or the sparsest network (any 10 of 69 active neurons hit everything).
- Only part of the memory computation: the group reset takes memory to .47-.74, not to the ~.3 of a whole-W_rec reset.

**Also learned today (meeting items 3-4):** the clamp value of part lesion (`lesion_taskgroups.lesion_changes`) is, per
time step, the mean rate over the evaluation batch of the same task (different stimulus conditions, noise-free
trials), not over noise repeats; evaluation is noise-free, training has recurrent noise.

**Decided / open (not started):**
- **The question.** "Where does each computation live" is answered above, but the project question is whether cortex-like
  motifs and modules emerge in the recurrent circuit. With trainable W_in / W_out part of the computation and of the rate
  saving sits outside W_rec, so the recurrent analyses see only part of it. Next (cluster, later): **train with W_in and
  W_out frozen** (at least W_out frozen, `--freeze w_out --w-out-init fanin`, which closes the rescaling loophole):
  (1) unconstrained network first, check all 20 tasks are learned and how many steps it needs; (2) three rays (rate,
  synaptic, both) x ~8 budgets x 2-3 seeds, batched, to find the cliffs (earlier ray runs exist: `dale_all_rays3_5seed`,
  `rateray`, `wiringray`); (3) then a front. Expected: the rate wall moves to higher rates (a fixed readout cannot
  amplify low rates); how far it moves measures how much of the rate effect was rescaling. Add `--budget-ramp` (init).
- **Initialisation (meeting item 14):** no big sweep. Two weights-only checks: overlap of the kept synapses with the
  strongest-k initial synapses (same k); motifs of the network pruned by initial weight against the same null
  (ratio ~1 while trained networks show 2-8x = motifs are learned). Plus `--budget-ramp` in the frozen pilot.
- Whole-front versions of the swap / partial reset / rule similarity: not worth it now (4 networks are clear; at most
  2-3 seeds per corner for a slide).

### 18.30 Freezing W_in / W_out: laptop pilots and the new scale flags (2026-12-30, laptop)

Question (§18.29 "decided"): what to freeze, and at what size, so the computation has to sit in W_rec. Two pilots,
core5, unconstrained, seed 0, `w_out_init fanin`, single-network training, current battery; scripts and logs in a
laptop scratch dir (not kept). One seed and 3-4k steps only: differences of ~0.1 are within seed noise.

| run | W_in | W_out | Go | Anti | DM 1 | Ctx DM 1 | DMS | min | mean rate |
|---|---|---|---|---|---|---|---|---|---|
| A (4k) | trained | trained | 1.00 | 1.00 | 1.00 | .99 | .93 | .93 | 0.47 |
| B (4k) | trained | frozen x1 | 1.00 | 1.00 | 1.00 | .95 | .84 | .84 | 1.92 |
| C (4k) | frozen x1 | frozen x1 | .80 | .07 | .34 | .40 | .35 | .07 | 1.28 |
| D (4k) | frozen x2 | frozen x1 | 1.00 | .78 | .83 | .67 | .55 | .55 | 1.81 |
| F1 (3k) | frozen x3 | frozen x1 | 1.00 | 1.00 | .89 | .70 | .50 | .50 | 2.26 |
| F2 (3k) | frozen x3 | frozen x4 | 1.00 | 1.00 | .95 | .86 | .62 | .62 | 0.87 |
| F3 (3k) | frozen x1 | frozen x4 | 1.00 | 1.00 | .94 | .81 | .53 | .53 | 0.62 |
| F4 (3k) | frozen, fix x2 / rings x2 / rules x5 | frozen x4 | 1.00 | 1.00 | .91 | .80 | .50 | .50 | 0.84 |
| F5 (3k) | frozen pattern, trainable per-row gain (init 3) | frozen x4 | 1.00 | 1.00 | .96 | .87 | .62 | .62 | 0.86 |
| F6 (3k) | trained | frozen x4 | 1.00 | 1.00 | 1.00 | .97 | .81 | .81 | 0.56 |

- A frozen readout at the plain fanin size forces high rates (B 4x A; the trained readout grows 2.4x on core5, 3.8x
  in the 20-task unconstrained networks). x4 brings the rate back down; it is a fixed size, so the rescaling loophole
  (docs/MOO_BUDGETS.md 6.1) stays closed.
- Both frozen at the default sizes fails on everything but Go; W_in x3 + W_out x4 learns. The rule inputs are not the
  problem (F4 no better); learned per-row input gains stay near 3 and add nothing (F5 = F2).
- DMS is the limit with both frozen (.62 vs .81 with trained W_in) and was rising slowly; whether it catches up with
  150k steps on 20 tasks is open.
- New flags `--w-in-scale`, `--w-out-scale` (DaleRNN, both CLIs, saved in model_kwargs; 1.0 bit-identical,
  tests/test_init_scale.py).
- Plan for the cluster: unconstrained 20 tasks, 150k, 2 seeds: (main) `--freeze w_in,w_out --w-out-init fanin
  --w-in-scale 3 --w-out-scale 4`, (reference) `--freeze w_out --w-out-init fanin --w-out-scale 4`; then three rays
  (rate, synaptic, both) and a front with the design that learns all 20 tasks.
