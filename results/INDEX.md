# Analysis index

One row per analysis: which script computes it (needs network weights), where the result is cached, which script
draws it (caches only), which deck assets it writes and on which slides they are. Paths: compute scripts in
`results/scripts/compute/`, figure scripts in `results/scripts/figures/`, caches in `results/cache/`, assets in
`presentation/html/assets/`, deck data files by `presentation/html/build_figs.py <name>` (shown as `build_figs <name>`).
`{f66}` = run with `CMC_FRONT=f66` (front66, cache `front_all_f66/`, assets `*_f66.*`); `{l1}` = `CMC_FRONT=l1`
(L1 front, `front_all_l1/`). Every SVG has a `_dark` twin, made by rerunning the figure script with `CMC_THEME=dark`.
Slide titles are the `##` headings of `presentation/html/slides.qmd`; "App." = appendix.

Drafted automatically on 2026-12-18 (script outputs matched against the asset names, assets against `slides.qmd`),
then checked by hand. When you add an analysis, add its row.

## The deck, in slide order

| Analysis | Compute | Cache | Figure / data | Deck assets | Slides |
|---|---|---|---|---|---|
| Title, logos | – | – | `fig_title_net.py`, `logo_tum_lmu.py`, `logo_trace.py` (GSN); animation `title_anim.js` | `title_net.svg`, `logo_{lmu,gsn,tum}.svg` | title, Thank you |
| Question sketches | – | – | hand-made: `presentation/html/sources/fig1_intro_question.pdf` -> `build_assets.py`; `fig_motifs_question` exported from Figma (docs/HANDOFF.md 18.19) | `fig1_intro_question.svg`, `fig_motifs_question.svg` | One network trained on multiple tasks; What network motifs emerge |
| Literature figures | – | – | `presentation/html/sources/*_crops.tex` (pdflatex, needs `papers/*.pdf`) -> `build_assets.py` | `yang2019_crops_p{1,2}.png`, `song2016_crops.svg`, `driscoll2024_crops_p{1,2}.png`, `fakhar2026_crops.png` | Yang et al. 2019; Song, Yang & Wang 2016; Driscoll, Shenoy & Sussillo 2024; Real neurons pay for activity and for synapses |
| Task battery, trial simulator | `build_figs trials` (simulates the example networks) | – | `task_demo_anim.js`, `trial_sim.js` | `trial_data.js` | The 20 tasks; The tasks in action; The setup |
| Objectives and budgets | – | – | `budget_anim.js` (schematic) | – | The network has 3 objectives while training; Costs are capped by budgets |
| NSGA-III search | `build_figs nsga` (pymoo replay; `PYTHONHASHSEED=0`) | `runs/moo/dale_all_nsga3_budget_p48g6_150k_fanin_yang_ratel1/runs.csv` | `nsga_anim.js`, `plot3d.js` | `nsga_data.js` | Mapping the front: NSGA-III |
| The front (3D) | `build_figs front` | run tables of the searches | `front_anim.js` | `front_data.js` | The front |
| front66: retrained front, top view | – | `runs/moo_zoom/dale_all_front66_.../runs.csv`, L1 front `runs.csv`, `runs/moo/..._l1_ms{1,2,3}` | `fig_front_l1.py` (`front66`, default) | `front66_top{,_s1,_s2}.svg`, `front_l1_top.svg`, `front_l1_seeds.svg` | Retraining the front: 5 seeds per point; App. The front, 3 seeds per point |
| Sparsity, activity, sanity maps | `front_all.py --parts weights,sparse,popsparse` {f66} | `front_all_f66/metrics_points.csv` | `basics_front_map.py` {f66} | `basics_sanity_f66.svg`, `basics_structure_activity_f66.svg` | Trends across the front: how to read the maps; ... synapses kept and neurons active |
| Rate and weight distributions | `dist_hist_front.py` {f66} | `front_all_f66/dist_hist.npz`, `dist_gini.npz` | `build_figs dist_front`; `dist_front_anim.js` | `dist_front_data_f66.js` | Trends across the front: rates and synaptic weights |
| E/I balance | `front_all.py --parts weights` {f66} | `front_all_f66/metrics_points.csv` | `basics_front_map.py` {f66} | `basics_ei_{w,rate,drive_e,drive,cbar}_f66.svg` | Trends across the front: inhibition vs excitation; App. Inhibition vs excitation: all five maps |
| ROC / AUC explainer | – | – | `roc_explain.js` (schematic) | – | Comparing two distributions: ROC and AUC |
| Fire together, wire together | `front_all.py --parts hebb` {f66}/{l1}; `hebb_hist_front.py` {f66} | `front_all_f66/hebb_hist.npz`, `metrics_points.csv`; full matrices `runs/hebb_mats/` (local) | `build_figs hebb_front` + `l2l_front_anim.js`; `hebb_front_map.py` {f66}; `hebb_origin_front.py`, `hebb_top1_front.py` {l1} | `hebb_front_data_f66.js`, `hebb_front_map_f66.svg`, `hebb_origin_l1.svg`, `hebb_top1_l1.svg` | Connected neurons and their firing across the front; App. Connected neurons fire together or against each other: all four types; App. Wired neurons co-fire: not shared input ...; App. ... strongest 1% vs all synapses |
| Motifs: pairs and inhibition (2-3 neurons) | `front_all.py --parts motifs9,motifs9d` {f66} | `front_all_f66/metrics.csv` | `motif9_front_map.py` {f66}; glyphs `motif_glyphs.js` | `motif9d_front_w_{ee_recip_y,ii_recip,ei_recip,lateral_y,ffi,disinh,loop_inh,shared_inh}_f66.svg`, `motif9d_front_map_all_f66.svg` | Connectivity motifs: 2 and 3 neurons; Motifs across the front: pairs and inhibition; App. Chance level: rewire the network ...; App. All motifs across the front: counted and weighted |
| I-only triplets (I cycle, I feedforward triangle, clustered I triad) | `front_all.py --parts imotifs` {f66} | `front_all_f66/front66/*_imotifs.json`, `metrics.csv` (`im_*`) | – (numbers in docs/HANDOFF.md 18.28) | – | – (not on a slide) |
| Dense E triads | `triads_dense.py` {f66} | `front_all_f66/triads_dense.csv` | `triads_front_map.py` {f66} | `triads_front_w_*_f66.svg`, `triads_front_c_*_f66.svg`, `triads_front_cbar_f66.svg` | Motifs across the front: 3 E neurons; App. E triads across the front: counted |
| Task variance explainer | `build_figs tv` (example network `g5_31` s0) | checkpoint task variance | `tv_anim.js` | `tv_data_f66.js` | Task variance |
| Shared task profiles (like-to-like) | `front_all.py --parts l2l,l2ltop` {f66}; `l2l_hist_front.py` {f66} | `front_all_f66/metrics_points.csv`, `l2l_hist.npz` | `l2l_front_map.py` {f66}; `build_figs l2l`, `build_figs l2l_front` + `l2l_anim.js`, `l2l_front_anim.js` | `l2l_front_{EE_y,EI,IE,II,cbar}_f66.svg`, `l2l_top1_front_map_f66.svg`, `l2l_data_f66.js`, `l2l_front_data_f66.js` | Do connected neurons share task profiles?; Shared task profiles across the front; App. ... histograms across the front; App. ... the strongest synapses only |
| Clustering on task variance | `front_all.py --parts tv` {f66}; `sil_fixed_n.py`, `neff_fixed_n.py` {f66}; `tv_ei_front_data.py`; `fig_tv_ei_inset.py` (one network) | `front_all_f66/metrics_points.csv`, `sil_fixed_n/`, `tv_ei_front.npz` | `silhouette_front_map.py`, `neff_front_map.py` {f66}; `sil_explain.js`, `tv_front_anim.js` | `silhouette_f66.svg`, `neff_f66.svg`, `neff_grid_f66.svg`, `tv_ei_inset_f66.svg`, `tv_ei_front_data_f66.js` | Clustering based on task variance across the front; App. Task-variance maps across the front; App. Groups at a fixed number of neurons |
| Clamping a task's top neurons (task-family clamping) | `front_all.py --parts lesion,lesionw` {f66} (`lesion_taskgroups.py` functions) | `front_all_f66/front66/*_lesion.json`, `metrics_points.csv` | `build_figs lesion`, `build_figs lesion_front` + `lesion_anim.js`, `lesion_front_anim.js`; `lesion_family_front_map.py --diff` / `--specific` {f66} | `lesion_data_f66.js`, `lesion_front_data_f66.js`, `lesion_diff_{E,I}_y_f66.svg`, `lesion_diff_cbar_{E,I}_f66.svg`, `lesion_spec_{E,I}_{same_y,other}_f66.svg`, `lesion_spec_cbar_{E,I}_f66.svg` | Clamping a task's top neurons, test all 20 tasks; Clamping damage stays in the family ...; App. Clamping matrices across the front; App. Specific clamping loss ... |
| Single-neuron clamping (fingerprints) | `lesion_fingerprint.py` {f66} | `front_all_f66/front66/*_fingerprint.npz` | `lesion_fingerprint_redundancy.py` {f66} | `lesion_fp_redundancy_f66.svg` | App. A synaptic budget removes redundancy ... |
| Computations and their smallest group (k50) | `lesion_components_k50.py` {f66} (GPU; `slurm/f66/gpu_worker.sh`), summary `lesion_components_f66_summary.py` | `front_all_f66/front66/*_components.npz`, `lesion_components_f66_summary.txt` | `build_figs k50` + `k50_anim.js`; `k50_explain.js`, `sep_explain.js` (schematic) | `k50_data_f66.js` | Tasks are mixtures of computations; Is a computation modular? ...; The smallest group that breaks one computation: k50; App. Optimised clamping: how the group is found |
| k50 example networks (state space, bars) | `fig_k50_pca.py` {f66} (simulates g3_35 s0, g0_31 s3) | reads `*_components.npz` | (same script draws) | `k50_pca_{delayanti,dm1}_f66_{intact,clamped}.gif`, `k50_pca_fdanti_f66_anti_{intact,clamped}.gif`, `k50_pca_delayanti_g0_31.gif`, `k50_bars_g3_35{,_anti}.svg`, `k50_bars2_{g3_35,g0_31}.svg` | Clamping the 9 memory neurons breaks only memory tasks; Optimised clamping for memory across the front; App. Clamping 11 other neurons breaks only the anti tasks |
| k50 across the front | (k50 above) | `front_all_f66/front66/*_components.npz`, `metrics_points.csv` | `k50_memory_front_map.py`, `k50_comp_front_map.py`, `k50_overlap_front_map.py` {f66} | `k50_mem_{k50,sep,rate}_f66.svg`, `k50_comp_{memory,anti,nogo,match}_{size,sep}_f66.svg`, `k50_comp_{size,sep}cbar_f66.svg`, `k50_ovl_*_f66.svg` | Optimised clamping for memory across the front; Each computation's own group across the front; Do computational groups overlap in neurons? |
| Weight change from init (W_in, W_rec, W_out) | `front_all.py --parts wchange` {f66} | `front_all_f66/front66/*_wchange.json`, `metrics.csv` (`wc_*`) | – (scratch maps; HANDOFF 18.28) | – | – (not on a slide) |
| Swap / partial reset of W_in, W_rec, W_out; task similarity from rule weights (4 networks) | `weight_swap4.py`, `weight_reset_rule4.py` {f66} | `front_all_f66/weight_tests/` (written when rerun; numbers in HANDOFF 18.29) | (same scripts, figures not git) | – | – (not on a slide) |
| Memory group's motifs vs the degree-preserving null | `memgroup_motifs.py`, `memgroup_motifs_report.py` {f66} | `front_all_f66/memgroup_motifs/report.txt`; per-network nulls `runs/memgroup_motifs/` (local, 1.2 GB) | (report script draws, not git) | – | – (not on a slide) |
| Reset only the memory group's recurrent synapses (5 networks) | `memgroup_reset.py`, `memgroup_reset_summary.py` {f66} | `front_all_f66/memgroup_reset/*.npz` | (summary script draws, not git) | – | – (not on a slide) |
| Memory ring clamping (old L1 front) | `lesion_ring.py` {l1} | – | `lesion_ring_anim.js` | `lesion_ring_data.js` | App. Memory sits in a few neurons under both budgets ... [old L1 front] |
| Takeaways | – (combines the caches above) | writes `front_all_f66/takeaway_effects.csv`, `takeaway_summary.txt` | `takeaway_front_map.py` {f66} | `takeaway_map_L{0..5}_f66.svg`, `takeaway_dirs_f66.svg` | Takeaways: what each budget does, and where; App. What the front tells us, and what it does not |
| Outline | – | – | `roadmap.js` | – | the outline slides |

Not on any slide at present, kept: `k50_clamp_data.py` -> `k50_clamp_data_f66.js` (+ `k50_clamp_anim.js`);
`build_figs` without arguments -> `_front3d.qmd`, `_auc.qmd`, `plotly.min.js`; the non-f66 data files
`k50_data.js`, `l2l_data.js`, `l2l_front_data.js`, `lesion_data.js`, `tv_data.js` (L1 / L2 versions).
Assets of earlier deck versions: `archives/presentation/assets_unused/`.

## Caches (`results/cache/`)

| Folder | Network set | Written by | README |
|---|---|---|---|
| `front_all_f66/` | front66 (333 networks; `CMC_FRONT=f66`) | `front_all.py` parts, `lesion_fingerprint.py`, `lesion_components_k50.py`, `*_hist_front.py`, `triads_dense.py`, `sil_fixed_n.py`, `neff_fixed_n.py`, `tv_ei_front_data.py`, `takeaway_front_map.py` | yes |
| `front_all_l1/` | 3-seed L1 front (210; `CMC_FRONT=l1`) | as above, plus `lesion_masks.py`, `lesion_components.py`, `lesion_fingerprint_front_map.py`, `lesion_units_col_front_map.py` | yes |
| `front_all/` | L2 front (490: front90, front4, 4pt; `CMC_FRONT=l2`) | `front_all.py`, `l2l_hist_front.py` | yes |
| `front/` | front run (`dale_all_woutfree_fanin_front4_5seed_150k_yang`, 5 points x 5 seeds) | `like2like.py --run front`, `lesion_taskgroups.py`, `lesion_clusters.py`, `motif_typed.py`, `silhouette_seeds.py` | – |
| `yang/` | 4-point run on the fixed battery (`dale_all_woutfree_fanin_4pt_5seed_150k_yang`) | `like2like.py --run yang`, `fig_tv_period.py` | – |
| `5seed/` | 4-point v1 run (`dale_all_woutfree_fanin_4pt_5seed_150k`, before the 2026-11-19 task fix) | `like2like.py --run 5seed`, `silhouette_seeds.py`; its `tv_period` caches sit in `results/front/` | – |

## Earlier analyses (L2 front, 4- and 5-point runs, cog20 runs; not in the current deck)

Their figures are in `archives/presentation/assets_unused/` or in the old figure folders `results/front/`,
`results/front_all/` and `archives/results/`; see `docs/HANDOFF.md` sections 8-18 for what each showed.

| Analysis | Compute | Figure | Output |
|---|---|---|---|
| L2-front maps (like-to-like, motifs, lesions, silhouette, basics) | `front_all.py` {l2} | `l2l_front_map.py`, `motif9_front_map.py`, `lesion_front_map.py`, `silhouette_front_map.py`, `basics_front_map.py`, `lesion_rate.py`, `lesion_wmatch.py` (`CMC_FRONT=l2`) | `*_front.svg` (archived), `results/front_all/*.png` |
| L1-front lesion units / costs / fingerprints / masks | `lesion_components.py`, `lesion_masks.py`, `lesion_fingerprint.py`, `lesion_components_k50_summary.py`, `lesion_components_k50_explore.py` {l1} | `lesion_units_front_map.py`, `lesion_units_col_front_map.py`, `lesion_costs_front.py`, `lesion_fingerprint_front_map.py`, `k50_overlap_matrix.py` | `*_l1.svg` (archived), text summaries in `front_all_l1/` |
| Front point runs: like-to-like, silhouette, selectivity, motifs, lesions | `like2like.py`, `silhouette_seeds.py`, `selectivity_rate.py`, `motif_typed.py`, `motif_reciprocity.py`, `motif_triads.py`, `lesion_taskgroups.py`, `lesion_clusters.py`, `fig_like2like_schematic.py` | (same scripts) | `results/cache/front/`, archived `like2like_*`, `motif_typed_front`, `lesion_dose_front`, `selectivity_front` |
| Yang / Driscoll analyses of the 4-point runs | `fig_tv_ei_fanin.py` (also the `RUNS` registry most scripts import), `fig_tv_period.py`, `fig_tv_period_driscoll.py`, `fig_lesion_period.py`, `fig_fp_delaygo.py`, `fig_fp_task_pair.py`, `fig_wiring_like2like*.py`, `fig_wiring_roc*.py`, `fig_wiring_matched_sparsity.py` | `fig_lesion_contrast_grid.py` | `results/front/*.png`, `results/front/dynamics_gifs/` |
| L2 front surface and searches | – | `front_yang.py` (also imported by `build_figs.py`), `fig_front_gif*.py`, `fig_front_top_fanin150k.py`, `fig_front_yang_ms12.py`, `fig_grid_proposal_150k.py`, `fig_acc_vs_steps*.py`, `anim_nsga3.py`, `fig_nsga3_scheme.py` | `results/front/`, `presentation/figs/talk/` (local) |
| cog20 zoom runs (single networks) | `fig_unit_task_variance.py`, `fig_task_variance_clusters.py`, `fig_conn_modules.py`, `fig_ei_weights.py`, `fig_task_io.py` | `fig_learning_curves.py`, `fig_cost_bars.py` | `results/<name>/` (git-ignored; old output in `archives/results/`) |
| Task-fix smoke test | `smoke_task_fix.py` | – | printed |
| front66 cache check | `front66_check.py` | – | `front_all_f66/CHECK.txt` |
