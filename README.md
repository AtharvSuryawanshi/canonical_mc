# Of Canonical Microcircuits

### Atharv Suryawanshi

Why are canonical circuits canonical? Why are they so widely present in the cortex?

The working hypothesis here is that cortical circuit motifs are what you get when
a network has to solve many tasks under **firing** and **wiring** budgets. So we
train sign-constrained (Dale's law) RNNs on the Yang et al. (2019) cognitive task
battery while charging them for higher firing rates and for recurrent connectivity, and
look at the Pareto front that trades task performance against those two costs.

## Start here

| You want to | Go to |
|---|---|
| know the rules (what goes in git, data flow between machines, naming, deck rules, wording) | [`RULES.md`](RULES.md) |
| find the script, cache and slide of an analysis | [`results/INDEX.md`](results/INDEX.md) |
| build or edit the talk | [`presentation/html/README.md`](presentation/html/README.md) |
| read what was done, when, and why | [`docs/HANDOFF.md`](docs/HANDOFF.md) (running log), [`docs/IDEAS.md`](docs/IDEAS.md) (claims) |
| the neuroscience behind the objectives / audited fixes | [`docs/theory.md`](docs/theory.md), [`docs/FIXED_ISSUES.md`](docs/FIXED_ISSUES.md) |
| the papers | [`papers/README.md`](papers/README.md) |
| context for an AI agent | [`CLAUDE.md`](CLAUDE.md) |

## Layout

```
README.md  RULES.md  CLAUDE.md
cmc/                    installable package -- all the training code
  task.py               Yang et al. (2019) task battery, trial generation, c_mask
  network.py            LeakyRNN and DaleRNN (sign-constrained, E-only readout)
  train_cog.py          objectives, regularizers, budgets, training loop, CLI
  front.py              Pareto dominance and the feasibility rule (shared)
  runner.py             train + evaluate one network, common CLI flags (shared)
  lambda_pareto.py      lambda-grid sweeps (weighted sum) and their fronts
  lambda_zoom.py        many seeds at a few chosen lambdas, every network saved
  moo.py                NSGA-III (pymoo) search over cost budgets
  moo_zoom.py           many seeds at a few chosen budget points, every network saved
  batched.py            many networks trained together in one process (--batched)
  moo_pick.py           picks zoom points from a finished moo front (cmc.moo_zoom --points)
  fixed_points.py       fixed points of a trained DaleRNN (results/scripts/compute/fig_fp_*.py)
  motifs.py             weighted E/I connectivity motifs with shuffle nulls (notebooks)
  paths.py              repo-anchored runs/ locations
  pareto.py, zoom_lambda.py   deprecated aliases of lambda_pareto / lambda_zoom
tests/                  pytest: task generators, batched == single-network training
slurm/                  batch scripts (LRZ AI Systems, lab cluster); slurm/f66/: the front66 analysis jobs
runs/                   all training output (RULES.md section 2: which parts are in git)
  checkpoints/          single trainings (cmc.train_cog)
  lambda_pareto/<run>/  lambda sweeps          lambda_zoom/<run>/  saved networks at chosen lambdas
  moo/<run>/            NSGA-III searches      moo_zoom/<run>/     saved networks at chosen budget points
results/
  INDEX.md              one row per analysis: compute script, cache, figure script, deck assets, slides
  scripts/compute/      needs network weights or simulates; writes caches (and deck data)
  scripts/figures/      reads caches only; writes figures (deck SVGs go to presentation/html/assets/)
  scripts/*.py          shared helpers: talk_style.py (figure style, save()), front_map_style.py (front maps)
  cache/                analysis caches, one folder per network set (front_all_f66 = front66, ...; README in each)
  front/, front_all/    figure output of older analyses that live scripts still write or read
presentation/html/      the talk: slides.qmd, animations (*.js), style.css, assets/, sources/, built slides.html
notebooks/              analysis notebooks (lambda / moo fronts, zoom sets, cog20 front, task battery)
docs/                   theory, fixed issues, implementation, MOO budgets, ideas, HANDOFF log; archive/
papers/                 README with the reference list (the PDFs stay local)
archives/               old code, notebooks, LaTeX deck, unused deck assets, old figure folders; never imported
```

## Install

```bash
conda create -n cmc_env python=3.12 -y
conda activate cmc_env
pip install -r requirements.txt
pip install -e .
```

`pip install -e .` installs the package in *editable* mode: `import cmc` resolves to
this working tree, so edits take effect without reinstalling, and the notebooks and
batch scripts can import it from any directory.

Check it worked:

```bash
python -c "import cmc, torch; print(cmc.__version__, torch.__version__, torch.cuda.is_available())"
```

`requirements.txt` installs the default torch wheel for your platform (CPU-only on
Windows and macOS). For a specific CUDA build, install torch first from the
[PyTorch index](https://pytorch.org/get-started/locally/) and then run
`pip install -r requirements.txt` -- the existing install already satisfies the pin
and will not be replaced.

`requirements.txt` includes pymoo (for `cmc.moo`). Without requirements.txt,
the same extra is available as:

```bash
pip install -e ".[optim]"
```

## Usage

Train a single model (the CLI is `cmc.train_cog`; `cmc-train` is installed as an
equivalent console script):

```bash
python -m cmc.train_cog --model dale --task-battery sanity3 --n-neurons 256 --steps 5000
```

Weights land in `runs/checkpoints/{model}_{n_tasks}_{n_steps}_{timestamp}.pt`, regardless
of which directory you launched from -- `cmc/paths.py` anchors the output directories
to the repo root. Set `CMC_ROOT` to redirect them (e.g. to cluster scratch).

Before choosing lambda ranges, print how large each loss term actually is and the
lambda at which it breaks even against the task loss:

```bash
python -m cmc.train_cog --model dale --task-battery sanity3 --report-scales
```

This reports at *initialization*. Between init and a trained solution the rate
cost grows ~26x and the task loss falls ~30x, so the break-even lambdas it prints
overshoot the useful range by ~500x (rate) and ~20x (wiring) -- treat it as a
check that the terms are finite rather than as the centre of the grid. The
`--lambda-*-min/max` defaults in `cmc/lambda_pareto.py` are already calibrated against
trained lambda=0 solutions, and the comment above them records the measurements.

Sweep the front:

```bash
python -m cmc.lambda_pareto --model dale --task-battery core5 --n-lambda 8 --n-seeds 3
```

Each sweep writes `runs/lambda_pareto/<run>/` containing `runs.csv` (one row per seed),
`summary.csv` (seed means, which the notebooks read) and `summary.json` (the full
configuration, including the regularizer settings the gradient actually saw).

To inspect networks rather than locate the front, train many seeds at a few
chosen points and keep every network (default: a control / rate / wiring / both
2x2 design taken from the core5 front, 10 seeds each, ~5 h on a GPU):

```bash
python -m cmc.lambda_zoom
sbatch slurm/lambda_zoom.sjob
```

Each network lands in `runs/lambda_zoom/<run>/<point>/seed_XX.pt`, loadable with
`cmc.train_cog.load_checkpoint`, together with its metrics and per-neuron task
variance; `runs.csv` lists which seeds still do every task (about 1 MB per network;
whether the weights go in git: RULES.md section 2).

Instead of a lambda grid, NSGA-III (pymoo) can choose which networks to train.
Objectives are worst-task error and log metabolic / wiring cost, with
`min_task_acc >= 0.6` as a constraint. The default genome is a pair of **cost
budgets**, not lambdas. Each network is trained to do the tasks as well as it
can while staying under its ceilings:
- **Wiring:** W_rec is projected onto the budget after every step.
- **Rate:** a learned multiplier.

The default run is population 12 x 6 generations = 72 networks.
`--genome lambda` (weighted sum, population 8 x 4) was used to validate the loop
against the 6x6 grid.

```bash
python -m cmc.moo --steps 200 --pop-size 10 --n-gen 2 --device cpu        # smoke test
python -m cmc.moo --points "0.0087,0.0045; 0.0144,0.0056"                 # fixed budgets, no search
sbatch slurm/moo.sjob --workers 4 --reference-run runs/lambda_pareto/dale_core5_6x6_2026_09_23_05_45_12_5802320
```

`moo_vs_reference.png` and `summary.json` report how many of the found networks
are dominated by a seed-0 network of the reference sweep. A job that hits its
time limit resumes when resubmitted with the same `--output-dir` and arguments.

To inspect networks on the budget front, `cmc.moo_zoom` trains 10 seeds at each of 5
budget points and saves every network: an unconstrained control, three points along
the ~0.65 iso-accuracy curve (rate-limited, middle, wiring-limited: equally competent,
different cost binding) and the knee. That's 50 networks, ~6-7 h one at a time.

```bash
python -m cmc.moo_zoom --steps 40 --n-seeds 2 --device cpu --eval-seeds 10000   # smoke test
sbatch slurm/moo_zoom.sjob --workers 4 --output-dir runs/moo_zoom/dale_core5_5pt_10seed
```

Seed 0 at a point is the network `cmc.moo` trained there: bit-identical on CPU, and on
the GPU equal up to CUDA nondeterminism (well within seed noise). Each
`runs/moo_zoom/<run>/<point>/seed_XX.pt` holds the weights, budgets, the learned
rate multiplier per step, metrics and per-neuron task variance.

**Batched training (`--batched`, opt-in).** A single small RNN leaves the GPU mostly
idle, so `cmc.moo` and `cmc.moo_zoom` can train up to `--batch-pop` networks (default
24) together in one process, with their weights stacked into the same tensors
(`cmc/batched.py`). P networks then cost roughly what one costs. Each network keeps
its own init, budgets, Adam state and gradient clipping, but all networks in a batch
see the same training trials. They are therefore not bit-identical to the default
one-at-a-time networks (they are equally valid samples), so use one mode per
comparison. With `--workers N` and `--batched`, N batches run at once, spread over
`--devices`. Without `--batched` nothing changes.

```bash
python -m cmc.batched --bench --task-battery all --pop 1,4,24 --steps 20        # time per step vs P
python -m cmc.moo --batched --batch-pop 24 --task-battery all --steps 40000     # whole generation per batch
python -m cmc.moo_zoom --batched --batch-pop 50 --workers 2 --devices cuda:0,cuda:1
python tests/test_batched.py      # batched == single-network training, to float precision
```

Notebooks in `notebooks/`: `lambda_pareto_analysis.ipynb` and `moo_pareto_analysis.ipynb` for the fronts,
`moo_zoom_analysis.ipynb` for the saved zoom networks, `cog20_*` for the 20-task fronts (`cog20_front_explorer.py` is
a marimo app: `marimo run notebooks/cog20_front_explorer.py`), `analysis_of_network.ipynb` for task variance and
clustering, `task_exploration.ipynb` for the task battery itself. Dead notebooks are in `archives/notebooks/`.

## Analyses, figures and the deck

Every analysis of the talk is a row of [`results/INDEX.md`](results/INDEX.md). The chain is always

```
runs/**/seed_XX.pt  --results/scripts/compute/-->  results/cache/<set>/  --results/scripts/figures/-->  presentation/html/assets/NAME_<set>.svg  -->  slides.qmd
```

- **Recompute a cache** (needs the weights; slow): e.g.
  `CMC_FRONT=f66 python results/scripts/compute/front_all.py --parts l2l --jobs 4`, then
  `CMC_FRONT=f66 python results/scripts/compute/front_all.py --aggregate --no-figs`. On a cluster: `slurm/f66/`.
- **Redraw a figure** (caches only; seconds): e.g.
  `CMC_FRONT=f66 python results/scripts/figures/k50_memory_front_map.py`, and its dark twin with `CMC_THEME=dark`
  in front. Figures land in `presentation/html/assets/`.
- **Rebuild the deck**: `quarto render presentation/html/slides.qmd` (details in `presentation/html/README.md`).

`CMC_FRONT` picks the network set: `f66` = front66 (the deck's main set), `l1` = the 3-seed L1 front, `l2` = the old
L2 front (RULES.md section 4).

## Where the big data lives

| Data | Where | How to get it |
|---|---|---|
| front66 weights (330 networks, 3.3 GB) | `runs/moo_zoom/dale_all_front66_ratel1_fanin_150k_yang_seeds0to4/` on the laptop, the lab cluster and LRZ; `runs.csv` / `summary.json` in git | slim weights: `python results/scripts/fetch_fronts.py` (GitHub release `fronts-v1`, 216 MB); full files with training history: scp / rsync / USB |
| L1 front weights (210 networks, 132 MB) | `runs/moo_zoom/dale_all_l1front_fanin_150k_yang_3seed/`; `runs.csv` in git | `python results/scripts/fetch_fronts.py l1front` (release `fronts-v1`, 138 MB) |
| Filippo's 90-point front (450 networks, 4.5 GB) | `runs/moo_zoom/dale_all_front90_fanin_150k_yang_seeds1to4/`; tables in git | scp / rsync (docs/LAB_CLUSTER_RUNS_filippo.md) |
| older runs (lambda sweeps, zoom sets, searches) | tables in git; weights local on the laptop (untracked 2026-12-18, still in git history) | scp / USB from the laptop |
| analysis caches (all fronts) | `results/cache/` in git | `git clone` |
| activity-correlation matrices (`front_all.py` part hebb) | `runs/hebb_mats/` (local) | recompute |
| paper PDFs | `papers/*.pdf` (local) | `papers/README.md` lists them |

## Train on GPU (LRZ)

`slurm/train.sjob` follows the [LRZ batch-script template](https://doku.lrz.de/running-large-memory-jobs-on-the-linux-cluster-1311572409.html#RunninglargememoryjobsontheLinuxCluster-Step1:Prepareabatchjobscript)
and requests one A100 MIG slice (`gpu:3g.20gb`, QoS `mig`) on
`lrz-dgx-a100-40x8-mig` ([AI Systems single-GPU jobs](https://doku.lrz.de/5-2-slurm-batch-jobs-single-gpu-1898974516.html)).
Submit from the repo root on an AI Systems login node; the scripts activate
`cmc_env` (override with `CONDA_ENV`) and run the package via `python -m`:

```bash
sbatch slurm/train.sjob
```

Pass extra flags straight through:

```bash
sbatch slurm/train.sjob --steps 5000 --model dale --n-neurons 256
sbatch slurm/lambda_pareto.sjob --n-lambda 5 --model dale
```

Check the queue and follow logs (`%x.%j.%N` is job name, job ID, and node; they are
written to the directory you submitted from):

```bash
squeue --me
tail -f cmc_train.*.out
```

Cancel with `scancel <job_id>`. To use another GPU partition (see `sinfo`), edit
`--partition` in the job script or override at submit time:

```bash
sbatch --partition=lrz-hgx-h100-94x4 slurm/train.sjob
```

Both CLIs pick CUDA when a GPU is visible; the job scripts force `--device cuda`.
