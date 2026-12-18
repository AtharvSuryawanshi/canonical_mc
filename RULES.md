# Repo rules

For humans and agents. README.md says what the project is and where things are; this file says what goes where,
what goes in git, how machines exchange data, and the naming and wording the code and the deck use. CLAUDE.md
holds the model and science facts an agent needs and points here for everything else.

## 1. What goes in git, and why

`.git` is already ~5 GB, almost all of it network weights and old copies of the built deck committed before
2026-12-18. Every committed version of a file stays in the history (and in every clone) for good, so the rule is:
**git holds what you need to read, rerun or rebuild an analysis; big binary data travels outside git.**

| In git | Not in git (local, or moved by scp / rsync / USB) |
|---|---|
| Code: `cmc/`, `results/scripts/`, `slurm/`, `tests/`, `presentation/html/*.py` | Network weights of new runs (`runs/**/*.pt` is ignored by default, see §2) |
| Docs: `README.md`, `RULES.md`, `CLAUDE.md`, `docs/`, `results/INDEX.md`, READMEs | Training histories, activity dumps (`runs/hebb_mats/`), anything over ~50 MB |
| Analysis caches: `results/cache/**` (per-network `.json` / `.npz`, aggregated `.csv`) | Slim weight copies (`*_slim/`, rebuilt with `front_all.py --slim`) |
| Run tables: `runs.csv` / `summary.json` of every run an analysis reads | `runs.csv.appended`, Slurm `.out` / `.err` logs, scratch scripts, per-seed debug plots |
| The deck: `presentation/html/` sources, the assets the slides use, the built `slides.html` | PDF exports of the deck (`presentation/html/slides*.pdf`) |
| Paper crops on slides (`presentation/html/sources/*_crops.pdf`) | Paper PDFs (`papers/*.pdf`; `papers/README.md` lists them with citations) |
| Old material, moved with `git mv` to `archives/` or `docs/archive/` | LaTeX build files (`*.aux`, `*.log`, `*.nav`, `*.out`, `*.snm`, `*.toc`) |

- `.gitignore` uses patterns, not file names. It never untracks a file that is already tracked: weights committed
  before 2026-12-18 stay tracked until they are removed on purpose (a selective history purge is planned; the
  user picks which runs).
- The built deck `presentation/html/slides.html` (~64 MB, every asset embedded) is tracked. Each commit of it adds a
  full copy to the history, so commit a rebuilt `slides.html` at milestones (a talk, a hand-off), not after every
  edit; the sources and assets are what get committed day to day.
- Never `git add -A` / `git add .` at the repo root, and never `git add runs/`: add files by name.
- A file that is too large for git but needed to rebuild something gets a line in the README of the folder that
  needs it (what, where it lives, how to get it).

## 2. Runs (`runs/`)

Every training writes to `runs/` (`cmc/paths.py`; `CMC_ROOT` redirects it). Four tiers:

| Tier | What | In git |
|---|---|---|
| Canonical fronts | **front66** = `runs/moo_zoom/dale_all_front66_ratel1_fanin_150k_yang_seeds0to4` (Filippo's L1 search, 66 front points x 5 seeds, 330 networks, 3.3 GB) and the **L1 front** = `runs/moo_zoom/dale_all_l1front_fanin_150k_yang_3seed` (70 points x 3 seeds, 132 MB). Every deck analysis since 2026-12-15 runs on front66 (+ the 3 unconstrained seeds of the L1 front). | `runs.csv` / `summary.json` yes; weights no; slim weights in the GitHub release `fronts-v1`, fetched with `python results/scripts/fetch_fronts.py`; full files on the laptop / lab storage |
| Older committed runs | `runs/lambda_pareto/`, `runs/lambda_zoom/`, `runs/moo/` searches, the 4- and 5-point `moo_zoom` sets, `runs/checkpoints/` | tables yes; weights untracked on 2026-12-18 (kept locally on the laptop, still in git history) |
| Large local runs | Filippo's 90-point front `..._front90_fanin_150k_yang_seeds1to4` (4.5 GB) and other big sets | tables only; weights by scp / rsync / USB |
| Pilots and probes | e.g. `moo_zoom/pilot_l1_rate_150k_yang`, `probe_l1_lowwiring_150k_yang` | nothing, unless an analysis reads its table |

A network is (run, point, seed); its `runs.csv` row carries budgets, costs and accuracy. To keep a new small run's
weights in git anyway, add them explicitly (`git add -f runs/.../seed_00.pt`) and say why in the commit message.

## 3. Machines and data flow (agreed 2026-12-03; every session follows this)

Machines: clusters = LRZ AI Systems (login.ai.lrz.de) and the lab cluster (tuwzc1n-amygdala);
workstations = the Windows laptop and the Ubuntu machine (Dell Vostro).

What travels how:
- **git**: code (`cmc/`, `results/scripts/`, `slurm/`), small results (per-network caches
  `results/cache/**/*.json|*.npz`, small `*.csv`), docs (`docs/`, including `docs/HANDOFF.md`), the deck
  (`presentation/` sources and built assets).
- **scp / rsync / USB, never git**: network files of large runs (full or slim `.pt`), training
  histories, activity dumps, anything over ~50 MB.
- **neither** (stays on the machine that made it): scratch scripts and figures, Slurm `.out`/`.err`
  logs, slim copies (`front_all.py --slim`, rebuilt from the full files), `runs.csv.appended`,
  per-seed debug plots.

Who does what:
- **Clusters** may: run jobs; add or extend the analysis code a job needs (e.g. a new
  `front_all.py` part, a new `.sjob`); write per-network caches and run `--aggregate`; run sanity
  checks; print text summaries; commit and push only those files.
- **Clusters must not**: make figures (png/pdf/svg); touch `presentation/`, `docs/` (HANDOFF.md, IDEAS.md and the
  reports), `README.md`, `RULES.md` or `CLAUDE.md`; edit `cmc/` unless asked; `git add runs/`; force-push or
  rebase.
- **Workstations**: figures, the deck, HANDOFF and reports, interpretation. Never commit large
  network files.
- The lab cluster (amygdala) does not commit or push at all: its outputs come to the laptop by scp.

Avoiding conflicts:
- `git pull` before starting, push when done, on every machine.
- One machine edits a given file at a time; if a cluster is working on a script, workstations wait
  for its push before editing it.
- Results come by git *or* by scp, never both for the same files (git then refuses to overwrite).
- `results/cache/front_all/metrics.csv` and `metrics_points.csv` (and the same files in `front_all_l1/`,
  `front_all_f66/`) are generated: never merge them by hand; on a conflict take either version and re-run
  `front_all.py --aggregate`.

## 4. Naming

- **Package:** `lambda_*` = anything driven by hand-set lambdas (weighted sum), `moo_*` = the NSGA-III budget search.
  Shared, method-agnostic code lives in `cmc.front` / `cmc.runner`, never in a `lambda_*` or `moo` module.
- **Analysis scripts** (`results/scripts/`):
  - `compute/`: needs network weights (`runs/**/*.pt`) or simulates; writes caches into `results/cache/`, deck data
    (`presentation/html/assets/*.js`) or text summaries. A few older ones draw straight from the weights.
  - `figures/`: reads only caches and run tables (`runs.csv`); writes figures. Runs on any machine with the repo.
  - root: shared helpers (`talk_style.py`: figure style and `save()`; `front_map_style.py`: front-map panels).
  - Scripts import each other by module name: each one puts the root, `compute/` and `figures/` on `sys.path` (first
    lines of every script). Run them from anywhere: `python results/scripts/figures/<name>.py`.
- **Which front:** the environment variable `CMC_FRONT` = `f66` (front66), `l1` (L1 front) or `l2` (the old L2
  front, default of `front_all.py`). It picks the cache folder (`results/cache/front_all_f66`, `front_all_l1`,
  `front_all`) and the figure suffix (`NAME_f66.svg`, `NAME_l1.svg`, `NAME_front.svg`).
- **Where an analysis lives:** `results/INDEX.md`, one row per analysis (compute script, cache, figure script, deck
  assets, slides).

## 5. Deck: one deck, light and dark (key D)

`presentation/html/slides.qmd` is ONE deck with a light/dark switch (key D; `?theme=dark` in the URL). Every edit
must work in both modes, so:
- Colours only through the CSS variables in `style.css` (`:root` = light, `html.dark` = dark partner). No new
  hex literals in slides, CSS or animations; add a variable pair instead.
- Animations (`*_anim.js`, `trial_sim.js`): SVG fills/strokes as `"var(--name)"` (or `color-mix(...)` with
  `var(--bg)`); canvas code reads colours when drawing via `cmcColor` / `cmcRGB` (`_theme.html`).
- Figures: a slide names `assets/NAME.svg` once; `dark_figs.lua` adds `assets/NAME_dark.svg` automatically if it
  exists. Figures without a twin sit on a white tile in dark mode. When a figure is (re)made, make its dark twin
  too: rerun the same script with `CMC_THEME=dark` (`talk_style.save` then writes only `NAME_dark.svg`, converting
  greys / palette colours / white-anchored colour maps itself; no script changes needed). Never recompute caches or
  re-simulate networks just for dark mode without asking.
- After an edit, check the slide in both modes.
- `presentation/html/assets/` holds only what the deck uses. Assets no slide uses go to
  `archives/presentation/assets_unused/` (`git mv`), with their dark twins.
- Build and asset details: `presentation/html/README.md`.

## 6. Wording (slides, docs, figure labels)

- The no-budget baseline is the **unconstrained** network, not "control" (since 2026-12-15). Point names in code,
  caches and run tables stay `control`.
- On slides, mean-clamping neurons is **clamping**, never "lesion" (literature slides quoting others excepted). Code,
  caches and file names keep `lesion_*`.
- Tasks are labelled with their Yang et al. 2019 display names (Go, RT Go, Dly Go, DM 1, Ctx DM 1, DMS, DNMS, ...),
  not the code names (`fdgo`, `dmsnogo`, ...).
- Budgets: say tighter / looser rate or synaptic budget.

## 7. Archives

- `archives/`: code, notebooks, figure output and deck material that nothing live imports or reads
  (`archives/notebooks/`, `archives/presentation/` incl. the old LaTeX deck and unused deck assets,
  `archives/results/` old figure folders, `archives/scripts/`, and the original legacy code at the top level).
- `docs/archive/`: superseded write-ups and generated report material.
- Archive with `git mv` (history kept); never delete. Nothing in `cmc/`, `results/scripts/` or the deck may import or
  read from `archives/`.
