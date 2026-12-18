# results/

Analysis code, caches and (older) figure output. **Start with [`INDEX.md`](INDEX.md)**: one row per analysis, from
the script that computes it to the slide that shows it.

```
INDEX.md            analysis -> compute script -> cache -> figure script -> deck assets -> slides
scripts/
  talk_style.py     figure style of the deck; save() writes presentation/html/assets/NAME.svg (+ _dark twin)
  front_map_style.py   panels of the front maps; CMC_FRONT picks the cache and the figure suffix
  compute/          needs network weights (runs/**/*.pt) or simulates; writes caches, deck data, summaries
  figures/          reads caches and run tables only; writes figures
cache/              one folder per network set (front_all_f66 = front66, front_all_l1, front_all = L2 front, ...)
front/              figure output and v1 tv_period caches of the 4- and 5-point runs (still read by fig_tv_period.py)
front_all/          overview figures of the L2 front (front_all.py --aggregate)
```

Run any script from anywhere in `cmc_env`, e.g. `CMC_FRONT=f66 python results/scripts/figures/silhouette_front_map.py`.
The scripts import each other by module name (each puts `scripts/`, `compute/` and `figures/` on `sys.path`).
Old figure folders (conn_modules, cost_bars, ei_weights, learning_curves, selectivity, task_io, trials,
unit_task_variance) are in `archives/results/`; their scripts still write to `results/<name>/`, which is git-ignored.
