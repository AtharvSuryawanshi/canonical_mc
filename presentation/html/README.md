# The talk (Quarto reveal.js deck)

`slides.qmd` is the one deck: main slides, Thank you, then the Appendix. `slides.html` is the built deck, one
self-contained file (every asset embedded, ~64 MB) that works offline; it is tracked in git (commit a rebuilt copy at
milestones only, RULES.md section 1).

## Build

From the repo root, in `cmc_env`:

```bash
quarto render presentation/html/slides.qmd          # -> presentation/html/slides.html
```

Preview while editing: serve the folder and open http://localhost:8765/slides.html (`.claude/launch.json`
"html-deck" does the same):

```bash
python -m http.server 8765 --directory presentation/html
```

PDF exports of the deck (`slides*.pdf`) are git-ignored.

## Light and dark (key D)

One deck, two themes: key **D** switches, `?theme=dark` in the URL starts dark. Rules (RULES.md section 5): colours
only through the CSS variables of `style.css` (`:root` light, `html.dark` dark), animations read them (`var(--name)`,
`cmcColor` / `cmcRGB` from `_theme.html`), and every figure `assets/NAME.svg` may have a twin `assets/NAME_dark.svg`,
which the Lua filter `dark_figs.lua` swaps in automatically. A figure script writes its twin when run with
`CMC_THEME=dark`.

## Files

| File | What |
|---|---|
| `slides.qmd` | the slides and speaker notes; the YAML header lists the build |
| `style.css`, `_theme.html` | layout, the light / dark variables, the D key, click navigation, `cmcColor` |
| `dark_figs.lua` | adds `NAME_dark.svg` next to every `NAME.svg` that has a twin |
| `*_anim.js`, `*_explain.js`, `trial_sim.js`, `plot3d.js`, `roadmap.js`, `motif_glyphs.js`, `title_anim.js` | the animations, loaded by `<script src>` in `slides.qmd`; their data are `assets/*_data*.js` |
| `assets/` | every figure, GIF and data file the slides use (245 files, ~52 MB) |
| `sources/` | hand-made source PDFs of some assets: the paper crops (`*_crops.tex` -> `pdflatex`, needs `papers/*.pdf`) and the intro sketch |
| `build_assets.py` | `sources/*.pdf` -> `assets/*.svg` (pdftocairo; PNG if it fails) |
| `build_figs.py` | the animations' data files (`assets/*_data*.js`) from runs and caches: `python presentation/html/build_figs.py nsga front l2l trials tv lesion lesion_front l2l_front dist_front hebb_front k50` (names = only those; `CMC_FRONT` picks the network set, default f66) |
| `k50_clamp_anim.js`, `_auc.qmd`, `_front3d.qmd`, `_plotly.html` | not on any slide at present (kept: `build_figs.py` without arguments still writes the last three, plus `assets/plotly.min.js`) |

## Where each asset comes from

Every figure is written straight into `assets/` by a script in `results/scripts/` (`talk_style.save`), the data
files by `build_figs.py` or a compute script. `results/INDEX.md` lists, per analysis, the compute script, the cache,
the figure script, the asset names and the slides. To redraw one figure from the caches (seconds):

```bash
CMC_FRONT=f66 python results/scripts/figures/k50_memory_front_map.py
CMC_FRONT=f66 CMC_THEME=dark python results/scripts/figures/k50_memory_front_map.py
```

Assets no slide uses were moved to `archives/presentation/assets_unused/` (2026-12-18; 206 files, ~116 MB).
To bring one back, `git mv` it (and its `_dark` twin) back into `assets/`. The old LaTeX deck (`main.tex`), its
frames and figure sources are in `archives/presentation/`.
