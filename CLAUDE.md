# CLAUDE.md

Analysis and figure code for the InterScale paper. The model itself lives in the **sibling**
repo `interscale/` — a sibling of this directory, not a subdirectory.

```
InterScale_reproducibility/     <- you are here
interscale/                     <- the package: model, training, config registry
```

Part of the layout below is the target, not what the tree holds today. The
[Migration status](#migration-status) table says which is which. Read it before you follow a
rule that mentions `config_files/figures.yml`, `cfg.path()` or `notebooks/exploration/`.

## Repo map

| Directory | Holds |
|---|---|
| `config_files/` | every value that is not an analysis parameter: obs columns, model ids, sweep ids, cluster roots, figure styling |
| `src/` | reusable analysis code; `src/configs/` holds the config loader |
| `notebooks/exploration/<dataset>/` | free-form exploration, no naming contract |
| `notebooks/figures/<FIG_ID>/` | one manuscript figure: the notebook, its `py:percent` twin, helper `.py`, `.sbatch` |
| `figures/<FIG_ID>/` | the `.png` panels that figure produces, and nothing else |
| `scripts/<dataset>/` | jupytext twins of the exploration notebooks |
| `tests/` | pytest for `src/` |

`notebooks/figures/F4_melton_analysis/` and `figures/F4_melton_analysis/` are the same figure:
code on one side, panels on the other. The figure id is the folder name on both sides.

## Naming

- `F<n>_<topic>` for main figures, `SF<n>_<topic>` for supplementary.
- Use `X` as the number while the manuscript numbering is unsettled: `SF_X_melton_CTxCT`.
- The folder name never ends in `.py`.
- Dataset keys are the registry's: `melton25`, `legnini23`, `damond19`, `chen22`, `vannan25`.
  The loader normalises the older spellings (`Melton_Jimenez`, `cosmx`, `melton_jimenez_25`,
  `legnini_23`, …) onto them, so both the canonical key and whatever a file already says
  resolve to the same dataset.

## Where values come from

This is the rule the layout exists to enforce. A figure notebook says *which* figure it makes
and *what it does*; it does not state where its inputs live.

| Value | Comes from | Never |
|---|---|---|
| h5ad paths, `results_root` | `interscale/config_files/registry.yaml` → `datasets/<key>.yaml`, via `cfg.dataset_path()` | a path literal, or a `BASE_DIR_PROJECT` f-string |
| cluster roots the registry does not list | `config_files/paths.yml`, via `cfg.path("data_root")` | `paths.py`, or a `/lustre/...` literal |
| example slides / FOVs | `config_files/figures.yml` → `slide_examples`, via `cfg.slides()` | a `SLIDES = {...}` dict at the top of the file |
| palettes, cmaps, fonts, dpi | `config_files/figures.yml`, via `cfg.style` (a `FigureStyle`) | a hex literal, `cmap="coolwarm"`, `fontsize=12`, inline `rcParams` |
| gene sets | `config_files/figures.yml` → `gene_sets`, via `cfg.gene_set()` | a list pasted into the notebook |
| obs column names | `config_files/data.yml`, via `cfg.data()` | `adata.obs["cell_type_coarse"]` spelled out at each site |
| wandb sweep / run ids | `config_files/sweeps.yml`, via `cfg.sweep()`; default checkpoint via `cfg.model()` | `SWEEP_ID = "..."` as a module constant |
| analysis parameters (radius, permutations, cutoffs) | **the notebook**, as named constants in the first code cell | `config_files/figures.yml` — these define the analysis, not its appearance |

That last row is the boundary: `figures.yml` is about how figures *look* and which examples the
paper shows. Burying an analysis parameter in it hides the thing a reader most needs to see.

Dataset paths resolve through the sibling registry because the models were trained against
those exact files. A figure that states its own path drifts — that is how
`scripts/legnini_23/4_a_decoder_stability.py` ended up reading `legnini23.h5ad` while its
checkpoints were trained on `legnini23_pp.h5ad`.

## Making a figure

1. Pick the figure id: `F<n>_<topic>` or `SF<n>_<topic>`.
2. Create `notebooks/figures/<FIG_ID>/`. The notebook, any helper `.py` and any `.sbatch` go
   there. Nothing about this figure lives anywhere else.
3. Open with this cell, and nothing before it:

```python
# %%
import sys
from pathlib import Path

FIG_ID = "SF_X_melton_CTxCT"

# `__file__` exists in the py:percent twin but not in the notebook, so resolve both ways.
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
REPO = HERE.parents[2]                      # notebooks/figures/<FIG_ID>/ -> repo root
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))           # the ROOT, never REPO/"src" (see Imports)

from src import load

cfg = load(start=HERE)
st = cfg.style                              # FigureStyle, rcParams already applied
out = cfg.fig_dir(FIG_ID)                   # -> figures/<FIG_ID>/, created if missing

# Analysis parameters. They define the analysis, so they live here and not in a config file.
RADIUS = 60
N_PERMUTATIONS = 1000
FDR_CUTOFF = 0.05
```

4. Take every input through `cfg`: `cfg.dataset_path(...)`, `cfg.slides(...)`,
   `cfg.gene_set(...)`, `cfg.sweep(...)`, `cfg.data(...)`.
5. Take every colour, cmap, font and size through `st`: `st.cell_types(...)`,
   `st.palette(...)`, `st.continuous_cmap`, `st.sequential(n)`, `st.legend_kw`, `st.title_kw`.
6. Save each panel as PNG, and only PNG:

```python
fig.savefig(out / f"{stem}.png", bbox_inches="tight")
```

Do not pass `dpi=`. `cfg.style` already set `savefig.dpi` from `figures.yml`, so passing it at
the call site is how two panels end up at different resolutions.

`out` is flat. Do not add an `img/` subfolder: two of the four existing figure folders have one
and two do not, and `cfg.fig_dir(FIG_ID)` is already the path `write_provenance` writes to, so a
subfolder puts the panels and their provenance record in different places.

**Restoring the CSV and the provenance file.** The previous layout also wrote the `.csv` each
panel was drawn from and a `provenance.json` recording the resolved h5ad, the registry path and
both git SHAs. Those are off by your decision. Without `provenance.json` a figure folder cannot
answer "which h5ad and which git sha made this", and the paths resolve through the *sibling*
repo, so nothing else records it. To turn them back on, add these two lines after the save:

```python
# df.to_csv(out / f"{stem}.csv", index=False)
# cfg.write_provenance(FIG_ID, datasets=["melton25"], params={"radius": RADIUS})
```

`write_provenance` takes a `filename=` argument, because one figure folder can hold several
analyses — `SF_X_melton_CTxCT` has three — and they would otherwise overwrite each other.

## Exploration notebooks

`notebooks/exploration/<dataset>/`. No naming contract, no figure id, no `cfg` requirement.

Plots stay inline, or go to a scratch path. Nothing is written into `figures/` without a figure
id. When an exploratory plot turns out to be a manuscript panel, give it a figure id and move
it into `notebooks/figures/<FIG_ID>/` — do not promote the folder it was in.

## Using the loader

```python
from src import load

cfg = load(start=Path(__file__).parent)
adata_path = cfg.dataset_path("melton25")    # registry -> melton25_pp.h5ad
slides     = cfg.slides("melton25")          # {'Ctrl': '1_12', 'T1D': '1_10'}
cols       = cfg.data("melton25")            # {'cell_type': 'cell_type_coarse', ...}
run        = cfg.model("melton25")           # {'wandb_id': ..., 'seed': ...}
arms       = cfg.sweep("melton25", "decoder_stability")
st         = cfg.style                       # FigureStyle, rcParams already applied
out_dir    = cfg.fig_dir("SF_X_melton_CTxCT")
```

`load(start=...)` walks upward from `start` looking for the sentinel file that marks the repo
root (`src/configs/repro_config.py`, `SENTINEL`). It reaches the sibling repo through
`$INTERSCALE_REPO`, falling back to `<repo>/../interscale`.

## Imports

Put the **repo root** on `sys.path`. Never `REPO/"src"`.

`src/wandb.py` is a local module. With `src/` on the path it becomes importable as top-level
`wandb` and shadows the real package, so `wandb.Api` raises `AttributeError`. With the repo
root on the path it is only reachable as `src.wandb`, and the real `wandb` still wins — a
regular installed package beats the repo's `wandb/` run-log directory, which is only a
namespace portion. Verified, not assumed.

Several older scripts load `src/figure_style.py` through
`importlib.util.spec_from_file_location` to dodge this. That workaround is no longer needed
now that `src/__init__.py` exists; do not copy it into new code.

## Running

The analysis environment is the apptainer container, not the host python:

```bash
/ictstr01/groups/ml01/workspace/francesca.drummer/tools/apptainer_containers/interscale/run_interscale.sh \
    notebooks/figures/SF_X_melton_CTxCT/cozi.py
```

The wrapper runs `apptainer exec --cleanenv`, which **drops every host environment variable**
except a `WANDB_*` whitelist. So `$INTERSCALE_FIG_DIR` and `$INTERSCALE_REPO` do not reach the
script inside the container, so no configuration may be env-var-only.

A helper `.py` that you submit directly takes a `--fig-dir` flag and sets
`os.environ["INTERSCALE_FIG_DIR"]` from it before calling `load()` — that is what
`figures/F4_melton_analysis/g_gene_programs.py:106,142` does. A figure notebook and its twin
take no arguments and write to `cfg.fig_dir(FIG_ID)`, because argparse in a notebook cell fails
under Jupyter.

What you submit to SLURM is the notebook's `py:percent` twin, not the `.ipynb`. The twin
therefore has to run headless: no `get_ipython()`, no `%` magics, no `display()`-only output.
Anything the notebook shows inline must also be written to `figures/<FIG_ID>/`.

## Stale trees

These predate the layout above. They are exploratory output from the previous setup, not
manuscript panels. Do not add to them; when the paper needs one of these plots, give it a
figure id and rebuild it under `notebooks/figures/<FIG_ID>/`.

- `figures/melton25/`, `figures/legnini23/`, `figures/damond19/`,
  `figures/reconstruction_baselines/` — dataset-named output trees written by `scripts/` and
  old notebooks.
- `config_files/hyperparameter.yaml` — a wandb sweep definition. No code reads it; only prose
  comments mention it.
- `scripts/classification/` — a second, independent config system (`models.yaml`, `configs/`,
  its own `fig_root()`). Leave it alone unless you are working on classification benchmarks.
- `paths.py` at the repo root — unimported, and its `DATA_DIR` points at a `data/` directory
  that does not exist. Superseded by `config_files/paths.yml`. Use `cfg` instead.

## Migration status

Nothing has moved yet. Each row says what a rule above assumes, what the tree holds today, and
the change that closes the gap. **Every step adds a file or edits one in place — no step
deletes or moves anything.**

| Rule above | Today | Change it needs |
|---|---|---|
| `config_files/figures.yml` | the file is `figures/config.yml` | write the new file; point `SENTINEL` (`src/configs/repro_config.py:76`) at it; extend the hardcoded search in `src/figure_style.py:44-45`. Keep `figures/config.yml` as the fallback — ~15 legacy scripts open it by literal path |
| `cfg.path("data_root")` | no such method | write `config_files/paths.yml` (project root, data root, scratch); read it in `ReproConfig.__init__` and add `path()` |
| `notebooks/exploration/<dataset>/` | notebooks sit at `notebooks/<dataset>/` | `git mv` each dataset folder under `exploration/`; update `[tool.jupytext.formats]` in `pyproject.toml` |
| figure notebook paired in place | `[tool.jupytext.formats]` maps `notebooks/` → `scripts/`, which would split a figure folder across two directories | add `notebooks/figures/jupytext.toml` holding `formats = "ipynb,py:percent"` so the twin sits beside the notebook. Verify jupytext honours the directory-level config before relying on it |
| `figures/` holds `F*`/`SF*` only | four `F*`/`SF_*` folders still hold their own `.py`, `.qmd` and `.sbatch`, plus four dataset trees | move each figure's code to `notebooks/figures/<FIG_ID>/` when you next touch that figure |
| PNG only | the existing scripts write paired `.pdf` + `.png` + `.csv` | applies to new figures. Leave the existing panels as they are |

## Porting a notebook

1. Write `notebooks/figures/<FIG_ID>/<name>.ipynb` following the rules above.
2. Verify it against the source notebook's **executed outputs** — cell counts, and the numbers
   behind each panel. A difference means the port changed the analysis; investigate it rather
   than accepting it.
3. Move the source notebook to `notebooks/_archive/`, add a first cell saying which notebook
   replaced it, and add a row to `notebooks/_archive/README.md`.

## Conventions

- numpy-style docstrings; ruff (`line-length = 119`, pydocstyle `D` selected), black (120),
  isort. Run `pre-commit run --files <paths>` before committing.
- Every notebook is jupytext-paired as `py:percent`, enforced by the pre-commit hook.
- `figures/` is **not** git-ignored. The outputs are ignored by the extension rules in
  `.gitignore` (`*.png`, `*.pdf`, `*.csv`, …). Do not re-add a `figures/` line to `.gitignore`.
- `*.json` is not ignored, so `provenance.json` files are tracked on purpose.
