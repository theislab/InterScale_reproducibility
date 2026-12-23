"""One entry point for everything a figure script needs to know about its inputs.

A script under ``figures/<FIG_ID>/`` should say *which* figure it makes and *what it does*,
and nothing else. Where the data lives, which slides are the published examples, which sweep
a checkpoint came from and what the panels look like are all answered here.

    import sys
    from pathlib import Path

    REPO = Path(__file__).resolve().parents[2]      # figures/<FIG_ID>/script.py -> repo root
    sys.path.insert(0, str(REPO))                   # the ROOT, never REPO/"src" (see src/__init__)

    from src import load

    cfg = load()
    adata_path = cfg.dataset_path("melton25")       # -> .../melton25_pp.h5ad, via the registry
    slides = cfg.slides("melton25")                 # -> {'Ctrl': '1_12', 'T1D': '1_10'}
    st = cfg.style                                  # -> FigureStyle, rcParams already applied
    out = cfg.fig_dir("SF_X_melton_CTxCT")

Where each kind of value lives, and why:

``interscale/config_files/`` (the SIBLING repo)
    h5ad paths and ``results_root``. The models were trained against these, so a figure that
    states its own path can silently drift onto a different file than the checkpoints it
    loads -- which is exactly how ``4_a_decoder_stability.py`` ended up reading
    ``legnini23.h5ad`` while its checkpoints were trained on ``legnini23_pp.h5ad``.
``figures/config.yml`` (this repo)
    Palettes, rcParams, ``slide_examples``, ``gene_sets`` -- how figures *look* and which
    examples the publication shows.
``config_files/sweeps.yml`` (this repo)
    wandb entity/project and the sweep/run ids per analysis. These churn independently of
    the data paths and belong to the analyses, not to the package.
The figure script itself
    Analysis parameters (radius, permutation count, cutoffs). These *define* the analysis
    rather than sharing styling across figures, so centralising them would hide the thing a
    reader most needs to see.

The registry is read as plain YAML rather than through ``interscale.config.registry``: a
figure script needs the dataset's *path*, not a merged ``(dataset, task)`` yacs config, and
reading the YAML keeps these scripts runnable in any environment with scanpy, without the
``interscale`` package installed. Nothing in ``registry.yaml`` overrides
``dataset.h5ad_data``, so the dataset file is authoritative; :func:`DatasetRegistry.path`
re-checks that and fails loudly if that ever stops being true.
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import yaml

# The three directory spellings for the CosMx pancreas data (notebooks/melton_jimenez_25/,
# notebooks/Cosmx/, figures/melton25/) and the two config spellings (`melton25`,
# `Melton_Jimenez`) all mean one dataset. Normalising here is what lets the canonical key be
# used everywhere without a breaking rename of the existing config.yml block.
DATASET_ALIASES = {
    "cosmx": "melton25",
    "cosmx_pancreas": "melton25",
    "melton_jimenez": "melton25",
    "melton_jimenez_25": "melton25",
    "melton25": "melton25",
    "legnini_23": "legnini23",
    "damond_19": "damond19",
    "chen_22": "chen22",
    "chen_2022": "chen22",
    "vannan_25": "vannan25",
}

# Sentinel that identifies the repo root. `figures/config.yml` is the right marker: it is the
# file every figure script needs, so a tree without it cannot run one anyway.
SENTINEL = Path("figures") / "config.yml"


def find_repo_root(start=None):
    """Walk upwards from ``start`` until the directory holding ``figures/config.yml``."""
    here = Path(start or Path.cwd()).resolve()
    for candidate in (here, *here.parents):
        if (candidate / SENTINEL).is_file():
            return candidate
    raise FileNotFoundError(
        f"no {SENTINEL} at or above {here}. Run this from inside the InterScale_reproducibility repo."
    )


def _git_sha(repo):
    """Short SHA of ``repo``, or None when it is not a git work tree."""
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


class DatasetRegistry:
    """Read-only view of the sibling repo's dataset registry."""

    def __init__(self, registry_path):
        self.path = Path(registry_path)
        if not self.path.is_file():
            raise FileNotFoundError(
                f"dataset registry not found: {self.path}\n"
                "The `interscale` repo is a SIBLING of this one. Point $INTERSCALE_REPO at it "
                "if it lives somewhere else."
            )
        self.registry = yaml.safe_load(self.path.read_text()) or {}
        if "datasets" not in self.registry:
            raise ValueError(f"{self.path} declares no `datasets:` block.")

    @property
    def datasets(self):
        """The dataset keys the registry defines, sorted."""
        return sorted(self.registry["datasets"])

    @property
    def results_root(self):
        """Root of the results tree, or None when the registry declares none."""
        root = self.registry.get("results_root")
        return Path(root) if root else None

    def _entry(self, dataset):
        datasets = self.registry["datasets"]
        if dataset not in datasets:
            raise KeyError(f"unknown dataset '{dataset}'. The registry knows: {', '.join(self.datasets)}")
        return datasets[dataset]

    def tasks(self, dataset):
        """The task keys registered for one dataset, sorted."""
        return sorted(self._entry(dataset).get("tasks") or {})

    def dataset_config(self, dataset):
        """Parsed ``datasets/<key>.yaml`` for one dataset."""
        entry = self._entry(dataset)
        rel = entry.get("config")
        if not rel:
            raise KeyError(f"registry entry '{dataset}' names no `config:` file.")
        return yaml.safe_load((self.path.parent / rel).read_text()) or {}

    def h5ad(self, dataset, task=None):
        """Absolute path to the h5ad the models for ``dataset`` were trained against."""
        entry = self._entry(dataset)

        # Guard the assumption this class is built on. If a pair ever starts overriding the
        # data file, reading the dataset yaml alone would quietly return the wrong one.
        for scope, overrides in [
            ("dataset", entry.get("overrides") or {}),
            *[(f"task {name}", (spec.get("overrides") or {})) for name, spec in (entry.get("tasks") or {}).items()],
        ]:
            if "dataset.h5ad_data" in overrides:
                if task is None or not scope.endswith(str(task)):
                    raise ValueError(
                        f"registry '{dataset}' overrides dataset.h5ad_data at {scope}; "
                        "resolve this through interscale.config.registry.resolve_config instead."
                    )
                return Path(overrides["dataset.h5ad_data"])

        path = (self.dataset_config(dataset).get("dataset") or {}).get("h5ad_data")
        if not path:
            raise KeyError(f"registry dataset '{dataset}' declares no dataset.h5ad_data.")
        return Path(path)


class ReproConfig:
    """Resolved view of every input a figure script needs."""

    def __init__(self, repo_root, interscale_repo, font_size=9):
        self.repo_root = Path(repo_root)
        self.interscale_repo = Path(interscale_repo)
        self._font_size = font_size
        self._style = None

        self.config_path = self.repo_root / SENTINEL
        self.config = yaml.safe_load(self.config_path.read_text()) or {}

        self.registry = DatasetRegistry(self.interscale_repo / "config_files" / "registry.yaml")

        sweeps_path = self.repo_root / "config_files" / "sweeps.yml"
        self.sweeps_path = sweeps_path
        self.sweeps = yaml.safe_load(sweeps_path.read_text()) if sweeps_path.is_file() else {}

        models_path = self.repo_root / "config_files" / "models.yml"
        self.models_path = models_path
        self.models = yaml.safe_load(models_path.read_text()) if models_path.is_file() else {}

        data_path = self.repo_root / "config_files" / "data.yml"
        self.data_path = data_path
        self.data_cfg = yaml.safe_load(data_path.read_text()) if data_path.is_file() else {}

        paths_path = self.repo_root / "config_files" / "paths.yml"
        self.paths_path = paths_path
        self.paths_cfg = yaml.safe_load(paths_path.read_text()) if paths_path.is_file() else {}

    # -- styling -----------------------------------------------------------------------------

    @property
    def style(self):
        """The shared :class:`~src.figure_style.FigureStyle`, constructed once, rcParams applied."""
        if self._style is None:
            from src.figure_style import FigureStyle

            self._style = FigureStyle(self.repo_root, font_size=self._font_size)
        return self._style

    # -- data --------------------------------------------------------------------------------

    @staticmethod
    def canonical(dataset):
        """Normalise any of the spellings in use to the registry's key."""
        return DATASET_ALIASES.get(str(dataset).lower(), str(dataset))

    def dataset_path(self, dataset, task=None, must_exist=True):
        """Absolute h5ad path for ``dataset``, as declared by the sibling registry."""
        key = self.canonical(dataset)
        path = self.registry.h5ad(key, task=task)
        if must_exist and not path.is_file():
            raise FileNotFoundError(f"registry dataset '{key}' points at a missing file: {path}")
        return path

    def results_root(self):
        """Root of the results tree declared by the registry."""
        return self.registry.results_root

    # -- figure semantics --------------------------------------------------------------------

    def slides(self, dataset):
        """The published example slides/FOVs for ``dataset``, as ``{condition: id}``.

        Looked up under the canonical key first, then under any alias, so the existing
        ``slide_examples.Melton_Jimenez`` block keeps working while new code says ``melton25``.
        """
        examples = self.config.get("slide_examples") or {}
        key = self.canonical(dataset)
        if key in examples:
            return dict(examples[key])
        for spelling, canon in DATASET_ALIASES.items():
            if canon == key:
                for written in examples:
                    if written.lower() == spelling:
                        return dict(examples[written])
        raise KeyError(
            f"no slide_examples for '{dataset}' in {self.config_path}. It has: {', '.join(sorted(examples))}"
        )

    def gene_set(self, dataset, name):
        """A named, order-preserving gene list from ``figures/config.yml``."""
        sets = (self.config.get("gene_sets") or {}).get(self.canonical(dataset)) or {}
        if name not in sets:
            raise KeyError(f"no gene_set '{name}' for '{dataset}'. It has: {', '.join(sorted(sets))}")
        return list(sets[name])

    # -- sweeps ------------------------------------------------------------------------------

    def sweep(self, dataset, analysis, arm=None):
        """Sweep ids for one analysis, as ``{arm: id}``, or one id when ``arm`` is given."""
        by_dataset = self.sweeps.get("sweeps") or {}
        key = self.canonical(dataset)
        if key not in by_dataset:
            raise KeyError(f"no sweeps for '{key}' in {self.sweeps_path}. It has: {', '.join(sorted(by_dataset))}")
        analyses = by_dataset[key] or {}
        if analysis not in analyses:
            raise KeyError(
                f"no sweep '{analysis}' for '{key}' in {self.sweeps_path}. " f"It has: {', '.join(sorted(analyses))}"
            )
        arms = dict(analyses[analysis] or {})
        if arm is None:
            return arms
        if arm not in arms:
            raise KeyError(f"sweep '{key}/{analysis}' has no arm '{arm}'. It has: {', '.join(sorted(arms))}")
        return arms[arm]

    def model(self, dataset):
        """The canonical trained model for ``dataset``, as ``{wandb_id, seed}``.

        ``wandb_id`` may be a sweep id or a single run id -- whichever
        :func:`src.sweep_models.load_sweep_models` is given resolves either.
        """
        by_dataset = self.models.get("models") or {}
        key = self.canonical(dataset)
        if key not in by_dataset:
            raise KeyError(f"no model for '{key}' in {self.models_path}. It has: {', '.join(sorted(by_dataset))}")
        entry = by_dataset[key]
        return {"wandb_id": entry["wandb_id"], "seed": entry["seed"]}

    def data(self, dataset):
        """Per-dataset obs column names for downstream analyses, from ``config_files/data.yml``.

        E.g. ``{"cell_type": "cell_type_coarse", "condition": "condition", "sample": "slide_fov",
        "sliding_window": "sliding_window_square"}``. Not the same thing as the registry's
        ``dataset.sample_key`` -- see that file's header comment.
        """
        by_dataset = self.data_cfg.get("data") or {}
        key = self.canonical(dataset)
        if key not in by_dataset:
            raise KeyError(f"no data config for '{key}' in {self.data_path}. It has: {', '.join(sorted(by_dataset))}")
        return dict(by_dataset[key])

    def path(self, name, must_exist=True):
        """One cluster path from ``config_files/paths.yml``, by its key under ``paths:``.

        For the roots that neither the dataset registry nor ``sweeps.yml`` records. Dataset h5ads
        are not among them: those resolve through the registry, via :meth:`dataset_path`.

        Parameters
        ----------
        name
            The key under ``paths:``.
        must_exist
            Raise when the path is not on this filesystem. On by default, because the failure a
            missing root causes otherwise surfaces far from here.
        """
        by_name = self.paths_cfg.get("paths") or {}
        if name not in by_name:
            raise KeyError(f"no path '{name}' in {self.paths_path}. It has: {', '.join(sorted(by_name))}")
        resolved = Path(by_name[name])
        if must_exist and not resolved.exists():
            raise FileNotFoundError(f"path '{name}' in {self.paths_path} does not exist: {resolved}")
        return resolved

    @property
    def wandb_entity(self):
        """The wandb entity the sweeps belong to."""
        return self.sweeps.get("entity")

    @property
    def wandb_project(self):
        """The wandb project the sweeps belong to."""
        return self.sweeps.get("project")

    def wandb_project_for(self, dataset):
        """The wandb project holding ``dataset``'s sweeps: its ``projects:`` entry, else ``project``."""
        return (self.sweeps.get("projects") or {}).get(self.canonical(dataset), self.wandb_project)

    @property
    def artifact_cache(self):
        """Where a sweep's downloaded checkpoints are cached, one subdirectory per run id.

        Declared as ``artifact_cache:`` in ``config_files/sweeps.yml``, because it belongs to the
        sweeps rather than to the data. Falls back to ``<results_root>/../../wandb_artifacts``,
        which is the tree the existing notebooks already write into -- the registry's
        ``results_root`` is ``<project>/results/revisions/``, so two levels up is ``<project>``.
        """
        declared = self.sweeps.get("artifact_cache")
        if declared:
            return Path(declared)
        root = self.results_root()
        if root is None:
            raise KeyError(
                f"no `artifact_cache:` in {self.sweeps_path} and the registry declares no "
                "results_root to derive one from. Pass artifact_dir= explicitly."
            )
        return root.parents[1] / "wandb_artifacts"

    # -- outputs -----------------------------------------------------------------------------

    def fig_root(self):
        """Figure root; override with ``$INTERSCALE_FIG_DIR`` to write outside the repo."""
        return Path(os.environ.get("INTERSCALE_FIG_DIR", self.repo_root / "figures"))

    def fig_dir(self, figure_id, mkdir=True):
        """Output directory for one manuscript figure, e.g. ``SF_X_melton_CTxCT``."""
        out = self.fig_root() / figure_id
        if mkdir:
            out.mkdir(parents=True, exist_ok=True)
        return out

    def write_provenance(self, figure_id, *, datasets=(), params=None, extra=None, filename="provenance.json"):
        """Record what this run actually resolved to, next to the panels it produced.

        Dataset paths come from the sibling repo, so without this the figure folder cannot
        answer "which file made this" on its own. Written on every run, so a stale figure and
        a fresh provenance file never disagree silently.

        ``filename`` exists because a figure folder can hold more than one analysis -- SF_X
        has three (cozi.py, GITIII_cci.py, CellAgentChat_cci.py). They would otherwise each
        overwrite the single ``provenance.json`` and the folder would record only whichever
        ran last. The default is unchanged, so the one-script folders keep the plain name.
        """
        out = self.fig_dir(figure_id)
        record = {
            "figure_id": figure_id,
            "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "repo": {"path": str(self.repo_root), "git_sha": _git_sha(self.repo_root)},
            "interscale": {"path": str(self.interscale_repo), "git_sha": _git_sha(self.interscale_repo)},
            "registry": str(self.registry.path),
            "style_config": str(self.config_path),
            "datasets": {self.canonical(d): str(self.dataset_path(d, must_exist=False)) for d in datasets},
            "params": dict(params or {}),
        }
        record.update(extra or {})
        path = out / filename
        path.write_text(json.dumps(record, indent=2, default=str) + "\n")
        return path


def load(start=None, font_size=9):
    """Build the :class:`ReproConfig` for the repo containing ``start`` (default: cwd)."""
    repo_root = find_repo_root(start)
    env = os.environ.get("INTERSCALE_REPO")
    interscale_repo = Path(env) if env else repo_root.parent / "interscale"
    if not interscale_repo.is_dir():
        raise FileNotFoundError(
            f"the interscale repo is not at {interscale_repo}. It is a SIBLING of this repo; "
            "set $INTERSCALE_REPO if it lives elsewhere."
        )
    return ReproConfig(repo_root, interscale_repo, font_size=font_size)
