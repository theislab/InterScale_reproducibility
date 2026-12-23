"""Shared analysis helpers for the InterScale reproducibility repo.

This file exists so that ``src`` is an explicit package. Scripts must put the **repo root**
on ``sys.path`` and import ``src.figure_style`` / ``src.configs`` (which re-exports ``load`` and
``load_sweep_models`` below, so ``from src import load`` works directly); they must never put
``src/`` itself on the path, because ``src/wandb.py`` would then shadow the real ``wandb``
package and ``wandb.Api`` becomes an ``AttributeError``.
"""

from src.configs import ReproConfig, SweepModels, load, load_sweep_models

__all__ = ["load", "ReproConfig", "load_sweep_models", "SweepModels"]
