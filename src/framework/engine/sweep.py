"""
engine/sweep.py — Hyperparameter Sweep Engine
==============================================
Provides ``GridSearchSweep`` and ``RandomSearchSweep`` that iterate over
experiment configurations and collect all results into a tidy DataFrame.

Design
------
- Both sweeps accept a *base* ``ExperimentConfig`` and a *param_grid* dict
  mapping dotted config paths (e.g. ``"model.n_hidden"``) to lists of values.
- Each configuration is run via ``PipelineBuilder`` (so callbacks, logging,
  all infrastructure is reused automatically).
- Results are exported to a CSV and the best config is identified by a
  target metric (default: ``"auroc"``).
- Both sweep classes are lightweight and fully serialisable — easy to
  checkpoint and resume.

Usage
-----
>>> from framework.engine.sweep import GridSearchSweep
>>> sweep = GridSearchSweep(
...     base_cfg=ExperimentConfig(),
...     param_grid={
...         "model.n_hidden": [32, 64, 128],
...         "trainer.lr": [0.001, 0.01],
...         "model.dropout": [0.3, 0.5],
...     },
...     output_dir="runs/sweep_gcn",
... )
>>> best_cfg, best_score, results_df = sweep.run()
"""

from __future__ import annotations

import copy
import itertools
import json
import os
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from framework.core.config import ExperimentConfig

# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────────────────────


def _apply_overrides(base_cfg: ExperimentConfig, overrides: Dict[str, Any]) -> ExperimentConfig:
    """Return a copy of *base_cfg* with dotted-key overrides applied."""
    return base_cfg.copy(**overrides)


def _run_one(cfg: ExperimentConfig, verbose: bool = False) -> Dict[str, float]:
    """Run one experiment configuration and return the metrics summary."""
    # Import here to avoid circular imports
    from framework.pipeline import PipelineBuilder

    try:
        result = PipelineBuilder(cfg).run()
        # result is {metric: {"mean": ..., "std": ...}}
        return {k: v["mean"] for k, v in result.items()}
    except Exception as exc:
        if verbose:
            print(f"    [Sweep] Run failed: {exc}")
        return {}


@dataclass
class SweepResult:
    """One row in the sweep results table."""

    overrides: Dict[str, Any]
    metrics: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        row: Dict[str, Any] = {}
        row.update(self.overrides)
        row.update(self.metrics)
        return row


# ─────────────────────────────────────────────────────────────────────────────
# GridSearchSweep
# ─────────────────────────────────────────────────────────────────────────────


class GridSearchSweep:
    """Exhaustive grid search over a parameter grid.

    Parameters
    ----------
    base_cfg : ExperimentConfig
        Starting configuration. Every value not in *param_grid* is fixed.
    param_grid : dict
        Mapping from dotted config key → list of candidate values.
        e.g. ``{"model.n_hidden": [32, 64], "trainer.lr": [0.001, 0.01]}``
    output_dir : str
        Directory to write ``sweep_results.csv`` and ``best_config.yaml``.
    target_metric : str
        Metric name used to rank runs. Higher is better.
    verbose : bool
        If True, print progress to stdout.
    """

    def __init__(
        self,
        base_cfg: ExperimentConfig,
        param_grid: Dict[str, List[Any]],
        output_dir: str = "runs/sweep",
        target_metric: str = "auroc",
        verbose: bool = True,
    ) -> None:
        self.base_cfg = base_cfg
        self.param_grid = param_grid
        self.output_dir = output_dir
        self.target_metric = target_metric
        self.verbose = verbose

    @property
    def n_combinations(self) -> int:
        total = 1
        for v in self.param_grid.values():
            total *= len(v)
        return total

    def run(self) -> Tuple[ExperimentConfig, float, pd.DataFrame]:
        """Execute the full grid and return (best_cfg, best_score, results_df)."""
        os.makedirs(self.output_dir, exist_ok=True)
        keys = list(self.param_grid.keys())
        values = list(self.param_grid.values())
        combos = list(itertools.product(*values))

        results: List[SweepResult] = []
        best_score = float("-inf")
        best_cfg: Optional[ExperimentConfig] = None

        if self.verbose:
            print(f"[GridSearch] {len(combos)} combinations × {keys}")

        for i, combo in enumerate(combos):
            overrides = dict(zip(keys, combo))
            cfg = _apply_overrides(self.base_cfg, overrides)
            cfg.logging.output_root = self.output_dir
            cfg.logging.run_name = f"grid_{i:04d}"

            if self.verbose:
                print(f"  [{i+1}/{len(combos)}] {overrides}")

            metrics = _run_one(cfg, verbose=self.verbose)
            results.append(SweepResult(overrides=overrides, metrics=metrics))

            score = metrics.get(self.target_metric, float("-inf"))
            if score > best_score:
                best_score = score
                best_cfg = copy.deepcopy(cfg)

        df = pd.DataFrame([r.to_dict() for r in results])
        df.to_csv(os.path.join(self.output_dir, "sweep_results.csv"), index=False)

        if best_cfg is not None:
            best_cfg.to_yaml(os.path.join(self.output_dir, "best_config.yaml"))
            if self.verbose:
                print(f"[GridSearch] Best {self.target_metric}={best_score:.4f}")

        return best_cfg or self.base_cfg, best_score, df


# ─────────────────────────────────────────────────────────────────────────────
# RandomSearchSweep
# ─────────────────────────────────────────────────────────────────────────────


class RandomSearchSweep:
    """Random hyperparameter search.

    Parameters
    ----------
    base_cfg : ExperimentConfig
    param_grid : dict
        Same format as ``GridSearchSweep`` (lists of candidates per key).
    n_trials : int
        How many random configurations to sample.
    output_dir, target_metric, verbose : same as ``GridSearchSweep``.
    seed : int
        Seed for the random sampler (configuration sampling, not model seed).
    """

    def __init__(
        self,
        base_cfg: ExperimentConfig,
        param_grid: Dict[str, List[Any]],
        n_trials: int = 20,
        output_dir: str = "runs/random_sweep",
        target_metric: str = "auroc",
        verbose: bool = True,
        seed: int = 42,
    ) -> None:
        self.base_cfg = base_cfg
        self.param_grid = param_grid
        self.n_trials = n_trials
        self.output_dir = output_dir
        self.target_metric = target_metric
        self.verbose = verbose
        self.seed = seed

    def run(self) -> Tuple[ExperimentConfig, float, pd.DataFrame]:
        """Sample *n_trials* random configurations and return the best."""
        os.makedirs(self.output_dir, exist_ok=True)
        rng = random.Random(self.seed)
        keys = list(self.param_grid.keys())
        results: List[SweepResult] = []
        best_score = float("-inf")
        best_cfg: Optional[ExperimentConfig] = None

        if self.verbose:
            print(f"[RandomSearch] {self.n_trials} trials")

        for i in range(self.n_trials):
            overrides = {k: rng.choice(self.param_grid[k]) for k in keys}
            cfg = _apply_overrides(self.base_cfg, overrides)
            cfg.logging.output_root = self.output_dir
            cfg.logging.run_name = f"rand_{i:04d}"

            if self.verbose:
                print(f"  [{i+1}/{self.n_trials}] {overrides}")

            metrics = _run_one(cfg, verbose=self.verbose)
            results.append(SweepResult(overrides=overrides, metrics=metrics))

            score = metrics.get(self.target_metric, float("-inf"))
            if score > best_score:
                best_score = score
                best_cfg = copy.deepcopy(cfg)

        df = pd.DataFrame([r.to_dict() for r in results])
        csv_path = os.path.join(self.output_dir, "sweep_results.csv")
        df.to_csv(csv_path, index=False)

        if best_cfg is not None:
            best_cfg.to_yaml(os.path.join(self.output_dir, "best_config.yaml"))
            if self.verbose:
                print(f"[RandomSearch] Best {self.target_metric}={best_score:.4f}")

        return best_cfg or self.base_cfg, best_score, df

    def save_results(self, results: List[SweepResult]) -> None:
        """Persist intermediate results (useful for long sweeps)."""
        path = os.path.join(self.output_dir, "sweep_results_partial.json")
        with open(path, "w") as f:
            json.dump([r.to_dict() for r in results], f, indent=2)
