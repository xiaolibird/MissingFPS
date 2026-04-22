"""
pipeline.py — High-Level Pipeline Orchestrator
================================================
Assembles and runs a full experiment from a YAML config in one call.

Usage (script):
    python -m framework.pipeline --config configs/kidney.yaml

Usage (Python):
    from framework.pipeline import PipelineBuilder
    result = PipelineBuilder.from_yaml("configs/kidney.yaml").run()

The orchestrator:
  1. Loads ExperimentConfig from YAML
  2. Instantiates Dataset via registry
  3. Instantiates GraphBuilder via registry (applied during dataset.load)
  4. Instantiates Model and Trainer via registry
  5. Instantiates Evaluator with the requested metrics
  6. Sets up ExperimentLogger (creates run/ directory)
  7. Loops over n_repeats: dataset.load → trainer.fit → logger.log_metrics
  8. Calls logger.finalize() → writes metrics_summary.json
  9. Returns the summary dict
"""

from __future__ import annotations

import argparse
import random
from typing import Any, Dict, List

import numpy as np
import torch

from framework.core.config import ExperimentConfig
from framework.core.registry import REGISTRY
from framework.engine.callbacks import Callback
from framework.engine.evaluation import Evaluator
from framework.engine.logger import ExperimentLogger


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


class PipelineBuilder:
    """Fluent builder that assembles and runs a complete experiment.

    Example
    -------
    >>> result = (
    ...     PipelineBuilder.from_yaml("configs/gcn_kidney.yaml")
    ...     .run()
    ... )
    >>> print(result["auroc"])
    """

    def __init__(self, cfg: ExperimentConfig) -> None:
        self.cfg = cfg
        self._callbacks: List[Callback] = []

    # ── Constructors ──────────────────────────────────────────────────────────

    @classmethod
    def from_yaml(cls, path: str) -> "PipelineBuilder":
        return cls(ExperimentConfig.from_yaml(path))

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PipelineBuilder":
        return cls(ExperimentConfig.from_dict(d))

    @classmethod
    def default(cls) -> "PipelineBuilder":
        return cls(ExperimentConfig())

    # ── Fluent setters ────────────────────────────────────────────────────────

    def with_model(self, model_type: str) -> "PipelineBuilder":
        self.cfg.model.model_type = model_type
        return self

    def with_dataset(self, dataset_type: str) -> "PipelineBuilder":
        self.cfg.data.dataset_type = dataset_type
        return self

    def with_builder(self, builder_type: str) -> "PipelineBuilder":
        self.cfg.graph.builder_type = builder_type
        return self

    def with_metrics(self, *names: str) -> "PipelineBuilder":
        self.cfg.evaluation.metrics = list(names)
        return self

    def with_output(self, path: str, run_name: str = "run") -> "PipelineBuilder":
        self.cfg.logging.output_root = path
        self.cfg.logging.run_name = run_name
        return self

    def with_callback(self, callback: Callback) -> "PipelineBuilder":
        """Append a custom ``Callback`` to the trainer's callback list.

        Default callbacks (EarlyStopping, LRScheduler, Logging) are always
        added automatically from config; callbacks registered here are
        *appended after* those defaults, so they run last in each hook.

        Example
        -------
        >>> from framework.engine import EarlyStoppingCallback
        >>> builder.with_callback(EarlyStoppingCallback(patience=30))
        """
        self._callbacks.append(callback)
        return self

    # ── Main run ──────────────────────────────────────────────────────────────

    def run(self) -> Dict[str, Any]:
        """Execute the full experiment and return the metrics summary."""
        cfg = self.cfg

        # ── Logger ────────────────────────────────────────────────────────────
        logger = ExperimentLogger(cfg)
        logger.setup()
        logger.info("=" * 60)
        logger.info(f"Experiment: {cfg.logging.run_name}")
        logger.info(f"  dataset : {cfg.data.dataset_type}")
        logger.info(f"  model   : {cfg.model.model_type}")
        logger.info(f"  builder : {cfg.graph.builder_type}")
        logger.info(f"  metrics : {cfg.evaluation.metrics}")
        logger.info(f"  repeats : {cfg.data.n_repeats}")
        logger.info("=" * 60)

        # ── Dataset ───────────────────────────────────────────────────────────
        dataset = REGISTRY.dataset.build(cfg.data.dataset_type)

        # ── Evaluator ─────────────────────────────────────────────────────────
        evaluator = Evaluator(cfg.evaluation.metrics)

        # ── Model factory (called per repeat to reset weights) ────────────────
        def _make_model():
            # Build with n_features and n_classes derived from first batch if available
            return REGISTRY.model.build(
                cfg.model.model_type,
                cfg={
                    "n_features": _n_features,
                    "n_classes": _n_classes,
                    "n_hidden": cfg.model.n_hidden,
                    "dropout": cfg.model.dropout,
                    "n_heads": cfg.model.n_heads,
                    "z_dim": cfg.model.z_dim,
                    **cfg.model.extra,
                },
            )

        # ── Trainer ───────────────────────────────────────────────────────────
        trainer = REGISTRY.trainer.build(
            cfg.trainer.trainer_type, cfg=cfg, callbacks=self._callbacks or None
        )

        # ── Repeat loop ───────────────────────────────────────────────────────
        _n_features: int = 0
        _n_classes: int = 2
        all_metrics = []

        for rep in range(cfg.data.n_repeats):
            logger.info(f"\n{'─' * 40}  Rep {rep + 1}/{cfg.data.n_repeats}")
            _set_seed(cfg.seed + rep)

            # Load data (each repeat gets its own random split)
            batch = dataset.load(cfg, rep=rep)
            _n_features = batch.graph.n_features
            # Infer n_classes from labels
            _n_classes = (
                int(batch.labels.max().item()) + 1
                if hasattr(batch.labels, "max")
                else 2
            )

            model = _make_model()
            metrics = trainer.fit(model, batch, evaluator, logger, rep=rep)
            all_metrics.append(metrics)

        # ── Summarise ─────────────────────────────────────────────────────────
        summary = logger.finalize()
        logger.info("\nFINAL SUMMARY:")
        for k, v in summary.items():
            logger.info(f"  {k}: {v['mean']:.4f} ± {v['std']:.4f}")

        return summary


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry-point
# ─────────────────────────────────────────────────────────────────────────────


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Framework Pipeline Runner")
    parser.add_argument(
        "--config", type=str, required=True, help="Path to YAML config file"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override model type (e.g. gcn, gat, graphsage)",
    )
    parser.add_argument(
        "--dataset", type=str, default=None, help="Override dataset type"
    )
    parser.add_argument(
        "--output", type=str, default=None, help="Override output root directory"
    )
    parser.add_argument(
        "--repeats", type=int, default=None, help="Override number of repeats"
    )
    args = parser.parse_args()

    builder = PipelineBuilder.from_yaml(args.config)
    if args.model:
        builder.with_model(args.model)
    if args.dataset:
        builder.with_dataset(args.dataset)
    if args.output:
        builder.with_output(args.output)
    if args.repeats:
        builder.cfg.data.n_repeats = args.repeats
    builder.run()


if __name__ == "__main__":
    _cli()
