"""
Framework: Modular Plug-and-Play EHR Graph Learning Pipeline
============================================================

Architecture layers:
  core/       - Registry, Config, Data structures
  engine/     - Trainer, Evaluator, Logger
  components/ - Registrable implementations (datasets, builders, models, metrics)
  pipeline.py - High-level orchestrator

Usage:
    from framework.pipeline import PipelineBuilder
    result = PipelineBuilder.from_yaml("configs/experiment.yaml").run()
"""

__version__ = "0.1.0"

from framework import components  # noqa: F401, E402

# Auto-import engine and components to trigger all @register decorators
from framework.engine import evaluation, trainer  # noqa: F401, E402
