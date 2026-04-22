"""
src/sweep — Sweep Engine
=============================
Orchestrates the large-scale degradation sweep:
25 datasets × 84 conditions × 11 methods × 30 repeats.
"""

from .engine import SweepEngine, SweepResult
from .surface import aggregate_surfaces

__all__ = ["SweepEngine", "SweepResult", "aggregate_surfaces"]
