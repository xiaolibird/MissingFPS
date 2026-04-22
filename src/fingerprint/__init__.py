"""
src/fingerprint — Fingerprint Layer
========================================
Computes static (10-dim) and dynamic fingerprints:
  V2 (current): 10-dim method-agnostic landscape descriptors
  V1 (legacy):  31-dim per-method degradation slopes
"""

from .decoupling import compute_decoupling_matrix, coupling_weights
from .dynamic import DynamicFingerprint, compute_dynamic, compute_dynamic_v1
from .perturbation import (
    PROBE_METHODS,
    compute_all_perturbation_fps,
    compute_perturbation_response,
    perturbation_dim_names,
    quick_probe_perturbation,
)
from .static import StaticFingerprint, compute_static, compute_static_extended

__all__ = [
    "StaticFingerprint",
    "DynamicFingerprint",
    "compute_static",
    "compute_static_extended",
    "compute_dynamic",
    "compute_dynamic_v1",
    "compute_decoupling_matrix",
    "coupling_weights",
    "compute_perturbation_response",
    "compute_all_perturbation_fps",
    "perturbation_dim_names",
    "quick_probe_perturbation",
    "PROBE_METHODS",
]
