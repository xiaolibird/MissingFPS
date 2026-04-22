"""
fingerprint/perturbation.py — Perturbation-Response Fingerprint
================================================================
Levine-style SARA scores quantifying each method's sensitivity to
data quality perturbations, computed per dataset from sweep raw AUCs.

Reference:
    Levine et al. (2015) Ch5, Eq 5.4:
    score = sgn(E[φ_s] − E[φ_b]) × (1 − p) × EMD(φ_b, φ_s)

    φ_b = AUC distribution at basal (clean) condition
    φ_s = AUC distribution at stressed (degraded) condition
    EMD  = Earth Mover's Distance (Wasserstein-1)
    p    = Mann-Whitney U test p-value

Each method's response to 3 representative quality perturbations is
summarized as a single SARA score, producing an M-dimensional
perturbation-response fingerprint per dataset.

Analogy to Levine Ch5:
    Levine:  14 markers × 16 perturbations  = 224-dim signaling phenotype
    Ours:    M methods  × 3 stress conditions = M-dim perturbation-response FP
                         (aggregated per method)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np

if TYPE_CHECKING:
    from sweep.engine import SweepResult

log = logging.getLogger(__name__)

# ── Reference conditions ─────────────────────────────────────────────────────

# Baseline = cleanest available condition ("unstimulated")
BASELINE_CONDITION = (0.0, 1.0, "MCAR")

# Three representative stress conditions spanning degradation axes
# (miss_rate, label_rate, mechanism)
STRESS_CONDITIONS: List[Tuple[float, float, str]] = [
    (0.5, 0.2, "MCAR"),   # high missingness stress
    (0.0, 0.05, "MCAR"),  # label scarcity stress
    (0.3, 0.2, "MNAR"),   # mechanism-shift stress
]


def compute_perturbation_response(
    sweep_result: "SweepResult",
    methods: Optional[List[str]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """Compute SARA perturbation-response vector for one dataset.

    For each method, computes the mean SARA score across available
    stress conditions vs the clean baseline.  Each individual SARA
    score follows Levine Eq 5.4:

        score = sgn(Δmedian) × (1 − p_MannWhitney) × EMD

    Parameters
    ----------
    sweep_result : SweepResult
        Must have ``auc_raw`` populated (30-repeat distributions).
    methods : list of str, optional
        Fixed method ordering.  If ``None``, discovers from sweep_result.

    Returns
    -------
    perturbation_fp : np.ndarray, shape (M,)
        One SARA score per method.  Range approximately [−1, 1].
    method_names : list of str
        Method name for each dimension (same order as fp).
    """
    from .dynamic import _emd_score

    if methods is None:
        methods = sweep_result.methods  # sorted

    auc_raw = sweep_result.auc_raw
    miss_rates = sweep_result.missing_rates
    label_rates = sweep_result.label_rates

    fp = np.zeros(len(methods), dtype=np.float32)

    for m_idx, method in enumerate(methods):
        # Baseline AUC distribution (30 repeats at clean condition)
        baseline_key = _find_nearest_key(
            auc_raw, method, *BASELINE_CONDITION, miss_rates, label_rates,
        )
        if baseline_key is None or baseline_key not in auc_raw:
            continue
        baseline_aucs = np.array(auc_raw[baseline_key], dtype=float)

        # SARA score vs each stress condition
        sara_scores: List[float] = []
        for stress_mr, stress_lr, stress_mech in STRESS_CONDITIONS:
            # Skip condition if mechanism not available (e.g. Route-B has no MNAR)
            available_mechs = set(k[3] for k in auc_raw if k[0] == method)
            if stress_mech not in available_mechs:
                continue

            stress_key = _find_nearest_key(
                auc_raw, method, stress_mr, stress_lr, stress_mech,
                miss_rates, label_rates,
            )
            if stress_key is None or stress_key not in auc_raw:
                continue
            stress_aucs = np.array(auc_raw[stress_key], dtype=float)

            sara = _emd_score(baseline_aucs, stress_aucs)
            sara_scores.append(sara)

        if sara_scores:
            fp[m_idx] = float(np.mean(sara_scores))

    return fp, methods


def compute_all_perturbation_fps(
    sweep_results: Dict[str, "SweepResult"],
) -> Tuple[np.ndarray, List[str], List[str]]:
    """Compute perturbation-response FPs for all datasets.

    Parameters
    ----------
    sweep_results : dict of {dataset_name: SweepResult}

    Returns
    -------
    raw_fps : np.ndarray, shape (N_datasets, M_methods)
        Raw SARA scores per dataset × method.
    dataset_names : list of str
        Dataset name for each row.
    method_names : list of str
        Method name for each column (sorted, union of all sweeps).
    """
    # Discover consistent method ordering across all sweeps
    all_methods: set = set()
    for sr in sweep_results.values():
        all_methods.update(sr.methods)
    method_names = sorted(all_methods)

    dataset_names = sorted(sweep_results.keys())
    raw_fps = np.zeros(
        (len(dataset_names), len(method_names)), dtype=np.float32,
    )

    for i, ds_name in enumerate(dataset_names):
        fp, _ = compute_perturbation_response(
            sweep_results[ds_name], methods=method_names,
        )
        raw_fps[i] = fp

    log.info(
        f"[PerturbationFP] Computed for {len(dataset_names)} datasets, "
        f"{len(method_names)} methods → shape {raw_fps.shape}"
    )
    return raw_fps, dataset_names, method_names


# ── Dimension names (populated after first computation) ──────────────────────

PERTURBATION_DIM_NAMES: List[str] = []  # filled by callers


def perturbation_dim_names(method_names: List[str]) -> List[str]:
    """Return dimension names for the perturbation FP."""
    return [f"pert_sara_{m}" for m in method_names]


# ── Quick-probe: lightweight perturbation for deployment ─────────────────────

# The 7 methods whose perturbation sensitivity is most discriminative
# (selected by Kruskal-Wallis discriminative weights on LODO-CV data).
# v10 alignment: missing_gct excluded from 19-method canonical set.
PROBE_METHODS: List[str] = [
    "appnp", "gcnii", "graphsgan",
    "mean_lr", "grape", "mean_xgb", "ch4_ch3",
]


def quick_probe_perturbation(
    dataset,
    probe_methods: Optional[List[str]] = None,
    seed: int = 42,
) -> np.ndarray:
    """Compute perturbation-response FP for a new dataset via quick probing.

    Runs each probe method once on baseline and 3 stress conditions,
    using simple AUC deltas as SARA proxies.  Total: 8 methods × 4
    conditions × 1 repeat = 32 method runs (~5–15 min).

    Empirically matches or exceeds the full 30-repeat SARA on LODO-CV
    (AUC 0.7164 vs 0.7140) because the ranking signal in the direction
    of degradation is more robust than distributional distance estimates.

    Parameters
    ----------
    dataset : EHRDataset
        The new dataset (with its natural missingness/labels).
    probe_methods : list of str, optional
        Methods to probe.  Defaults to ``PROBE_METHODS`` (top-8).
    seed : int

    Returns
    -------
    quick_fp : np.ndarray, shape (len(probe_methods),)
        Mean signed AUC delta per method across stress conditions.
    """
    from data.degradation import apply_degradation, trim_labels
    from methods import METHOD_REGISTRY

    if probe_methods is None:
        probe_methods = PROBE_METHODS

    def _run_once(method_name: str, ds) -> float:
        """Run one method on a dataset, return AUC."""
        method = METHOD_REGISTRY.get(method_name)
        try:
            result = method.run(ds, epochs=5, seed=seed)
            return result.metrics.get("auroc", 0.5)
        except Exception:
            return 0.5

    fp = np.zeros(len(probe_methods), dtype=np.float32)

    # Prepare stress conditions
    stress_datasets = []
    for stress_mr, stress_lr, stress_mech in STRESS_CONDITIONS:
        try:
            if stress_mech == "natural" or stress_mr == 0.0:
                stressed = trim_labels(dataset, label_rate=stress_lr, seed=seed)
            else:
                stressed = apply_degradation(
                    dataset,
                    missing_rate=stress_mr,
                    mechanism=stress_mech,
                    label_rate=stress_lr,
                    seed=seed,
                )
            stress_datasets.append(stressed)
        except Exception:
            stress_datasets.append(None)

    for m_idx, method_name in enumerate(probe_methods):
        baseline_auc = _run_once(method_name, dataset)

        deltas: List[float] = []
        for stressed in stress_datasets:
            if stressed is None:
                continue
            stress_auc = _run_once(method_name, stressed)
            deltas.append(float(np.clip(stress_auc - baseline_auc, -1, 1)))

        if deltas:
            fp[m_idx] = float(np.mean(deltas))

    return fp


# ── Helpers ──────────────────────────────────────────────────────────────────

def _find_nearest_key(
    auc_raw: Dict,
    method: str,
    target_mr: float,
    target_lr: float,
    target_mech: str,
    miss_rates: List[float],
    label_rates: List[float],
) -> Optional[tuple]:
    """Find the nearest grid key to (method, target_mr, target_lr, target_mech)."""
    if not miss_rates or not label_rates:
        return None
    nearest_mr = min(miss_rates, key=lambda x: abs(x - target_mr))
    nearest_lr = min(label_rates, key=lambda x: abs(x - target_lr))
    key = (method, nearest_mr, nearest_lr, target_mech)
    return key if key in auc_raw else None
