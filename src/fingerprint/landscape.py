"""
fingerprint/landscape.py — 8-Dimensional Method-Agnostic Landscape Descriptors
================================================================================
Pure AUROC-based landscape descriptors (no Brier dependency).

Dimensions d₁–d₈
-----------------
d₁ : baseline_dispersion     — std of AUC across methods at (min_mr, max_lr, MCAR)
d₂ : stress_dispersion       — std of AUC across methods at (min(max_mr,0.4), max(min_lr,0.1), MCAR)
d₃ : mean_degradation        — mean slope of AUC vs miss_rate (MCAR, lr≈0.2)
d₄ : mnar_mcar_gap           — mean(AUC_MNAR − AUC_MCAR) at mr≈0.3, lr≈0.2
d₅ : winner_stability        — frac of MCAR cells where baseline winner dominates
d₆ : winner_diversity        — frac of methods winning ≥1 cell (MCAR + MNAR)
d₇ : label_efficiency_spread — std of AUC vs label_rate slopes (MCAR, mr≈0)
d₈ : pareto_approx           — frac methods with AUC > mean − 0.5·std at eval condition
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

import numpy as np

if TYPE_CHECKING:
    from sweep.engine import SweepResult

LANDSCAPE_DIM_NAMES: List[str] = [
    "baseline_dispersion",
    "stress_dispersion",
    "mean_degradation",
    "mnar_mcar_gap",
    "winner_stability",
    "winner_diversity",
    "label_efficiency_spread",
    "pareto_approx",
]


def compute_landscape_descriptors(
    sweep_result: "SweepResult",
    methods: Optional[List[str]] = None,
) -> np.ndarray:
    """Compute 8-dim landscape descriptor vector from sweep results.

    Parameters
    ----------
    sweep_result : SweepResult
        Must have a non-empty `auc_mean` dict keyed by
        (method, miss_rate, label_rate, mechanism).
    methods : List[str], optional
        Subset of methods to use. Defaults to all methods in sweep_result.

    Returns
    -------
    np.ndarray, shape (8,), dtype float32
        All dimensions clipped to [0, 1] where applicable.
    """
    auc_mean = sweep_result.auc_mean
    if not auc_mean:
        return np.zeros(8, dtype=np.float32)

    if methods is None:
        methods = sorted(set(k[0] for k in auc_mean))

    miss_rates = sorted(set(k[1] for k in auc_mean))
    label_rates = sorted(set(k[2] for k in auc_mean))

    min_mr = miss_rates[0] if miss_rates else 0.0
    max_mr = miss_rates[-1] if miss_rates else 0.0
    min_lr = label_rates[0] if label_rates else 1.0
    max_lr = label_rates[-1] if label_rates else 1.0

    def _auc_at(mr_target: float, lr_target: float, mech: str) -> dict:
        """Return {method: auc} at grid point closest to (mr_target, lr_target, mech)."""
        result = {}
        for method in methods:
            best_key = None
            best_dist = float("inf")
            for k in auc_mean:
                if k[0] != method or k[3] != mech:
                    continue
                dist = abs(k[1] - mr_target) + abs(k[2] - lr_target)
                if dist < best_dist:
                    best_dist = dist
                    best_key = k
            if best_key is not None:
                result[method] = auc_mean[best_key]
        return result

    # ── d₁: baseline_dispersion ───────────────────────────────────────────────
    baseline_aucs = _auc_at(min_mr, max_lr, "MCAR")
    d1 = float(np.std(list(baseline_aucs.values()))) if baseline_aucs else 0.0
    d1 = float(np.clip(d1, 0.0, 1.0))  # F-20 fix: normalize to [0,1]

    # ── d₂: stress_dispersion ─────────────────────────────────────────────────
    stress_mr = min(max_mr, 0.4)
    stress_lr = max(min_lr, 0.1)
    stress_aucs = _auc_at(stress_mr, stress_lr, "MCAR")
    d2 = float(np.std(list(stress_aucs.values()))) if stress_aucs else 0.0
    d2 = float(np.clip(d2, 0.0, 1.0))  # F-20 fix: normalize to [0,1]

    # ── d₃: mean_degradation (slope of AUC vs miss_rate, MCAR, lr≈0.2) ───────
    lr_ref = min(label_rates, key=lambda lr: abs(lr - 0.2))
    slopes = []
    for method in methods:
        pts = []
        for mr in miss_rates:
            k = _best_key_for(auc_mean, method, mr, lr_ref, "MCAR")
            if k is not None:
                pts.append((mr, auc_mean[k]))
        if len(pts) >= 2:
            xs = np.array([p[0] for p in pts])
            ys = np.array([p[1] for p in pts])
            slope = float(np.polyfit(xs, ys, 1)[0])
            slopes.append(slope)
    d3 = float(np.mean(slopes)) if slopes else 0.0
    # Negate and clip: larger positive d3 means faster degradation
    d3 = float(np.clip(-d3, 0.0, 1.0))

    # ── d₄: mnar_mcar_gap (mean AUC_MNAR − AUC_MCAR at mr≈0.3, lr≈0.2) ─────
    mr_ref = min(miss_rates, key=lambda mr: abs(mr - 0.3))
    gaps = []
    for method in methods:
        aucs_mcar = _auc_at(mr_ref, lr_ref, "MCAR")
        aucs_mnar = _auc_at(mr_ref, lr_ref, "MNAR")
        if method in aucs_mcar and method in aucs_mnar:
            gaps.append(aucs_mnar[method] - aucs_mcar[method])
    d4 = float(np.mean(gaps)) if gaps else 0.0
    # Clip to [-1, 1] range and normalise to [0, 1]
    d4 = float(np.clip((d4 + 1.0) / 2.0, 0.0, 1.0))

    # ── d₅: winner_stability ──────────────────────────────────────────────────
    if baseline_aucs:
        baseline_winner = max(baseline_aucs, key=baseline_aucs.get)
    else:
        baseline_winner = methods[0] if methods else ""

    total_cells = 0
    winner_cells = 0
    for mr in miss_rates:
        for lr in label_rates:
            cell_aucs = _auc_at(mr, lr, "MCAR")
            if cell_aucs:
                total_cells += 1
                if max(cell_aucs, key=cell_aucs.get) == baseline_winner:
                    winner_cells += 1
    d5 = float(winner_cells / total_cells) if total_cells > 0 else 0.0

    # ── d₆: winner_diversity ──────────────────────────────────────────────────
    winning_methods: set = set()
    for mech in ("MCAR", "MNAR"):
        for mr in miss_rates:
            for lr in label_rates:
                cell_aucs = _auc_at(mr, lr, mech)
                if cell_aucs:
                    winning_methods.add(max(cell_aucs, key=cell_aucs.get))
    d6 = float(len(winning_methods) / len(methods)) if methods else 0.0
    d6 = float(np.clip(d6, 0.0, 1.0))

    # ── d₇: label_efficiency_spread ───────────────────────────────────────────
    mr_near_zero = min(miss_rates, key=lambda mr: abs(mr - 0.0))
    lr_slopes = []
    for method in methods:
        pts = []
        for lr in label_rates:
            k = _best_key_for(auc_mean, method, mr_near_zero, lr, "MCAR")
            if k is not None:
                pts.append((lr, auc_mean[k]))
        if len(pts) >= 2:
            xs = np.array([p[0] for p in pts])
            ys = np.array([p[1] for p in pts])
            slope = float(np.polyfit(xs, ys, 1)[0])
            lr_slopes.append(slope)
    d7 = float(np.std(lr_slopes)) if lr_slopes else 0.0
    d7 = float(np.clip(d7, 0.0, 1.0))  # F-20 fix: normalize to [0,1]

    # ── d₈: pareto_approx (frac methods above mean − 0.5·std at eval cond) ───
    eval_aucs = _auc_at(0.3, 0.2, "MCAR")
    if eval_aucs:
        vals = np.array(list(eval_aucs.values()))
        threshold = vals.mean() - 0.5 * vals.std()
        d8 = float(np.mean(vals >= threshold))
    else:
        d8 = 0.5

    return np.array([d1, d2, d3, d4, d5, d6, d7, d8], dtype=np.float32)


def _best_key_for(
    auc_mean: dict,
    method: str,
    target_mr: float,
    target_lr: float,
    mech: str,
):
    """Return the closest key in auc_mean for (method, mr, lr, mech), or None."""
    best_key = None
    best_dist = float("inf")
    for k in auc_mean:
        if k[0] != method or k[3] != mech:
            continue
        dist = abs(k[1] - target_mr) + abs(k[2] - target_lr)
        if dist < best_dist:
            best_dist = dist
            best_key = k
    return best_key
