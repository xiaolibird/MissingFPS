"""
src/augmentation/instance_augmentor.py
Constructive Instance Space Population via Quality Perturbation

Reference:
    Levine et al. (Cell 2015) — perturbation-response profiling to reveal
    hidden functional states; analogously, quality perturbations reveal
    hidden data quality structures that determine method suitability.
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class AugmentedInstance:
    """One augmented meta-instance: degraded dataset + fingerprint + method AUCs."""
    instance_name: str          # e.g. "eicu_03__moderate_mcar"
    base_dataset: str           # e.g. "eicu_03" — for LODO fold partitioning
    static_fp: np.ndarray       # (11,) — 10-dim original + Little's test
    method_aucs: Dict[str, float]
    best_method: str
    degradation_tag: str        # e.g. "moderate_mcar"
    missing_rate_injected: float
    label_rate_applied: float
    mechanism: str              # "natural" | "MCAR" | "MNAR"
    littles_test_pvalue: float
    perturbation_fp: Optional[np.ndarray] = None  # (M,) SARA scores, shared per base


# Representative degradation grid — 6 conditions per base dataset
# (miss_rate, label_rate, mechanism, tag)
AUGMENTATION_GRID: List[Tuple[float, float, str, str]] = [
    (0.00, 0.50, "natural",  "baseline_halflabel"),
    (0.10, 0.60, "MCAR",     "light_mcar"),
    (0.30, 0.20, "MCAR",     "moderate_mcar"),
    (0.50, 0.10, "MCAR",     "heavy_mcar"),
    (0.20, 0.40, "MNAR",     "moderate_mnar"),
    (0.40, 0.10, "MNAR",     "heavy_mnar"),
]


def augment_dataset(
    base_dataset,       # EHRDataset
    sweep_result,       # SweepResult with .auc_mean
    seed: int = 42,
) -> List[AugmentedInstance]:
    """Generate augmented instances for one base dataset.

    Does NOT rerun any model — AUCs come from existing sweep checkpoints,
    and fingerprints are recomputed on the degraded data (millisecond ops).

    Parameters
    ----------
    base_dataset : EHRDataset
    sweep_result : SweepResult
    seed : int

    Returns
    -------
    List[AugmentedInstance] — up to 6 per base dataset
    """
    from augmentation.littles_test import littles_mcar_test
    from data.degradation import apply_degradation
    from fingerprint.static import compute_static

    instances = []
    base_name = base_dataset.name

    for cond_idx, (mr, lr, mech, tag) in enumerate(AUGMENTATION_GRID):
        instance_name = f"{base_name}__{tag}"
        # F-21 fix: derive unique seed per condition to avoid identical
        # RNG state across all augmentation conditions
        cond_seed = seed + cond_idx * 1000

        # Step 1: execute degradation (or keep original missingness)
        if mech == "natural":
            # Keep natural missingness; only trim labels
            from data.degradation import trim_labels
            try:
                degraded = trim_labels(base_dataset, label_rate=lr, seed=cond_seed)
            except Exception as e:
                log.warning(f"  Label trim failed for {instance_name}: {e}")
                continue
        else:
            try:
                degraded = apply_degradation(
                    base_dataset,
                    missing_rate=mr,
                    mechanism=mech,
                    label_rate=lr,
                    seed=cond_seed,
                )
            except Exception as e:
                log.warning(f"  Degradation failed for {instance_name}: {e}")
                continue

        # Step 2: compute static fingerprint (10-dim) on degraded data
        try:
            static_fp_10 = compute_static(degraded)
        except Exception as e:
            log.warning(f"  Static fp failed for {instance_name}: {e}")
            continue

        # Step 3: Little's MCAR test → 11th dimension
        try:
            littles_p = littles_mcar_test(degraded.X, degraded.M)
        except Exception as e:
            log.warning(f"  Little's test failed for {instance_name}: {e}")
            littles_p = 1.0

        # f₁₁ = -log10(p), clipped to [0, 30]
        f11 = float(np.clip(-np.log10(max(littles_p, 1e-300)), 0.0, 30.0))
        static_fp_11 = np.append(static_fp_10, f11).astype(np.float32)

        # Step 4: look up method AUCs from sweep result
        method_aucs = _lookup_aucs_from_sweep(sweep_result, mr, lr, mech)

        if not method_aucs:
            log.warning(f"  No AUC data for {instance_name} at ({mr}, {lr}, {mech})")
            continue

        best_method = max(method_aucs, key=method_aucs.get)

        instances.append(AugmentedInstance(
            instance_name=instance_name,
            base_dataset=base_name,
            static_fp=static_fp_11,
            method_aucs=method_aucs,
            best_method=best_method,
            degradation_tag=tag,
            missing_rate_injected=mr,
            label_rate_applied=lr,
            mechanism=mech,
            littles_test_pvalue=littles_p,
        ))
        log.info(
            f"    {instance_name}: fp_mean={static_fp_11.mean():.3f}, "
            f"best={best_method}, f11={f11:.2f}, little_p={littles_p:.2e}"
        )

    return instances


def _lookup_aucs_from_sweep(
    sweep_result,
    target_mr: float,
    target_lr: float,
    target_mech: str,
) -> Dict[str, float]:
    """Find method AUCs from sweep_result closest to (mr, lr, mech).

    For "natural" (baseline), uses effective_mech="MCAR" since at mr=0
    MCAR and MNAR are equivalent.

    Parameters
    ----------
    sweep_result : SweepResult
        Keys of auc_mean: (method, miss_rate, label_rate, mechanism)
    """
    if not sweep_result.auc_mean:
        return {}

    effective_mech = "MCAR" if target_mech == "natural" else target_mech

    methods = sorted(set(k[0] for k in sweep_result.auc_mean))
    result: Dict[str, float] = {}

    for method in methods:
        best_key = None
        best_dist = float("inf")
        for k in sweep_result.auc_mean:
            if k[0] != method:
                continue
            if target_mech != "natural" and k[3] != effective_mech:
                continue
            dist = abs(k[1] - target_mr) + abs(k[2] - target_lr)
            if dist < best_dist:
                best_dist = dist
                best_key = k

        if best_key is not None:
            result[method] = sweep_result.auc_mean[best_key]

    return result
