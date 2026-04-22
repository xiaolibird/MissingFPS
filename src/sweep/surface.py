"""
sweep/surface.py — AUC Surface Aggregation
==========================================
Aggregates sweep results across datasets and generates summary statistics.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


def aggregate_surfaces(
    sweep_results: List["SweepResult"],
) -> Dict[str, np.ndarray]:
    """Aggregate AUC surfaces across multiple datasets.

    Parameters
    ----------
    sweep_results : List[SweepResult]
        Results from sweeping multiple datasets.

    Returns
    -------
    Dict with keys:
        "mean_surface"   : mean AUC per (method, miss_rate, label_rate, mechanism)
        "std_surface"    : std AUC per same key
        "rank_surface"   : mean rank per (method, miss_rate, label_rate, mechanism)
        "winner_map"     : best method per (miss_rate, label_rate, mechanism) as str
        "winner_count"   : count of wins per method
    """
    if not sweep_results:
        return {}

    # Collect all grid keys
    all_keys = set()
    for sr in sweep_results:
        all_keys.update(sr.auc_mean.keys())

    methods = sorted(set(k[0] for k in all_keys))
    miss_rates = sorted(set(k[1] for k in all_keys))
    label_rates = sorted(set(k[2] for k in all_keys))
    mechanisms = sorted(set(k[3] for k in all_keys))

    # Aggregate mean AUC across datasets
    aggregated_mean: Dict[Tuple, List[float]] = {}
    for sr in sweep_results:
        for key, auc in sr.auc_mean.items():
            if key not in aggregated_mean:
                aggregated_mean[key] = []
            aggregated_mean[key].append(auc)

    mean_surface = {k: np.mean(v) for k, v in aggregated_mean.items()}
    std_surface = {k: np.std(v) for k, v in aggregated_mean.items()}

    # Compute rank surface: rank methods per (miss_rate, label_rate, mechanism)
    rank_counts: Dict[str, int] = {m: 0 for m in methods}
    winner_map: Dict[Tuple, str] = {}

    for mr in miss_rates:
        for lr in label_rates:
            for mech in mechanisms:
                cond_key = (mr, lr, mech)
                cond_aucs = {}
                for method in methods:
                    key = (method, mr, lr, mech)
                    if key in mean_surface:
                        cond_aucs[method] = mean_surface[key]

                if not cond_aucs:
                    continue

                best_method = max(cond_aucs, key=lambda m: cond_aucs[m])
                winner_map[cond_key] = best_method
                rank_counts[best_method] += 1

    return {
        "mean_surface": mean_surface,
        "std_surface": std_surface,
        "winner_map": winner_map,
        "winner_count": rank_counts,
        "methods": methods,
        "miss_rates": miss_rates,
        "label_rates": label_rates,
        "mechanisms": mechanisms,
    }


def compute_degradation_curves(
    sweep_results: List["SweepResult"],
    label_rate: float = 0.2,
    mechanism: str = "MCAR",
) -> Dict[str, Dict[str, np.ndarray]]:
    """Extract AUC degradation curves at a fixed label rate.

    Returns
    -------
    Dict[method_name, Dict["mean" | "std", np.ndarray]]
        Arrays indexed by missing_rate.
    """
    if not sweep_results:
        return {}

    methods = sorted(set(
        k[0] for sr in sweep_results for k in sr.auc_mean.keys()
    ))
    miss_rates = sorted(set(
        k[1] for sr in sweep_results for k in sr.auc_mean.keys()
    ))

    # Find closest label_rate in grid
    all_lrs = sorted(set(
        k[2] for sr in sweep_results for k in sr.auc_mean.keys()
    ))
    actual_lr = min(all_lrs, key=lambda lr: abs(lr - label_rate)) if all_lrs else label_rate

    curves = {}
    for method in methods:
        means = []
        stds = []
        for mr in miss_rates:
            aucs_across = []
            for sr in sweep_results:
                key = (method, mr, actual_lr, mechanism)
                if key in sr.auc_mean:
                    aucs_across.append(sr.auc_mean[key])
            means.append(np.mean(aucs_across) if aucs_across else 0.5)
            stds.append(np.std(aucs_across) if len(aucs_across) > 1 else 0.0)

        # Calculate EMD Score against max missing rate for this method
        emd_score = 0.0
        if len(miss_rates) > 1:
            mr_min = min(miss_rates)
            mr_max = max(miss_rates)

            aucs_min = []
            aucs_max = []
            for sr in sweep_results:
                k_min = (method, mr_min, actual_lr, mechanism)
                if k_min in sr.auc_mean: aucs_min.append(sr.auc_mean[k_min])
                k_max = (method, mr_max, actual_lr, mechanism)
                if k_max in sr.auc_mean: aucs_max.append(sr.auc_mean[k_max])

            d0, d40 = np.array(aucs_min), np.array(aucs_max)
            d0, d40 = d0[~np.isnan(d0)], d40[~np.isnan(d40)]

            if len(d0) >= 2 and len(d40) >= 2:
                import scipy.stats as sp_stats
                ci0_lo, ci0_hi = np.percentile(d0, [2.5, 97.5]) if len(d0) > 2 else (d0.min(), d0.max())
                ci1_lo, ci1_hi = np.percentile(d40, [2.5, 97.5]) if len(d40) > 2 else (d40.min(), d40.max())

                d0_crop = d0[(d0 >= ci0_lo) & (d0 <= ci0_hi)]
                d40_crop = d40[(d40 >= ci1_lo) & (d40 <= ci1_hi)]
                if len(d0_crop) == 0: d0_crop = d0
                if len(d40_crop) == 0: d40_crop = d40

                emd = sp_stats.wasserstein_distance(d0_crop, d40_crop)
                try:
                    _, pval = sp_stats.mannwhitneyu(d0_crop, d40_crop, alternative='two-sided')
                    if pval == 0.0 or np.isnan(pval): pval = 1e-10
                except ValueError:
                    pval = 1.0

                med_drop = np.median(d0_crop) - np.median(d40_crop)
                sign_drop = np.sign(med_drop) if med_drop != 0 else 1.0
                emd_score = float(sign_drop * (1 - pval) * emd)

        curves[method] = {
            "mean": np.array(means),
            "std": np.array(stds),
            "miss_rates": np.array(miss_rates),
            "emd_score": emd_score,
        }

    return curves


def compute_label_efficiency_curves(
    sweep_results: List["SweepResult"],
    miss_rate: float = 0.3,
    mechanism: str = "MCAR",
) -> Dict[str, Dict[str, np.ndarray]]:
    """Extract AUC label-efficiency curves at a fixed missing rate."""
    if not sweep_results:
        return {}

    methods = sorted(set(
        k[0] for sr in sweep_results for k in sr.auc_mean.keys()
    ))
    label_rates = sorted(set(
        k[2] for sr in sweep_results for k in sr.auc_mean.keys()
    ))

    all_mrs = sorted(set(
        k[1] for sr in sweep_results for k in sr.auc_mean.keys()
    ))
    actual_mr = min(all_mrs, key=lambda mr: abs(mr - miss_rate)) if all_mrs else miss_rate

    curves = {}
    for method in methods:
        means = []
        stds = []
        for lr in label_rates:
            aucs_across = []
            for sr in sweep_results:
                key = (method, actual_mr, lr, mechanism)
                if key in sr.auc_mean:
                    aucs_across.append(sr.auc_mean[key])
            means.append(np.mean(aucs_across) if aucs_across else 0.5)
            stds.append(np.std(aucs_across) if len(aucs_across) > 1 else 0.0)

        curves[method] = {
            "mean": np.array(means),
            "std": np.array(stds),
            "label_rates": np.array(label_rates),
        }

    return curves
