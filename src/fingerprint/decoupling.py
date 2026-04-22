"""
fingerprint/decoupling.py — Static–Dynamic Decoupling Analysis
===============================================================
Computes the 10×D_dynamic Spearman correlation matrix between static
fingerprint dimensions and dynamic fingerprint dimensions across all datasets.

Also identifies "coupled" vs "orthogonal" dimension pairs and computes
coupling weights for the weighted kNN recommender.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import scipy.stats as stats

from .dynamic import DYNAMIC_DIM_NAMES
from .static import STATIC_DIM_NAMES


def compute_decoupling_matrix(
    static_fingerprints: np.ndarray,
    dynamic_fingerprints: np.ndarray,
) -> np.ndarray:
    """Compute 10×D_dynamic Spearman correlation matrix.

    Parameters
    ----------
    static_fingerprints : np.ndarray, shape (D, 10)
        Static fingerprints for D datasets.
    dynamic_fingerprints : np.ndarray, shape (D, D_dynamic)
        Dynamic fingerprints for D datasets.

    Returns
    -------
    np.ndarray, shape (10, D_dynamic)
        Spearman correlation matrix. Entry [i, j] is the correlation
        between static dimension i and dynamic dimension j.
    """
    D, n_static = static_fingerprints.shape
    _, n_dynamic = dynamic_fingerprints.shape

    corr_matrix = np.zeros((n_static, n_dynamic), dtype=np.float64)

    for i in range(n_static):
        for j in range(n_dynamic):
            x = static_fingerprints[:, i]
            y = dynamic_fingerprints[:, j]
            if x.std() < 1e-8 or y.std() < 1e-8:
                corr_matrix[i, j] = 0.0
            else:
                try:
                    r, _ = stats.spearmanr(x, y)
                    corr_matrix[i, j] = r if not np.isnan(r) else 0.0
                except Exception:
                    corr_matrix[i, j] = 0.0

    return corr_matrix


def compute_conditional_decoupling(
    static_fingerprints: np.ndarray,
    dynamic_fingerprints: np.ndarray,
    condition_col: int,
    condition_threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute decoupling matrices split by a static dimension threshold.

    Useful for understanding how coupling changes at different missing rates.

    Parameters
    ----------
    static_fingerprints : np.ndarray, shape (D, 10)
    dynamic_fingerprints : np.ndarray, shape (D, D_dynamic)
    condition_col : int
        Static dimension to split on (e.g. 0 = global_missing_rate).
    condition_threshold : float
        Split point.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (corr_low, corr_high) — each shape (10, D_dynamic).
    """
    n_dynamic = dynamic_fingerprints.shape[1]
    vals = static_fingerprints[:, condition_col]
    low_mask = vals <= condition_threshold
    high_mask = ~low_mask

    if low_mask.sum() >= 3:
        corr_low = compute_decoupling_matrix(
            static_fingerprints[low_mask], dynamic_fingerprints[low_mask]
        )
    else:
        corr_low = np.zeros((10, n_dynamic))

    if high_mask.sum() >= 3:
        corr_high = compute_decoupling_matrix(
            static_fingerprints[high_mask], dynamic_fingerprints[high_mask]
        )
    else:
        corr_high = np.zeros((10, n_dynamic))

    return corr_low, corr_high


def coupling_weights(
    corr_matrix: np.ndarray,
    threshold: float = 0.3,
) -> np.ndarray:
    """Compute per-static-dimension coupling weights for kNN recommender.

    Dimensions that are strongly correlated with dynamic outcomes (coupled)
    get higher weight; orthogonal dimensions get lower weight.

    Parameters
    ----------
    corr_matrix : np.ndarray, shape (10, D_dynamic)
        Spearman correlation matrix from compute_decoupling_matrix.
    threshold : float
        Absolute correlation threshold above which a dim is "coupled".

    Returns
    -------
    np.ndarray, shape (10,)
        Normalised weights (sum = 1) for each static dimension.
    """
    # Weight = max absolute correlation with any dynamic dimension
    weights = np.max(np.abs(corr_matrix), axis=1)

    # Zero out dimensions below the coupling threshold (uncoupled dims)
    weights[weights < threshold] = 0.0

    # Add small regularisation to coupled dims only (keeps uncoupled at 0)
    coupled = weights > 0
    if coupled.any():
        weights[coupled] += 0.1

    # Normalise to sum = 1
    total = weights.sum()
    if total > 1e-8:
        weights = weights / total
    else:
        weights = np.ones(len(weights), dtype=np.float32) / len(weights)

    return weights.astype(np.float32)


def discriminative_weights(
    static_fps: np.ndarray,
    best_methods: List[str],
    floor: float = 0.05,
    cap: float = 10.0,
) -> np.ndarray:
    """Levine Eq 5.5: w_d = -log10(p_d) from Kruskal-Wallis H-test.

    For each static dimension d:
      1. Group fingerprint values by best_method label.
      2. Kruskal-Wallis H-test across groups (non-parametric ANOVA).
      3. w_d = -log10(p_d), clipped to [floor, cap].
      4. Normalise to sum = 1.

    Parameters
    ----------
    static_fps : np.ndarray, shape (N, D)
        Static fingerprints for N instances.
    best_methods : List[str], length N
        Best-performing method label for each instance.
    floor : float
        Minimum weight before normalisation (prevents zeros; applied even when
        Kruskal-Wallis cannot be computed due to insufficient group sizes).
    cap : float
        Maximum -log10(p) before normalisation.

    Returns
    -------
    np.ndarray, shape (D,), dtype float32
        Normalised discriminative weights summing to 1.
    """
    from scipy.stats import kruskal

    N, D = static_fps.shape
    unique_methods = sorted(set(best_methods))
    best_methods_arr = np.array(best_methods)

    weights = np.zeros(D, dtype=np.float64)

    for d in range(D):
        col = static_fps[:, d]

        # Constant dimension: no discriminative power
        if col.std() < 1e-8:
            weights[d] = floor
            continue

        groups = [col[best_methods_arr == m] for m in unique_methods]
        valid_groups = [g for g in groups if len(g) >= 2]

        if len(valid_groups) < 2:
            weights[d] = floor
            continue

        try:
            _, p_val = kruskal(*valid_groups)
            w = -np.log10(max(float(p_val), 1e-10))
            weights[d] = float(np.clip(w, floor, cap))
        except Exception:
            weights[d] = floor

    total = weights.sum()
    if total > 1e-8:
        weights = weights / total
    else:
        weights = np.ones(D, dtype=np.float64) / D

    return weights.astype(np.float32)


def learn_dynamic_weights(
    static_fps: np.ndarray,
    dynamic_fps: np.ndarray,
    best_methods: List[str],
    n_restarts: int = 10,
) -> np.ndarray:
    """Learn static FP weights that preserve dynamic similarity structure.

    Uses dynamic fingerprints (requiring sweep data) as supervision to learn
    optimal weights for static-only kNN at inference time.  This way dynamic
    information is "baked into" the learned weights — no sweep data needed
    for new query datasets.

    Objective: maximise Spearman rank correlation between weighted-static
    distances and dynamic distances, with a secondary term rewarding correct
    nearest-neighbour best_method matches.
    """
    from scipy.stats import spearmanr

    N, D = static_fps.shape

    from scipy.optimize import differential_evolution

    # Drop rows with NaN in dynamic FP
    valid = ~np.isnan(dynamic_fps).any(axis=1)
    if valid.sum() < 4:
        return np.ones(D, dtype=np.float32) / D
    static_fps = static_fps[valid]
    dynamic_fps = dynamic_fps[valid]
    best_methods = [best_methods[i] for i in range(N) if valid[i]]
    N = len(best_methods)

    # Precompute pairwise indices and distances
    pairs_i, pairs_j = [], []
    for i in range(N):
        for j in range(i + 1, N):
            pairs_i.append(i)
            pairs_j.append(j)
    pairs_i, pairs_j = np.array(pairs_i), np.array(pairs_j)
    dyn_diffs = dynamic_fps[pairs_i] - dynamic_fps[pairs_j]
    dyn_dists = np.sqrt(np.sum(dyn_diffs ** 2, axis=1))
    static_diffs = static_fps[pairs_i] - static_fps[pairs_j]  # (P, D)

    same_method = np.array([
        best_methods[i] == best_methods[j]
        for i, j in zip(pairs_i, pairs_j)
    ], dtype=np.float64)

    def _objective(log_w):
        w = np.exp(log_w)
        w = w / w.sum()
        s_dists = np.sqrt(np.sum(w * static_diffs ** 2, axis=1))
        rho, _ = spearmanr(s_dists, dyn_dists)
        close = s_dists < np.median(s_dists)
        match_rate = same_method[close].mean() if close.any() else 0.0
        return -(0.7 * rho + 0.3 * match_rate)

    bounds = [(-3, 3)] * D
    res = differential_evolution(_objective, bounds, seed=42,
                                 maxiter=500, tol=1e-8)
    w = np.exp(res.x)
    best_w = w / w.sum()

    return best_w.astype(np.float32)


def identify_coupled_dimensions(
    corr_matrix: np.ndarray,
    threshold: float = 0.4,
) -> Dict:
    """Identify strongly coupled static–dynamic dimension pairs.

    Parameters
    ----------
    corr_matrix : np.ndarray, shape (10, D_dynamic)
    threshold : float
        Minimum |correlation| to be considered "coupled".

    Returns
    -------
    Dict with keys:
        "coupled" : List of (static_dim, dynamic_dim, corr) tuples (|r| >= threshold)
        "orthogonal" : List of static dimensions with max |r| < threshold
    """
    coupled = []
    orthogonal = []

    for i in range(corr_matrix.shape[0]):
        max_corr = np.max(np.abs(corr_matrix[i]))
        if max_corr >= threshold:
            for j in range(corr_matrix.shape[1]):
                if abs(corr_matrix[i, j]) >= threshold:
                    coupled.append((
                        STATIC_DIM_NAMES[i],
                        DYNAMIC_DIM_NAMES[j],
                        float(corr_matrix[i, j]),
                    ))
        else:
            orthogonal.append(STATIC_DIM_NAMES[i])

    return {"coupled": coupled, "orthogonal": orthogonal}
