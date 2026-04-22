"""
src/augmentation/littles_test.py
Little's MCAR Test (Little, 1988)

Reference:
    Little, R.J.A. (1988). A test of missing completely at random for
    multivariate data with missing values. JASA, 83(404), 1198-1202.
"""

import numpy as np
from scipy import stats


def littles_mcar_test(X: np.ndarray, M: np.ndarray) -> float:
    """Execute Little's MCAR test.

    Parameters
    ----------
    X : (n, p) feature matrix; missing positions as NaN
    M : (n, p) observed mask, True = observed

    Returns
    -------
    p_value : float
        Small p-value rejects MCAR (missingness is not completely random).
        Returns 1.0 on edge cases (insufficient data, no missingness,
        singular covariance).
    """
    n, p = X.shape

    if n < 10 or p < 2:
        return 1.0

    missing_rate = 1.0 - M.mean()
    if missing_rate < 0.001:
        return 1.0

    mu_global = np.nanmean(X, axis=0)  # (p,)

    # Identify unique missing patterns
    patterns: dict = {}
    for i in range(n):
        pat = tuple(M[i].astype(int))
        if pat not in patterns:
            patterns[pat] = []
        patterns[pat].append(i)

    # Keep only patterns with >= 2 rows
    patterns = {pat: idx for pat, idx in patterns.items() if len(idx) >= 2}

    if len(patterns) <= 1:
        return 1.0

    try:
        cov_global = _pairwise_cov(X, M)
    except Exception:
        return 1.0

    # Little's test statistic: d² = Σ_j n_j (x̄_j - μ̂)ᵀ (Σ̂_j / n_j)⁻¹ (x̄_j - μ̂)
    d2 = 0.0
    df = 0

    for pat_tuple, row_indices in patterns.items():
        obs_cols = [c for c in range(p) if pat_tuple[c] == 1]
        if len(obs_cols) == 0:
            continue

        n_j = len(row_indices)
        X_j = X[np.ix_(row_indices, obs_cols)]

        mean_j = np.nanmean(X_j, axis=0)
        mu_j = mu_global[obs_cols]
        cov_j = cov_global[np.ix_(obs_cols, obs_cols)]

        try:
            cov_j_scaled = cov_j / n_j
            cov_j_inv = np.linalg.inv(cov_j_scaled)
            diff = mean_j - mu_j
            d2 += float(diff @ cov_j_inv @ diff)
            df += len(obs_cols)
        except np.linalg.LinAlgError:
            continue

    df_adjusted = df - p
    if df_adjusted <= 0:
        return 1.0

    p_value = 1.0 - stats.chi2.cdf(d2, df_adjusted)
    return float(p_value)


def _pairwise_cov(X: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Compute pairwise complete-case covariance matrix."""
    p = X.shape[1]
    cov = np.zeros((p, p))
    mu = np.nanmean(X, axis=0)

    for i in range(p):
        for j in range(i, p):
            both_obs = M[:, i] & M[:, j]
            if both_obs.sum() < 2:
                cov[i, j] = cov[j, i] = 0.0
                continue
            xi = X[both_obs, i] - mu[i]
            xj = X[both_obs, j] - mu[j]
            cov[i, j] = cov[j, i] = np.dot(xi, xj) / (both_obs.sum() - 1)

    return cov
