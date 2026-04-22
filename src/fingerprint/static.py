"""
fingerprint/static.py — Static Fingerprint
============================================
Computes the static fingerprint of an EHRDataset from its structure alone
(no sweep results required).

**Core 10-dim** (``compute_static``) — missingness structure only:

f₁  : global_missing_rate       — 1 - M.mean()
f₂  : label_rate                — fraction of labelled samples
f₃  : feature_miss_rate_variance — var(per-feature miss rates) / 0.25
f₄  : max_feature_missing_rate  — max(per-feature miss rates)
f₅  : mean_missing_correlation  — mean |corr(miss_indicators)| off-diag
f₆  : max_missing_correlation   — max  |corr(miss_indicators)| off-diag
f₇  : missing_label_correlation — |corr(row_miss_rate, label_status)|
f₈  : class_imbalance_ratio     — min_count / max_count (1=balanced)
f₉  : missing_pattern_diversity — n_unique_M_rows / N
f₁₀ : dominant_pattern_fraction — most_common_M_row_count / N

**Extended 13-dim** (``compute_static_extended``) — adds dataset-level
descriptors for cross-domain matching:

f₁₁ : positive_rate             — (y==1).sum / n_labelled
f₁₂ : log_sample_size           — log10(N) / 5  (capped at 1)
f₁₃ : continuous_feature_frac   — fraction of continuous features
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from data.schema import EHRDataset

# Fingerprint dimension labels
STATIC_DIM_NAMES = [
    "global_missing_rate",
    "label_rate",
    "feature_miss_rate_variance",
    "max_feature_missing_rate",
    "mean_missing_correlation",
    "max_missing_correlation",
    "missing_label_correlation",
    "class_imbalance_ratio",
    "missing_pattern_diversity",
    "dominant_pattern_fraction",
]

# Extended fingerprint includes 3 additional dataset-level descriptors
STATIC_EXTENDED_DIM_NAMES = STATIC_DIM_NAMES + [
    "positive_rate",
    "log_sample_size",
    "continuous_feature_fraction",
]


@dataclass
class StaticFingerprint:
    """10-dimensional static fingerprint."""

    values: np.ndarray  # shape (10,)

    @property
    def dim_names(self):
        return STATIC_DIM_NAMES

    def __repr__(self) -> str:
        parts = [f"{n}={v:.3f}" for n, v in zip(STATIC_DIM_NAMES, self.values)]
        return f"StaticFingerprint([{', '.join(parts)}])"

    def __len__(self) -> int:
        return 10


def compute_static(ds: "EHRDataset") -> np.ndarray:
    """Compute 10-dim static fingerprint from an EHRDataset.

    Parameters
    ----------
    ds : EHRDataset
        Dataset with X, y, M fields.

    Returns
    -------
    np.ndarray, shape (10,)
        Fingerprint vector with values in [0, 1].
    """
    M = ds.M.astype(bool)    # (N, F), True = observed
    X = ds.X                  # (N, F), NaN where missing
    y = ds.y                  # (N,)
    N, F = X.shape

    f = np.zeros(10, dtype=np.float32)

    # f₁ : global_missing_rate = 1 - M.mean()
    f[0] = 1.0 - float(M.mean())

    # f₂ : label_rate = (y != -1).sum() / N
    labelled = (y != -1).sum()
    f[1] = float(labelled) / N if N > 0 else 0.0

    # f₃ : feature_miss_rate_variance = var(per-feature miss rates) / 0.25
    # Normalised by maximum possible variance (0.25, when rates are 0 or 1)
    per_feat_miss = 1.0 - M.mean(axis=0)   # (F,)
    f[2] = min(1.0, float(np.var(per_feat_miss)) / 0.25) if F > 0 else 0.0

    # f₄ : max_feature_missing_rate = max(per-feature miss rates)
    f[3] = float(per_feat_miss.max()) if F > 0 else 0.0

    # f₅ / f₆ : mean / max |corr(miss_indicators)| off-diagonal
    # miss_indicators = (~M).astype(float)  (1 = missing)
    global_miss = float(f[0])
    if F >= 2 and global_miss > 0.01:
        rng = np.random.RandomState(42)
        # Sample up to 20 columns if F > 20
        if F > 20:
            col_sample = rng.choice(F, 20, replace=False)
        else:
            col_sample = np.arange(F)
        mi = (~M[:, col_sample]).astype(float)   # (N, Fc)
        Fc = mi.shape[1]

        corr_vals = []
        for i in range(Fc):
            for j in range(i + 1, Fc):
                ci = mi[:, i]
                cj = mi[:, j]
                if ci.std() > 1e-8 and cj.std() > 1e-8:
                    c = np.corrcoef(ci, cj)[0, 1]
                    if not np.isnan(c):
                        corr_vals.append(abs(float(c)))

        if corr_vals:
            f[4] = float(np.mean(corr_vals))
            f[5] = float(np.max(corr_vals))
        # else f[4], f[5] stay 0.0
    # else f[4], f[5] stay 0.0

    # f₇ : missing_label_correlation = |corr(row_miss_rate, label_status)|
    # row_miss_rate  = 1 - M.mean(axis=1)
    # label_status   = (y != -1).astype(float)
    labelled_y = y[y != -1]
    if len(labelled_y) > 0:
        row_miss_rate = 1.0 - M.mean(axis=1)       # (N,)
        label_status  = (y != -1).astype(float)     # (N,)
        if row_miss_rate.std() > 1e-8 and label_status.std() > 1e-8:
            c = np.corrcoef(row_miss_rate, label_status)[0, 1]
            f[6] = 0.0 if np.isnan(c) else float(abs(c))
        # else f[6] stays 0.0
    # else f[6] stays 0.0

    # f₈ : class_imbalance_ratio = min_count / max_count  (1.0 = balanced)
    if len(labelled_y) >= 2:
        unique, counts = np.unique(labelled_y, return_counts=True)
        if len(unique) >= 2:
            f[7] = float(counts.min()) / float(counts.max())
        else:
            f[7] = 1.0  # only 1 class present → treat as balanced
    else:
        f[7] = 1.0  # no labels or single sample → balanced

    # f₉ : missing_pattern_diversity = n_unique_M_rows / N
    # f₁₀: dominant_pattern_fraction = most_common_M_row_count / N
    row_tuples = [tuple(M[i].view(np.uint8)) for i in range(N)]
    pattern_counter = Counter(row_tuples)
    n_unique = len(pattern_counter)
    f[8] = float(n_unique) / N if N > 0 else 1.0
    most_common_count = pattern_counter.most_common(1)[0][1] if pattern_counter else N
    f[9] = float(most_common_count) / N if N > 0 else 1.0

    return f.astype(np.float32)


def compute_static_extended(ds: "EHRDataset") -> np.ndarray:
    """Compute 13-dim extended static fingerprint.

    Appends 3 dataset-level descriptors to the core 10-dim fingerprint:
      f₁₁ positive_rate:  (y==1).sum / n_labelled  (0 if no labels)
      f₁₂ log_sample_size:  log10(N) / 5, capped at 1.0
      f₁₃ continuous_feature_fraction:  fraction of features typed "continuous"

    Useful for cross-domain matching where missingness structure alone
    cannot differentiate datasets (e.g. complete-case MIMIC subsets).

    Parameters
    ----------
    ds : EHRDataset

    Returns
    -------
    np.ndarray, shape (13,), dtype float32, values in [0, 1].
    """
    base = compute_static(ds)  # (10,)

    y = ds.y
    labelled_y = y[y != -1]
    if len(labelled_y) > 0:
        pos_rate = float((labelled_y == 1).sum()) / len(labelled_y)
    else:
        pos_rate = 0.0

    N = ds.N
    log_n = min(1.0, np.log10(max(N, 1)) / 5.0)  # 5 ≈ log10(100 000)

    feat_types = getattr(ds, "feature_types", None)
    if feat_types:
        cont_frac = sum(1 for t in feat_types if t == "continuous") / len(feat_types)
    else:
        cont_frac = 1.0  # assume all continuous if unknown

    extra = np.array([pos_rate, log_n, cont_frac], dtype=np.float32)
    return np.concatenate([base, extra])
