"""CRC and Kidney guide and prior matrices for GCT.

Adapts the GCT's graph-structured attention mechanism for CRC tabular data.

Original GCT uses:
- Guide matrix: controls which tokens can attend to each other
- Prior matrix: provides initial attention distribution (empirical co-occurrence)

Guide rules (following original GCT philosophy — block within-group, allow cross-group):
    - CLS <-> all: 1 (CLS aggregates global information)
    - Cross-group: 1 (force learning inter-group interactions)
    - Within-group: 0 (suppress redundant reinforcement)
    - Diagonal: 1 (self-attention always allowed)
"""

import numpy as np
import torch

# ============================================================
# CRC name-based feature grouping (order-independent)
# ============================================================
# Works for any feature order (17 or 18 features, any route).
CRC_FEATURE_GROUPS = {
    "tumor_morph": {"diameter", "tstage_grouped", "grade_grouped", "hist_grouped", "site"},
    "tumor_func":  {"cea", "aishuan", "neuro", "obstruction"},
    "nodal":       {"ln", "ln.met", "nstage_grouped"},
    "host_treat":  {"gender", "age_grouped", "R0", "op.compli", "adjuvant", "op.time"},
}

# rf_top 8-feature grouping (uses different naming: nstage, tstage, age, grade)
CRC_RF_TOP_GROUPS = {
    "tumor":  {"cea", "diameter", "tstage_grouped", "grade_grouped"},
    "nodal":  {"ln", "ln.met", "nstage_grouped"},
    "host":   {"age_grouped"},
}


def _resolve_groups_by_name(feat_names, group_defs):
    """Convert name-based group definitions to index-based groups.

    Returns list of index lists, one per group. Features not in any group
    are silently skipped (they get default cross-group attention via fallback).
    """
    name_to_idx = {name: i for i, name in enumerate(feat_names)}
    groups = []
    for group_names in group_defs.values():
        indices = [name_to_idx[n] for n in group_names if n in name_to_idx]
        if indices:
            groups.append(indices)
    return groups


def _build_guide_from_groups(n_features, groups):
    """Build a guide matrix from a list of feature-index groups.

    CLS (position 0) attends to everything. Cross-group attention allowed,
    within-group blocked (except diagonal).
    """
    n_tokens = n_features + 1  # +1 for CLS
    guide = torch.zeros(n_tokens, n_tokens)

    # Diagonal: always allowed
    guide.fill_diagonal_(1.0)

    # CLS (row/col 0) <-> all features
    guide[0, :] = 1.0
    guide[:, 0] = 1.0

    # Cross-group attention
    for g1_idx in range(len(groups)):
        for g2_idx in range(g1_idx + 1, len(groups)):
            for fi in groups[g1_idx]:
                for fj in groups[g2_idx]:
                    guide[fi + 1, fj + 1] = 1.0  # +1 for CLS offset
                    guide[fj + 1, fi + 1] = 1.0

    return guide


def build_crc_guide_matrix(n_features: int = 8, feat_names=None) -> torch.Tensor:
    """Build the clinically-informed guide matrix for CRC data.

    When feat_names is provided, uses name-based group lookup (order-independent,
    works for any feature count including 17 and 18). When not provided, falls
    back to all-ones (full attention) for safety.

    Args:
        n_features: number of features
        feat_names: list of feature name strings (recommended)

    Returns:
        (n_features+1, n_features+1) float tensor
    """
    if feat_names is not None:
        # Name-based lookup: works for any feature order and count
        if n_features <= 8:
            groups = _resolve_groups_by_name(feat_names, CRC_RF_TOP_GROUPS)
        else:
            groups = _resolve_groups_by_name(feat_names, CRC_FEATURE_GROUPS)
        if groups:
            return _build_guide_from_groups(n_features, groups)

    # Fallback: no grouping, all attention allowed
    n_tokens = n_features + 1
    return torch.ones(n_tokens, n_tokens)


# ============================================================
# Kidney name-based feature grouping (order-independent)
# ============================================================
# Clinical grouping (4 groups, aligned with NB03 data dictionary source tables):
#   Group A — Demographics (一般资料): sex, age, height, weight, bmi
#   Group B — Vitals & Exam (体检): sbp, dbp, pulse, resp_rate, temp, edema, anemia_face
#   Group C — Comorbidities (诊断): n_diagnoses, has_diabetes, has_hypertension,
#             has_cvd, has_infection, has_anemia
#   Group D — Treatment & Assessment (透析方案+总结表): dry_weight, heparin_type,
#             hemoglobin_status, iron_status, nutrition_status, cv_function,
#             chronic_inflammation, ca_p_status, vascular_access, dialysis_adequacy

KIDNEY_FEATURE_GROUPS = {
    "demographics": {"sex", "age", "height", "weight", "bmi"},
    "vitals_exam":  {"sbp", "dbp", "pulse", "resp_rate", "temp", "edema", "anemia_face"},
    "comorbidities": {"n_diagnoses", "has_diabetes", "has_hypertension",
                      "has_cvd", "has_infection", "has_anemia"},
    "treatment":    {"dry_weight", "heparin_type", "hemoglobin_status", "iron_status",
                     "nutrition_status", "cv_function", "chronic_inflammation",
                     "ca_p_status", "vascular_access", "dialysis_adequacy"},
}


def build_kidney_guide_matrix(n_features: int = 28, feat_names=None) -> torch.Tensor:
    """Build the clinically-informed guide matrix for kidney dialysis data.

    Uses 4-group partition (aligned with NB03 data dictionary source tables):
    - Group A: Demographics (一般资料)
    - Group B: Vitals & Physical Exam (体检)
    - Group C: Comorbidities (诊断)
    - Group D: Treatment & Assessment (透析方案 + 总结表)

    Returns:
        (n_features+1, n_features+1) float tensor
    """
    if feat_names is not None:
        groups = _resolve_groups_by_name(feat_names, KIDNEY_FEATURE_GROUPS)
        if groups:
            return _build_guide_from_groups(n_features, groups)

    # Fallback: no grouping, all attention allowed
    n_tokens = n_features + 1
    return torch.ones(n_tokens, n_tokens)


def build_crc_prior_matrix(X_train: np.ndarray) -> torch.Tensor:
    """Build the prior attention matrix from training data correlations.

    Computes absolute Pearson correlation between features, then expands
    to (n+1, n+1) with CLS row/column using uniform weights.

    Args:
        X_train: (n_samples, n_features) training feature matrix

    Returns:
        (n_features+1, n_features+1) float tensor, row-normalized
    """
    n_features = X_train.shape[1]
    n_tokens = n_features + 1

    # Absolute Pearson correlation matrix (robust to zero-variance features)
    with np.errstate(invalid='ignore'):
        corr = np.abs(np.corrcoef(X_train, rowvar=False))
    corr = np.nan_to_num(corr, nan=0.0)

    # Expand to (n+1, n+1): add CLS row/col with uniform weights
    prior = np.zeros((n_tokens, n_tokens), dtype=np.float32)

    # Feature-feature block
    prior[1:, 1:] = corr

    # CLS row/col: uniform
    prior[0, 1:] = 1.0 / n_features
    prior[1:, 0] = 1.0 / n_features
    prior[0, 0] = 1.0 / n_tokens

    # Diagonal: moderate self-attention
    for i in range(1, n_tokens):
        prior[i, i] = 0.5

    # Row-normalize
    row_sums = prior.sum(axis=1, keepdims=True)
    row_sums = np.maximum(row_sums, 1e-12)
    prior = prior / row_sums

    return torch.from_numpy(prior)
