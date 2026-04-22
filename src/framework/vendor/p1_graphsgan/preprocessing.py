"""Data preprocessing for colorectal cancer dataset (浙二).

Implements cleaning logic based on R scripts (zhe.R, data_cleaningV0.R, data_cleaningV1.R)
and field definitions from 浙二数据说明.txt.

Two preprocessing methods available:
- 'unified' (default): UnifiedPreprocessor with QuantileTransformer + BayesianGMM analysis.
    Treats ordinals as ordinal (scaled to [0,1]), continuous via QuantileTransformer.
    Ensures balanced kNN distance contribution across all features.
- 'legacy': Original MinMaxScaler on continuous + one-hot on ordinals.

Key references:
- 浙二数据说明.txt: Column definitions and encoding rules
- zhe.R: Keeps more features, uses survival directly
- data_cleaningV0.R: Feature grouping and recoding
- temp_functions_v6.R: 5-year survival label construction

Column mapping (浙二数据说明 → CSV):
    op_year → year, sex → gender, location → site (pre-recoded to 0/1),
    op_way → R0 (1=姑息切除, 2=根治切除), op_compli → op.compli (pre-recoded to 0/1),
    his_type → histro (1=dominant type ~88%, 2=粘液/印戒, 3=other),
    vas_infuse → aishuan, neuro_infuse → neuro,
    total_lymph → ln, M_lymph → ln.met (duplicate of M_lymph column),
    T → Tstage (1-5), N → Nstage (0-4),
    survive(随访月数) → time, survival(死亡标记, 研究团队后加) → survival
"""

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from .feature_transformer import UnifiedPreprocessor


def load_raw_data(path: str) -> pd.DataFrame:
    """Load raw cancerdata.csv."""
    return pd.read_csv(path, encoding="latin-1")


def build_label(df: pd.DataFrame, scheme: str = "binary_5yr") -> pd.DataFrame:
    """Construct survival label according to scheme.

    Schemes:
        'binary_5yr': died within 5 years (time<60 & survival==1) → 1, else 0
        'binary_3yr': died within 3 years (time<36 & survival==1) → 1, else 0
        '3class': 0=survived 5yr+, 1=died 24-60mo, 2=died <24mo
        '4class': 0=survived 5yr+, 1=died 3-5yr, 2=died 1-3yr, 3=died <1yr

    Also keeps original `survival` column for comparison.
    """
    df = df.copy()
    if scheme == "binary_5yr":
        df["year5status"] = ((df["survival"] == 1) & (df["time"] < 60)).astype(int)
    elif scheme == "binary_3yr":
        df["year5status"] = ((df["survival"] == 1) & (df["time"] < 36)).astype(int)
    elif scheme == "binary_1yr":
        df["year5status"] = ((df["survival"] == 1) & (df["time"] < 12)).astype(int)
    elif scheme == "3class":
        # 0 = survived 5+ years, 1 = died 24-60mo, 2 = died <24mo
        conditions = [
            (df["survival"] == 0) | (df["time"] >= 60),  # survived
            (df["survival"] == 1) & (df["time"] >= 24) & (df["time"] < 60),  # died 24-60mo
            (df["survival"] == 1) & (df["time"] < 24),  # died <24mo
        ]
        df["year5status"] = np.select(conditions, [0, 1, 2], default=0).astype(int)
    elif scheme == "4class":
        # 0 = survived 5+ years, 1 = died 36-60mo, 2 = died 12-36mo, 3 = died <12mo
        conditions = [
            (df["survival"] == 0) | (df["time"] >= 60),  # long-term survival
            (df["survival"] == 1) & (df["time"] >= 36) & (df["time"] < 60),  # late death
            (df["survival"] == 1) & (df["time"] >= 12) & (df["time"] < 36),  # intermediate death
            (df["survival"] == 1) & (df["time"] < 12),  # early death (<1yr)
        ]
        df["year5status"] = np.select(conditions, [0, 1, 2, 3], default=0).astype(int)
    else:
        raise ValueError(
            f"Unknown label scheme: {scheme}. Use 'binary_5yr', 'binary_3yr', 'binary_1yr', '3class', or '4class'."
        )
    return df


def compare_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Compare original survival vs reconstructed year5status.

    Returns a summary DataFrame with agreement statistics.
    """
    agree = (df["survival"] == df["year5status"]).sum()
    disagree = len(df) - agree
    return pd.DataFrame(
        {
            "metric": [
                "total",
                "agree",
                "disagree",
                "agreement_rate",
                "survival_pos_rate",
                "year5status_pos_rate",
            ],
            "value": [
                len(df),
                agree,
                disagree,
                agree / len(df),
                df["survival"].mean(),
                df["year5status"].mean(),
            ],
        }
    )


def _prepare_features(
    df: pd.DataFrame, use_year5status: bool = True, label_scheme: str = "binary_5yr"
):
    """Common data preparation: label construction, missing values, feature recoding.

    Shared between legacy and unified methods.

    Returns:
        (df_features, y): cleaned feature DataFrame and label array.
    """
    df = df.copy()

    # Build label
    df = build_label(df, scheme=label_scheme)

    # Select label
    if use_year5status:
        y = df["year5status"].values
    else:
        y = df["survival"].values

    # Drop identifiers and label-related columns
    drop_cols = ["name", "id", "year", "survival", "time", "year5status"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # diameter > 98 → NaN (per data_cleaningV0.R)
    # diameter == 0 → NaN (肿瘤不可能为0cm, 0为缺失/未记录)
    df.loc[df["diameter"] > 98, "diameter"] = np.nan
    df.loc[df["diameter"] == 0, "diameter"] = np.nan

    # Drop columns not useful for modeling
    drop_modeling = ["stage7", "stage8"]
    df = df.drop(columns=[c for c in drop_modeling if c in df.columns])

    # Complete case deletion (matching R: complete.cases())
    valid_mask = df.notna().all(axis=1)
    df = df[valid_mask].reset_index(drop=True)
    y = y[valid_mask.values]

    # Recode categorical features

    # age → age_grouped
    df["age_grouped"] = pd.cut(
        df["age"], bins=[-np.inf, 55, 65, 75, np.inf], labels=[0, 1, 2, 3], right=False
    ).astype(int)

    # gender: 1→0 (male), 2→1 (female)
    df["gender"] = (df["gender"] - 1).astype(int)

    # R0 (op_way): 1=姑息性切除(palliative)→1, 2=根治性切除(radical)→0
    if "R0" in df.columns:
        df["R0"] = (2 - df["R0"]).astype(int)

    # diff → grade_grouped: 1(高分化)→0, 2(中分化)→1, 3(低分化)→2
    grade_map = {1: 0, 2: 1, 3: 2}
    df["grade_grouped"] = df["diff"].map(grade_map).fillna(2).astype(int)

    # histro → hist_grouped: 1→0, 2,3→1
    df["hist_grouped"] = (df["histro"] != 1).astype(int)

    # Tstage: 1→0, 2→1, 3→2, 4→3, 5→4
    tstage_map = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}
    df["tstage_grouped"] = df["Tstage"].map(tstage_map).fillna(4).astype(int)

    # Nstage: 0→0, 1→1, 2→2, 3→3, 4→4
    nstage_map = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}
    df["nstage_grouped"] = df["Nstage"].map(nstage_map).fillna(4).astype(int)

    # Drop original coded columns
    drop_recoded = ["age", "diff", "histro", "Tstage", "Nstage"]
    df = df.drop(columns=[c for c in drop_recoded if c in df.columns])

    # Drop M_lymph (confirmed identical to ln.met — both are 转移淋巴结数)
    if "M_lymph" in df.columns:
        df = df.drop(columns=["M_lymph"])

    return df, y


# --- Feature type specifications for this dataset ---

# Continuous: diameter, ln (total lymph nodes), ln.met (positive LN), cea
CONTINUOUS_COLS = ["diameter", "ln.met", "cea", "ln"]

# Binary: gender, obstruction, op.compli, R0, aishuan, neuro, site, adjuvant, hist_grouped
BINARY_COLS = [
    "gender",
    "obstruction",
    "op.compli",
    "R0",
    "aishuan",
    "neuro",
    "site",
    "adjuvant",
    "hist_grouped",
]

# Ordinal: age_grouped (0-3), grade_grouped (0-2), tstage_grouped (0-4), nstage_grouped (0-4)
ORDINAL_COLS = ["age_grouped", "grade_grouped", "tstage_grouped", "nstage_grouped"]


def _build_type_overrides(df_feat: pd.DataFrame, feature_types: Optional[dict] = None) -> dict:
    """Build type override dict from known feature type specifications.

    Args:
        df_feat: DataFrame whose columns are checked for membership.
        feature_types: {'continuous': [...], 'binary': [...], 'ordinal': [...]}
            If None, falls back to module-level CONTINUOUS_COLS/BINARY_COLS/ORDINAL_COLS.
    """
    if feature_types is None:
        feature_types = {
            "continuous": CONTINUOUS_COLS,
            "binary": BINARY_COLS,
            "ordinal": ORDINAL_COLS,
        }
    overrides = {}
    for dtype, cols in feature_types.items():
        for col in cols:
            if col in df_feat.columns:
                overrides[col] = dtype
    return overrides


def _clean_data_unified(
    df: pd.DataFrame,
    use_year5status: bool = True,
    label_scheme: str = "binary_5yr",
    feature_types: Optional[dict] = None,
) -> tuple:
    """Clean data using UnifiedPreprocessor.

    - Continuous → QuantileTransformer (uniform [0,1])
    - Ordinal → linear scale to [0,1] (preserves ordering, 1 dimension each)
    - Binary → passthrough (0/1)

    All features contribute equally to Euclidean distance.
    """
    df_feat, y = _prepare_features(df, use_year5status, label_scheme=label_scheme)

    type_overrides = _build_type_overrides(df_feat, feature_types=feature_types)
    preprocessor = UnifiedPreprocessor(
        type_overrides=type_overrides,
        random_state=42,
    )
    X, feature_names = preprocessor.fit_transform(df_feat)

    return X, y.astype(np.int64), feature_names


def _clean_data_legacy(
    df: pd.DataFrame,
    use_year5status: bool = True,
    label_scheme: str = "binary_5yr",
    feature_types: Optional[dict] = None,
) -> tuple:
    """Clean data using the original MinMaxScaler + one-hot pipeline."""
    df_feat, y = _prepare_features(df, use_year5status, label_scheme=label_scheme)

    if feature_types is None:
        feature_types = {
            "continuous": CONTINUOUS_COLS,
            "binary": BINARY_COLS,
            "ordinal": ORDINAL_COLS,
        }
    continuous_cols = [c for c in feature_types["continuous"] if c in df_feat.columns]
    categorical_cols = [c for c in feature_types["ordinal"] if c in df_feat.columns]

    # MinMaxScaler on continuous features
    scaler = MinMaxScaler()
    if continuous_cols:
        df_feat[continuous_cols] = scaler.fit_transform(df_feat[continuous_cols].values)

    # One-hot encode ordinal features (legacy behavior)
    df_onehot = pd.get_dummies(df_feat, columns=categorical_cols, prefix=categorical_cols)

    X = df_onehot.values.astype(np.float32)
    feature_names = list(df_onehot.columns)

    return X, y.astype(np.int64), feature_names


def clean_data(
    df: pd.DataFrame,
    use_year5status: bool = True,
    method: str = "unified",
    label_scheme: str = "binary_5yr",
    feature_types: Optional[dict] = None,
) -> tuple:
    """Clean and preprocess the cancer dataset.

    Args:
        df: Raw DataFrame from load_raw_data
        use_year5status: If True, use reconstructed 5-year label; else use survival
        method: 'unified' (QuantileTransformer + ordinal scaling) or
                'legacy' (MinMaxScaler + one-hot)
        label_scheme: 'binary_5yr', 'binary_3yr', or '3class'
        feature_types: {'continuous': [...], 'binary': [...], 'ordinal': [...]}
            If None, falls back to module-level defaults.

    Returns:
        (X, y, feature_names): preprocessed features, labels, and feature names.
    """
    if method == "unified":
        return _clean_data_unified(
            df, use_year5status, label_scheme=label_scheme, feature_types=feature_types
        )
    elif method == "legacy":
        return _clean_data_legacy(
            df, use_year5status, label_scheme=label_scheme, feature_types=feature_types
        )
    else:
        raise ValueError(f"Unknown method: {method}. Use 'unified' or 'legacy'.")


def preprocess(
    data_path: str,
    use_year5status: bool = True,
    method: str = "unified",
    label_scheme: str = "binary_5yr",
    feature_types: Optional[dict] = None,
) -> tuple:
    """End-to-end preprocessing: load → clean → return (X, y, feature_names)."""
    df = load_raw_data(data_path)
    return clean_data(
        df,
        use_year5status=use_year5status,
        method=method,
        label_scheme=label_scheme,
        feature_types=feature_types,
    )


def preprocess_with_analysis(
    data_path: str, use_year5status: bool = True, feature_types: Optional[dict] = None
):
    """Preprocess and return the fitted UnifiedPreprocessor for diagnostic reports.

    Use this in notebooks to inspect the BayesianGMM mode analysis and
    distance balance report.

    Returns:
        (X, y, feature_names, preprocessor): features, labels, names, and
        the fitted UnifiedPreprocessor instance.
    """
    df = load_raw_data(data_path)
    df_feat, y = _prepare_features(df, use_year5status)

    type_overrides = _build_type_overrides(df_feat, feature_types=feature_types)
    preprocessor = UnifiedPreprocessor(
        type_overrides=type_overrides,
        random_state=42,
    )
    X, feature_names = preprocessor.fit_transform(df_feat)

    return X, y.astype(np.int64), feature_names, preprocessor


# --- Censoring-aware preprocessing (Chi 2019 inspired) ---


def build_label_with_censoring(df: pd.DataFrame, scheme: str = "binary_5yr") -> pd.DataFrame:
    """Construct survival label with censoring mask.

    Censored patients: survival=0 (alive at last follow-up) AND time < cutoff.
    Their true outcome is unknown — they should NOT receive a definitive label.

    Schemes:
        'binary_5yr': cutoff=60 months
        'binary_3yr': cutoff=36 months
        'binary_1yr': cutoff=12 months

    Returns:
        DataFrame with added columns:
            'year5status': label (1=died within cutoff, 0=survived past cutoff,
                          -1=censored/unknown)
            'censored': bool, True for censored patients
    """
    cutoffs = {"binary_5yr": 60, "binary_3yr": 36, "binary_1yr": 12}
    if scheme not in cutoffs:
        raise ValueError(
            f"Censoring-aware labels only support binary schemes: " f"{list(cutoffs.keys())}"
        )
    cutoff = cutoffs[scheme]
    df = df.copy()

    # Censored: alive at last follow-up BUT follow-up time < cutoff
    df["censored"] = (df["survival"] == 0) & (df["time"] < cutoff)

    # Labels: only valid for non-censored patients
    df["year5status"] = 0  # default: survived past cutoff
    # Died within cutoff → class 1
    df.loc[(df["survival"] == 1) & (df["time"] < cutoff), "year5status"] = 1
    # Censored → label unknown
    df.loc[df["censored"], "year5status"] = -1

    return df


def _prepare_features_with_censoring(df: pd.DataFrame, label_scheme: str = "binary_5yr"):
    """Common data preparation with censoring mask.

    Same logic as _prepare_features() but uses build_label_with_censoring()
    and returns the censoring mask alongside features and labels.

    Returns:
        (df_features, y, censored_mask):
            y: int array, -1 for censored patients
            censored_mask: bool array, True = censored
    """
    df = df.copy()

    # Build label with censoring info
    df = build_label_with_censoring(df, scheme=label_scheme)
    y = df["year5status"].values
    censored_mask = df["censored"].values

    # Drop identifiers and label-related columns (including 'censored')
    drop_cols = ["name", "id", "year", "survival", "time", "year5status", "censored"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # diameter > 98 → NaN (per data_cleaningV0.R)
    # diameter == 0 → NaN (肿瘤不可能为0cm, 0为缺失/未记录)
    df.loc[df["diameter"] > 98, "diameter"] = np.nan
    df.loc[df["diameter"] == 0, "diameter"] = np.nan

    # Drop columns not useful for modeling
    drop_modeling = ["stage7", "stage8"]
    df = df.drop(columns=[c for c in drop_modeling if c in df.columns])

    # Complete case deletion (matching R: complete.cases())
    valid_mask = df.notna().all(axis=1)
    df = df[valid_mask].reset_index(drop=True)
    y = y[valid_mask.values]
    censored_mask = censored_mask[valid_mask.values]

    # Recode categorical features (identical to _prepare_features)
    df["age_grouped"] = pd.cut(
        df["age"], bins=[-np.inf, 55, 65, 75, np.inf], labels=[0, 1, 2, 3], right=False
    ).astype(int)
    df["gender"] = (df["gender"] - 1).astype(int)
    if "R0" in df.columns:
        df["R0"] = (2 - df["R0"]).astype(int)
    grade_map = {1: 0, 2: 1, 3: 2}
    df["grade_grouped"] = df["diff"].map(grade_map).fillna(2).astype(int)
    df["hist_grouped"] = (df["histro"] != 1).astype(int)
    tstage_map = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}
    df["tstage_grouped"] = df["Tstage"].map(tstage_map).fillna(4).astype(int)
    nstage_map = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}
    df["nstage_grouped"] = df["Nstage"].map(nstage_map).fillna(4).astype(int)

    drop_recoded = ["age", "diff", "histro", "Tstage", "Nstage"]
    df = df.drop(columns=[c for c in drop_recoded if c in df.columns])
    if "M_lymph" in df.columns:
        df = df.drop(columns=["M_lymph"])

    return df, y, censored_mask


def preprocess_censoring_aware(
    data_path: str,
    label_scheme: str = "binary_5yr",
    method: str = "unified",
    feature_types: Optional[dict] = None,
) -> tuple:
    """End-to-end preprocessing with censoring awareness.

    Returns:
        (X, y, censored_mask, feature_names):
            X: (n, d) feature matrix
            y: labels (-1 for censored patients)
            censored_mask: bool array, True = censored
            feature_names: list of feature names
    """
    df = load_raw_data(data_path)
    df_feat, y, censored_mask = _prepare_features_with_censoring(df, label_scheme=label_scheme)

    if method == "unified":
        type_overrides = _build_type_overrides(df_feat, feature_types=feature_types)
        preprocessor = UnifiedPreprocessor(
            type_overrides=type_overrides,
            random_state=42,
        )
        X, feature_names = preprocessor.fit_transform(df_feat)
    elif method == "legacy":
        if feature_types is None:
            feature_types = {
                "continuous": CONTINUOUS_COLS,
                "binary": BINARY_COLS,
                "ordinal": ORDINAL_COLS,
            }
        continuous_cols = [c for c in feature_types["continuous"] if c in df_feat.columns]
        categorical_cols = [c for c in feature_types["ordinal"] if c in df_feat.columns]
        scaler = MinMaxScaler()
        if continuous_cols:
            df_feat[continuous_cols] = scaler.fit_transform(df_feat[continuous_cols].values)
        df_onehot = pd.get_dummies(df_feat, columns=categorical_cols, prefix=categorical_cols)
        X = df_onehot.values.astype(np.float32)
        feature_names = list(df_onehot.columns)
    else:
        raise ValueError(f"Unknown method: {method}. Use 'unified' or 'legacy'.")

    return X, y.astype(np.int64), censored_mask, feature_names
