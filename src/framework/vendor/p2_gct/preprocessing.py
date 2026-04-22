"""Data preprocessing for colorectal cancer dataset.

Copied from P1 for P2 independence. See P1/src/preprocessing.py for full docs.
"""

from typing import Optional

import numpy as np
import pandas as pd

from .feature_transformer import UnifiedPreprocessor


def load_raw_data(path: str) -> pd.DataFrame:
    """Load raw cancerdata.csv."""
    return pd.read_csv(path, encoding='latin-1')


def build_label(df: pd.DataFrame, scheme: str = 'binary_5yr') -> pd.DataFrame:
    """Construct survival label according to scheme."""
    df = df.copy()
    if scheme == 'binary_5yr':
        df['year5status'] = ((df['survival'] == 1) & (df['time'] < 60)).astype(int)
    elif scheme == 'binary_3yr':
        df['year5status'] = ((df['survival'] == 1) & (df['time'] < 36)).astype(int)
    elif scheme == 'binary_1yr':
        df['year5status'] = ((df['survival'] == 1) & (df['time'] < 12)).astype(int)
    elif scheme == '3class':
        conditions = [
            (df['survival'] == 0) | (df['time'] >= 60),
            (df['survival'] == 1) & (df['time'] >= 24) & (df['time'] < 60),
            (df['survival'] == 1) & (df['time'] < 24),
        ]
        df['year5status'] = np.select(conditions, [0, 1, 2], default=0).astype(int)
    elif scheme == '4class':
        conditions = [
            (df['survival'] == 0) | (df['time'] >= 60),
            (df['survival'] == 1) & (df['time'] >= 36) & (df['time'] < 60),
            (df['survival'] == 1) & (df['time'] >= 12) & (df['time'] < 36),
            (df['survival'] == 1) & (df['time'] < 12),
        ]
        df['year5status'] = np.select(conditions, [0, 1, 2, 3], default=0).astype(int)
    else:
        raise ValueError(f"Unknown label scheme: {scheme}.")
    return df


CONTINUOUS_COLS = ['diameter', 'ln.met', 'cea', 'ln', 'op.time']
BINARY_COLS = ['gender', 'obstruction', 'op.compli', 'R0', 'aishuan',
               'neuro', 'site', 'adjuvant', 'hist_grouped']
ORDINAL_COLS = ['age_grouped', 'grade_grouped', 'tstage_grouped', 'nstage_grouped']


def _build_type_overrides(df_feat: pd.DataFrame, feature_types: Optional[dict] = None) -> dict:
    if feature_types is None:
        feature_types = {
            'continuous': CONTINUOUS_COLS,
            'binary': BINARY_COLS,
            'ordinal': ORDINAL_COLS,
        }
    overrides = {}
    for dtype, cols in feature_types.items():
        for col in cols:
            if col in df_feat.columns:
                overrides[col] = dtype
    return overrides


def _impute_missing(df: pd.DataFrame, feature_types: Optional[dict] = None) -> pd.DataFrame:
    """Impute missing values: median for continuous, mode for binary/ordinal.

    Applied BEFORE feature recoding so raw columns (age, diff, etc.) are imputed
    in their original scale.
    """
    df = df.copy()
    if feature_types is None:
        feature_types = {
            'continuous': CONTINUOUS_COLS,
            'binary': BINARY_COLS,
            'ordinal': ORDINAL_COLS,
        }

    # Build a set of all known feature columns for type lookup
    col_type = {}
    for dtype, cols in feature_types.items():
        for col in cols:
            col_type[col] = dtype

    for col in df.columns:
        if df[col].isna().sum() == 0:
            continue
        # Determine imputation strategy based on type
        dtype = col_type.get(col, None)
        if dtype == 'continuous':
            df[col] = df[col].fillna(df[col].median())
        elif dtype in ('binary', 'ordinal'):
            df[col] = df[col].fillna(df[col].mode().iloc[0])
        else:
            # Unknown column (e.g., raw columns before recoding like age, diff)
            # Use median for numeric
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
    return df


def _prepare_features(df: pd.DataFrame, use_year5status: bool = True,
                      label_scheme: str = 'binary_5yr',
                      impute: bool = False):
    df = df.copy()
    df = build_label(df, scheme=label_scheme)
    if use_year5status:
        y = df['year5status'].values
    else:
        y = df['survival'].values

    drop_cols = ['name', 'id', 'year', 'survival', 'time', 'year5status']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    df.loc[df['diameter'] > 98, 'diameter'] = np.nan
    df.loc[df['diameter'] == 0, 'diameter'] = np.nan

    drop_modeling = ['stage7', 'stage8']
    df = df.drop(columns=[c for c in drop_modeling if c in df.columns])

    if impute:
        # Impute missing values before recoding (preserves all rows)
        df = _impute_missing(df)
    else:
        # Original behavior: complete case deletion
        valid_mask = df.notna().all(axis=1)
        df = df[valid_mask].reset_index(drop=True)
        y = y[valid_mask.values]

    df['age_grouped'] = pd.cut(
        df['age'], bins=[-np.inf, 55, 65, 75, np.inf],
        labels=[0, 1, 2, 3], right=False
    ).astype(int)
    df['gender'] = (df['gender'] - 1).astype(int)
    if 'R0' in df.columns:
        df['R0'] = (2 - df['R0']).astype(int)
    grade_map = {1: 0, 2: 1, 3: 2}
    df['grade_grouped'] = df['diff'].map(grade_map).fillna(2).astype(int)
    df['hist_grouped'] = (df['histro'] != 1).astype(int)
    tstage_map = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}
    df['tstage_grouped'] = df['Tstage'].map(tstage_map).fillna(4).astype(int)
    nstage_map = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}
    df['nstage_grouped'] = df['Nstage'].map(nstage_map).fillna(4).astype(int)

    drop_recoded = ['age', 'diff', 'histro', 'Tstage', 'Nstage']
    df = df.drop(columns=[c for c in drop_recoded if c in df.columns])
    if 'M_lymph' in df.columns:
        df = df.drop(columns=['M_lymph'])

    return df, y


def _clean_data_unified(df: pd.DataFrame, use_year5status: bool = True,
                        label_scheme: str = 'binary_5yr',
                        feature_types: Optional[dict] = None,
                        impute: bool = False) -> tuple:
    df_feat, y = _prepare_features(df, use_year5status, label_scheme=label_scheme,
                                    impute=impute)
    type_overrides = _build_type_overrides(df_feat, feature_types=feature_types)
    preprocessor = UnifiedPreprocessor(
        type_overrides=type_overrides,
        random_state=42,
    )
    X, feature_names = preprocessor.fit_transform(df_feat)
    return X, y.astype(np.int64), feature_names


def clean_data(df: pd.DataFrame, use_year5status: bool = True,
               method: str = 'unified', label_scheme: str = 'binary_5yr',
               feature_types: Optional[dict] = None,
               impute: bool = False) -> tuple:
    if method == 'unified':
        return _clean_data_unified(df, use_year5status, label_scheme=label_scheme,
                                   feature_types=feature_types, impute=impute)
    else:
        raise ValueError(f"Unknown method: {method}. Use 'unified'.")


def preprocess(data_path: str, use_year5status: bool = True,
               method: str = 'unified', label_scheme: str = 'binary_5yr',
               feature_types: Optional[dict] = None,
               impute: bool = False,
               censoring_aware: bool = False) -> tuple:
    """End-to-end preprocessing: load -> clean -> return (X, y, feature_names).

    If censoring_aware=True, censored patients are excluded.
    """
    df = load_raw_data(data_path)

    if censoring_aware:
        # Use censoring-aware labels, then filter
        df_cens = build_label_with_censoring(df, scheme=label_scheme)
        censored_idx = df_cens['censored'].values
        # Remove censored rows before any processing
        df = df[~censored_idx].reset_index(drop=True)

    return clean_data(df, use_year5status=use_year5status, method=method,
                      label_scheme=label_scheme, feature_types=feature_types,
                      impute=impute)


# ============================================================
# Missing-mask-aware preprocessing (for missing-aware GCT)
# ============================================================

# Mapping from raw columns (where NaN originates) to final feature names
_RAW_TO_FINAL = {
    'age': 'age_grouped',
    'diff': 'grade_grouped',
    'op.compli': 'op.compli',
    'cea': 'cea',
    'diameter': 'diameter',
}


def _prepare_features_with_mask(df: pd.DataFrame, use_year5status: bool = True,
                                label_scheme: str = 'binary_5yr'):
    """Prepare features, impute for preprocessing, and record missing mask.

    Returns (df_feat, y, raw_missing) where raw_missing maps final column names
    to boolean arrays indicating which rows were originally missing.
    """
    df = df.copy()
    df = build_label(df, scheme=label_scheme)
    y = df['year5status'].values if use_year5status else df['survival'].values

    drop_cols = ['name', 'id', 'year', 'survival', 'time', 'year5status']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    df.loc[df['diameter'] > 98, 'diameter'] = np.nan
    df.loc[df['diameter'] == 0, 'diameter'] = np.nan

    drop_modeling = ['stage7', 'stage8']
    df = df.drop(columns=[c for c in drop_modeling if c in df.columns])

    # Record NaN positions BEFORE imputation (raw column → final column name)
    raw_missing = {}
    for raw_col, final_col in _RAW_TO_FINAL.items():
        if raw_col in df.columns:
            raw_missing[final_col] = df[raw_col].isna().values.copy()

    # Impute so preprocessor can run
    df = _impute_missing(df)

    # Recode (same as _prepare_features)
    df['age_grouped'] = pd.cut(
        df['age'], bins=[-np.inf, 55, 65, 75, np.inf],
        labels=[0, 1, 2, 3], right=False
    ).astype(int)
    df['gender'] = (df['gender'] - 1).astype(int)
    if 'R0' in df.columns:
        df['R0'] = (2 - df['R0']).astype(int)
    grade_map = {1: 0, 2: 1, 3: 2}
    df['grade_grouped'] = df['diff'].map(grade_map).fillna(2).astype(int)
    df['hist_grouped'] = (df['histro'] != 1).astype(int)
    tstage_map = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}
    df['tstage_grouped'] = df['Tstage'].map(tstage_map).fillna(4).astype(int)
    nstage_map = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}
    df['nstage_grouped'] = df['Nstage'].map(nstage_map).fillna(4).astype(int)

    drop_recoded = ['age', 'diff', 'histro', 'Tstage', 'Nstage']
    df = df.drop(columns=[c for c in drop_recoded if c in df.columns])
    if 'M_lymph' in df.columns:
        df = df.drop(columns=['M_lymph'])

    return df, y, raw_missing


def _prepare_features_with_mask_censoring(df: pd.DataFrame,
                                           label_scheme: str = 'binary_5yr'):
    """Like _prepare_features_with_mask but uses censoring-aware labels.

    Censored patients (alive, follow-up < cutoff) get y=-1.
    All rows are kept (imputed); caller should filter y==-1 after preprocessing.
    """
    df = df.copy()
    df = build_label_with_censoring(df, scheme=label_scheme)
    y = df['year5status'].values

    drop_cols = ['name', 'id', 'year', 'survival', 'time', 'year5status', 'censored']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    df.loc[df['diameter'] > 98, 'diameter'] = np.nan
    df.loc[df['diameter'] == 0, 'diameter'] = np.nan

    drop_modeling = ['stage7', 'stage8']
    df = df.drop(columns=[c for c in drop_modeling if c in df.columns])

    # Record NaN positions BEFORE imputation
    raw_missing = {}
    for raw_col, final_col in _RAW_TO_FINAL.items():
        if raw_col in df.columns:
            raw_missing[final_col] = df[raw_col].isna().values.copy()

    # Impute so preprocessor can run
    df = _impute_missing(df)

    # Recode (same as _prepare_features)
    df['age_grouped'] = pd.cut(
        df['age'], bins=[-np.inf, 55, 65, 75, np.inf],
        labels=[0, 1, 2, 3], right=False
    ).astype(int)
    df['gender'] = (df['gender'] - 1).astype(int)
    if 'R0' in df.columns:
        df['R0'] = (2 - df['R0']).astype(int)
    grade_map = {1: 0, 2: 1, 3: 2}
    df['grade_grouped'] = df['diff'].map(grade_map).fillna(2).astype(int)
    df['hist_grouped'] = (df['histro'] != 1).astype(int)
    tstage_map = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}
    df['tstage_grouped'] = df['Tstage'].map(tstage_map).fillna(4).astype(int)
    nstage_map = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}
    df['nstage_grouped'] = df['Nstage'].map(nstage_map).fillna(4).astype(int)

    drop_recoded = ['age', 'diff', 'histro', 'Tstage', 'Nstage']
    df = df.drop(columns=[c for c in drop_recoded if c in df.columns])
    if 'M_lymph' in df.columns:
        df = df.drop(columns=['M_lymph'])

    return df, y, raw_missing


def preprocess_with_mask(data_path: str, label_scheme: str = 'binary_5yr',
                         feature_types: Optional[dict] = None,
                         censoring_aware: bool = False) -> tuple:
    """Preprocess and return (X, y, missing_mask, feature_names).

    X contains imputed values (for features that were missing).
    missing_mask is (n_samples, n_features) bool — True where originally missing.
    The model should use [MASK] embeddings at missing_mask=True positions.

    If censoring_aware=True, censored patients (alive but follow-up < cutoff)
    are excluded from the returned arrays.
    """
    df = load_raw_data(data_path)

    if censoring_aware:
        # Use censoring-aware labels: dead=1, survived=0, censored=-1
        df_feat, y, raw_missing = _prepare_features_with_mask_censoring(
            df, label_scheme=label_scheme
        )
    else:
        df_feat, y, raw_missing = _prepare_features_with_mask(
            df, label_scheme=label_scheme
        )

    type_overrides = _build_type_overrides(df_feat, feature_types=feature_types)
    preprocessor = UnifiedPreprocessor(type_overrides=type_overrides, random_state=42)
    X, feature_names = preprocessor.fit_transform(df_feat)

    # Build (n_samples, n_features) missing mask aligned to final feature order
    n_samples = X.shape[0]
    n_features = len(feature_names)
    missing_mask = np.zeros((n_samples, n_features), dtype=bool)
    for col_idx, col_name in enumerate(feature_names):
        if col_name in raw_missing:
            missing_mask[:, col_idx] = raw_missing[col_name]

    if censoring_aware:
        # Filter out censored patients (y == -1)
        labeled_mask = y != -1
        X = X[labeled_mask]
        y = y[labeled_mask]
        missing_mask = missing_mask[labeled_mask]

    return X, y.astype(np.int64), missing_mask, feature_names


def build_label_with_censoring(df: pd.DataFrame,
                               scheme: str = 'binary_5yr') -> pd.DataFrame:
    cutoffs = {'binary_5yr': 60, 'binary_3yr': 36, 'binary_1yr': 12}
    if scheme not in cutoffs:
        raise ValueError(f"Censoring-aware labels only support binary schemes: "
                         f"{list(cutoffs.keys())}")
    cutoff = cutoffs[scheme]
    df = df.copy()
    df['censored'] = (df['survival'] == 0) & (df['time'] < cutoff)
    df['year5status'] = 0
    df.loc[(df['survival'] == 1) & (df['time'] < cutoff), 'year5status'] = 1
    df.loc[df['censored'], 'year5status'] = -1
    return df


def _prepare_features_with_censoring(df: pd.DataFrame,
                                     label_scheme: str = 'binary_5yr'):
    df = df.copy()
    df = build_label_with_censoring(df, scheme=label_scheme)
    y = df['year5status'].values
    censored_mask = df['censored'].values

    drop_cols = ['name', 'id', 'year', 'survival', 'time', 'year5status', 'censored']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    df.loc[df['diameter'] > 98, 'diameter'] = np.nan
    df.loc[df['diameter'] == 0, 'diameter'] = np.nan

    drop_modeling = ['stage7', 'stage8']
    df = df.drop(columns=[c for c in drop_modeling if c in df.columns])

    valid_mask = df.notna().all(axis=1)
    df = df[valid_mask].reset_index(drop=True)
    y = y[valid_mask.values]
    censored_mask = censored_mask[valid_mask.values]

    df['age_grouped'] = pd.cut(
        df['age'], bins=[-np.inf, 55, 65, 75, np.inf],
        labels=[0, 1, 2, 3], right=False
    ).astype(int)
    df['gender'] = (df['gender'] - 1).astype(int)
    if 'R0' in df.columns:
        df['R0'] = (2 - df['R0']).astype(int)
    grade_map = {1: 0, 2: 1, 3: 2}
    df['grade_grouped'] = df['diff'].map(grade_map).fillna(2).astype(int)
    df['hist_grouped'] = (df['histro'] != 1).astype(int)
    tstage_map = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}
    df['tstage_grouped'] = df['Tstage'].map(tstage_map).fillna(4).astype(int)
    nstage_map = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}
    df['nstage_grouped'] = df['Nstage'].map(nstage_map).fillna(4).astype(int)

    drop_recoded = ['age', 'diff', 'histro', 'Tstage', 'Nstage']
    df = df.drop(columns=[c for c in drop_recoded if c in df.columns])
    if 'M_lymph' in df.columns:
        df = df.drop(columns=['M_lymph'])

    return df, y, censored_mask


def preprocess_censoring_aware(data_path: str,
                               label_scheme: str = 'binary_5yr',
                               method: str = 'unified',
                               feature_types: Optional[dict] = None) -> tuple:
    df = load_raw_data(data_path)
    df_feat, y, censored_mask = _prepare_features_with_censoring(
        df, label_scheme=label_scheme
    )

    if method == 'unified':
        type_overrides = _build_type_overrides(df_feat, feature_types=feature_types)
        preprocessor = UnifiedPreprocessor(
            type_overrides=type_overrides,
            random_state=42,
        )
        X, feature_names = preprocessor.fit_transform(df_feat)
    else:
        raise ValueError(f"Unknown method: {method}. Use 'unified'.")

    return X, y.astype(np.int64), censored_mask, feature_names
