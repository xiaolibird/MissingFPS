"""Unified feature transformer for EHR tabular data.

Ensures balanced feature contributions to kNN distance by mapping all
features to [0, 1] range with appropriate transformations:

- Binary (2 unique values): passthrough 0/1
- Ordinal (3-10 unique, ordered): linear scale to [0, 1]
- Continuous (>10 unique): QuantileTransformer → uniform [0, 1]
- Nominal (>2 unique, unordered): one-hot encode (each column 0/1)

Includes BayesianGMM (Dirichlet process) mode analysis for continuous
variables as diagnostic — inspired by SDV's ClusterBasedNormalizer.

References:
- SDV (rdt.transformers.ClusterBasedNormalizer): BayesianGMM mode detection
- FIDDLE (Flexible Data-Driven Pipeline): variance-based feature filtering
- sklearn QuantileTransformer: robust normalization for kNN distance balance
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.mixture import BayesianGaussianMixture
from sklearn.preprocessing import QuantileTransformer


@dataclass
class FeatureSpec:
    """Diagnostic specification for a single feature."""

    name: str
    dtype: str  # 'binary', 'ordinal', 'continuous', 'nominal'
    n_unique: int = 0
    # For continuous: BayesianGMM analysis
    n_modes: int = 0
    mode_means: Optional[np.ndarray] = None
    mode_weights: Optional[np.ndarray] = None


class UnifiedPreprocessor:
    """Sklearn-style unified preprocessor for EHR tabular data.

    Applies type-appropriate transformations so all features are in [0, 1],
    giving balanced contribution to Euclidean distance in kNN graph construction.

    Args:
        type_overrides: Dict mapping column names to forced types
            ('binary', 'ordinal', 'continuous', 'nominal').
        ordinal_threshold: Columns with unique values <= this and not
            overridden are treated as ordinal (default: 10).
        variance_threshold: Drop features with variance below this after
            transformation (FIDDLE-style). Default 0.0 = no filtering.
        n_quantiles: Number of quantiles for QuantileTransformer.
            Default None = min(n_samples, 1000).
        bgm_max_components: Max components for BayesianGMM diagnostic.
        random_state: Random seed for reproducibility.
    """

    def __init__(
        self,
        type_overrides: Optional[Dict[str, str]] = None,
        ordinal_threshold: int = 10,
        variance_threshold: float = 0.0,
        n_quantiles: Optional[int] = None,
        bgm_max_components: int = 5,
        random_state: int = 42,
    ):
        self.type_overrides = type_overrides or {}
        self.ordinal_threshold = ordinal_threshold
        self.variance_threshold = variance_threshold
        self.n_quantiles = n_quantiles
        self.bgm_max_components = bgm_max_components
        self.random_state = random_state

        # Fitted state
        self.feature_specs_: List[FeatureSpec] = []
        self.qt_: Optional[QuantileTransformer] = None
        self.continuous_cols_: List[str] = []
        self.ordinal_ranges_: Dict[str, Tuple[float, float]] = {}
        self.nominal_categories_: Dict[str, List] = {}
        self.binary_value_map_: Dict[str, Tuple] = {}
        self.output_feature_names_: List[str] = []
        self.dropped_features_: List[str] = []
        self.is_fitted_ = False

    def _detect_type(self, series: pd.Series, name: str) -> str:
        """Auto-detect feature type from data."""
        if name in self.type_overrides:
            return self.type_overrides[name]

        n_unique = series.nunique()
        if n_unique <= 2:
            return "binary"
        elif n_unique <= self.ordinal_threshold:
            return "ordinal"
        else:
            return "continuous"

    def _analyze_continuous(self, values: np.ndarray, name: str) -> FeatureSpec:
        """Run BayesianGMM mode analysis on a continuous variable."""
        n_unique = len(np.unique(values[~np.isnan(values)]))
        spec = FeatureSpec(name=name, dtype="continuous", n_unique=n_unique)

        clean = values[~np.isnan(values)].reshape(-1, 1)
        if len(clean) < 10:
            spec.n_modes = 1
            return spec

        bgm = BayesianGaussianMixture(
            n_components=self.bgm_max_components,
            weight_concentration_prior_type="dirichlet_process",
            weight_concentration_prior=0.1,
            max_iter=200,
            random_state=self.random_state,
        )
        bgm.fit(clean)

        # Count significant modes (weight > 5%)
        significant = bgm.weights_ > 0.05
        spec.n_modes = int(significant.sum())
        spec.mode_means = bgm.means_[significant].flatten()
        spec.mode_weights = bgm.weights_[significant]

        # Sort by mean
        order = np.argsort(spec.mode_means)
        spec.mode_means = spec.mode_means[order]
        spec.mode_weights = spec.mode_weights[order]

        return spec

    def fit(self, df: pd.DataFrame) -> "UnifiedPreprocessor":
        """Fit the preprocessor: detect types, analyze distributions, fit transformers."""
        self.feature_specs_ = []
        self.continuous_cols_ = []
        self.ordinal_ranges_ = {}
        self.nominal_categories_ = {}
        self.binary_value_map_ = {}

        for col in df.columns:
            dtype = self._detect_type(df[col], col)

            if dtype == "continuous":
                spec = self._analyze_continuous(df[col].values, col)
                self.continuous_cols_.append(col)
            elif dtype == "ordinal":
                vals = sorted(df[col].dropna().unique())
                spec = FeatureSpec(name=col, dtype="ordinal", n_unique=len(vals))
                self.ordinal_ranges_[col] = (float(min(vals)), float(max(vals)))
            elif dtype == "nominal":
                cats = sorted(df[col].dropna().unique())
                spec = FeatureSpec(name=col, dtype="nominal", n_unique=len(cats))
                self.nominal_categories_[col] = list(cats)
            else:  # binary
                vals = sorted(df[col].dropna().unique())
                spec = FeatureSpec(name=col, dtype="binary", n_unique=len(vals))
                self.binary_value_map_[col] = tuple(vals)

            self.feature_specs_.append(spec)

        # Fit QuantileTransformer on continuous columns
        if self.continuous_cols_:
            n_q = self.n_quantiles or min(len(df), 1000)
            self.qt_ = QuantileTransformer(
                n_quantiles=n_q,
                output_distribution="uniform",
                random_state=self.random_state,
            )
            self.qt_.fit(df[self.continuous_cols_].values)

        # Build output feature names
        self.output_feature_names_ = []
        for spec in self.feature_specs_:
            if spec.dtype in ("binary", "ordinal", "continuous"):
                self.output_feature_names_.append(spec.name)
            elif spec.dtype == "nominal":
                for cat in self.nominal_categories_[spec.name]:
                    self.output_feature_names_.append(f"{spec.name}_{cat}")

        self.is_fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
        """Transform features to [0, 1] range.

        Returns:
            (X, feature_names): float32 array and list of feature names.
        """
        assert self.is_fitted_, "Call fit() first"

        # Pre-transform continuous columns together
        cont_dict = {}
        if self.continuous_cols_ and self.qt_ is not None:
            cont_transformed = self.qt_.transform(df[self.continuous_cols_].values)
            for i, col in enumerate(self.continuous_cols_):
                cont_dict[col] = cont_transformed[:, i]

        # Build output column by column
        result_cols = []
        feature_names = []

        for spec in self.feature_specs_:
            col = spec.name

            if spec.dtype == "binary":
                result_cols.append(df[col].values.astype(np.float32))
                feature_names.append(col)

            elif spec.dtype == "ordinal":
                lo, hi = self.ordinal_ranges_[col]
                if hi > lo:
                    scaled = (df[col].values.astype(float) - lo) / (hi - lo)
                else:
                    scaled = np.zeros(len(df), dtype=np.float32)
                result_cols.append(scaled.astype(np.float32))
                feature_names.append(col)

            elif spec.dtype == "continuous":
                result_cols.append(cont_dict[col].astype(np.float32))
                feature_names.append(col)

            elif spec.dtype == "nominal":
                for cat in self.nominal_categories_[col]:
                    result_cols.append((df[col].values == cat).astype(np.float32))
                    feature_names.append(f"{col}_{cat}")

        X = np.column_stack(result_cols)

        # Variance filter (FIDDLE-style)
        if self.variance_threshold > 0:
            variances = X.var(axis=0)
            keep = variances >= self.variance_threshold
            self.dropped_features_ = [n for n, k in zip(feature_names, keep) if not k]
            X = X[:, keep]
            feature_names = [n for n, k in zip(feature_names, keep) if k]

        self.output_feature_names_ = feature_names
        return X, feature_names

    def fit_transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
        """Fit and transform in one step."""
        return self.fit(df).transform(df)

    def get_analysis_report(self) -> pd.DataFrame:
        """Return a diagnostic DataFrame summarizing feature types and modes.

        Useful for notebooks — inspect before running the full pipeline.
        """
        assert self.is_fitted_, "Call fit() first"

        rows = []
        for spec in self.feature_specs_:
            row = {
                "feature": spec.name,
                "type": spec.dtype,
                "n_unique": spec.n_unique,
                "n_modes": spec.n_modes if spec.dtype == "continuous" else "",
                "mode_means": "",
                "mode_weights": "",
            }
            if spec.dtype == "continuous" and spec.mode_means is not None:
                row["mode_means"] = ", ".join(f"{m:.2f}" for m in spec.mode_means)
                if spec.mode_weights is not None:
                    row["mode_weights"] = ", ".join(f"{w:.2f}" for w in spec.mode_weights)
            rows.append(row)

        return pd.DataFrame(rows)

    def get_distance_balance_report(self, X: np.ndarray) -> pd.DataFrame:
        """Analyze per-feature contribution to Euclidean distance.

        Computes mean pairwise distance contribution per feature dimension.
        Balanced features should have similar values.
        """
        n = min(X.shape[0], 500)  # subsample for speed
        idx = np.random.choice(X.shape[0], n, replace=False)
        Xs = X[idx]

        # Mean absolute difference per feature (proxy for distance contribution)
        contributions = []
        for j in range(X.shape[1]):
            col = Xs[:, j]
            # Mean absolute pairwise difference
            diffs = np.abs(col[:, None] - col[None, :])
            mean_diff = diffs[np.triu_indices(n, k=1)].mean()
            contributions.append(mean_diff)

        return pd.DataFrame(
            {
                "feature": self.output_feature_names_,
                "mean_pairwise_diff": contributions,
                "std": [X[:, j].std() for j in range(X.shape[1])],
                "min": [X[:, j].min() for j in range(X.shape[1])],
                "max": [X[:, j].max() for j in range(X.shape[1])],
            }
        )
