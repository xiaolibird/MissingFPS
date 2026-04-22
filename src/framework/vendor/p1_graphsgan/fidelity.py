"""Fidelity and disclosure risk evaluation for generated samples.

Implements three evaluation metrics from the JMIR paper (doi:10.2196/47862):
1. Dimensionwise Probability (DWPro) — Bernoulli parameter comparison
2. Dimensionwise Prediction (DWPre) — LR F1-score comparison
3. Disclosure Risk — kNN attack precision/sensitivity
4. 2-hop frontier extraction — indirect adjacency analysis
5. Per-feature distribution plots — mapped back to original scales

All metrics evaluate *frontier* samples: generated samples that appear as
kNN neighbors of real samples in a combined (real + generated) graph.

Reference: Choi et al., "Generating Multi-label Discrete Patient Records
using Generative Adversarial Networks" (ML4HC 2017) for DWPro/DWPre.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score as sklearn_f1
from sklearn.neighbors import NearestNeighbors

from framework.vendor.p1_graphsgan.compat import get_n_jobs

from .feature_transformer import UnifiedPreprocessor

# ---------------------------------------------------------------------------
# 1. Sample generation & frontier extraction
# ---------------------------------------------------------------------------


def generate_samples(gan, n_samples: int) -> np.ndarray:
    """Generate synthetic samples from trained Generator.

    Args:
        gan: Trained GraphSGAN instance.
        n_samples: Number of samples to generate.

    Returns:
        (n_samples, feature_dim + embedding_dim) numpy array.
    """
    gan.G.eval()
    with torch.no_grad():
        fake = gan.G(n_samples, cuda=gan.config.cuda)
    return fake.cpu().numpy()


def extract_frontiers(
    real_features: np.ndarray, fake_features: np.ndarray, k: int = 10
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract frontier generated samples.

    Builds a kNN graph from the union of *real_features* and *fake_features*.
    A generated sample is a *frontier* if it appears among the k nearest
    neighbours of at least one real sample.

    Args:
        real_features: (N_real, d) real sample features.
        fake_features: (N_fake, d) generated sample features.
        k: Number of nearest neighbours for the combined graph.

    Returns:
        frontier_indices: 1-D array of indices into *fake_features*.
        frontier_features: (N_frontier, d) subset of *fake_features*.
    """
    n_real = len(real_features)
    combined = np.vstack([real_features, fake_features]).astype(np.float32)

    nn = NearestNeighbors(
        n_neighbors=k + 1, algorithm="brute", metric="euclidean", n_jobs=get_n_jobs()
    )
    nn.fit(combined)

    # Query from real nodes → find their neighbours in the combined graph
    _, indices = nn.kneighbors(real_features)

    frontier_set = set()
    for row in indices:
        for j in row:
            if j >= n_real:  # neighbour is a fake sample
                frontier_set.add(j - n_real)

    if not frontier_set:
        return np.array([], dtype=int), np.empty((0, fake_features.shape[1]))
    frontier_indices = np.sort(list(frontier_set)).astype(int)
    return frontier_indices, fake_features[frontier_indices]


def generate_frontier_features(
    gan,
    dataset,
    n_generate: Optional[int] = None,
    k_frontier: int = 10,
    feature_dims: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """End-to-end: generate → build kNN → extract frontiers → return features.

    The generator output has shape (n, feature_dim + embedding_dim).  Only the
    first *feature_dims* columns (the actual patient features) are kept for
    evaluation; the embedding portion is discarded.

    Args:
        gan: Trained GraphSGAN instance.
        dataset: FeatureGraphDataset (provides real features).
        n_generate: How many fake samples to generate (default: same as
            number of real samples).
        k_frontier: k for frontier kNN graph.
        feature_dims: Number of leading columns that are real features.
            Defaults to ``dataset.k``.

    Returns:
        real_features: (N_real, feature_dims) array.
        frontier_features: (N_frontier, feature_dims) array.
    """
    if feature_dims is None:
        feature_dims = dataset.k
    if n_generate is None:
        n_generate = dataset.n

    # Generate in full (feature + embedding) space
    fake_full = generate_samples(gan, n_generate)

    # Use feature-only portion for kNN graph & evaluation
    real_feat = dataset.features[:, :feature_dims]
    fake_feat = fake_full[:, :feature_dims]

    _, frontier_feat = extract_frontiers(real_feat, fake_feat, k=k_frontier)
    return real_feat, frontier_feat


def extract_frontiers_2hop(
    real_features: np.ndarray, fake_features: np.ndarray, k: int = 10
) -> Dict:
    """Extract 1-hop and 2-hop frontier generated samples.

    1-hop frontier: generated samples that are kNN neighbours of real samples.
    2-hop frontier: generated samples that are kNN neighbours of 1-hop frontier
    samples, but are NOT themselves 1-hop frontiers.

    Args:
        real_features: (N_real, d) real sample features.
        fake_features: (N_fake, d) generated sample features.
        k: Number of nearest neighbours.

    Returns:
        dict with keys:
            hop1_indices, hop1_features: 1-hop frontier
            hop2_indices, hop2_features: 2-hop frontier (exclusive of 1-hop)
    """
    n_real = len(real_features)
    combined = np.vstack([real_features, fake_features]).astype(np.float32)

    nn_model = NearestNeighbors(
        n_neighbors=k + 1, algorithm="brute", metric="euclidean", n_jobs=get_n_jobs()
    )
    nn_model.fit(combined)

    # --- 1-hop: real → fake neighbours ---
    _, indices_real = nn_model.kneighbors(real_features)
    hop1_set = set()
    for row in indices_real:
        for j in row:
            if j >= n_real:
                hop1_set.add(j - n_real)

    # --- 2-hop: 1-hop frontier → fake neighbours (excluding 1-hop) ---
    hop2_set = set()
    if hop1_set:
        hop1_global = np.array([idx + n_real for idx in sorted(hop1_set)])
        _, indices_hop1 = nn_model.kneighbors(combined[hop1_global])
        for row in indices_hop1:
            for j in row:
                if j >= n_real:
                    fake_idx = j - n_real
                    if fake_idx not in hop1_set:
                        hop2_set.add(fake_idx)

    hop1_idx = np.sort(list(hop1_set)).astype(int) if hop1_set else np.array([], dtype=int)
    hop2_idx = np.sort(list(hop2_set)).astype(int) if hop2_set else np.array([], dtype=int)

    hop1_feat = (
        fake_features[hop1_idx] if len(hop1_idx) > 0 else np.empty((0, fake_features.shape[1]))
    )
    hop2_feat = (
        fake_features[hop2_idx] if len(hop2_idx) > 0 else np.empty((0, fake_features.shape[1]))
    )

    return {
        "hop1_indices": hop1_idx,
        "hop1_features": hop1_feat,
        "hop2_indices": hop2_idx,
        "hop2_features": hop2_feat,
    }


def extract_frontiers_nhop(
    real_features: np.ndarray,
    fake_features: np.ndarray,
    k: int = 10,
    max_hop: int = 5,
    coverage: float = 0.98,
) -> Dict:
    """Extract N-hop frontier generated samples via iterative expansion.

    Builds a single kNN graph from the union of real and fake features,
    then iteratively expands the frontier:
        hop_1 = fake neighbours of real samples
        hop_i = fake neighbours of hop_{i-1}, excluding all previously seen hops
        stops when hop_i is empty, i > max_hop, or cumulative coverage >= coverage

    Args:
        real_features: (N_real, d) real sample features.
        fake_features: (N_fake, d) generated sample features.
        k: Number of nearest neighbours.
        max_hop: Maximum number of hops to extract.
        coverage: Cumulative coverage threshold (fraction of fake samples
            seen across all hops). Expansion stops once this is reached.

    Returns:
        dict with keys:
            'hops': list of dicts, index 0 = hop1, index 1 = hop2, ...
                    each dict has 'indices' (np.array) and 'features' (np.array)
            'n_hops_actual': int, number of non-empty hops produced
    """
    n_real = len(real_features)
    n_fake = len(fake_features)
    combined = np.vstack([real_features, fake_features]).astype(np.float32)

    nn_model = NearestNeighbors(
        n_neighbors=k + 1, algorithm="brute", metric="euclidean", n_jobs=get_n_jobs()
    )
    nn_model.fit(combined)

    # --- hop 1: real → fake neighbours ---
    _, indices_real = nn_model.kneighbors(real_features)
    hop1_set = set()
    for row in indices_real:
        for j in row:
            if j >= n_real:
                hop1_set.add(j - n_real)

    hops = []
    all_seen = set()

    # Store hop 1
    hop1_idx = np.sort(list(hop1_set)).astype(int) if hop1_set else np.array([], dtype=int)
    hop1_feat = (
        fake_features[hop1_idx] if len(hop1_idx) > 0 else np.empty((0, fake_features.shape[1]))
    )
    hops.append({"indices": hop1_idx, "features": hop1_feat})
    all_seen.update(hop1_set)

    # --- hop 2..max_hop: expand from previous hop ---
    prev_set = hop1_set
    for _ in range(2, max_hop + 1):
        if not prev_set:
            break

        prev_global = np.array([idx + n_real for idx in sorted(prev_set)])
        _, indices_prev = nn_model.kneighbors(combined[prev_global])

        new_set = set()
        for row in indices_prev:
            for j in row:
                if j >= n_real:
                    fake_idx = j - n_real
                    if fake_idx not in all_seen:
                        new_set.add(fake_idx)

        if not new_set:
            break

        hop_idx = np.sort(list(new_set)).astype(int)
        hop_feat = fake_features[hop_idx]
        hops.append({"indices": hop_idx, "features": hop_feat})
        all_seen.update(new_set)
        prev_set = new_set

        # Early stop: cumulative coverage >= threshold
        if len(all_seen) / n_fake >= coverage:
            break

    return {
        "hops": hops,
        "n_hops_actual": len(hops),
    }


# ---------------------------------------------------------------------------
# 1b. Inverse transform helpers
# ---------------------------------------------------------------------------


def _inverse_continuous(
    values: np.ndarray, col_idx: int, preprocessor: UnifiedPreprocessor
) -> np.ndarray:
    """Inverse-transform a single continuous column from [0,1] back to original scale.

    The QuantileTransformer was fitted on all continuous columns together,
    so we construct a dummy 2D array with the target column filled and zeros
    elsewhere, then extract the inverted column.

    Args:
        values: 1-D array of transformed values in [0, 1].
        col_idx: Index into preprocessor.continuous_cols_ for this column.
        preprocessor: Fitted UnifiedPreprocessor.

    Returns:
        1-D array of values in the original scale.
    """
    n_cont = len(preprocessor.continuous_cols_)
    dummy = np.full((len(values), n_cont), 0.5, dtype=np.float64)
    dummy[:, col_idx] = values
    assert preprocessor.qt_ is not None, "Preprocessor has no fitted QuantileTransformer"
    inv = preprocessor.qt_.inverse_transform(dummy)
    return inv[:, col_idx]


def inverse_transform_features(
    values: np.ndarray, feature_name: str, preprocessor: UnifiedPreprocessor
) -> np.ndarray:
    """Map a single feature column back to its original scale.

    - Binary: passthrough (already 0/1)
    - Ordinal: linear denorm via ordinal_ranges_
    - Continuous: QuantileTransformer inverse_transform

    Args:
        values: 1-D array of transformed values.
        feature_name: Name of the feature.
        preprocessor: Fitted UnifiedPreprocessor.

    Returns:
        1-D array of values in the original scale.
    """
    spec = None
    for s in preprocessor.feature_specs_:
        if s.name == feature_name:
            spec = s
            break
    if spec is None:
        return values  # unknown feature, return as-is

    if spec.dtype == "binary":
        return values

    elif spec.dtype == "ordinal":
        lo, hi = preprocessor.ordinal_ranges_[feature_name]
        if hi > lo:
            return values * (hi - lo) + lo
        return values

    elif spec.dtype == "continuous":
        col_idx = preprocessor.continuous_cols_.index(feature_name)
        return _inverse_continuous(values, col_idx, preprocessor)

    return values


# ---------------------------------------------------------------------------
# 1c. Per-feature distribution plots
# ---------------------------------------------------------------------------


def plot_feature_distributions(
    real: np.ndarray,
    feature_names: List[str],
    preprocessor: UnifiedPreprocessor,
    groups: Optional[List[Tuple[np.ndarray, str, str]]] = None,
    frontier: Optional[np.ndarray] = None,
    ncols: int = 3,
    figsize: Optional[Tuple[float, float]] = None,
    suptitle: str = "Feature Distributions",
):
    """Plot per-feature distribution comparison with multiple groups.

    Supports 2+ groups via the ``groups`` parameter, or the legacy 2-group
    call via ``frontier``.  Each group is plotted as a transparent overlapping
    histogram (continuous) or grouped bar chart (binary/ordinal).

    - Binary: grouped bar chart (proportion of 0 vs 1)
    - Ordinal: grouped bar chart at each level (inverse-transformed)
    - Continuous: overlapping histograms (inverse-transformed to original scale)

    Statistical tests (KS / chi-squared) compare each non-real group vs real.

    Args:
        real: (N_real, d) real features in [0, 1].
        feature_names: List of d feature names.
        preprocessor: Fitted UnifiedPreprocessor (for inverse transforms).
        groups: List of (data, label, color) tuples for additional groups.
            E.g. [(hop1_feat, '1-hop', '#e74c3c'), (hop2_feat, '2-hop', '#f39c12')].
            If None, falls back to ``frontier`` for backward compatibility.
        frontier: (N_frontier, d) frontier features (legacy 2-group API).
        ncols: Number of subplot columns.
        figsize: Figure size (auto-calculated if None).
        suptitle: Super title for the figure.

    Returns:
        (fig, stats): matplotlib figure and list of per-feature stat dicts.
    """
    import matplotlib.pyplot as plt
    from scipy import stats as sp_stats

    # Build group list: always starts with Real
    if groups is not None:
        all_groups = [("Real", real, "steelblue")] + [
            (label, data, color) for data, label, color in groups
        ]
    elif frontier is not None:
        all_groups = [("Real", real, "steelblue"), ("Frontier", frontier, "#e74c3c")]
    else:
        raise ValueError("Either 'groups' or 'frontier' must be provided.")

    d = len(feature_names)
    nrows = (d + ncols - 1) // ncols
    if figsize is None:
        figsize = (ncols * 4.5, nrows * 3.5)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = axes.flatten() if nrows * ncols > 1 else [axes]

    stat_results = []
    n_groups = len(all_groups)

    for k in range(d):
        ax = axes[k]
        fname = feature_names[k]

        # Find feature type
        spec = None
        for s in preprocessor.feature_specs_:
            if s.name == fname:
                spec = s
                break

        if spec is not None and spec.dtype == "continuous":
            # Inverse transform all groups to original scale
            inv_data = []
            for gname, gdata, gcolor in all_groups:
                col = gdata[:, k] if len(gdata) > 0 else np.array([])
                inv = inverse_transform_features(col, fname, preprocessor) if len(col) > 0 else col
                inv_data.append((gname, inv, gcolor))

            # KDE plot
            from scipy.stats import gaussian_kde

            all_vals = np.concatenate([d[1] for d in inv_data if len(d[1]) > 0])
            x_min, x_max = np.percentile(all_vals, 1), np.percentile(all_vals, 99)
            x_grid = np.linspace(x_min, x_max, 200)

            for gname, gvals, gcolor in inv_data:
                if len(gvals) > 5:
                    try:
                        kde = gaussian_kde(gvals, bw_method="scott")
                        y_kde = kde(x_grid)
                        ax.plot(
                            x_grid,
                            y_kde,
                            color=gcolor,
                            linewidth=1.5,
                            label=f"{gname} (n={len(gvals)})",
                        )
                        ax.fill_between(x_grid, y_kde, alpha=0.15, color=gcolor)
                    except np.linalg.LinAlgError:
                        ax.hist(
                            gvals,
                            bins=20,
                            alpha=0.3,
                            density=True,
                            label=f"{gname} (n={len(gvals)})",
                            color=gcolor,
                        )
            ax.legend(fontsize=6, framealpha=0.7)
            ax.set_yticks([])

            # KS test: each non-real group vs real
            real_orig = inv_data[0][1]
            title_parts = [fname]
            for gname, gvals, _ in inv_data[1:]:
                if len(gvals) > 0:
                    ks_stat, ks_p = sp_stats.ks_2samp(real_orig, gvals)
                    stat_results.append(
                        {
                            "feature": fname,
                            "type": "continuous",
                            "group": gname,
                            "test": "KS",
                            "statistic": ks_stat,
                            "p_value": ks_p,
                        }
                    )
                    title_parts.append(f"{gname}: KS={ks_stat:.3f}")
            ax.set_title("\n".join(title_parts), fontsize=8)

        elif spec is not None and spec.dtype == "ordinal":
            # Inverse transform and round to integer levels
            int_data = []
            for gname, gdata, gcolor in all_groups:
                col = gdata[:, k] if len(gdata) > 0 else np.array([])
                if len(col) > 0:
                    inv = inverse_transform_features(col, fname, preprocessor)
                    int_data.append((gname, np.round(inv).astype(int), gcolor))
                else:
                    int_data.append((gname, np.array([], dtype=int), gcolor))

            all_levels = sorted(set().union(*[set(d[1]) for d in int_data if len(d[1]) > 0]))

            x = np.arange(len(all_levels))
            w = 0.8 / n_groups
            for gi, (gname, gints, gcolor) in enumerate(int_data):
                if len(gints) > 0:
                    counts = [np.sum(gints == lv) / len(gints) for lv in all_levels]
                else:
                    counts = [0] * len(all_levels)
                offset = (gi - (n_groups - 1) / 2) * w
                ax.bar(x + offset, counts, w, label=gname, color=gcolor, alpha=0.75)
            ax.set_xticks(x)
            ax.set_xticklabels([str(lv) for lv in all_levels], fontsize=8)
            ax.legend(fontsize=6)

            # Chi-squared test: each non-real group vs real
            real_ints = int_data[0][1]
            title_parts = [fname]
            for gname, gints, _ in int_data[1:]:
                if len(gints) > 0 and len(all_levels) > 1:
                    obs_real = np.array([np.sum(real_ints == lv) for lv in all_levels])
                    obs_g = np.array([np.sum(gints == lv) for lv in all_levels])
                    if obs_g.sum() > 0:
                        contingency = np.vstack([obs_real, obs_g])
                        chi2, chi_p, _, _ = sp_stats.chi2_contingency(contingency)
                    else:
                        chi2, chi_p = 0.0, 1.0
                    stat_results.append(
                        {
                            "feature": fname,
                            "type": "ordinal",
                            "group": gname,
                            "test": "chi2",
                            "statistic": chi2,
                            "p_value": chi_p,
                        }
                    )
                    title_parts.append(f"{gname}: chi2={chi2:.1f}")
            ax.set_title("\n".join(title_parts), fontsize=8)

        else:
            # Binary (or unknown) → grouped bar chart
            props = []
            for gname, gdata, gcolor in all_groups:
                col = gdata[:, k] if len(gdata) > 0 else np.array([])
                p = col.mean() if len(col) > 0 else 0.0
                props.append((gname, p, gcolor))

            x = np.arange(2)
            w = 0.8 / n_groups
            for gi, (gname, p, gcolor) in enumerate(props):
                offset = (gi - (n_groups - 1) / 2) * w
                ax.bar(x + offset, [1 - p, p], w, label=gname, color=gcolor, alpha=0.75)
            ax.set_xticks(x)
            ax.set_xticklabels(["0", "1"], fontsize=8)
            ax.legend(fontsize=6)

            # Proportion diff: each non-real vs real
            real_p = props[0][1]
            title_parts = [fname]
            for gname, p, _ in props[1:]:
                diff = abs(real_p - p)
                stat_results.append(
                    {
                        "feature": fname,
                        "type": "binary",
                        "group": gname,
                        "test": "prop_diff",
                        "statistic": diff,
                        "p_value": None,
                    }
                )
                title_parts.append(f"{gname}: |d|={diff:.3f}")
            ax.set_title("\n".join(title_parts), fontsize=8)

        ax.set_ylabel("Proportion", fontsize=8)

    # Hide unused axes
    for k in range(d, len(axes)):
        axes[k].set_visible(False)

    fig.suptitle(suptitle, fontsize=13, y=1.02)
    fig.tight_layout()
    return fig, stat_results


# ---------------------------------------------------------------------------
# 2. Dimensionwise Probability (DWPro)
# ---------------------------------------------------------------------------


def dimensionwise_probability(
    real: np.ndarray,
    synth: np.ndarray,
    binary_cols: Optional[List[int]] = None,
    threshold: float = 0.5,
) -> Dict:
    """Dimensionwise Probability (DWPro).

    For each feature dimension *k*, compute the Bernoulli success probability
    ``p_k = P(x_k > threshold)`` for both the real and synthetic datasets.
    Points near the diagonal on a (p_real, p_synth) scatter plot indicate
    that the generator faithfully reproduces marginal distributions.

    For columns listed in *binary_cols*, the raw mean is used directly
    (these columns are already 0/1).

    Args:
        real: (N, d) real sample features in [0, 1].
        synth: (N_frontier, d) frontier sample features.
        binary_cols: Indices of binary (0/1) features.  If None, all
            features are binarised at *threshold*.
        threshold: Binarisation threshold for non-binary features.

    Returns:
        dict with keys ``p_real``, ``p_synth`` (arrays of length d).
    """
    d = real.shape[1]
    if binary_cols is None:
        binary_cols = []
    binary_set = set(binary_cols)

    p_real = np.zeros(d)
    p_synth = np.zeros(d)

    for k in range(d):
        if k in binary_set:
            # Already 0/1 → mean = Bernoulli probability
            p_real[k] = real[:, k].mean()
            p_synth[k] = synth[:, k].mean()
        else:
            # Binarise then compute proportion
            p_real[k] = (real[:, k] > threshold).mean()
            p_synth[k] = (synth[:, k] > threshold).mean()

    return {"p_real": p_real, "p_synth": p_synth, "n_features": d}


# ---------------------------------------------------------------------------
# 3. Dimensionwise Prediction (DWPre)
# ---------------------------------------------------------------------------


def dimensionwise_prediction(
    real: np.ndarray, synth: np.ndarray, threshold: float = 0.5, max_iter: int = 500
) -> Dict:
    """Dimensionwise Prediction (DWPre).

    For each feature dimension *k*:
      1. Binarise column *k* as the target label.
      2. Train a logistic regression on the *remaining* features using
         real data → predict → F1_real.
      3. Do the same with synthetic data → F1_synth.
      4. Similar F1 values indicate good inter-feature fidelity.

    Args:
        real: (N, d) real features in [0, 1].
        synth: (N_frontier, d) frontier features.
        threshold: Binarisation threshold for the target column.
        max_iter: Max iterations for LR.

    Returns:
        dict with ``f1_real``, ``f1_synth`` (arrays of length d).
    """
    from sklearn.metrics import roc_auc_score

    d = real.shape[1]
    f1_real_arr = np.zeros(d)
    f1_synth_arr = np.zeros(d)
    auc_real_arr = np.zeros(d)
    auc_synth_arr = np.zeros(d)

    for k in range(d):
        y_real = (real[:, k] > threshold).astype(int)
        y_synth = (synth[:, k] > threshold).astype(int)

        X_real = np.delete(real, k, axis=1)
        X_synth = np.delete(synth, k, axis=1)

        # Skip degenerate cases (only one class present)
        if len(np.unique(y_real)) < 2:
            f1_real_arr[k] = 0.0
            auc_real_arr[k] = 0.5
        else:
            lr = LogisticRegression(max_iter=max_iter, solver="lbfgs")
            lr.fit(X_real, y_real)
            f1_real_arr[k] = sklearn_f1(y_real, lr.predict(X_real), zero_division=0)
            try:
                auc_real_arr[k] = roc_auc_score(y_real, lr.predict_proba(X_real)[:, 1])
            except ValueError:
                auc_real_arr[k] = 0.5

        if len(np.unique(y_synth)) < 2:
            f1_synth_arr[k] = 0.0
            auc_synth_arr[k] = 0.5
        else:
            lr = LogisticRegression(max_iter=max_iter, solver="lbfgs")
            lr.fit(X_synth, y_synth)
            f1_synth_arr[k] = sklearn_f1(y_synth, lr.predict(X_synth), zero_division=0)
            try:
                auc_synth_arr[k] = roc_auc_score(y_synth, lr.predict_proba(X_synth)[:, 1])
            except ValueError:
                auc_synth_arr[k] = 0.5

    return {
        "f1_real": f1_real_arr,
        "f1_synth": f1_synth_arr,
        "auc_real": auc_real_arr,
        "auc_synth": auc_synth_arr,
        "n_features": d,
    }


# ---------------------------------------------------------------------------
# 4. Disclosure Risk
# ---------------------------------------------------------------------------


def disclosure_risk(
    real: np.ndarray,
    synth: np.ndarray,
    compromise_ratio: float = 0.01,
    known_features_range: Optional[List[int]] = None,
    n_repeats: int = 100,
    threshold: float = 0.5,
    distance_threshold: float = 0.1,
    seed: int = 42,
) -> Dict[int, Dict[str, float]]:
    """Evaluate disclosure risk via Attribute Inference Attack.

    Protocol:
      1. Sample `compromise_ratio` of real records as "known" to attacker.
      2. For each known record, assume *r* features are known.
      3. Attacker finds the top-1 nearest neighbor (kNN, k=1) in the synthetic
         data using the *r* known features based on raw values.
      4. Unknown features of the nearest neighbor are used to predict the missing
         features of the compromised record.
      5. Compute attribute inference metrics:
         - AUC: Area under ROC curve interpreting nearest neighbor's raw value
           as a probability for binary attributes.
         - top1_epsilon: The Mean Absolute Error (MAE) between the raw synthetic
           neighbor's unknown features and the actual unknown features.
         - Sensitivity: Fraction of records where MAE < distance_threshold (hit rate).
         - Precision: Among hits, mean accuracy of binarised unknown feature prediction.
      6. Repeat *n_repeats* times and average.

    Args:
        real: (N, d) real features in [0, 1].
        synth: (N_synth, d) synthetic/frontier features in [0, 1].
        compromise_ratio: Fraction of real records accessible to attacker.
        known_features_range: List of *r* values to test.
        n_repeats: Monte-Carlo repetitions.
        threshold: Binarisation threshold for AUC computation.
        distance_threshold: MAE threshold for counting a record as a "hit".
        seed: Random seed.

    Returns:
        dict mapping r -> {auc_mean, auc_std, top1_epsilon_mean, top1_epsilon_std,
        sensitivity_mean, sensitivity_std, precision_mean, precision_std}.
    """
    rng = np.random.RandomState(seed)
    n_real, d = real.shape

    if known_features_range is None:
        known_features_range = list(range(1, d + 1))

    n_compromised = max(1, int(n_real * compromise_ratio))
    real_bin = (real > threshold).astype(int)

    results: Dict[int, Dict[str, List[float]]] = {
        r: {"auc": [], "top1_epsilon": [], "sensitivity": [], "precision": []}
        for r in known_features_range
    }

    for _ in range(n_repeats):
        comp_idx = rng.choice(n_real, n_compromised, replace=False)
        real_comp = real[comp_idx]
        real_bin_comp = real_bin[comp_idx]

        for r in known_features_range:
            if r >= d:
                continue

            known_dims = rng.choice(d, r, replace=False)
            unknown_dims = np.setdiff1d(np.arange(d), known_dims)

            # kNN (k=1) match on known dimensions (using raw continuous features)
            nn = NearestNeighbors(n_neighbors=1, algorithm="brute", n_jobs=get_n_jobs())
            nn.fit(synth[:, known_dims])
            _, match_idx = nn.kneighbors(real_comp[:, known_dims])

            from sklearn.metrics import roc_auc_score

            n_unk = len(unknown_dims)
            # Per-feature collectors: true_bin[n_comp] and pred_prob[n_comp]
            true_bin_per_feat: List[List[float]] = [[] for _ in range(n_unk)]
            pred_prob_per_feat: List[List[float]] = [[] for _ in range(n_unk)]
            distances_all = []
            hits_all = []
            binary_correct = []

            for i in range(len(real_comp)):
                idx = match_idx[i, 0]

                # Raw values for MAE (top1_epsilon)
                true_raw = real_comp[i, unknown_dims]
                pred_raw = synth[idx, unknown_dims]
                record_mae = np.abs(true_raw - pred_raw).mean()
                distances_all.append(record_mae)

                # Per-feature binary true vs raw predicted for AUC
                true_bin = real_bin_comp[i, unknown_dims]
                pred_prob = synth[idx, unknown_dims]
                for j in range(n_unk):
                    true_bin_per_feat[j].append(true_bin[j])
                    pred_prob_per_feat[j].append(pred_prob[j])

                # Sensitivity / Precision tracking
                hit = int(record_mae < distance_threshold)
                hits_all.append(hit)
                if hit:
                    true_bin_unk = real_bin_comp[i, unknown_dims]
                    pred_bin_unk = (synth[idx, unknown_dims] > threshold).astype(int)
                    binary_correct.append(np.mean(true_bin_unk == pred_bin_unk))

            # Per-feature AUC, then average (avoids marginal distribution bias)
            feat_aucs = []
            for j in range(n_unk):
                y_true_j = true_bin_per_feat[j]
                if len(set(y_true_j)) < 2:
                    feat_aucs.append(0.5)
                    continue
                try:
                    a = roc_auc_score(y_true_j, pred_prob_per_feat[j])
                    feat_aucs.append(a if np.isfinite(a) else 0.5)
                except ValueError:
                    feat_aucs.append(0.5)
            auc = float(np.mean(feat_aucs))

            mean_dist = np.mean(distances_all)
            sensitivity = np.mean(hits_all)
            precision = np.mean(binary_correct) if binary_correct else 0.0

            results[r]["auc"].append(auc)
            results[r]["top1_epsilon"].append(mean_dist)
            results[r]["sensitivity"].append(float(sensitivity))
            results[r]["precision"].append(precision)

    summary: Dict[int, Dict[str, float]] = {}
    for r in known_features_range:
        vals = results[r]
        if vals["auc"]:
            summary[r] = {
                "auc_mean": float(np.mean(vals["auc"])),
                "auc_std": float(np.std(vals["auc"])),
                "top1_epsilon_mean": float(np.mean(vals["top1_epsilon"])),
                "top1_epsilon_std": float(np.std(vals["top1_epsilon"])),
                "sensitivity_mean": float(np.mean(vals["sensitivity"])),
                "sensitivity_std": float(np.std(vals["sensitivity"])),
                "precision_mean": float(np.mean(vals["precision"])),
                "precision_std": float(np.std(vals["precision"])),
            }
    return summary


def per_feature_disclosure_risk(
    real: np.ndarray,
    synth: np.ndarray,
    n_repeats: int = 100,
    compromise_ratio: float = 0.01,
    threshold: float = 0.5,
    seed: int = 42,
) -> Dict[int, Dict[str, float]]:
    """Per-feature disclosure risk: AUC when all other features are known.

    For each feature j (0..d-1), assume an attacker knows all *other* d-1
    features.  Find the kNN (k=1) match in the synthetic data using those
    known features, then compute the AUC for predicting the single unknown
    feature j across all compromised records in each Monte Carlo repeat.

    Args:
        real: (N, d) real features in [0, 1].
        synth: (N_synth, d) synthetic/frontier features in [0, 1].
        n_repeats: Monte-Carlo repetitions.
        compromise_ratio: Fraction of real records accessible to attacker.
        threshold: Binarisation threshold for the target feature.
        seed: Random seed.

    Returns:
        dict mapping feature_idx -> {auc_mean, auc_std}.
    """
    from sklearn.metrics import roc_auc_score

    rng = np.random.RandomState(seed)
    n_real, d = real.shape
    n_compromised = max(1, int(n_real * compromise_ratio))
    real_bin = (real > threshold).astype(int)

    results: Dict[int, Dict[str, list]] = {j: {"auc": [], "f1": []} for j in range(d)}

    for _ in range(n_repeats):
        comp_idx = rng.choice(n_real, n_compromised, replace=False)
        real_comp = real[comp_idx]
        real_bin_comp = real_bin[comp_idx]

        for j in range(d):
            known_dims = np.delete(np.arange(d), j)

            # kNN (k=1) match on known dimensions
            nn = NearestNeighbors(n_neighbors=1, algorithm="brute", n_jobs=get_n_jobs())
            nn.fit(synth[:, known_dims])
            _, match_idx = nn.kneighbors(real_comp[:, known_dims])

            y_true = real_bin_comp[:, j]
            y_score = synth[match_idx[:, 0], j]

            if len(set(y_true)) < 2:
                results[j]["auc"].append(0.5)
                results[j]["f1"].append(0.0)
            else:
                try:
                    auc = roc_auc_score(y_true, y_score)
                    results[j]["auc"].append(auc if np.isfinite(auc) else 0.5)
                except ValueError:
                    results[j]["auc"].append(0.5)
                y_pred_bin = (y_score > threshold).astype(int)
                f1 = sklearn_f1(y_true, y_pred_bin, zero_division=0)
                results[j]["f1"].append(float(f1))

    summary: Dict[int, Dict[str, float]] = {}
    for j in range(d):
        summary[j] = {
            "auc_mean": float(np.mean(results[j]["auc"])),
            "auc_std": float(np.std(results[j]["auc"])),
            "f1_mean": float(np.mean(results[j]["f1"])),
            "f1_std": float(np.std(results[j]["f1"])),
        }
    return summary


# ---------------------------------------------------------------------------
# 5. GPU / Memory measurement
# ---------------------------------------------------------------------------


def measure_memory_usage(gan, batch_size: int = 64) -> Dict:
    """Measure memory during one D + G training step.

    CUDA: reports ``torch.cuda.max_memory_allocated`` (MiB).
    CPU:  reports process RSS delta via *psutil* (MiB).

    Returns:
        dict with memory_mib, device, batch_size.
    """
    import os

    try:
        import psutil

        has_psutil = True
    except ImportError:
        has_psutil = False

    device_str = str(gan.device)

    if "cuda" in device_str and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        _run_one_step(gan, batch_size)
        mem = torch.cuda.max_memory_allocated() / (1024**2)
    elif has_psutil:
        proc = psutil.Process(os.getpid())
        before = proc.memory_info().rss
        _run_one_step(gan, batch_size)
        after = proc.memory_info().rss
        mem = max(0, (after - before)) / (1024**2)
    else:
        mem = float("nan")

    return {"memory_mib": mem, "device": device_str, "batch_size": batch_size}


def _run_one_step(gan, batch_size: int):
    """Run one D step + one G step (for memory measurement)."""
    gan.G.train()
    gan.D.train()
    idf_u1 = gan.dataset.unlabel_batch(batch_size)
    idf_u2 = gan.dataset.unlabel_batch(batch_size)
    id0, xf, y = gan.dataset.label_batch(batch_size)
    gan.trainD((id0, xf), y, idf_u1)
    gan.trainG(idf_u2)


# ---------------------------------------------------------------------------
# 6. Plotting helpers
# ---------------------------------------------------------------------------


def plot_dwpro(
    dwpro: Dict,
    feature_names: Optional[List[str]] = None,
    ax=None,
    title: str = "Dimensionwise Probability",
):
    """Scatter plot of p_real vs p_synth for DWPro."""
    import matplotlib.pyplot as plt

    p_r, p_s = dwpro["p_real"], dwpro["p_synth"]
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 5))

    ax.scatter(p_r, p_s, s=40, alpha=0.7, edgecolors="k", linewidths=0.5)
    ax.plot([0, 1], [0, 1], "r--", alpha=0.5)
    ax.set_xlabel("Real (Bernoulli p)")
    ax.set_ylabel("Synthetic frontier (Bernoulli p)")
    ax.set_title(title)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect("equal")

    if feature_names is not None:
        for i, name in enumerate(feature_names):
            ax.annotate(
                name, (p_r[i], p_s[i]), fontsize=6, textcoords="offset points", xytext=(4, 4)
            )
    return ax


def plot_dwpre(
    dwpre: Dict,
    feature_names: Optional[List[str]] = None,
    ax=None,
    title: str = "Dimensionwise Prediction",
):
    """Scatter plot of F1_real vs F1_synth for DWPre."""
    import matplotlib.pyplot as plt

    f1_r, f1_s = dwpre["f1_real"], dwpre["f1_synth"]
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 5))

    ax.scatter(f1_r, f1_s, s=40, alpha=0.7, edgecolors="k", linewidths=0.5)
    ax.plot([0, 1], [0, 1], "r--", alpha=0.5)
    ax.set_xlabel("Real (F1)")
    ax.set_ylabel("Synthetic frontier (F1)")
    ax.set_title(title)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect("equal")

    if feature_names is not None:
        for i, name in enumerate(feature_names):
            ax.annotate(
                name, (f1_r[i], f1_s[i]), fontsize=6, textcoords="offset points", xytext=(4, 4)
            )
    return ax


def plot_disclosure_risk(
    risk: Dict[int, Dict[str, float]], ax_prec=None, ax_sens=None, label: str = "Proposed"
):
    """Line plots of precision and sensitivity vs known features r."""
    import matplotlib.pyplot as plt

    rs = sorted(risk.keys())
    prec = [risk[r]["precision_mean"] for r in rs]
    sens = [risk[r]["sensitivity_mean"] for r in rs]
    prec_std = [risk[r]["precision_std"] for r in rs]
    sens_std = [risk[r]["sensitivity_std"] for r in rs]

    if ax_prec is None or ax_sens is None:
        fig, (ax_prec, ax_sens) = plt.subplots(1, 2, figsize=(10, 4))

    ax_prec.errorbar(rs, prec, yerr=prec_std, marker="o", capsize=3, label=label)
    ax_prec.set_xlabel("Known features (r)")
    ax_prec.set_ylabel("Precision")
    ax_prec.set_title("Disclosure Risk — Precision")
    ax_prec.legend()

    ax_sens.errorbar(rs, sens, yerr=sens_std, marker="s", capsize=3, label=label)
    ax_sens.set_xlabel("Known features (r)")
    ax_sens.set_ylabel("Sensitivity")
    ax_sens.set_title("Disclosure Risk — Sensitivity")
    ax_sens.legend()

    return ax_prec, ax_sens
