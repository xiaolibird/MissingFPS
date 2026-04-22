"""Graph construction: k-NN + Jaccard kernel refinement + graph optimization.

Replaces phenograph dependency with a self-implemented Jaccard kernel.
Reference: 03_modeling.py from original pipeline.
"""

from typing import Optional, Tuple

import numpy as np
from sklearn.neighbors import NearestNeighbors

from framework.vendor.p1_graphsgan.compat import get_n_jobs


def build_knn_graph(
    X: np.ndarray, k: int = 30, metric: str = "euclidean", n_jobs: Optional[int] = None
):
    """Build k-NN graph using brute-force distance.

    Args:
        X: Feature matrix, shape (n_samples, n_features)
        k: Number of neighbors (excluding self)
        metric: Distance metric for sklearn NearestNeighbors
            ('euclidean', 'manhattan', 'cosine')
        n_jobs: Parallelism for sklearn

    Returns:
        distances: shape (n_samples, k+1), includes self
        indices: shape (n_samples, k+1), includes self at index 0
    """
    if n_jobs is None:
        n_jobs = get_n_jobs()
    nbrs = NearestNeighbors(n_neighbors=k + 1, algorithm="brute", metric=metric, n_jobs=n_jobs).fit(
        X
    )
    distances, indices = nbrs.kneighbors(X)
    return distances, indices


def jaccard_kernel(indices: np.ndarray) -> np.ndarray:
    """Compute Jaccard similarity for k-NN neighbor pairs.

    For each node i and each of its neighbors j, computes:
        J(i, j) = |N(i) ∩ N(j)| / |N(i) ∪ N(j)|

    This replaces phenograph.core.parallel_jaccard_kernel.

    Args:
        indices: k-NN indices, shape (n_samples, k+1). Column 0 is self.

    Returns:
        jac_weights: Jaccard similarities, shape (n_samples, k+1)
    """
    n = indices.shape[0]
    k_plus_1 = indices.shape[1]
    jac_weights = np.zeros((n, k_plus_1), dtype=np.float64)

    # Build neighbor sets (excluding self) for fast lookup
    neighbor_sets = [set(indices[i, 1:]) for i in range(n)]

    for i in range(n):
        ni = neighbor_sets[i]
        for col in range(k_plus_1):
            j = indices[i, col]
            if i == j:
                jac_weights[i, col] = 1.0
                continue
            nj = neighbor_sets[j]
            intersection = len(ni & nj)
            union = len(ni | nj)
            jac_weights[i, col] = intersection / union if union > 0 else 0.0

    return jac_weights


def build_adjacency(indices: np.ndarray) -> dict:
    """Build adjacency dictionary from k-NN indices (no self-loops).

    Args:
        indices: shape (n_samples, k+1)

    Returns:
        adj: dict {node_id: [neighbor_ids]}
    """
    adj = {}
    for i, row in enumerate(indices):
        adj[i] = [int(j) for j in row if j != i]
    return adj


def build_mutual_knn(indices: np.ndarray) -> dict:
    """Build mutual k-NN adjacency: only keep edges where both nodes
    consider each other as neighbors.

    Standard k-NN is directional (i→j doesn't imply j→i).
    Mutual k-NN requires both directions, removing asymmetric/noisy edges.

    Args:
        indices: k-NN indices, shape (n_samples, k+1). Column 0 is self.

    Returns:
        adj: dict {node_id: [mutual_neighbor_ids]}
    """
    n = indices.shape[0]
    neighbor_sets = [set(indices[i, 1:].tolist()) for i in range(n)]

    adj = {}
    for i in range(n):
        mutual = [j for j in neighbor_sets[i] if i in neighbor_sets[j]]
        adj[i] = mutual
    return adj


def build_weighted_knn_graph(
    X: np.ndarray,
    feature_weights: np.ndarray,
    k: int = 30,
    metric: str = "euclidean",
    n_jobs: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build k-NN graph with feature-weighted distance.

    Each feature dimension is scaled by sqrt(weight) before computing
    distances, so that more discriminative features contribute more.

    Args:
        X: Feature matrix, shape (n_samples, n_features)
        feature_weights: Per-feature weights, shape (n_features,).
            Typically mutual information with labels, normalized to sum=1.
        k: Number of neighbors
        metric: Distance metric ('euclidean', 'manhattan', 'cosine')
        n_jobs: Parallelism

    Returns:
        distances, indices: same shapes as build_knn_graph
    """
    w = np.sqrt(np.maximum(feature_weights, 0))
    X_weighted = X * w[np.newaxis, :]
    return build_knn_graph(X_weighted, k=k, metric=metric, n_jobs=n_jobs)


def prune_by_jaccard_threshold(
    indices: np.ndarray,
    jac_weights: np.ndarray,
    threshold: float = 0.1,
) -> dict:
    """Prune edges with Jaccard similarity below threshold.

    Keeps graph topology (same nodes) but removes weak edges,
    effectively making the graph sparser and potentially more homophilic.

    Args:
        indices: k-NN indices, shape (n_samples, k+1)
        jac_weights: Jaccard weights, shape (n_samples, k+1)
        threshold: Minimum Jaccard similarity to keep an edge

    Returns:
        adj: dict {node_id: [neighbor_ids]} with pruned edges
    """
    n = indices.shape[0]
    adj = {}
    for i in range(n):
        neighbors = []
        for col in range(1, indices.shape[1]):
            j = int(indices[i, col])
            if jac_weights[i, col] >= threshold:
                neighbors.append(j)
        adj[i] = neighbors
    return adj


def prune_by_labeled_nodes(
    adj: dict,
    y: np.ndarray,
    labeled_ids: np.ndarray,
) -> dict:
    """Semi-supervised edge pruning: remove edges between labeled nodes
    that have different labels.

    Only affects edges where BOTH endpoints are labeled.
    Unlabeled nodes and edges to unlabeled nodes are untouched.

    Args:
        adj: adjacency dict {node_id: [neighbor_ids]}
        y: label array, shape (n_samples,)
        labeled_ids: array of labeled node indices

    Returns:
        adj_pruned: new adjacency dict with cross-label edges removed
    """
    labeled_set = set(labeled_ids.tolist())
    adj_pruned = {}
    for i, neighbors in adj.items():
        if i in labeled_set:
            adj_pruned[i] = [j for j in neighbors if j not in labeled_set or y[j] == y[i]]
        else:
            adj_pruned[i] = list(neighbors)
    return adj_pruned


def compute_homophily(adj: dict, y: np.ndarray) -> float:
    """Compute mean label homophily across all nodes.

    Args:
        adj: adjacency dict
        y: label array

    Returns:
        mean homophily (fraction of same-label neighbors per node)
    """
    scores = []
    for i, neighbors in adj.items():
        if len(neighbors) == 0:
            continue
        same = sum(1 for j in neighbors if y[j] == y[i])
        scores.append(same / len(neighbors))
    return float(np.mean(scores)) if scores else 0.0


def export_edge_list(
    indices: np.ndarray, jac_weights: np.ndarray, path: str, one_indexed: bool = True
):
    """Export weighted edge list for external embedding tools.

    Format: src\\tdst\\tweight (bidirectional)

    Args:
        indices: k-NN indices, shape (n_samples, k+1)
        jac_weights: Jaccard weights, shape (n_samples, k+1)
        path: Output file path
        one_indexed: If True, node IDs start at 1 (for LINE compatibility)
    """
    offset = 1 if one_indexed else 0
    with open(path, "w") as f:
        for i in range(indices.shape[0]):
            for j_idx in range(indices.shape[1]):
                dest = indices[i, j_idx]
                if dest == i:
                    continue
                w = jac_weights[i, j_idx]
                # Bidirectional edges
                f.write(f"{i + offset}\t{dest + offset}\t{w:.5f}\n")
                f.write(f"{dest + offset}\t{i + offset}\t{w:.5f}\n")
