"""Graph embedding generation: Node2Vec + LINE (optional).

Node2Vec uses networkx + node2vec + gensim with workers=1 to avoid
joblib semaphore leaks in long-running processes (Optuna, multi-round sweeps).
LINE requires an external binary — this module provides I/O helpers.
"""

import networkx as nx
import numpy as np


def build_nx_graph(
    indices: np.ndarray, jac_weights: np.ndarray, one_indexed: bool = False
) -> nx.Graph:
    """Build a networkx Graph from k-NN indices and Jaccard weights.

    Args:
        indices: shape (n_samples, k+1)
        jac_weights: shape (n_samples, k+1)
        one_indexed: If True, node IDs start at 1

    Returns:
        G: weighted undirected networkx Graph
    """
    offset = 1 if one_indexed else 0
    G = nx.Graph()
    n = indices.shape[0]
    G.add_nodes_from(range(offset, n + offset))

    for i in range(n):
        for j_idx in range(indices.shape[1]):
            dest = indices[i, j_idx]
            if dest == i:
                continue
            w = float(jac_weights[i, j_idx])
            if w > 0:
                G.add_edge(i + offset, dest + offset, weight=w)
    return G


def generate_node2vec_embeddings(
    indices: np.ndarray,
    jac_weights: np.ndarray,
    dimensions: int = 64,
    walk_length: int = 80,
    num_walks: int = 10,
    p: float = 1.0,
    q: float = 1.0,
    workers: int = 4,
    seed: int = 42,
) -> np.ndarray:
    """Generate Node2Vec embeddings from k-NN graph.

    Uses workers=1 internally regardless of the ``workers`` argument to
    prevent gensim/joblib semaphore leaks that crash long-running processes
    (e.g. Optuna trials, multi-round sweeps).  On small graphs (<2k nodes)
    the single-worker overhead is negligible (~1-2 s).

    Args:
        indices: k-NN indices, shape (n_samples, k+1)
        jac_weights: Jaccard weights, shape (n_samples, k+1)
        dimensions: Embedding dimensionality
        walk_length: Length of each random walk
        num_walks: Number of walks per node
        p: Return parameter
        q: In-out parameter
        workers: Accepted for API compat; forced to 1 internally
        seed: Random seed

    Returns:
        embeddings: shape (n_samples, dimensions)
    """
    from node2vec import Node2Vec

    G = build_nx_graph(indices, jac_weights, one_indexed=False)
    n = indices.shape[0]

    # Force workers=1 to avoid gensim/joblib semaphore leaks
    node2vec_model = Node2Vec(
        G,
        dimensions=dimensions,
        walk_length=walk_length,
        num_walks=num_walks,
        p=p,
        q=q,
        workers=1,
        seed=seed,
        quiet=True,
    )

    model = node2vec_model.fit(window=10, min_count=1, batch_words=4)

    embeddings = np.zeros((n, dimensions), dtype=np.float32)
    for node_id in range(n):
        if str(node_id) in model.wv:
            embeddings[node_id] = model.wv[str(node_id)]
        elif node_id in model.wv:
            embeddings[node_id] = model.wv[node_id]

    return embeddings


def generate_spectral_embeddings(
    indices: np.ndarray,
    jac_weights: np.ndarray,
    dimensions: int = 64,
    seed: int = 42,
) -> np.ndarray:
    """Spectral embedding via graph Laplacian eigendecomposition.

    Uses Jaccard similarity as a precomputed affinity matrix and calls
    sklearn SpectralEmbedding for eigendecomposition.

    Args:
        indices: k-NN indices, shape (n_samples, k+1)
        jac_weights: Jaccard weights, shape (n_samples, k+1)
        dimensions: Embedding dimensionality
        seed: Random seed

    Returns:
        embeddings: shape (n_samples, dimensions)
    """
    from scipy.sparse import lil_matrix
    from sklearn.manifold import SpectralEmbedding

    n = indices.shape[0]
    # Build sparse affinity matrix
    W = lil_matrix((n, n), dtype=np.float64)
    for i in range(n):
        for j_idx in range(indices.shape[1]):
            j = indices[i, j_idx]
            if j != i:
                w = jac_weights[i, j_idx]
                if w > 0:
                    W[i, j] = w
                    W[j, i] = w  # symmetric

    se = SpectralEmbedding(
        n_components=dimensions,
        affinity="precomputed",
        random_state=seed,
    )
    return se.fit_transform(W.tocsr()).astype(np.float32)


def read_line_embeddings(vec_file: str, n_nodes: int) -> np.ndarray:
    """Read LINE embedding output file.

    LINE format: first line is "n d", subsequent lines are "node_id v1 v2 ... vd"
    Node IDs are 1-indexed.

    Args:
        vec_file: Path to LINE output file
        n_nodes: Expected number of nodes

    Returns:
        embeddings: shape (n_nodes, d)
    """
    with open(vec_file, "r") as f:
        lines = f.readlines()
        n, d = [int(i) for i in lines[0].split()]
        assert n == n_nodes, f"Expected {n_nodes} nodes, got {n}"
        embeddings = np.zeros((n, d), dtype=np.float32)
        for line in lines[1:]:
            parts = line.strip().split()
            node_id = int(parts[0]) - 1  # Convert to 0-indexed
            embeddings[node_id] = [float(v) for v in parts[1:]]
    return embeddings


def export_line_input(edge_list_path: str, output_path: str):
    """Convert edge list to LINE input format.

    LINE expects: src dst weight (space-separated, 1-indexed)
    Our edge list is already in that format (tab-separated, 1-indexed).
    """
    with open(edge_list_path, "r") as fin, open(output_path, "w") as fout:
        for line in fin:
            parts = line.strip().split("\t")
            fout.write(" ".join(parts) + "\n")
