"""
engine/cache.py — Hash-Based Graph Cache
=========================================
Avoids re-computing expensive graph construction (k-NN, Jaccard, embeddings)
by persisting ``GraphData`` objects to disk keyed by a deterministic hash
of the inputs (feature matrix fingerprint + graph config).

Design
------
- **Hash key**: SHA-256 of (X numeric fingerprint + GraphConfig dict).
  Collision-free in practice for the range of configs we use.
- **Storage**: Individual ``.pkl`` files in a flat cache dir.
- **Thread safety**: Uses atomic rename for writes (safe for joblib workers).

Usage (in a GraphBuilder)
-------------------------
>>> from framework.engine.cache import GraphCache
>>> cache = GraphCache(cfg)
>>> key = cache.key(X, cfg.graph)
>>> if cache.has(key):
...     graph = cache.load(key)
... else:
...     graph = build_knn_graph(X, cfg)
...     cache.save(key, graph)

Or use the convenience wrapper::
>>> graph = cache.get_or_build(X, cfg.graph, builder_fn=build_knn_graph)
"""

from __future__ import annotations

import hashlib
import os
import pickle
import tempfile
from typing import Any, Callable, Optional

import numpy as np

from framework.core.config import ExperimentConfig, GraphConfig
from framework.core.data import GraphData


def _hash_array(X: np.ndarray) -> str:
    """Fast fingerprint of a numpy array."""
    # Use a fixed-size summary to avoid hashing huge arrays
    arr = np.asarray(X, dtype=np.float32)
    summary = np.array(
        [
            float(np.nanmean(arr)),
            float(np.nanstd(arr)),
            float(arr.shape[0]),
            float(arr.shape[1] if arr.ndim > 1 else 1),
            float(np.isnan(arr).sum()),
        ]
    )
    digest = hashlib.sha256(arr[:100].tobytes() + summary.tobytes()).hexdigest()[:16]
    return digest


def _hash_graph_config(gcfg: GraphConfig) -> str:
    """Deterministic string key for a GraphConfig."""
    parts = [
        gcfg.builder_type,
        str(gcfg.k_neighbors),
        gcfg.distance_metric,
        str(gcfg.radius),
        gcfg.embedding_method,
        str(gcfg.embedding_dim),
    ]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


class GraphCache:
    """Disk-backed cache for `GraphData` objects.

    Parameters
    ----------
    cfg : ExperimentConfig | str
        Full config (used to derive ``cache_dir``), or a directory path.
    """

    def __init__(self, cfg: ExperimentConfig | str) -> None:
        if isinstance(cfg, str):
            self._cache_dir = cfg
        else:
            self._cache_dir = cfg.graph.cache_dir or os.path.join(
                cfg.logging.output_root, ".graph_cache"
            )

    def key(self, X: np.ndarray, gcfg: GraphConfig) -> str:
        """Compute the cache key for a given X + GraphConfig pair."""
        return f"{_hash_array(X)}_{_hash_graph_config(gcfg)}"

    def _path(self, key: str) -> str:
        return os.path.join(self._cache_dir, f"{key}.pkl")

    def has(self, key: str) -> bool:
        """Return True if the cache has a stored graph for *key*."""
        return os.path.isfile(self._path(key))

    def load(self, key: str) -> GraphData:
        """Load and return the cached ``GraphData``."""
        with open(self._path(key), "rb") as f:
            return pickle.load(f)  # noqa: S301

    def save(self, key: str, graph: GraphData) -> None:
        """Persist *graph* atomically (safe for concurrent access)."""
        os.makedirs(self._cache_dir, exist_ok=True)
        path = self._path(key)
        # Atomic write via temp file + rename
        with tempfile.NamedTemporaryFile(
            dir=self._cache_dir, suffix=".pkl.tmp", delete=False
        ) as tmp:
            pickle.dump(graph, tmp)
            tmp_path = tmp.name
        os.replace(tmp_path, path)

    def get_or_build(
        self,
        X: np.ndarray,
        gcfg: GraphConfig,
        builder_fn: Callable[..., GraphData],
        **builder_kwargs: Any,
    ) -> GraphData:
        """Return cached graph if it exists, otherwise build, cache, and return.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix passed to *builder_fn*.
        gcfg : GraphConfig
        builder_fn : callable
            Function that accepts ``(X, **builder_kwargs)`` and returns a
            ``GraphData``.
        **builder_kwargs : Any
            Extra keyword arguments forwarded to *builder_fn*.
        """
        key = self.key(X, gcfg)
        if self.has(key):
            return self.load(key)
        graph = builder_fn(X, **builder_kwargs)
        self.save(key, graph)
        return graph

    def clear(self, key: Optional[str] = None) -> None:
        """Delete one cache entry (or the whole cache dir if key is None)."""
        if key is not None:
            path = self._path(key)
            if os.path.isfile(path):
                os.remove(path)
        else:
            import shutil

            if os.path.isdir(self._cache_dir):
                shutil.rmtree(self._cache_dir)

    def list_keys(self) -> list[str]:
        """Return all cached keys (file stems)."""
        if not os.path.isdir(self._cache_dir):
            return []
        return [
            f[:-4]  # strip ".pkl"
            for f in os.listdir(self._cache_dir)
            if f.endswith(".pkl")
        ]
