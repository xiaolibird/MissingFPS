"""
meta/knowledge_store.py — Meta-Knowledge Store
===============================================
Stores fingerprint–performance mappings for all datasets in the knowledge base.
Supports add, query, save (JSON + npy), and load operations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


class MetaKnowledgeStore:
    """Persistent meta-knowledge store mapping fingerprints to best methods.

    Each entry contains:
    - dataset_name : str
    - static_fp    : np.ndarray (10,)
    - dynamic_fp   : np.ndarray (31,) or None
    - best_method  : str — method with highest mean AUC
    - method_aucs  : Dict[method_name, float] — mean AUC per method
    - metadata     : Dict — extra info
    """

    def __init__(self, store_dir: Optional[Path] = None) -> None:
        self.store_dir = Path(store_dir) if store_dir else None
        self._entries: List[Dict[str, Any]] = []

    def add(
        self,
        dataset_name: str,
        static_fp: np.ndarray,
        method_aucs: Dict[str, float],
        dynamic_fp: Optional[np.ndarray] = None,
        metadata: Optional[Dict] = None,
        base_dataset: Optional[str] = None,
        method_briers: Optional[Dict[str, float]] = None,
        method_runtimes: Optional[Dict[str, float]] = None,
        method_auc_stds: Optional[Dict[str, float]] = None,
        perturbation_fp: Optional[np.ndarray] = None,
    ) -> None:
        """Add a dataset entry to the knowledge store.

        Parameters
        ----------
        dataset_name : str
        static_fp : np.ndarray, shape (10,) or (11,) for augmented instances
        method_aucs : Dict[method_name, float]
            Mean AUC per method at default conditions.
        dynamic_fp : np.ndarray, shape (31,), optional
        metadata : Dict, optional
        base_dataset : str, optional
            Name of the original base dataset this entry derives from.
            Used for base-dataset-level LODO to prevent data leakage.
            Defaults to ``dataset_name`` itself (self-referential).
        method_briers : Dict[method_name, float], optional
            Mean Brier score per method at default conditions.
        method_runtimes : Dict[method_name, float], optional
            Mean runtime in seconds per method.
        method_auc_stds : Dict[method_name, float], optional
            Std of AUC over repeats per method at default conditions.
            Used by SARA significance-weighted voting.
        perturbation_fp : np.ndarray, shape (M,), optional
            Levine-style SARA perturbation-response fingerprint.
            Shared per base dataset; captures each method's sensitivity
            to data quality perturbations.
        """
        best_method = max(method_aucs, key=lambda m: method_aucs[m])
        entry = {
            "dataset_name": dataset_name,
            "base_dataset": base_dataset if base_dataset is not None else dataset_name,
            "static_fp": np.array(static_fp, dtype=np.float32),
            "dynamic_fp": (
                np.array(dynamic_fp, dtype=np.float32)
                if dynamic_fp is not None else None
            ),
            "perturbation_fp": (
                np.array(perturbation_fp, dtype=np.float32)
                if perturbation_fp is not None else None
            ),
            "best_method": best_method,
            "method_aucs": dict(method_aucs),
            "method_briers": dict(method_briers) if method_briers else {},
            "method_runtimes": dict(method_runtimes) if method_runtimes else {},
            "method_auc_stds": dict(method_auc_stds) if method_auc_stds else {},
            "metadata": metadata or {},
        }
        # Update if already exists
        for i, e in enumerate(self._entries):
            if e["dataset_name"] == dataset_name:
                self._entries[i] = entry
                return
        self._entries.append(entry)

    def query(
        self,
        static_fp: np.ndarray,
        k: int = 3,
        weights: Optional[np.ndarray] = None,
        exclude_names: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Find the k nearest neighbours in static fingerprint space.

        Parameters
        ----------
        static_fp : np.ndarray, shape (10,)
        k : int
            Number of neighbours.
        weights : np.ndarray, shape (10,), optional
            Per-dimension weights for distance computation.
        exclude_names : List[str], optional
            Dataset names to exclude from results (e.g. for LODO-CV).

        Returns
        -------
        List of entry dicts sorted by distance (nearest first).
        Each entry has "distance" added.
        """
        if not self._entries:
            return []

        exclude = set(exclude_names or [])
        candidates = [e for e in self._entries if e["dataset_name"] not in exclude]

        if not candidates:
            return []

        # Weighted Euclidean distances: dist = sqrt( sum( w_i * (x_i - y_i)^2 ) )
        # w_i are importance weights (from coupling_weights), applied linearly to
        # squared differences — NOT squared again (which would give w_i^2 weighting).
        w = weights if weights is not None else np.ones(len(static_fp))
        w = np.array(w, dtype=np.float32)

        distances = []
        n_dims = len(static_fp)
        for entry in candidates:
            fp = entry["static_fp"][:n_dims]  # truncate to query dimensionality
            diff = static_fp - fp
            dist = float(np.sqrt((w * diff ** 2).sum()))
            distances.append(dist)

        distances = np.array(distances)
        sorted_idx = np.argsort(distances)
        k_actual = min(k, len(candidates))
        top_k_idx = sorted_idx[:k_actual]

        results = []
        for idx in top_k_idx:
            entry = dict(candidates[idx])
            entry["distance"] = float(distances[idx])
            results.append(entry)

        return results

    def all_static_fingerprints(self) -> Optional[np.ndarray]:
        """Return all static fingerprints as (D, 10) array."""
        if not self._entries:
            return None
        fps = [e["static_fp"] for e in self._entries]
        return np.stack(fps, axis=0)

    def all_dynamic_fingerprints(self) -> Optional[np.ndarray]:
        """Return all dynamic fingerprints as (D, 31) array, or None."""
        fps = [e["dynamic_fp"] for e in self._entries if e["dynamic_fp"] is not None]
        if not fps:
            return None
        return np.stack(fps, axis=0)

    def all_perturbation_fingerprints(self) -> Optional[np.ndarray]:
        """Return all perturbation FPs as (D, M) array, or None."""
        fps = [e["perturbation_fp"] for e in self._entries
               if e.get("perturbation_fp") is not None]
        if not fps:
            return None
        return np.stack(fps, axis=0)

    def get_base_datasets(self) -> List[str]:
        """Return all unique base dataset names (sorted)."""
        return sorted(set(e.get("base_dataset", e["dataset_name"]) for e in self._entries))

    def get_entries_by_base(self, base_name: str) -> List[Dict[str, Any]]:
        """Return all entries derived from a given base dataset."""
        return [e for e in self._entries if e.get("base_dataset", e["dataset_name"]) == base_name]

    def exclude_base(self, base_name: str) -> "MetaKnowledgeStore":
        """Return a new store excluding all entries from a given base dataset."""
        new_store = MetaKnowledgeStore(store_dir=self.store_dir)
        for e in self._entries:
            if e.get("base_dataset", e["dataset_name"]) != base_name:
                new_store._entries.append(e.copy())
        return new_store

    def filter_by_names(self, keep_names: List[str]) -> "MetaKnowledgeStore":
        """Return a new store containing only entries whose dataset_name is in *keep_names*."""
        keep = set(keep_names)
        new_store = MetaKnowledgeStore(store_dir=self.store_dir)
        for e in self._entries:
            if e["dataset_name"] in keep:
                new_store._entries.append(e.copy())
        return new_store

    @property
    def n_entries(self) -> int:
        return len(self._entries)

    @property
    def dataset_names(self) -> List[str]:
        return [e["dataset_name"] for e in self._entries]

    def save(self, path: Optional[Path] = None) -> Path:
        """Save to disk as JSON metadata + npy arrays."""
        save_dir = Path(path) if path else self.store_dir
        if save_dir is None:
            raise ValueError("No save directory specified")
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        # Save metadata as JSON (excluding numpy arrays)
        meta = []
        static_fps = []
        dynamic_fps = []
        perturbation_fps = []
        has_any_pert = False

        for entry in self._entries:
            pert = entry.get("perturbation_fp")
            m = {
                "dataset_name": entry["dataset_name"],
                "base_dataset": entry.get("base_dataset", entry["dataset_name"]),
                "best_method": entry["best_method"],
                "method_aucs": entry["method_aucs"],
                "method_briers": entry.get("method_briers", {}),
                "method_runtimes": entry.get("method_runtimes", {}),
                "method_auc_stds": entry.get("method_auc_stds", {}),
                "metadata": entry["metadata"],
                "has_dynamic_fp": entry["dynamic_fp"] is not None,
                "has_perturbation_fp": pert is not None,
            }
            meta.append(m)
            static_fps.append(entry["static_fp"])
            dyn = entry["dynamic_fp"]
            dynamic_fps.append(dyn if dyn is not None else np.zeros(31, dtype=np.float32))
            if pert is not None:
                perturbation_fps.append(pert)
                has_any_pert = True
            else:
                perturbation_fps.append(None)

        with open(save_dir / "knowledge_store_meta.json", "w") as f:
            json.dump(meta, f, indent=2)

        if static_fps:
            np.save(save_dir / "static_fingerprints.npy", np.stack(static_fps))
        if dynamic_fps:
            np.save(save_dir / "dynamic_fingerprints.npy", np.stack(dynamic_fps))
        if has_any_pert:
            # Determine pert dimension from first non-None entry
            pert_dim = next(p.shape[0] for p in perturbation_fps if p is not None)
            pert_arr = np.stack([
                p if p is not None else np.zeros(pert_dim, dtype=np.float32)
                for p in perturbation_fps
            ])
            np.save(save_dir / "perturbation_fingerprints.npy", pert_arr)

        return save_dir

    @classmethod
    def load(cls, path: Path) -> "MetaKnowledgeStore":
        """Load from disk."""
        path = Path(path)
        store = cls(store_dir=path)

        meta_path = path / "knowledge_store_meta.json"
        static_path = path / "static_fingerprints.npy"
        dynamic_path = path / "dynamic_fingerprints.npy"
        pert_path = path / "perturbation_fingerprints.npy"

        if not meta_path.exists():
            return store

        with open(meta_path) as f:
            meta = json.load(f)

        static_fps = np.load(static_path) if static_path.exists() else None
        dynamic_fps = np.load(dynamic_path) if dynamic_path.exists() else None
        pert_fps = np.load(pert_path) if pert_path.exists() else None

        for i, m in enumerate(meta):
            sfp = static_fps[i] if static_fps is not None else np.zeros(10)
            dfp = (
                (dynamic_fps[i] if m.get("has_dynamic_fp") else None)
                if dynamic_fps is not None else None
            )
            pfp = (
                (pert_fps[i] if m.get("has_perturbation_fp") else None)
                if pert_fps is not None else None
            )
            store._entries.append({
                "dataset_name": m["dataset_name"],
                "base_dataset": m.get("base_dataset", m["dataset_name"]),
                "static_fp": sfp.astype(np.float32),
                "dynamic_fp": dfp.astype(np.float32) if dfp is not None else None,
                "perturbation_fp": pfp.astype(np.float32) if pfp is not None else None,
                "best_method": m["best_method"],
                "method_aucs": m["method_aucs"],
                "method_briers": m.get("method_briers", {}),
                "method_runtimes": m.get("method_runtimes", {}),
                "method_auc_stds": m.get("method_auc_stds", {}),
                "metadata": m.get("metadata", {}),
            })

        return store
