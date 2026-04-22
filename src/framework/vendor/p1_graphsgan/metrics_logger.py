"""Metrics collection, caching, and export.

All training/evaluation data is cached as structured files (CSV, JSON, NPZ).
Visualization functions read from these caches — never from live training state.
"""

import json
import os
from datetime import datetime

import numpy as np
import pandas as pd


class MetricsLogger:
    """Training/evaluation metrics collector and exporter."""

    def __init__(self, log_dir: str):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.history: dict = {}  # {'loss_sup': [...], 'auc': [...], ...}
        self.predictions: list = []  # [(y_true, y_pred, y_prob), ...]
        self._embeddings: dict = {}
        self._graph_stats: dict = {}
        self._generated_samples: dict = {}

    def log_epoch(self, epoch: int, **kwargs):
        """Record metrics for one epoch.

        Example: logger.log_epoch(5, loss_sup=0.3, loss_gen=1.2, auc=0.85)
        """
        if "epoch" not in self.history:
            self.history["epoch"] = []
        self.history["epoch"].append(epoch)
        for key, value in kwargs.items():
            if key not in self.history:
                self.history[key] = []
            val = value
            if hasattr(val, "item"):
                val = val.item()
            self.history[key].append(val)

    def log_prediction(self, y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray):
        """Cache prediction results for ROC/PR curve plotting."""
        self.predictions.append(
            {
                "y_true": np.asarray(y_true),
                "y_pred": np.asarray(y_pred),
                "y_prob": np.asarray(y_prob),
            }
        )

    def log_embeddings(self, embeddings: np.ndarray, labels: np.ndarray, name: str = "node2vec"):
        """Cache embeddings for t-SNE visualization."""
        self._embeddings[name] = {
            "embeddings": np.asarray(embeddings),
            "labels": np.asarray(labels),
        }

    def log_graph_stats(self, distances: np.ndarray, jac_weights: np.ndarray):
        """Cache graph structure statistics."""
        self._graph_stats = {
            "knn_distances": np.asarray(distances).flatten(),
            "jaccard_weights": np.asarray(jac_weights).flatten(),
        }

    def log_generated_samples(self, real_features: np.ndarray, fake_features: np.ndarray):
        """Cache real vs generated samples for fidelity analysis."""
        self._generated_samples = {
            "real_features": np.asarray(real_features),
            "fake_features": np.asarray(fake_features),
        }

    # --- Export methods ---

    def save_history_csv(self):
        """Export history.csv — one row per epoch."""
        if not self.history:
            return
        df = pd.DataFrame(self.history)
        path = os.path.join(self.log_dir, "history.csv")
        df.to_csv(path, index=False)
        return path

    def save_history_json(self):
        """Export history.json — full experiment record with metadata."""
        data = {
            "timestamp": datetime.now().isoformat(),
            "log_dir": self.log_dir,
            "history": {
                k: [
                    float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v
                    for v in vals
                ]
                for k, vals in self.history.items()
            },
        }
        path = os.path.join(self.log_dir, "history.json")
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        return path

    def save_predictions_npz(self):
        """Export predictions.npz with y_true, y_pred, y_prob."""
        if not self.predictions:
            return
        last = self.predictions[-1]
        path = os.path.join(self.log_dir, "predictions.npz")
        np.savez(path, **last)
        return path

    def save_embeddings_npz(self):
        """Export embeddings.npz."""
        if not self._embeddings:
            return
        save_dict = {}
        for name, data in self._embeddings.items():
            save_dict[f"{name}_embeddings"] = data["embeddings"]
            save_dict[f"{name}_labels"] = data["labels"]
        path = os.path.join(self.log_dir, "embeddings.npz")
        np.savez(path, **save_dict)
        return path

    def save_graph_stats_npz(self):
        """Export graph_stats.npz."""
        if not self._graph_stats:
            return
        path = os.path.join(self.log_dir, "graph_stats.npz")
        np.savez(path, **self._graph_stats)
        return path

    def save_generated_samples_npz(self):
        """Export generated_samples.npz."""
        if not self._generated_samples:
            return
        path = os.path.join(self.log_dir, "generated_samples.npz")
        np.savez(path, **self._generated_samples)
        return path

    def save_all(self):
        """Export all cached data at once."""
        paths = {}
        if self.history:
            paths["history_csv"] = self.save_history_csv()
            paths["history_json"] = self.save_history_json()
        if self.predictions:
            paths["predictions"] = self.save_predictions_npz()
        if self._embeddings:
            paths["embeddings"] = self.save_embeddings_npz()
        if self._graph_stats:
            paths["graph_stats"] = self.save_graph_stats_npz()
        if self._generated_samples:
            paths["generated"] = self.save_generated_samples_npz()
        return paths

    # --- Load methods (static, for plotting) ---

    @staticmethod
    def load_history(csv_path: str) -> pd.DataFrame:
        return pd.read_csv(csv_path)

    @staticmethod
    def load_predictions(npz_path: str) -> dict:
        data = np.load(npz_path)
        return {k: data[k] for k in data.files}

    @staticmethod
    def load_embeddings(npz_path: str) -> dict:
        data = np.load(npz_path)
        return {k: data[k] for k in data.files}

    @staticmethod
    def load_graph_stats(npz_path: str) -> dict:
        data = np.load(npz_path)
        return {k: data[k] for k in data.files}
