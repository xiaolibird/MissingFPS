"""
components/methods/graphsgan_method.py — GraphSGAN BaseMethod Adapter
======================================================================
Wraps the P1 GraphSGAN implementation as a framework ``BaseMethod`` so it
can be plugged into sweep-style mass experiments via the stateless
``fit_predict()`` interface.

This file demonstrates the **adapter pattern**: the underlying model code
(from P1/GraphSGAN/) is unchanged; we just wrap its training loop and
unify the I/O to the framework's standard signature.

Registration key: "graphsgan"

Usage (in MF experiment):
    from framework.core.registry import REGISTRY
    method = REGISTRY.method.build("graphsgan")
    probs  = method.fit_predict(X_missing, y_partial, M, label_mask, X_full, cfg)
"""

from __future__ import annotations

import os
import sys

import numpy as np

from framework.components.base import BaseMethod
from framework.core.config import ExperimentConfig

# P1 source path — adjust if needed.
# We add it at import-time only when this method is instantiated.
_P1_PATH = os.environ.get(
    "P1_SRC_PATH", os.environ.get("P1_ROOT", "")
)


def _ensure_p1_on_path() -> None:
    if _P1_PATH not in sys.path:
        sys.path.insert(0, _P1_PATH)


class GraphSGANMethod(BaseMethod):
    """Stateless GraphSGAN adapter for MF experiments.

    Internally calls the P1 GraphSGAN training code.
    If P1 is not importable (e.g. different environment), falls back to a
    simple label-spreading baseline and prints a warning.
    """

    def name(self) -> str:
        return "Ch3:GraphSGAN"

    def supports_semisupervised(self) -> bool:
        return True

    def fit_predict(
        self,
        X_missing: np.ndarray,
        y_partial: np.ndarray,
        M: np.ndarray,
        label_mask: np.ndarray,
        X_full: np.ndarray,
        cfg: ExperimentConfig,
    ) -> np.ndarray:
        try:
            return self._run_real(X_missing, y_partial, M, label_mask, X_full, cfg)
        except ImportError as e:
            print(f"  [GraphSGANMethod] P1 import failed ({e}). Using fallback.")
            return self._fallback(X_missing, y_partial, label_mask)

    def _run_real(
        self,
        X_missing: np.ndarray,
        y_partial: np.ndarray,
        M: np.ndarray,
        label_mask: np.ndarray,
        X_full: np.ndarray,
        cfg: ExperimentConfig,
    ) -> np.ndarray:
        """Delegate to P1's GraphSGAN training pipeline."""
        _ensure_p1_on_path()

        from GraphSGAN import Config, Discriminator, FeatureGraphDataset, Generator
        from GraphSGAN.trainer import GraphSGAN
        from pipeline.common import build_graph_and_embeddings

        gcfg = cfg.graph
        tcfg = cfg.trainer
        mcfg = cfg.model

        # ── Build graph with median imputation ────────────────────────────────
        X_filled = X_missing.copy()
        col_med = np.nanmedian(X_filled, axis=0)
        for j in range(X_filled.shape[1]):
            X_filled[np.isnan(X_filled[:, j]), j] = col_med[j]

        adj, emb, idx, jac = build_graph_and_embeddings(
            X_filled,
            k=gcfg.k_neighbors,
            emb_dim=gcfg.embedding_dim,
            seed=cfg.seed,
            metric=gcfg.distance_metric,
            embedding_method=gcfg.embedding_method,
        )

        # ── Prepare dataset ───────────────────────────────────────────────────
        n = X_filled.shape[0]  # noqa: F841
        label_ids = np.where(label_mask)[0].tolist()
        test_ids = np.where(~label_mask)[0].tolist()
        unlabel_ids = test_ids

        # Convert y_partial: -1 → class guess 0 for FeatureGraphDataset
        y_full = y_partial.copy()
        y_full[y_full == -1] = 0

        ds = FeatureGraphDataset(X_filled, y_full, adj)
        ds.set_embeddings(emb)
        ds.setting(len(label_ids), len(test_ids))
        ds.label_ids = label_ids
        ds.test_ids = test_ids
        ds.unlabel_ids = unlabel_ids

        input_dim = ds.k + ds.d

        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        exp_cfg = Config(
            epochs=tcfg.epochs,
            batch_size=int(tcfg.batch_size),
            lr=tcfg.lr,
            z_dim=int(mcfg.z_dim),
            embedding_dim=gcfg.embedding_dim,
            lambda_gp=mcfg.lambda_gp,
            lambda_entropy=mcfg.lambda_entropy,
            lambda_pull_away=mcfg.lambda_pull_away,
            n_critic=mcfg.n_critic,
            patience=tcfg.patience,
            seed=cfg.seed,
            device=device,
            results_dir="/tmp/framework_graphsgan",
            savedir="/tmp/framework_graphsgan/models",
            logdir="/tmp/framework_graphsgan/logs",
        )

        G = Generator(
            exp_cfg.z_dim, input_dim, feature_dim=ds.k, hidden_sizes=exp_cfg.hidden_g
        )
        D = Discriminator(input_dim, ds.m, hidden_sizes=exp_cfg.hidden_d)
        gan = GraphSGAN(G, D, ds, exp_cfg)
        metrics = gan.train_with_wgan_gp(print_every=0)  # noqa: F841

        # Infer probabilities for all nodes
        G.eval()
        # GraphSGAN returns test metrics; reconstruct probs via discriminator
        with torch.no_grad():
            import torch.nn.functional as F_torch

            x_t = torch.FloatTensor(np.hstack([X_filled, emb])).to(device)
            logits = D(x_t)
            probs_all = F_torch.softmax(logits, dim=-1).cpu().numpy()[:, 1]

        return probs_all

    def _fallback(
        self,
        X: np.ndarray,
        y_partial: np.ndarray,
        label_mask: np.ndarray,
    ) -> np.ndarray:
        """Label-spreading fallback when P1 is not available."""
        from sklearn.semi_supervised import LabelSpreading

        X_filled = np.nan_to_num(X, nan=np.nanmedian(X, axis=0)[None, :])
        y_ssl = np.where(label_mask, y_partial, -1)
        model = LabelSpreading(kernel="knn", max_iter=50)
        model.fit(X_filled, y_ssl)
        probs = model.label_distributions_[:, 1]
        return probs.astype(np.float32)


# ── Registration (lazy to avoid forcing P1 import at framework import time) ──

try:
    from framework.core.registry import REGISTRY

    REGISTRY.metric.register  # sanity check
    # Register under 'method' family — extend _GlobalRegistry if needed
    if not hasattr(REGISTRY, "method"):
        from framework.core.registry import Registry

        REGISTRY.method = Registry("method")
    REGISTRY.method.register("graphsgan", GraphSGANMethod)
except Exception:
    pass  # graceful degradation
