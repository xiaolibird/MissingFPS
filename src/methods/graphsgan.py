"""
methods/graphsgan.py — GraphSGAN Adapter
=========================================
Wraps the P1 vendor GraphSGAN (WGAN-GP semi-supervised GAN) for sweep.

Pipeline:
  1. Mean imputation + StandardScaler normalisation
  2. KNN graph with Jaccard edge weights (k=10)
  3. Node2Vec embeddings (64-dim) via vendor embedding.py
  4. FeatureGraphDataset construction with manual label/unlabel/test splits
  5. WGAN-GP training via vendor GraphSGAN.train_with_wgan_gp()
  6. Discriminator inference on test nodes → y_proba → metrics

Fallback: MICEXGBoost (via try/except in fit_predict)
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from .registry import METHOD_REGISTRY, ClinicalMethod

# Vendor package directory — added to sys.path once on first use
_VENDOR_DIR = str(Path(__file__).parent.parent / "framework" / "vendor")


@METHOD_REGISTRY.register("graphsgan")
class GraphSGANMethod(ClinicalMethod):
    """GraphSGAN: KNN graph + Node2Vec embeddings + WGAN-GP semi-supervised GAN."""

    name = "graphsgan"
    supports_missing = True
    requires_graph = True

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(cfg)
        self.k_neighbors = self.cfg.get("k_neighbors", 10)
        self.epochs      = self.cfg.get("epochs", 30)

    def fit_predict(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test:  np.ndarray,
        y_test:  np.ndarray,
        M_train: Optional[np.ndarray] = None,
        M_test:  Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        try:
            metrics, _ = self._run_graphsgan(
                X_train, y_train, X_test, y_test, M_train, M_test
            )
            return metrics
        except Exception:
            from .mice_xgb import MICEXGBoostMethod
            return MICEXGBoostMethod(self.cfg).fit_predict(
                X_train, y_train, X_test, y_test, M_train, M_test
            )

    def _run_graphsgan(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test:  np.ndarray,
        y_test:  np.ndarray,
        M_train: Optional[np.ndarray],
        M_test:  Optional[np.ndarray],
    ) -> tuple:
        import torch
        import torch.nn.functional as torch_F
        torch.set_num_threads(1)

        labelled_mask = y_train != -1
        n_labelled    = int(labelled_mask.sum())
        if n_labelled < 4:
            return {"auroc": 0.5, "auprc": 0.5}, np.zeros((0, 2), dtype=np.float32)

        # ── Load vendor modules ────────────────────────────────────────────
        # p1_graphsgan uses relative imports, so we need it importable as a
        # package. Add the vendor parent directory to sys.path once.
        if _VENDOR_DIR not in sys.path:
            sys.path.insert(0, _VENDOR_DIR)

        from p1_graphsgan.config import Config
        from p1_graphsgan.dataset import FeatureGraphDataset
        from p1_graphsgan.embedding import generate_node2vec_embeddings
        from p1_graphsgan.graphsgan import GraphSGAN
        from p1_graphsgan.nets import Discriminator, Generator

        # ── Step 1: Impute + scale ─────────────────────────────────────────
        from sklearn.neighbors import NearestNeighbors
        from sklearn.preprocessing import StandardScaler

        X_tr_imp = self._mean_impute(X_train)
        X_te_imp = self._mean_impute_with_train(X_train, X_test)
        X_all    = np.vstack([X_tr_imp, X_te_imp])
        N_tr     = len(X_train)
        N_total  = len(X_all)
        F        = X_train.shape[1]

        scaler       = StandardScaler()
        scaler.fit(X_all[:N_tr])
        X_all_scaled = scaler.transform(X_all).astype(np.float32)

        # ── Step 2: KNN graph + Jaccard weights ────────────────────────────
        k = min(self.k_neighbors, N_total - 1)
        nn_model = NearestNeighbors(n_neighbors=k, metric="euclidean")
        nn_model.fit(X_all_scaled)
        indices = nn_model.kneighbors(X_all_scaled, return_distance=False)
        # indices: (N_total, k)

        neighbour_sets = [set(indices[i]) for i in range(N_total)]

        # Build adjacency dict and per-neighbour Jaccard weight array
        adj_dict    = {i: [] for i in range(N_total)}
        jac_weights = np.zeros_like(indices, dtype=np.float32)   # (N_total, k)

        for i in range(N_total):
            for j_local, j in enumerate(indices[i]):
                if j == i:
                    continue
                inter = len(neighbour_sets[i] & neighbour_sets[j])
                union = len(neighbour_sets[i] | neighbour_sets[j])
                jac   = inter / union if union > 0 else 0.0
                if jac > 0:
                    jac_weights[i, j_local] = jac
                    if j not in adj_dict[i]:
                        adj_dict[i].append(j)
                    if i not in adj_dict[j]:
                        adj_dict[j].append(i)

        # Ensure every node has at least one neighbour (self-loop fallback)
        for i in range(N_total):
            if len(adj_dict[i]) == 0:
                adj_dict[i] = [i]

        # ── Step 3: Node2Vec embeddings ────────────────────────────────────
        embedding_dim = 64
        try:
            embeddings = generate_node2vec_embeddings(
                indices, jac_weights,
                dimensions=embedding_dim, workers=1, seed=42,
            )
        except Exception:
            embeddings = np.zeros((N_total, embedding_dim), dtype=np.float32)

        # ── Step 4: FeatureGraphDataset ────────────────────────────────────
        n_classes = len(np.unique(y_train[labelled_mask]))
        if n_classes < 2:
            return {"auroc": 0.5, "auprc": 0.5}, np.zeros((0, 2), dtype=np.float32)

        # Replace -1 (unlabelled) with 0 for the dataset constructor.
        # This affects: (a) unlabelled train nodes (excluded from label_ids,
        # so their placeholder value is irrelevant to supervised loss), and
        # (b) any -1 values in y_test (only possible outside the sweep, e.g.
        # smoke tests — the real sweep always passes fully-labelled test sets).
        # The final _compute_metrics call uses the original y_test.
        y_train_clean = y_train.copy()
        y_train_clean[y_train_clean == -1] = 0
        y_test_clean  = np.where(y_test == -1, 0, y_test)
        labels_all    = np.concatenate([y_train_clean, y_test_clean]).astype(int)

        dataset = FeatureGraphDataset(
            X_all_scaled, labels_all, adj_dict, smooth_ratio=0.5
        )

        # Manual transductive split: test nodes are in unlabel_ids
        dataset.label_ids   = [i for i in range(N_tr) if y_train[i] != -1]
        dataset.unlabel_ids = (
            [i for i in range(N_tr) if y_train[i] == -1]
            + list(range(N_tr, N_total))
        )
        dataset.test_ids    = list(range(N_tr, N_total))
        dataset.label_num   = len(dataset.label_ids)
        dataset.test_num    = len(dataset.test_ids)

        # Safety: need at least one unlabelled node for generator training
        if len(dataset.unlabel_ids) == 0:
            dataset.unlabel_ids = list(range(N_tr, N_total))

        dataset.set_embeddings(embeddings)

        # ── Step 5: Build G, D, Config ────────────────────────────────────
        input_dim  = F + embedding_dim
        batch_size = min(32, n_labelled)
        if batch_size < 2:
            return {"auroc": 0.5, "auprc": 0.5}, np.zeros((0, 2), dtype=np.float32)

        G_net = Generator(
            z_dim=20,
            output_dim=input_dim,
            feature_dim=F,
            hidden_sizes=[256, 256],
        )
        D_net = Discriminator(
            input_dim=input_dim,
            output_dim=n_classes,
            hidden_sizes=[100, 100, 50, 50, 50],
        )

        tmp_dir = tempfile.mkdtemp(prefix="graphsgan_")
        config  = Config(
            epochs=self.epochs,
            batch_size=batch_size,
            num_batches_per_epoch=min(50, max(5, n_labelled * 2)),
            embedding_dim=embedding_dim,
            cuda=torch.cuda.is_available(),
            use_tensorboard=False,
            results_dir=tmp_dir,
            savedir=tmp_dir,
            log_interval=10,   # train G every 10 batches
            lr=0.003,
            momentum=0.5,
        )

        sgan = GraphSGAN(G_net, D_net, dataset, config)

        # ── Step 6: Train ──────────────────────────────────────────────────
        try:
            sgan.train_with_wgan_gp(print_every=0)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        # ── Step 7: Inference on test nodes ───────────────────────────────
        test_ids_t  = torch.LongTensor(list(range(N_tr, N_total)))
        test_feat_t = torch.FloatTensor(X_all_scaled[N_tr:])
        x_test      = sgan.make_input(test_ids_t, test_feat_t)

        sgan.G.eval()
        sgan.D.eval()
        with torch.no_grad():
            output  = sgan.D(x_test, cuda=torch.cuda.is_available())
        y_proba = torch_F.softmax(output, dim=1).cpu().numpy()

        return self._compute_metrics(y_test, y_proba), y_proba

    def predict_proba_unlabeled(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        M_train: Optional[np.ndarray] = None,
    ) -> tuple:
        """Return discriminator probabilities for unlabeled training nodes.

        Returns
        -------
        proba     : np.ndarray, shape (N_unlab, n_classes)
        unlab_idx : np.ndarray of int — indices into X_train that are unlabeled
        """
        labelled_mask = y_train != -1
        unlabeled_mask = ~labelled_mask
        if not unlabeled_mask.any():
            return np.zeros((0, 2), dtype=np.float32), np.array([], dtype=int)

        X_lab   = X_train[labelled_mask]
        y_lab   = y_train[labelled_mask]
        X_unlab = X_train[unlabeled_mask]
        M_lab   = M_train[labelled_mask]   if M_train is not None else None
        M_unlab = M_train[unlabeled_mask]  if M_train is not None else None
        n_classes = max(2, len(np.unique(y_lab)))
        y_dummy = np.zeros(len(X_unlab), dtype=int)

        try:
            _, proba = self._run_graphsgan(
                X_lab, y_lab, X_unlab, y_dummy, M_lab, M_unlab
            )
            return proba, np.where(unlabeled_mask)[0]
        except Exception:
            uniform = np.full((len(X_unlab), n_classes), 1.0 / n_classes, dtype=np.float32)
            return uniform, np.where(unlabeled_mask)[0]

    # ── Helpers ────────────────────────────────────────────────────────────

    def _mean_impute_with_train(self, X_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
        """Impute X_test using column means from X_train."""
        col_means = np.nanmean(X_train, axis=0)
        col_means = np.where(np.isnan(col_means), 0.0, col_means)
        X_te = X_test.copy()
        for j in range(X_te.shape[1]):
            nan_mask = np.isnan(X_te[:, j])
            X_te[nan_mask, j] = col_means[j]
        return X_te
