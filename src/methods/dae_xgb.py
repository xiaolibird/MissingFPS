"""
methods/dae_xgb.py — Denoising Autoencoder + XGBoost
=====================================================
Trains a denoising autoencoder to reconstruct observed entries from corrupted
input, then uses the decoder output to fill missing positions. Imputed data
is classified by XGBoost.

Reference
---------
Gondara, L. & Wang, K. (2018). MIDA: Multiple Imputation using Denoising
Autoencoders. PAKDD 2018.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from .registry import METHOD_REGISTRY, ClinicalMethod


class _DAEImputer:
    """Denoising Autoencoder for missing value imputation.

    Architecture
    ------------
    Encoder: Linear(F, 256) -> ReLU -> Linear(256, 128) -> ReLU
    Decoder: Linear(128, 256) -> ReLU -> Linear(256, F) -> Sigmoid

    Training: corrupt 20% of observed entries, reconstruct. Loss is MSE
    only on originally-observed positions.
    """

    def __init__(
        self,
        epochs: int = 200,
        batch_size: int = 128,
        lr: float = 0.001,
        corruption_rate: float = 0.2,
        seed: int = 42,
    ) -> None:
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.corruption_rate = corruption_rate
        self.seed = seed
        self._model = None
        self._col_min: Optional[np.ndarray] = None
        self._col_range: Optional[np.ndarray] = None
        self._col_means: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "_DAEImputer":
        """Fit DAE on training data X (may contain NaN)."""
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            return self

        torch.set_num_threads(1)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        n, p = X.shape
        observed = ~np.isnan(X)

        # Column means for initial fill
        self._col_means = np.nanmean(X, axis=0)
        self._col_means = np.where(np.isnan(self._col_means), 0.0, self._col_means)

        # Min-max normalize to [0, 1]
        X_filled = X.copy()
        for j in range(p):
            X_filled[~observed[:, j], j] = self._col_means[j]

        self._col_min = X_filled.min(axis=0)
        self._col_range = X_filled.max(axis=0) - self._col_min
        self._col_range = np.where(self._col_range < 1e-8, 1.0, self._col_range)

        X_norm = ((X_filled - self._col_min) / self._col_range).astype(np.float32)
        obs_mask = observed.astype(np.float32)

        X_t = torch.tensor(X_norm)
        M_t = torch.tensor(obs_mask)

        # Build model
        model = nn.Sequential(
            # Encoder
            nn.Linear(p, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            # Decoder
            nn.Linear(128, 256), nn.ReLU(),
            nn.Linear(256, p), nn.Sigmoid(),
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)

        model.train()
        for _ in range(self.epochs):
            # Sample minibatch
            idx = np.random.randint(0, n, min(self.batch_size, n))
            x_mb = X_t[idx]
            m_mb = M_t[idx]

            # Corrupt: mask additional corruption_rate of observed entries
            corrupt_mask = (torch.rand_like(x_mb) < self.corruption_rate) & (m_mb > 0.5)
            x_corrupted = x_mb.clone()
            x_corrupted[corrupt_mask] = 0.0

            # Forward
            x_recon = model(x_corrupted)

            # Loss: MSE only on observed positions
            loss = ((x_recon - x_mb) ** 2 * m_mb).sum() / (m_mb.sum() + 1e-8)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        self._model = model
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Impute missing values using trained DAE."""
        if self._model is None or self._col_means is None:
            return self._fallback_mean(X)

        try:
            import torch
        except ImportError:
            return self._fallback_mean(X)

        observed = ~np.isnan(X)
        X_filled = X.copy()
        for j in range(X_filled.shape[1]):
            X_filled[~observed[:, j], j] = self._col_means[j]

        X_norm = ((X_filled - self._col_min) / self._col_range).astype(np.float32)

        self._model.eval()
        with torch.no_grad():
            X_recon = self._model(torch.tensor(X_norm)).numpy()

        # Denormalize
        X_recon_denorm = X_recon * self._col_range + self._col_min

        # Replace missing positions with DAE output, keep observed
        X_out = X.copy()
        X_out[~observed] = X_recon_denorm[~observed]
        return X_out

    @staticmethod
    def _fallback_mean(X: np.ndarray) -> np.ndarray:
        X_out = X.copy()
        col_means = np.nanmean(X_out, axis=0)
        col_means = np.where(np.isnan(col_means), 0.0, col_means)
        for j in range(X_out.shape[1]):
            X_out[np.isnan(X_out[:, j]), j] = col_means[j]
        return X_out


@METHOD_REGISTRY.register("dae_xgb")
class DAEXGBMethod(ClinicalMethod):
    """Denoising Autoencoder imputation + XGBoost classifier."""

    name = "dae_xgb"
    supports_missing = True
    requires_graph = False

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(cfg)
        self.dae_epochs = self.cfg.get("dae_epochs", 200)
        self.dae_batch_size = self.cfg.get("dae_batch_size", 128)
        self.dae_lr = self.cfg.get("dae_lr", 0.001)
        self.dae_corruption = self.cfg.get("dae_corruption", 0.2)
        self.xgb_n_estimators = self.cfg.get("xgb_n_estimators", 100)
        self.xgb_max_depth = self.cfg.get("xgb_max_depth", 6)
        self.xgb_lr = self.cfg.get("xgb_lr", 0.1)
        self.seed = self.cfg.get("seed", 42)

    def fit_predict(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        M_train: Optional[np.ndarray] = None,
        M_test: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        labelled_mask = y_train != -1
        if labelled_mask.sum() < 2:
            return {"auroc": 0.5, "auprc": 0.5, "brier": 1.0}

        y_tr_lab = y_train[labelled_mask]
        n_classes = len(np.unique(y_tr_lab))
        if n_classes < 2:
            return {"auroc": 0.5, "auprc": 0.5, "brier": 1.0}

        try:
            return self._run(X_train, y_train, X_test, y_test, labelled_mask)
        except Exception:
            # Fallback: mean impute + XGBoost
            X_tr_imp = self._mean_impute(X_train[labelled_mask])
            X_te_imp = self._mean_impute(X_test)
            return self._xgb_classify(X_tr_imp, y_tr_lab, X_te_imp, y_test)

    def _run(self, X_train, y_train, X_test, y_test, labelled_mask):
        imputer = _DAEImputer(
            epochs=self.dae_epochs,
            batch_size=self.dae_batch_size,
            lr=self.dae_lr,
            corruption_rate=self.dae_corruption,
            seed=self.seed,
        )
        # Fit on full training data
        imputer.fit(X_train)
        X_tr_imp = imputer.transform(X_train)
        X_te_imp = imputer.transform(X_test)

        X_tr_lab = X_tr_imp[labelled_mask]
        y_tr_lab = y_train[labelled_mask]

        return self._xgb_classify(X_tr_lab, y_tr_lab, X_te_imp, y_test)

    def _xgb_classify(self, X_tr, y_tr, X_te, y_test):
        try:
            from xgboost import XGBClassifier
            clf = XGBClassifier(
                n_estimators=self.xgb_n_estimators,
                max_depth=self.xgb_max_depth,
                learning_rate=self.xgb_lr,
                use_label_encoder=False,
                eval_metric="logloss",
                random_state=self.seed,
                verbosity=0,
                n_jobs=1,
            )
        except ImportError:
            from sklearn.ensemble import GradientBoostingClassifier
            clf = GradientBoostingClassifier(
                n_estimators=self.xgb_n_estimators,
                max_depth=self.xgb_max_depth,
                learning_rate=self.xgb_lr,
                random_state=self.seed,
            )
        clf.fit(X_tr, y_tr)
        y_proba = clf.predict_proba(X_te)
        return self._compute_metrics(y_test, y_proba)
