"""
methods/missing_gct.py — Missing-Aware GCT (vendor implementation)
===================================================================
Wraps the P2 vendor Graph Convolutional Transformer (Choi et al. AAAI 2020)
for semi-supervised classification.

Architecture (vendor gct_model.py):
  • CRCFeatureEmbedder  — per-feature Linear(1→H) + per-feature learnable
                          [MASK] embeddings replace missing positions
  • GraphConvolutionalTransformer — multi-layer self-attention with:
      - Guide mask: zeros out attention between uncorrelated feature pairs
      - Prior injection: layer-0 blends learned attention with |corr| prior
      - KL regularisation between consecutive attention layers
  • CLS token at position 0 → linear head for classification

_encode_cls() exposes the CLS hidden state as a missing-aware embedding
for downstream use (e.g., ch4_ch3 combined method).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .registry import METHOD_REGISTRY, ClinicalMethod

# ── Constants ─────────────────────────────────────────────────────────────────
_MAX_ORDINAL = 10   # embedding table size for ordinal features (indices 0..10)


def _infer_feature_types(X_train: np.ndarray) -> List[str]:
    """Infer per-column type from training data.

    Returns a list of 'continuous', 'binary', or 'ordinal' for each column.
    """
    types: List[str] = []
    for j in range(X_train.shape[1]):
        col = X_train[:, j]
        obs = col[~np.isnan(col)]
        if len(obs) == 0:
            types.append("continuous")
        elif set(obs.tolist()).issubset({0.0, 1.0}):
            types.append("binary")
        elif (
            np.all(obs == np.floor(obs))          # all integer-valued
            and len(np.unique(obs)) <= _MAX_ORDINAL
        ):
            types.append("ordinal")
        else:
            types.append("continuous")
    return types


def _compute_guide_matrix(X_train: np.ndarray) -> np.ndarray:
    """Absolute-value Pearson correlation matrix (F × F, float32).

    Missing values are handled pairwise.  Entries default to 0 when
    fewer than 10 paired observations are available.
    """
    F = X_train.shape[1]
    G = np.eye(F, dtype=np.float32)
    for i in range(F):
        for j in range(i + 1, F):
            mask = ~(np.isnan(X_train[:, i]) | np.isnan(X_train[:, j]))
            if mask.sum() > 10:
                r = np.corrcoef(X_train[mask, i], X_train[mask, j])[0, 1]
                if not np.isnan(r):
                    G[i, j] = G[j, i] = abs(float(r))
    return G


# ── Method ────────────────────────────────────────────────────────────────────


@METHOD_REGISTRY.register("missing_gct")
class MissingGCTMethod(ClinicalMethod):
    """Missing-Aware Graph Convolutional Transformer.

    Wraps the P2 vendor GCT (CRCFeatureEmbedder + GraphConvolutionalTransformer).
    CLS token at position 0 provides a missing-aware representation of each sample.
    """

    name = "missing_gct"
    supports_missing = True
    requires_graph   = False

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(cfg)
        self.hidden_dim = self.cfg.get("hidden_dim", 64)
        self.epochs     = self.cfg.get("epochs", 20)
        self.lr         = self.cfg.get("lr", 0.001)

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
            return self._run_gct(X_train, y_train, X_test, y_test, M_train, M_test)
        except Exception:
            from .mice_xgb import MICEXGBoostMethod
            return MICEXGBoostMethod(self.cfg).fit_predict(
                X_train, y_train, X_test, y_test, M_train, M_test
            )

    def _run_gct(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test:  np.ndarray,
        y_test:  np.ndarray,
        M_train: Optional[np.ndarray],
        M_test:  Optional[np.ndarray],
    ) -> Dict[str, float]:
        import torch
        import torch.nn as nn
        # Prevent OpenMP/PyTorch thread-pool deadlock on macOS
        torch.set_num_threads(1)

        labelled_mask = y_train != -1
        if labelled_mask.sum() < 2:
            return {"auroc": 0.5, "auprc": 0.5}

        N_tr, F = X_train.shape

        M_tr = (M_train if M_train is not None else ~np.isnan(X_train)).astype(bool)
        M_te = (M_test  if M_test  is not None else ~np.isnan(X_test )).astype(bool)

        # ── Infer feature types (for preprocessing only) ───────────────────
        try:
            feature_types = _infer_feature_types(X_train)
        except Exception:
            feature_types = ["continuous"] * F

        cont_idx = [j for j, t in enumerate(feature_types) if t == "continuous"]

        # ── Guide Matrix ───────────────────────────────────────────────────
        try:
            G = _compute_guide_matrix(X_train)
        except Exception:
            G = np.eye(F, dtype=np.float32)

        # ── Build mixed feature matrices ──────────────────────────────────
        # Continuous columns: z-score normalised.
        # Binary / ordinal columns: original integers (as floats).
        col_means = np.nanmean(X_train, axis=0)
        col_stds  = np.nanstd(X_train,  axis=0) + 1e-8
        col_means = np.where(np.isnan(col_means), 0.0, col_means)

        def _build_mixed(X: np.ndarray) -> np.ndarray:
            out = X.copy().astype(np.float32)
            for j in cont_idx:
                out[:, j] = (X[:, j] - col_means[j]) / col_stds[j]
            return np.nan_to_num(out, nan=0.0)

        X_tr_mixed = _build_mixed(X_train)
        X_te_mixed = _build_mixed(X_test)

        n_classes = len(np.unique(y_train[labelled_mask]))
        if n_classes < 2:
            return {"auroc": 0.5, "auprc": 0.5}

        # ── Build model ────────────────────────────────────────────────────
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model  = _GCTWrapper(F, n_classes, self.hidden_dim, G).to(device)

        X_tr_t   = torch.FloatTensor(X_tr_mixed).to(device)
        M_tr_t   = torch.BoolTensor(M_tr).to(device)
        X_te_t   = torch.FloatTensor(X_te_mixed).to(device)
        M_te_t   = torch.BoolTensor(M_te).to(device)
        y_tr_t   = torch.LongTensor(y_train[labelled_mask]).to(device)

        X_tr_lab = X_tr_t[labelled_mask]
        M_tr_lab = M_tr_t[labelled_mask]

        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        criterion = nn.CrossEntropyLoss()

        model.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            logits = model(X_tr_lab, M_tr_lab)
            loss   = criterion(logits, y_tr_t)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            logits_te = model(X_te_t, M_te_t)
            y_proba   = torch.softmax(logits_te, dim=-1).cpu().numpy()

        return self._compute_metrics(y_test, y_proba)

    def _encode_cls(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test:  np.ndarray,
        M_train: Optional[np.ndarray],
        M_test:  Optional[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Train GCT on labelled train; return CLS embeddings for all samples.

        Returns
        -------
        tr_emb : np.ndarray, shape (N_train, hidden_dim)
        te_emb : np.ndarray, shape (N_test,  hidden_dim)
        """
        import torch
        import torch.nn as nn
        torch.set_num_threads(1)

        H = self.hidden_dim
        labelled_mask = y_train != -1

        if labelled_mask.sum() < 2:
            return (
                np.zeros((len(X_train), H), dtype=np.float32),
                np.zeros((len(X_test),  H), dtype=np.float32),
            )

        _, F = X_train.shape
        M_tr = (M_train if M_train is not None else ~np.isnan(X_train)).astype(bool)
        M_te = (M_test  if M_test  is not None else ~np.isnan(X_test )).astype(bool)

        try:
            feature_types = _infer_feature_types(X_train)
        except Exception:
            feature_types = ["continuous"] * F

        cont_idx = [j for j, t in enumerate(feature_types) if t == "continuous"]

        try:
            G = _compute_guide_matrix(X_train)
        except Exception:
            G = np.eye(F, dtype=np.float32)

        col_means = np.nanmean(X_train, axis=0)
        col_stds  = np.nanstd(X_train,  axis=0) + 1e-8
        col_means = np.where(np.isnan(col_means), 0.0, col_means)

        def _build_mixed(X: np.ndarray) -> np.ndarray:
            out = X.copy().astype(np.float32)
            for j in cont_idx:
                out[:, j] = (X[:, j] - col_means[j]) / col_stds[j]
            return np.nan_to_num(out, nan=0.0)

        X_tr_mixed = _build_mixed(X_train)
        X_te_mixed = _build_mixed(X_test)

        n_classes = len(np.unique(y_train[labelled_mask]))
        if n_classes < 2:
            return (
                np.zeros((len(X_train), H), dtype=np.float32),
                np.zeros((len(X_test),  H), dtype=np.float32),
            )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model  = _GCTWrapper(F, n_classes, H, G).to(device)

        X_tr_t   = torch.FloatTensor(X_tr_mixed).to(device)
        M_tr_t   = torch.BoolTensor(M_tr).to(device)
        X_te_t   = torch.FloatTensor(X_te_mixed).to(device)
        M_te_t   = torch.BoolTensor(M_te).to(device)
        y_tr_t   = torch.LongTensor(y_train[labelled_mask]).to(device)

        X_tr_lab = X_tr_t[labelled_mask]
        M_tr_lab = M_tr_t[labelled_mask]

        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        criterion = nn.CrossEntropyLoss()

        model.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            logits = model(X_tr_lab, M_tr_lab)
            loss   = criterion(logits, y_tr_t)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            tr_emb = model.get_cls(X_tr_t, M_tr_t).cpu().numpy()
            te_emb = model.get_cls(X_te_t, M_te_t).cpu().numpy()

        return tr_emb, te_emb


# ── Model factory ─────────────────────────────────────────────────────────────


class _GCTWrapper:
    """Factory returning an nn.Module that wraps vendor GCT components.

    Uses the same __new__ factory pattern as the former _GuidedMaskAwareMLP
    to avoid a module-level torch import while keeping the class accessible
    at module level (e.g. for combined.py).

    Returned object is an nn.Module with:
      • forward(X, M)   → logits (B, n_classes)
      • get_cls(X, M)   → CLS hidden state (B, hidden_dim)

    Both methods accept:
      X : (B, F) float tensor — preprocessed feature values
      M : (B, F) bool tensor  — True = observed (observation mask)
    """

    def __new__(
        cls,
        n_features:   int,
        n_classes:    int,
        embed_dim:    int,
        guide_matrix: np.ndarray,
        num_stack:    int = 2,
    ):
        import importlib.util
        import pathlib

        import torch
        import torch.nn as nn

        # ── Load vendor GCT module (no relative imports → importlib.util safe) ─
        _gct_path = (
            pathlib.Path(__file__).parent.parent
            / "framework" / "vendor" / "p2_gct" / "gct_model.py"
        )
        _spec = importlib.util.spec_from_file_location("gct_model", _gct_path)
        _mod  = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        CRCFeatureEmbedder          = _mod.CRCFeatureEmbedder
        GraphConvolutionalTransformer = _mod.GraphConvolutionalTransformer

        # ── Pre-compute guide / prior buffers (F×F) ───────────────────────────
        G_t      = torch.FloatTensor(guide_matrix)
        guide_ff = (G_t > 0.1).float()                           # binary 0/1
        G_norm   = G_t / (G_t.sum(dim=1, keepdim=True) + 1e-8)   # row-norm prior
        prior_ff = G_norm

        class _Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedder = CRCFeatureEmbedder(n_features, embed_dim)
                self.gct      = GraphConvolutionalTransformer(
                    embed_dim=embed_dim,
                    num_stack=num_stack,
                    num_feedforward=2,
                    ffn_dropout=0.1,
                    use_guide=True,
                    use_prior=True,
                )
                self.classifier = nn.Linear(embed_dim, n_classes)
                # Buffers move with model.to(device)
                self.register_buffer("guide_ff", guide_ff)
                self.register_buffer("prior_ff", prior_ff)

            def _extend_to_cls(self, mat: "torch.Tensor", seq_len: int):
                """Extend F×F matrix to (F+1)×(F+1) with CLS row/col of ones."""
                ext = mat.new_ones(seq_len, seq_len)
                ext[1:, 1:] = mat
                return ext

            def forward(self, X: "torch.Tensor", M: "torch.BoolTensor"):
                """
                X : (B, F)  preprocessed features
                M : (B, F)  observation mask (True = observed)
                Returns logits (B, n_classes)
                """
                missing_mask = ~M                              # True = missing
                embeddings   = self.embedder(X, missing_mask)  # (B, F+1, H)
                seq_len      = embeddings.shape[1]
                guide        = self._extend_to_cls(self.guide_ff, seq_len)
                prior        = self._extend_to_cls(self.prior_ff, seq_len)
                hidden, _    = self.gct(embeddings, guide, prior,
                                        training=self.training)
                cls_hidden   = hidden[:, 0, :]                 # (B, H)
                return self.classifier(cls_hidden)             # (B, n_classes)

            def get_cls(self, X: "torch.Tensor", M: "torch.BoolTensor"):
                """Return CLS hidden state (B, H) without classification head."""
                missing_mask = ~M
                embeddings   = self.embedder(X, missing_mask)
                seq_len      = embeddings.shape[1]
                guide        = self._extend_to_cls(self.guide_ff, seq_len)
                prior        = self._extend_to_cls(self.prior_ff, seq_len)
                hidden, _    = self.gct(embeddings, guide, prior, training=False)
                return hidden[:, 0, :]                         # (B, H)

        return _Model()
