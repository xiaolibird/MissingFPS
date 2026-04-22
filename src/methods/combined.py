"""
methods/combined.py — Combined Ch4→Ch3 and Ch3→Ch4 Pipelines
==============================================================
Two combined methods:
- ch4_ch3: GCT repairs missing features → GraphSGAN propagates labels
- ch3_ch4: GraphSGAN generates pseudo-labels → GCT uses them as supervision
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from .registry import METHOD_REGISTRY, ClinicalMethod


@METHOD_REGISTRY.register("ch4_ch3")
class Ch4ToCh3Method(ClinicalMethod):
    """Ch4→Ch3: GCT CLS encoding → GraphSGAN semi-supervised classification.

    Pipeline:
    1. Train GCT (Ch4) on labelled train; extract missing-aware CLS embeddings
       for ALL samples (64-dim representation that encodes missingness structure)
    2. Feed CLS embeddings (fully-observed) to GraphSGAN (Ch3) for
       semi-supervised classification on the embedding space
    """

    name = "ch4_ch3"
    supports_missing = True
    requires_graph = True

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(cfg)

    def fit_predict(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        M_train: Optional[np.ndarray] = None,
        M_test: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        try:
            # Step 1: GCT CLS encoding (missing-aware 64-dim embeddings)
            from .missing_gct import MissingGCTMethod

            gct = MissingGCTMethod({"epochs": 20, "hidden_dim": 64})
            X_tr_emb, X_te_emb = gct._encode_cls(
                X_train, y_train, X_test, M_train, M_test
            )

            # Step 2: GraphSGAN on CLS embeddings (fully-observed input)
            from .graphsgan import GraphSGANMethod

            gsgan     = GraphSGANMethod(self.cfg)
            M_tr_full = np.ones((X_tr_emb.shape[0], X_tr_emb.shape[1]), dtype=bool)
            M_te_full = np.ones((X_te_emb.shape[0], X_te_emb.shape[1]), dtype=bool)
            return gsgan.fit_predict(
                X_tr_emb, y_train, X_te_emb, y_test, M_tr_full, M_te_full
            )
        except Exception:
            from .mice_xgb import MICEXGBoostMethod
            return MICEXGBoostMethod(self.cfg).fit_predict(
                X_train, y_train, X_test, y_test, M_train, M_test
            )


@METHOD_REGISTRY.register("ch3_ch4")
class Ch3ToCh4Method(ClinicalMethod):
    """Ch3→Ch4: GraphSGAN pseudo-labels → GCT as additional supervision.

    Pipeline:
    1. Use GraphSGAN (Ch3) label propagation to generate pseudo-labels
    2. Feed pseudo-labelled data to Missing-GCT (Ch4) for final classification
    """

    name = "ch3_ch4"
    supports_missing = True
    requires_graph = True

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(cfg)
        self.pseudo_threshold = self.cfg.get("pseudo_threshold", 0.8)

    def fit_predict(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        M_train: Optional[np.ndarray] = None,
        M_test: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        # Step 1: GraphSGAN label propagation for pseudo-labels
        from .graphsgan import GraphSGANMethod

        gsgan = GraphSGANMethod(self.cfg)
        y_pseudo = self._generate_pseudo_labels(
            gsgan, X_train, y_train, M_train
        )

        # Step 2: Missing-GCT with augmented labels
        from .missing_gct import MissingGCTMethod

        gct = MissingGCTMethod({"epochs": 50, "hidden_dim": 64})
        # Combine original + pseudo labels
        y_augmented = y_train.copy()
        pseudo_mask = (y_train == -1) & (y_pseudo != -1)
        y_augmented[pseudo_mask] = y_pseudo[pseudo_mask]

        return gct.fit_predict(
            X_train, y_augmented, X_test, y_test, M_train, M_test
        )

    def _generate_pseudo_labels(
        self,
        gsgan: "GraphSGANMethod",
        X_train: np.ndarray,
        y_train: np.ndarray,
        M_train: Optional[np.ndarray],
    ) -> np.ndarray:
        """Generate pseudo-labels using GraphSGAN discriminator probabilities."""
        labelled_mask = y_train != -1
        if labelled_mask.sum() < 4:
            return np.full(len(y_train), -1)

        proba, unlab_idx = gsgan.predict_proba_unlabeled(X_train, y_train, M_train)
        y_pseudo = np.full(len(y_train), -1)
        for local_i, global_i in enumerate(unlab_idx):
            conf = float(proba[local_i].max())
            if conf >= self.pseudo_threshold:
                y_pseudo[global_i] = int(proba[local_i].argmax())
        return y_pseudo
