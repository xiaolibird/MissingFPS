"""
components/datasets/crc_dataset.py — SAHZU CRC Dataset Adapter
==============================================================
Wraps the P1/P2 ``CRCLoader`` as a ``BaseDataset`` registered under
``"crc"`` for use in the MF framework pipeline.

Registration key: ``"crc"``

Environment requirements
------------------------
Same as ``kidney_dataset.py`` (P1 root on sys.path or ``P1_ROOT`` env var).
Falls back to a synthetic 1,800-patient CRC profile (34 % 5-yr mortality)
when P1 is not available.
"""

from __future__ import annotations

import os
import sys
from typing import List, Optional, Tuple

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from framework.components.base import BaseDataset
from framework.core.config import ExperimentConfig
from framework.core.data import Batch
from framework.core.registry import REGISTRY

_DEFAULT_P1_ROOT = os.environ.get("P1_ROOT", "")


def _try_load_crc(
    cfg: ExperimentConfig,
) -> Optional[Tuple[np.ndarray, np.ndarray, List[str]]]:
    """Try to import P1's CRCLoader and load the real dataset."""
    p1_root = cfg.data.dataset_path or _DEFAULT_P1_ROOT
    if p1_root not in sys.path:
        sys.path.insert(0, p1_root)
    try:
        from pipeline.data_loader import CRCLoader  # type: ignore[import]

        loader = CRCLoader()
        X, y, feat_names = loader.load(
            label_scheme=cfg.data.label_scheme or "binary_5yr",
            feature_route=cfg.data.feature_route,
        )
        return X, y, feat_names
    except Exception:
        return None


def _crc_fallback(
    cfg: ExperimentConfig, seed: int
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Synthetic 1800-patient CRC-profile dataset when P1 is unavailable."""
    from sklearn.datasets import make_classification

    rng = np.random.RandomState(seed)
    X, y = make_classification(
        n_samples=1800,
        n_features=34,
        n_informative=16,
        n_redundant=6,
        weights=[0.66, 0.34],  # ~34 % 5-yr mortality (CRC profile)
        flip_y=0.03,
        random_state=seed,
    )
    # Introduce realistic moderate missingness (~15 %)
    mask = rng.rand(*X.shape) < 0.15
    X[mask] = np.nan
    feat_names = [f"feature_{i}" for i in range(X.shape[1])]
    return X.astype(np.float32), y.astype(np.int64), feat_names


@REGISTRY.dataset("crc")
class CRCDataset(BaseDataset):
    """SAHZU Colorectal Cancer (CRC) Dataset.

    Attempts to load the real P1 dataset; falls back to a synthetic
    1800-patient CRC-profile dataset if P1 is not on ``sys.path``.
    """

    def load(self, cfg: ExperimentConfig, rep: int = 0) -> Batch:
        seed = cfg.seed + rep
        rng = np.random.RandomState(seed)

        # ── Load raw data ─────────────────────────────────────────────────────
        result = _try_load_crc(cfg)
        if result is not None:
            X_full, y, feat_names = result
        else:
            X_full, y, feat_names = _crc_fallback(cfg, seed)

        n_samples = len(y)

        # ── Inject missing ────────────────────────────────────────────────────
        mr = cfg.data.missing_rate
        if mr > 0:
            extra_mask = rng.rand(*X_full.shape) < mr
            X_full[extra_mask] = np.nan

        missing_mask = np.isnan(X_full)

        # ── Build graph ───────────────────────────────────────────────────────
        builder = REGISTRY.builder.build(cfg.graph.builder_type)
        graph = builder.build(X_full, cfg, missing_mask=missing_mask)

        # ── Train / Val / Test splits ─────────────────────────────────────────
        idx = np.arange(n_samples)
        tr_ratio = cfg.data.split_ratios.get("train", 0.6)
        val_ratio = cfg.data.split_ratios.get("val", 0.2)
        train_idx, tmp_idx = train_test_split(
            idx,
            test_size=1.0 - tr_ratio,
            random_state=seed,
            stratify=y,
        )
        test_size_rel = 1.0 - val_ratio / (1.0 - tr_ratio)
        val_idx, test_idx = train_test_split(
            tmp_idx,
            test_size=test_size_rel,
            random_state=seed,
            stratify=y[tmp_idx],
        )

        # ── Label masking ─────────────────────────────────────────────────────
        lr = cfg.data.label_rate
        n_labelled = max(4, int(len(train_idx) * lr))
        labelled_train = rng.choice(train_idx, size=n_labelled, replace=False)

        label_mask = np.zeros(n_samples, dtype=bool)
        label_mask[labelled_train] = True
        train_mask = label_mask.copy()
        val_mask = np.zeros(n_samples, dtype=bool)
        val_mask[val_idx] = True
        test_mask = np.zeros(n_samples, dtype=bool)
        test_mask[test_idx] = True

        return Batch(
            graph=graph,
            labels=torch.LongTensor(y),
            label_mask=torch.BoolTensor(label_mask),
            train_mask=torch.BoolTensor(train_mask),
            val_mask=torch.BoolTensor(val_mask),
            test_mask=torch.BoolTensor(test_mask),
            missing_rate=mr,
            label_rate=lr,
            meta={
                "dataset": "crc",
                "rep": rep,
                "seed": seed,
                "feature_names": feat_names,
                "n_features": len(feat_names),
            },
        )
