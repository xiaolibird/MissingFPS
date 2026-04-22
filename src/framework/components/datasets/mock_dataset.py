"""
components/datasets/mock_dataset.py — Mock Dataset for Framework Smoke Testing
==============================================================================
Generates synthetic data in the correct Batch format.
Use this to verify that the framework pipeline runs end-to-end without
requiring real patient data.

Registration key: "mock"

Usage:
    from framework.pipeline import PipelineBuilder
    result = (
        PipelineBuilder.default()
        .with_dataset("mock")
        .with_model("gcn")
        .with_metrics("auroc", "accuracy")
        .with_output("runs/test", run_name="smoke_test")
        .run()
    )
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from framework.components.base import BaseDataset
from framework.core.config import ExperimentConfig
from framework.core.data import Batch
from framework.core.registry import REGISTRY


@REGISTRY.dataset("mock")
class MockDataset(BaseDataset):
    """Generates synthetic classification data and builds a k-NN graph in-line."""

    def load(self, cfg: ExperimentConfig, rep: int = 0) -> Batch:
        seed = cfg.seed + rep
        rng = np.random.RandomState(seed)

        n_samples = 300
        n_features = 20

        # ── Synthetic features + labels ───────────────────────────────────────
        X, y = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=10,
            n_redundant=5,
            random_state=seed,
        )
        X = X.astype(np.float32)
        y = y.astype(np.int64)

        # ── Inject optional missingness ───────────────────────────────────────
        mr = cfg.data.missing_rate
        missing_mask = None
        if mr > 0:
            missing_mask = rng.rand(*X.shape) < mr
            X[missing_mask] = np.nan

        # ── Build graph (use the registered builder) ─────────────────────────
        builder = REGISTRY.builder.build(cfg.graph.builder_type)
        graph = builder.build(X, cfg, missing_mask=missing_mask)

        # ── Splits ───────────────────────────────────────────────────────────
        idx = np.arange(n_samples)
        train_idx, tmp_idx = train_test_split(
            idx, test_size=0.4, random_state=seed, stratify=y
        )
        val_idx, test_idx = train_test_split(
            tmp_idx, test_size=0.5, random_state=seed, stratify=y[tmp_idx]
        )

        # Semi-supervised: randomly mask some labels
        lr = cfg.data.label_rate
        n_labelled = max(4, int(len(train_idx) * lr))
        labelled_train = rng.choice(train_idx, size=n_labelled, replace=False)

        label_mask = np.zeros(n_samples, dtype=bool)
        label_mask[labelled_train] = True

        train_mask = np.zeros(n_samples, dtype=bool)
        train_mask[labelled_train] = True  # only labelled nodes train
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
            meta={"dataset": "mock", "rep": rep, "seed": seed},
        )
