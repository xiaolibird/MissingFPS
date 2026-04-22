"""Modernized FeatureGraphDataset for PyTorch 2.x.

Ported from P1-scripts/FeatureGraphDataset.py with fixes:
- Added `from functools import reduce`
- Parameterized feature smoothing ratio
- set_embeddings() method (no need for external file)
- Modern PyTorch tensor handling
"""

import random
from functools import reduce
from typing import Optional

import numpy as np
from torch import LongTensor, Tensor


class FeatureGraphDataset:
    def __init__(
        self, features: np.ndarray, label: np.ndarray, adj: dict, smooth_ratio: float = 0.5
    ):
        """Initialize dataset with optional feature smoothing.

        Args:
            features: shape (n_samples, n_features), float
            label: shape (n_samples,), int class labels
            adj: dict {node_id: [neighbor_ids]}
            smooth_ratio: Weight for self-features vs neighbor average.
                         0.5 means 50% self + 50% neighbor mean.
                         Set to 1.0 to disable smoothing.
        """
        assert len(features) == len(label)
        assert isinstance(features, np.ndarray) and isinstance(label, np.ndarray)

        self.features = features.astype(np.float32).copy()
        self.label = label.copy()
        self.n = len(features)
        self.m = int(np.max(label) + 1)
        self.k = features.shape[1]
        self.adj = adj
        self.d = 0  # embedding dim, set later
        self.embeddings: Optional[np.ndarray] = None

        # Feature smoothing: average with neighbor features
        if smooth_ratio < 1.0:
            for node, neighbors in adj.items():
                if len(neighbors) > 0:
                    adj_features = reduce(
                        lambda x, y: x + y, [self.features[nb] for nb in neighbors]
                    )
                    self.features[node] = self.features[node] * smooth_ratio + adj_features * (
                        1 - smooth_ratio
                    ) / len(neighbors)

    def set_embeddings(self, embeddings: np.ndarray):
        """Set pre-computed embeddings (e.g., from Node2Vec or LINE).

        Args:
            embeddings: shape (n_samples, embedding_dim)
        """
        assert embeddings.shape[0] == self.n
        self.embeddings = embeddings.astype(np.float32)
        self.d = embeddings.shape[1]

    def read_embeddings(self, embedding_file: str):
        """Read embeddings from LINE output file (legacy compatibility).

        Format: first line "n d", then "node_id v1 v2 ... vd" (1-indexed).
        """
        with open(embedding_file, "r") as f:
            lines = f.readlines()
            n, self.d = [int(i) for i in lines[0].split()]
            assert n == self.n
            self.embeddings = np.zeros((n, self.d), dtype=np.float32)
            for line in lines[1:]:
                parts = line.split()
                node_id = int(parts[0]) - 1  # 0-indexed
                self.embeddings[node_id] = [float(v) for v in parts[1:]]

    def setting(
        self, label_num_per_class: int, test_num: int, transductive: bool = True, censored_ids=None
    ):
        """Configure semi-supervised splits: labeled / unlabeled / test.

        Args:
            label_num_per_class: Number of labeled samples per class
            test_num: Number of test samples
            transductive: If True (default), unlabel_ids includes test nodes
                         (correct for transductive SSL — model sees test features
                         but not labels during training). If False, test nodes are
                         excluded from unlabeled pool.
            censored_ids: Optional list of censored patient indices. If provided,
                         these patients are NEVER sampled into label_ids or test_ids.
                         They always go into unlabel_ids, avoiding label noise.
        """
        if censored_ids is not None:
            censored_set = set(censored_ids)
            non_censored = [i for i in range(self.n) if i not in censored_set]

            # Test: sample only from non-censored patients
            test_num = min(test_num, len(non_censored))
            self.test_ids = random.sample(non_censored, test_num)
            remains = [i for i in non_censored if i not in set(self.test_ids)]

            # Labeled: sample only from non-censored remains
            num_of_class = [0] * self.m
            self.label_ids = []
            for i in remains:
                if num_of_class[self.label[i]] < label_num_per_class:
                    self.label_ids.append(i)
                    num_of_class[self.label[i]] += 1

            # Unlabeled: non-labeled nodes (includes censored + optionally test)
            if transductive:
                self.unlabel_ids = list(set(range(self.n)) - set(self.label_ids))
            else:
                self.unlabel_ids = list(
                    set(range(self.n)) - set(self.label_ids) - set(self.test_ids)
                )
        else:
            # Original logic: no censoring awareness
            test_num = min(test_num, self.n)
            self.test_ids = random.sample(range(self.n), test_num)
            remains = [i for i in range(self.n) if i not in set(self.test_ids)]

            num_of_class = [0] * self.m
            self.label_ids = []
            for i in remains:
                if num_of_class[self.label[i]] < label_num_per_class:
                    self.label_ids.append(i)
                    num_of_class[self.label[i]] += 1

            if transductive:
                self.unlabel_ids = list(set(range(self.n)) - set(self.label_ids))
            else:
                self.unlabel_ids = list(
                    set(range(self.n)) - set(self.label_ids) - set(self.test_ids)
                )

        self.test_num = test_num
        self.label_num = len(self.label_ids)

    def label_batch(self, batch_size: int, tensor: bool = True):
        """Sample a batch from labeled data.

        Returns:
            (ids, features, labels) — as tensors or numpy arrays
        """
        assert len(self.label_ids) >= batch_size
        ids = random.sample(self.label_ids, batch_size)
        if tensor:
            return LongTensor(ids), Tensor(self.features[ids]), LongTensor(self.label[ids])
        return ids, self.features[ids], self.label[ids]

    def unlabel_batch(self, batch_size: int, tensor: bool = True):
        """Sample a batch from unlabeled data.

        Returns:
            (ids, features)
        """
        if batch_size == -1:
            ids = self.unlabel_ids
        else:
            ids = random.sample(self.unlabel_ids, min(batch_size, len(self.unlabel_ids)))
        if tensor:
            return LongTensor(ids), Tensor(self.features[ids])
        return ids, self.features[ids]

    def test_batch(self, batch_size: int = -1, tensor: bool = True):
        """Get test data batch.

        Returns:
            (ids, features, labels)
        """
        if batch_size == -1:
            ids = self.test_ids
        else:
            ids = random.sample(self.test_ids, min(batch_size, len(self.test_ids)))
        if tensor:
            return LongTensor(ids), Tensor(self.features[ids]), LongTensor(self.label[ids])
        return ids, self.features[ids], self.label[ids]

    def adj_batch(self, batch: list, tensor: bool = True):
        """Get neighbor features for a batch of node IDs.

        Returns:
            (neighbor_ids, neighbor_features)
        """
        ids = [random.choice(self.adj[i]) for i in batch]
        if tensor:
            return LongTensor(ids), Tensor(self.features[ids])
        return ids, self.features[ids]
