"""Modernized FeatureGraphDataset for PyTorch 2.x.

Copied from P1 for P2 independence. See P1/src/dataset.py for full docs.
"""

import random
from functools import reduce

import numpy as np
from torch import LongTensor, Tensor


class FeatureGraphDataset:
    def __init__(self, features: np.ndarray, label: np.ndarray, adj: dict,
                 smooth_ratio: float = 0.5):
        assert len(features) == len(label)
        assert isinstance(features, np.ndarray) and isinstance(label, np.ndarray)

        self.features = features.astype(np.float32).copy()
        self.label = label.copy()
        self.n = len(features)
        self.m = int(np.max(label) + 1)
        self.k = features.shape[1]
        self.adj = adj
        self.d = 0
        self.embeddings = None

        if smooth_ratio < 1.0:
            for node, neighbors in adj.items():
                if len(neighbors) > 0:
                    adj_features = reduce(
                        lambda x, y: x + y,
                        [self.features[nb] for nb in neighbors]
                    )
                    self.features[node] = (
                        self.features[node] * smooth_ratio +
                        adj_features * (1 - smooth_ratio) / len(neighbors)
                    )

    def set_embeddings(self, embeddings: np.ndarray):
        assert embeddings.shape[0] == self.n
        self.embeddings = embeddings.astype(np.float32)
        self.d = embeddings.shape[1]

    def setting(self, label_num_per_class: int, test_num: int,
                transductive: bool = True, censored_ids=None):
        if censored_ids is not None:
            censored_set = set(censored_ids)
            non_censored = [i for i in range(self.n) if i not in censored_set]

            test_num = min(test_num, len(non_censored))
            self.test_ids = random.sample(non_censored, test_num)
            remains = [i for i in non_censored if i not in set(self.test_ids)]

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
        else:
            test_num = min(test_num, self.n)
            self.test_ids = random.sample(range(self.n), test_num)
            remains = set(range(self.n)) - set(self.test_ids)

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
        assert len(self.label_ids) >= batch_size
        ids = random.sample(self.label_ids, batch_size)
        if tensor:
            return LongTensor(ids), Tensor(self.features[ids]), LongTensor(self.label[ids])
        return ids, self.features[ids], self.label[ids]

    def unlabel_batch(self, batch_size: int, tensor: bool = True):
        if batch_size == -1:
            ids = self.unlabel_ids
        else:
            ids = random.sample(self.unlabel_ids, min(batch_size, len(self.unlabel_ids)))
        if tensor:
            return LongTensor(ids), Tensor(self.features[ids])
        return ids, self.features[ids]

    def test_batch(self, batch_size: int = -1, tensor: bool = True):
        if batch_size == -1:
            ids = self.test_ids
        else:
            ids = random.sample(self.test_ids, min(batch_size, len(self.test_ids)))
        if tensor:
            return LongTensor(ids), Tensor(self.features[ids]), LongTensor(self.label[ids])
        return ids, self.features[ids], self.label[ids]

    def adj_batch(self, batch: list, tensor: bool = True):
        ids = [random.choice(self.adj[i]) for i in batch]
        if tensor:
            return LongTensor(ids), Tensor(self.features[ids])
        return ids, self.features[ids]
