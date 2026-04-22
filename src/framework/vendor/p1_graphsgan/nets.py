"""Modernized Generator and Discriminator for PyTorch 2.x.

Ported from P1-scripts/Nets.py with changes:
- nn.init.xavier_uniform_() (with underscore)
- Removed Variable() wrapping — direct tensor ops
- torch.tanh() replaces F.tanh()
- Configurable hidden_sizes for matching original code capacity
"""

from typing import List, Optional

import torch
from torch import nn
from torch.nn import functional as F

from .functional import LinearWeightNorm


class Discriminator(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int = 2,
        noise_input: float = 0.05,
        noise_hidden: float = 0.5,
        hidden_sizes: Optional[List[int]] = None,
    ):
        """Multi-layer discriminator with weight normalization and noise injection.

        Args:
            input_dim: Feature dim + embedding dim
            output_dim: Number of real classes (M). Output is M classes
                       (fake class is implicit via log_sum_exp).
            noise_input: Std of Gaussian noise added to input during training.
            noise_hidden: Std of Gaussian noise added to hidden layers during training.
            hidden_sizes: List of hidden layer sizes.
                None → [100, 100, 50, 50, 50] (our default).
                Original paper: [500, 500, 250, 250, 250].
        """
        super().__init__()
        self.input_dim = input_dim
        self.noise_input = noise_input
        self.noise_hidden = noise_hidden

        if hidden_sizes is None:
            hidden_sizes = [100, 100, 50, 50, 50]

        sizes = [input_dim] + list(hidden_sizes)
        self.layers = nn.ModuleList(
            [LinearWeightNorm(sizes[i], sizes[i + 1]) for i in range(len(sizes) - 1)]
        )
        self.final = LinearWeightNorm(hidden_sizes[-1], output_dim, weight_scale=1)

    def forward(self, x, feature=False, cuda=False, first=False):
        x = x.view(-1, self.input_dim)
        if self.training and self.noise_input > 0:
            noise = torch.randn_like(x) * self.noise_input
            x = x + noise.detach()

        if first:
            return self.layers[0](x)

        for layer in self.layers:
            x_f = F.elu(layer(x))
            if self.training and self.noise_hidden > 0:
                noise = torch.randn_like(x_f) * self.noise_hidden
                x = x_f + noise.detach()
            else:
                x = x_f

        if feature:
            return x_f, self.final(x)
        return self.final(x)


class Generator(nn.Module):
    def __init__(
        self,
        z_dim: int,
        output_dim: int,
        feature_dim: Optional[int] = None,
        hidden_sizes: Optional[List[int]] = None,
    ):
        """3-layer generator with batch normalization.

        Args:
            z_dim: Latent noise dimension
            output_dim: Feature dim + embedding dim
            feature_dim: Number of leading output dimensions that represent
                patient features (in [0, 1]).  If provided, these dimensions
                use sigmoid activation while the remaining (embedding)
                dimensions use tanh.  If None, tanh is applied to the entire
                output (legacy behaviour).
            hidden_sizes: List of 2 hidden layer sizes.
                None → [100, 100] (our default).
                Original paper: [500, 500].
        """
        super().__init__()
        self.z_dim = z_dim
        self.feature_dim = feature_dim

        if hidden_sizes is None:
            hidden_sizes = [100, 100]
        assert (
            len(hidden_sizes) == 2
        ), f"Generator requires exactly 2 hidden sizes, got {len(hidden_sizes)}"
        h1, h2 = hidden_sizes

        self.fc1 = nn.Linear(z_dim, h1, bias=False)
        self.bn1 = nn.BatchNorm1d(h1, affine=True, eps=1e-6, momentum=0.1)
        self.fc2 = nn.Linear(h1, h2, bias=False)
        self.bn2 = nn.BatchNorm1d(h2, affine=True, eps=1e-6, momentum=0.1)
        self.fc3 = LinearWeightNorm(h2, output_dim, weight_scale=1)
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)

    def forward(self, batch_size, cuda=False, seed=-1):
        x = torch.randn(batch_size, self.z_dim)
        if cuda:
            x = x.cuda()
        if not self.training:
            x = x.detach()
        x = F.elu(self.bn1(self.fc1(x)))
        x = F.elu(self.bn2(self.fc2(x)))
        x = self.fc3(x)
        if self.feature_dim is not None and self.feature_dim < x.size(1):
            # Split activation: sigmoid [0,1] for features, tanh [-1,1] for embeddings
            feat = torch.sigmoid(x[:, : self.feature_dim])
            emb = torch.tanh(x[:, self.feature_dim :])
            x = torch.cat([feat, emb], dim=1)
        else:
            x = torch.tanh(x)
        return x
