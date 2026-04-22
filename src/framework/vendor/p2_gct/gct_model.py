"""Graph Convolutional Transformer (GCT) — PyTorch port.

Ported from Google Health's TF1 implementation (Choi et al., AAAI 2020).
Reference: records-research-master/graph-convolutional-transformer/graph_convolutional_transformer.py

Adapted for CRC tabular data:
- N features + 1 CLS token = N+1 tokens
- No padding mask needed (fixed-size input)
- Single-head attention
- Missing-aware: per-feature learnable [MASK] embeddings replace missing values,
  so the attention structure naturally encodes missingness patterns.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CRCFeatureEmbedder(nn.Module):
    """Embed each scalar feature into a vector, plus a learnable [CLS] token.

    Missing-aware: when missing_mask is provided, missing features use per-feature
    learnable [MASK] embeddings instead of projected values. This lets the attention
    mechanism naturally produce different graph structures based on which features
    are present vs absent — encoding missingness as structural information.

    Input:  (batch, n_features)  e.g. (batch, 17)
    Output: (batch, n_features+1, embed_dim)  e.g. (batch, 18, embed_dim)
    """

    def __init__(self, n_features: int, embed_dim: int):
        super().__init__()
        self.n_features = n_features
        self.embed_dim = embed_dim

        # Each feature gets its own linear projection from scalar to vector
        self.feature_projections = nn.ModuleList([
            nn.Linear(1, embed_dim) for _ in range(n_features)
        ])

        # Learnable [CLS] token (replaces original "visit" embedding)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

        # Per-feature [MASK] embeddings: when a feature is missing, use this
        # instead of the projected value. Per-feature so the model can distinguish
        # "CEA missing" from "diameter missing" — different clinical implications.
        self.mask_embeddings = nn.ParameterList([
            nn.Parameter(torch.randn(embed_dim) * 0.02) for _ in range(n_features)
        ])

    def forward(self, x, missing_mask=None):
        """
        Args:
            x: (batch, n_features) float tensor (imputed values at missing positions)
            missing_mask: (batch, n_features) bool tensor, True = missing.
                          If None, all features treated as present.
        Returns:
            (batch, n_features+1, embed_dim) — [CLS] is at position 0
        """
        batch_size = x.shape[0]

        feature_embeds = []
        for i in range(self.n_features):
            feat_i = x[:, i:i+1]  # (batch, 1)
            emb_i = self.feature_projections[i](feat_i)  # (batch, embed_dim)

            if missing_mask is not None:
                # Replace embedding with [MASK] where feature is missing
                mask_i = missing_mask[:, i].unsqueeze(1).float()  # (batch, 1)
                mask_emb = self.mask_embeddings[i].unsqueeze(0).expand(batch_size, -1)
                emb_i = emb_i * (1.0 - mask_i) + mask_emb * mask_i

            feature_embeds.append(emb_i)

        # Stack: (batch, n_features, embed_dim)
        features = torch.stack(feature_embeds, dim=1)

        # Prepend CLS token: (batch, 1, embed_dim)
        cls_expanded = self.cls_token.expand(batch_size, -1, -1)

        # (batch, n_features+1, embed_dim)
        return torch.cat([cls_expanded, features], dim=1)


class GraphConvolutionalTransformer(nn.Module):
    """GCT core: multi-layer self-attention with guide mask and prior injection.

    Ports the TF1 GCT class (lines 105-356 of original).

    Key differences from vanilla Transformer:
    1. Guide mask: zeros out attention between certain token pairs
    2. Prior injection: layer 0 uses prior matrix instead of Q·K attention
    3. KL regularization between consecutive layers' attention distributions
    """

    def __init__(
        self,
        embed_dim: int = 64,
        num_stack: int = 2,
        num_feedforward: int = 2,
        num_heads: int = 1,
        ffn_dropout: float = 0.1,
        use_guide: bool = True,
        use_prior: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_stack = num_stack
        self.num_heads = num_heads
        self.ffn_dropout = ffn_dropout
        self.use_guide = use_guide
        self.use_prior = use_prior

        # Per-layer Q, K, V projections
        self.Q = nn.ModuleList([
            nn.Linear(embed_dim, embed_dim * num_heads, bias=False)
            for _ in range(num_stack)
        ])
        self.K = nn.ModuleList([
            nn.Linear(embed_dim, embed_dim * num_heads, bias=False)
            for _ in range(num_stack)
        ])
        self.V = nn.ModuleList([
            nn.Linear(embed_dim, embed_dim * num_heads, bias=False)
            for _ in range(num_stack)
        ])

        # Learnable prior blending weight for layer 0 (sigmoid -> [0,1])
        # Initialized so that sigmoid(0) = 0.5 → equal blend of prior and learned
        if use_prior:
            self.prior_mix_logit = nn.Parameter(torch.tensor(0.0))

        # Feedforward networks per layer
        self.ffn = nn.ModuleList()
        for _ in range(num_stack):
            layers = []
            for j in range(num_feedforward - 1):
                layers.append(nn.Linear(embed_dim, embed_dim))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(ffn_dropout))
            layers.append(nn.Linear(embed_dim, embed_dim))
            layers.append(nn.Dropout(ffn_dropout))
            self.ffn.append(nn.Sequential(*layers))

        # Layer norms (2 per stack: post-attention, post-ffn)
        self.ln_attn = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(num_stack)])
        self.ln_ffn = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(num_stack)])

    def _compute_attention(self, features, layer_idx, guide):
        """Compute scaled dot-product attention with optional guide mask.

        Args:
            features: (batch, seq_len, embed_dim)
            layer_idx: which transformer layer
            guide: (seq_len, seq_len) or None — 1 where attention is allowed, 0 where blocked

        Returns:
            attention: (batch, seq_len, seq_len) — normalized attention weights
        """
        batch_size, seq_len, _ = features.shape

        # Q, K projections  (single head: num_heads=1)
        q = self.Q[layer_idx](features)  # (batch, seq, embed_dim)
        k = self.K[layer_idx](features)  # (batch, seq, embed_dim)

        # Scaled dot-product: (batch, seq, seq)
        scale = math.sqrt(self.embed_dim)
        attn_logits = torch.bmm(q, k.transpose(1, 2)) / scale

        # Apply guide mask: set blocked positions to -inf
        if self.use_guide and guide is not None:
            # guide is (seq, seq), expand to (1, seq, seq)
            inf_mask = (guide == 0).float() * 1e9
            attn_logits = attn_logits - inf_mask.unsqueeze(0)

        attention = F.softmax(attn_logits, dim=-1)
        return attention

    def forward(self, features, guide=None, prior=None, training=False):
        """Forward pass through all GCT layers.

        Args:
            features: (batch, seq_len, embed_dim)
            guide: (seq_len, seq_len) — guide matrix (1=allowed, 0=blocked)
            prior: (seq_len, seq_len) — prior attention matrix (row-normalized)
            training: whether in training mode (affects dropout)

        Returns:
            hidden: (batch, seq_len, embed_dim) — final hidden states
            attentions: list of (batch, seq_len, seq_len) attention matrices per layer
        """
        attentions = []

        for i in range(self.num_stack):
            # Prior blending: layer 0 blends prior with learned attention
            # (instead of replacing learned attention entirely)
            if self.use_prior and i == 0 and prior is not None:
                learned_attn = self._compute_attention(features, i, guide)
                alpha = torch.sigmoid(self.prior_mix_logit)
                prior_attn = prior.unsqueeze(0).expand(features.shape[0], -1, -1)
                attention = alpha * prior_attn + (1.0 - alpha) * learned_attn
            else:
                attention = self._compute_attention(features, i, guide)

            attentions.append(attention)

            # Value projection + attention-weighted sum
            v = self.V[i](features)  # (batch, seq, embed_dim)
            post_attention = torch.bmm(attention, v)  # (batch, seq, embed_dim)

            # Residual + LayerNorm
            features = self.ln_attn[i](post_attention + features)

            # FFN + Residual + LayerNorm
            post_ffn = self.ffn[i](features)
            features = self.ln_ffn[i](post_ffn + features)

        return features, attentions


class GCTClassifier(nn.Module):
    """Complete GCT classifier: Embedder -> GCT -> CLS -> binary logit.

    Args:
        n_features: number of input features (e.g. 8 for CRC Route B)
        embed_dim: embedding dimension
        num_stack: number of transformer layers
        num_feedforward: number of FF layers per transformer block
        ffn_dropout: dropout rate in FFN
        use_guide: whether to use guide matrix
        use_prior: whether to use prior matrix
    """

    def __init__(
        self,
        n_features: int = 8,
        embed_dim: int = 64,
        num_stack: int = 2,
        num_feedforward: int = 2,
        ffn_dropout: float = 0.1,
        use_guide: bool = True,
        use_prior: bool = True,
    ):
        super().__init__()
        self.embedder = CRCFeatureEmbedder(n_features, embed_dim)
        self.gct = GraphConvolutionalTransformer(
            embed_dim=embed_dim,
            num_stack=num_stack,
            num_feedforward=num_feedforward,
            num_heads=1,
            ffn_dropout=ffn_dropout,
            use_guide=use_guide,
            use_prior=use_prior,
        )
        self.classifier = nn.Linear(embed_dim, 1)

    def forward(self, x, guide=None, prior=None, training=False, missing_mask=None,
                return_embeddings=False):
        """
        Args:
            x: (batch, n_features) raw feature values
            guide: (n_tokens, n_tokens) guide matrix
            prior: (n_tokens, n_tokens) prior matrix
            training: bool
            missing_mask: (batch, n_features) bool tensor, True = missing
            return_embeddings: if True, also return CLS hidden representation

        Returns:
            logit: (batch,) — raw logit for binary classification
            attentions: list of attention matrices
            (optional) cls_hidden: (batch, embed_dim) — CLS representation before classifier
        """
        # Embed features + CLS token (missing features get [MASK] embeddings)
        embeddings = self.embedder(x, missing_mask)  # (batch, n_tokens, embed_dim)

        # GCT transformer
        hidden, attentions = self.gct(embeddings, guide, prior, training)

        # CLS token output -> classification
        cls_hidden = hidden[:, 0, :]  # (batch, embed_dim)
        logit = self.classifier(cls_hidden).squeeze(-1)  # (batch,)

        if return_embeddings:
            return logit, attentions, cls_hidden

        return logit, attentions


def compute_kl_regularization(attentions):
    """KL divergence regularization between consecutive layers' attention.

    Ports original TF code lines 746-758:
        KL(attn[i-1] || attn[i]) for i in 1..num_stack-1

    Args:
        attentions: list of (batch, seq, seq) attention matrices

    Returns:
        kl_loss: scalar tensor
    """
    if len(attentions) < 2:
        return torch.tensor(0.0, device=attentions[0].device)

    kl_terms = []
    for i in range(1, len(attentions)):
        p = attentions[i - 1] + 1e-12
        q = attentions[i] + 1e-12
        # KL(P || Q) = sum(P * log(P/Q))
        kl = p * (torch.log(p) - torch.log(q))
        kl = kl.sum(dim=-1).mean()  # sum over last dim, mean over batch+seq
        kl_terms.append(kl)

    return torch.stack(kl_terms).mean()
