"""
engine/attention_viz.py — Attention Weight Visualization
=========================================================
Visualizes per-node multi-head attention weights produced by GAT-style
(and GCT-style) models.  Given a ``ModelOutput`` that carries attention
matrices in ``output.aux["attn_weights"]``, this module produces:

1. **Node attention heatmap** — average attention weight received by each
   node across all heads (top-N most/least attended nodes highlighted).
2. **Head correlation matrix** — cosine similarity between heads to detect
   redundant heads.
3. **Attention distribution** — histogram of normalized attention entropy
   per node.

Usage
-----
>>> from framework.engine.attention_viz import AttentionVisualizer
>>> viz = AttentionVisualizer(model, batch, output)
>>> viz.save(output_dir="runs/attention", figure_format="pdf")
"""

from __future__ import annotations

import os
from typing import Any, List, Optional

import numpy as np


class AttentionVisualizer:
    """Extracts and visualizes attention weights from a model's output.

    Parameters
    ----------
    model : any
        The trained model (used only for metadata).
    batch : Batch
        The data batch forwarded through the model.
    output : ModelOutput
        Must have ``output.aux["attn_weights"]``: a numpy/tensor array of
        shape ``(N, N, H)`` or ``(E, H)`` (edge-indexed sparse attention).
    top_k : int
        Number of most/least attended nodes shown in the heatmap annotation.
    """

    def __init__(
        self,
        model: Any,
        batch: Any,
        output: Any,
        top_k: int = 10,
    ) -> None:
        self.model = model
        self.batch = batch
        self.output = output
        self.top_k = top_k
        self._attn: Optional[np.ndarray] = self._extract_attention()

    # ── Extraction ────────────────────────────────────────────────────────────

    def _extract_attention(self) -> Optional[np.ndarray]:
        """Pull ``attn_weights`` from output.aux into a float32 numpy array."""
        if self.output is None or not hasattr(self.output, "aux"):
            return None
        attn = self.output.aux.get("attn_weights")
        if attn is None:
            return None
        try:
            import torch

            if isinstance(attn, torch.Tensor):
                attn = attn.detach().cpu().numpy()
        except ImportError:
            pass
        return np.asarray(attn, dtype=np.float32)

    # ── Public ────────────────────────────────────────────────────────────────

    def node_attention_scores(self) -> Optional[np.ndarray]:
        """Return per-node mean attention score averaged across all heads.

        Shape: (N,) if available else None.
        For dense ``(N, N, H)`` attention: mean over receiver axis and heads.
        For sparse ``(E, H)`` attention: aggregate per destination node.
        """
        if self._attn is None:
            return None
        attn = self._attn
        if attn.ndim == 3:
            # (N, N, H) — mean over source (axis 0) and heads (axis 2)
            return attn.mean(axis=(0, 2))
        if attn.ndim == 2:
            # (E, H) — we need edge_index to aggregate; return head mean only
            return attn.mean(axis=1)
        return None

    def head_similarity_matrix(self) -> Optional[np.ndarray]:
        """Return pairwise cosine similarity between attention heads.

        Shape: (H, H).  Requires ``(N, N, H)`` or ``(E, H)`` attention.
        """
        if self._attn is None or self._attn.ndim < 2:
            return None
        attn = self._attn
        # Reshape to (H, -1)
        if attn.ndim == 3:
            H = attn.shape[2]
            heads = attn.reshape(-1, H).T  # (H, N*N)
        else:
            heads = attn.T  # (H, E)

        # Cosine similarity
        norms = np.linalg.norm(heads, axis=1, keepdims=True) + 1e-8
        heads_norm = heads / norms
        sim: np.ndarray = heads_norm @ heads_norm.T
        return sim

    def save(
        self,
        output_dir: str,
        figure_format: str = "pdf",
        node_labels: Optional[List[str]] = None,
    ) -> None:
        """Produce and save all attention visualizations to *output_dir*."""
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            return  # graceful no-op if matplotlib not installed

        os.makedirs(output_dir, exist_ok=True)
        scores = self.node_attention_scores()
        sim = self.head_similarity_matrix()

        n_plots = (scores is not None) + (sim is not None) + (self._attn is not None)
        if n_plots == 0:
            return

        fig, axes = plt.subplots(
            1, max(n_plots, 1), figsize=(5 * max(n_plots, 1), 4.5)
        )
        if n_plots == 1:
            axes = [axes]

        plot_idx = 0

        # ── 1. Node attention bar chart ───────────────────────────────────────
        if scores is not None:
            ax = axes[plot_idx]
            plot_idx += 1
            n = len(scores)
            top_k = min(self.top_k, n)
            top_idx = np.argsort(scores)[-top_k:][::-1]
            top_scores = scores[top_idx]
            labels = (
                [node_labels[i] for i in top_idx]
                if node_labels
                else [f"Node {i}" for i in top_idx]
            )
            ax.barh(range(top_k), top_scores[::-1], color="#2196F3", alpha=0.8)
            ax.set_yticks(range(top_k))
            ax.set_yticklabels(labels[::-1], fontsize=7)
            ax.set_xlabel("Mean Attention Score")
            ax.set_title(f"Top-{top_k} Most Attended Nodes")
            ax.grid(alpha=0.3, axis="x")

        # ── 2. Head similarity heatmap ────────────────────────────────────────
        if sim is not None:
            ax = axes[plot_idx]
            plot_idx += 1
            try:
                import seaborn as sns

                sns.heatmap(
                    sim,
                    ax=ax,
                    vmin=0,
                    vmax=1,
                    cmap="Blues",
                    annot=(sim.shape[0] <= 12),
                    fmt=".2f",
                    square=True,
                )
            except ImportError:
                im = ax.imshow(sim, vmin=0, vmax=1, cmap="Blues")
                plt.colorbar(im, ax=ax)
            ax.set_title("Head Similarity Matrix")
            ax.set_xlabel("Head index")
            ax.set_ylabel("Head index")

        # ── 3. Attention entropy distribution ─────────────────────────────────
        if self._attn is not None:
            ax = axes[plot_idx]
            attn = self._attn
            if attn.ndim == 3:
                # Per-node entropy averaged over heads
                dist = attn.mean(axis=2)  # (N, N)
                dist = np.clip(dist, 1e-9, 1.0)
                dist /= dist.sum(axis=1, keepdims=True)
                entropy = -(dist * np.log(dist + 1e-9)).sum(axis=1)
                ax.hist(entropy, bins=30, color="#9C27B0", alpha=0.7, edgecolor="white")
                ax.set_xlabel("Attention Entropy (nats)")
                ax.set_ylabel("Number of nodes")
                ax.set_title("Node Attention Entropy Distribution")
                ax.grid(alpha=0.3, axis="y")

        plt.tight_layout()
        fig_path = os.path.join(output_dir, f"attention_viz.{figure_format}")
        fig.savefig(fig_path, bbox_inches="tight")
        plt.close(fig)
