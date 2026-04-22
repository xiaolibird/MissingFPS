"""
viz/pareto.py — Fig 5-6: Efficiency-Performance Pareto Frontier
================================================================
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np

from .mdpi_style import (
    FS_SMALL,
    MDPI_DPI,
    MDPI_WIDTH,
)
from .mdpi_style import (
    apply_mdpi_style as _apply_thesis_style,
)


def plot_pareto_frontier(
    method_stats: Dict[str, Dict[str, float]],
    output_dir: Optional[Path] = None,
) -> Path:
    """Fig 5-6: Efficiency-Performance Pareto Frontier (bubble plot).

    Bubble size encodes peak memory (MB). Three dimensions in one figure:
    AUC (y) vs Runtime (x) vs Memory (bubble size).

    Parameters
    ----------
    method_stats : Dict[method_name, {"mean_auc": float, "mean_runtime_sec": float}]
        Mean AUC and mean runtime per method (averaged over all conditions).
        Optionally include "peak_memory_mb" per method for bubble sizing.
    output_dir : Path

    Returns
    -------
    Path to PDF.
    """
    import matplotlib.pyplot as plt

    _apply_thesis_style(plt)
    output_dir = Path(output_dir or "results/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    if not method_stats:
        fig, ax = plt.subplots(figsize=(MDPI_WIDTH, 4.0))
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        fig_path = output_dir / "Figure6_pareto"
        plt.close(fig)
        return fig_path.with_suffix(".pdf")

    methods = list(method_stats.keys())
    aucs = np.array([method_stats[m].get("mean_auc", 0.5) for m in methods])
    runtimes = np.array([method_stats[m].get("mean_runtime_sec", 1.0) for m in methods])
    memories = np.array([method_stats[m].get("peak_memory_mb", _DEFAULT_MEMORY.get(m, 2.0))
                         for m in methods])

    # Normalise runtimes to log scale
    log_runtimes = np.log10(np.clip(runtimes, 0.01, None))

    # Bubble sizes: scale memory to point area [40, 600]
    mem_min, mem_max = memories.min(), memories.max()
    if mem_max > mem_min:
        bubble_sizes = 40 + 560 * (memories - mem_min) / (mem_max - mem_min)
    else:
        bubble_sizes = np.full_like(memories, 150.0)

    # Find Pareto-optimal methods (high AUC, low runtime)
    pareto_mask = _is_pareto_optimal(aucs, -log_runtimes)

    fig, ax = plt.subplots(figsize=(MDPI_WIDTH, 4.5))

    # Plot all methods as bubbles
    from viz.curves import _METHOD_COLORS, _METHOD_DISPLAY_NAMES
    for i, method in enumerate(methods):
        color = _METHOD_COLORS.get(method, "#607D8B")
        edge = "black" if pareto_mask[i] else "#666666"
        lw = 1.5 if pareto_mask[i] else 0.5
        ax.scatter(log_runtimes[i], aucs[i], c=color, s=bubble_sizes[i],
                   marker="o", zorder=5, edgecolors=edge, linewidths=lw,
                   alpha=0.85)
        ax.annotate(
            _METHOD_DISPLAY_NAMES.get(method, method),
            (log_runtimes[i], aucs[i]),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=FS_SMALL,
            color=color,
        )

    # Draw Pareto frontier
    pareto_idx = np.where(pareto_mask)[0]
    if len(pareto_idx) > 1:
        pareto_sorted = pareto_idx[np.argsort(log_runtimes[pareto_idx])]
        ax.step(
            log_runtimes[pareto_sorted],
            aucs[pareto_sorted],
            where="post",
            color="#F44336",
            linewidth=2,
            linestyle="--",
            label="Pareto frontier",
            zorder=4,
        )

    # Memory size legend (3 reference bubbles)
    mem_refs = [2, 30, 90]
    for mem_val in mem_refs:
        if mem_max > mem_min:
            sz = 40 + 560 * (mem_val - mem_min) / (mem_max - mem_min)
        else:
            sz = 150.0
        ax.scatter([], [], c="white", edgecolors="gray", s=max(sz, 30),
                   linewidths=0.8, label=f"{mem_val} MB")

    ax.set_xlabel("log$_{10}$(Runtime [sec])")
    ax.set_ylabel("Mean AUROC")

    ax.grid(True, alpha=0.3)

    ax.legend(fontsize=FS_SMALL, framealpha=0.9,
              title="Bubble = peak memory", title_fontsize=FS_SMALL,
              loc="upper left", ncol=1)

    plt.tight_layout()

    fig_path = output_dir / "Figure6_pareto"
    fig.savefig(str(fig_path) + ".pdf", dpi=MDPI_DPI, bbox_inches="tight")
    plt.close(fig)
    return fig_path.with_suffix(".pdf")


# Profiling data (eicu_04, epochs=5) for default bubble sizes
_DEFAULT_MEMORY = {
    "mean_lr": 1.0, "mean_xgb": 1.5,
    "mice_xgb": 3.0, "missforest_xgb": 14.7,
    "knn_imp_xgb": 2.5, "gain_xgb": 8.0,
    "softimpute_xgb": 2.0, "dae_xgb": 6.0,
    "grape": 95.6, "feat_prop": 11.4,
    "graphsgan": 55.3, "ch4_ch3": 34.5, "ch3_ch4": 25.0,
    "gin": 12.0, "gcnii": 15.0, "appnp": 10.0, "h2gcn": 13.0,
    "xgb_native": 1.2, "ft_transformer": 18.0,
}


def _is_pareto_optimal(aucs: np.ndarray, efficiencies: np.ndarray) -> np.ndarray:
    """Identify Pareto-optimal points (higher AUC and higher efficiency is better)."""
    n = len(aucs)
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            # j dominates i if j is better in both objectives
            if aucs[j] >= aucs[i] and efficiencies[j] >= efficiencies[i]:
                if aucs[j] > aucs[i] or efficiencies[j] > efficiencies[i]:
                    is_pareto[i] = False
                    break
    return is_pareto
