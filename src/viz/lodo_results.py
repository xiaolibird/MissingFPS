"""
viz/lodo_results.py — Fig 5-8/5-9: LODO-CV Results
====================================================
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from .mdpi_style import (
    FS_LABEL,
    FS_SMALL,
    FS_TICK,
    FS_TINY,
    MDPI_DPI,
    MDPI_WIDTH,
)
from .mdpi_style import (
    apply_mdpi_style as _apply_thesis_style,
)

_STRATEGY_COLORS = {
    "random": "#9E9E9E",
    "always_grape": "#4CAF50",
    "always_mice_xgb": "#2196F3",
    "always_missforest_xgb": "#00BCD4",
    "always_gain_xgb": "#8BC34A",
    "always_knn_imp_xgb": "#1565C0",
    "always_ch4_ch3": "#FF9800",
    "decision_tree": "#9C27B0",
    "static_knn": "#78909C",
    "phenograph_knn": "#E91E63",
    "static_knn_aug": "#FF5722",
    "dynamic_v1_knn": "#795548",
    "dynamic_v2_knn": "#3F51B5",
    "landscape_knn": "#E91E63",
    "dynamic_learned_knn": "#D32F2F",
    "oracle": "#607D8B",
}

_STRATEGY_LABELS = {
    "random": "Random",
    "always_grape": "Always-GRAPE",
    "always_mice_xgb": "Always-MICE+XGB",
    "always_missforest_xgb": "Always-MissForest",
    "always_gain_xgb": "Always-GAIN",
    "always_knn_imp_xgb": "Always-KNN-Imp",
    "always_ch4_ch3": "Always-Combined-B",
    "decision_tree": "DTree",
    "static_knn": "Static-kNN",
    "dynamic_v1_knn": "Dynamic-v1",
    "dynamic_v2_knn": "Dynamic-v2",
    "landscape_knn": "Landscape-kNN\n(+sweep)",
    "phenograph_knn": "Phenograph-kNN",
    "static_knn_aug": "Static-kNN-Aug",
    "dynamic_learned_knn": "Dynamic-Learned\nkNN (Ours)",
    "oracle": "Oracle",
}

# Strategies to show in LODO figures (fig 5-8/5-9)
LODO_FIGURE_STRATEGIES = [
    "random",
    "always_missforest_xgb",
    "always_gain_xgb",
    "always_mice_xgb",
    "decision_tree",
    "dynamic_learned_knn",
    "oracle",
]

# Strategies to show in LOBDO figures (fig 5-7)
LOBDO_FIGURE_STRATEGIES = [
    "random",
    "always_missforest_xgb",
    "always_gain_xgb",
    "always_mice_xgb",
    "always_ch4_ch3",
    "static_knn_aug",
    "dynamic_learned_knn",
    "oracle",
]


def plot_lodo_results(
    lodo_result: "LODOResult",
    output_dir: Optional[Path] = None,
) -> Path:
    """Fig 5-8: LODO mean AUC by strategy, Fig 5-9: Per-dataset breakdown.

    Parameters
    ----------
    lodo_result : LODOResult
    output_dir : Path

    Returns
    -------
    Path to PNG (Fig 5-8).
    """
    import matplotlib.pyplot as plt

    _apply_thesis_style(plt)
    output_dir = Path(output_dir or "results/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Fig 5-8: Mean AUC bar chart ──────────────────────────────────────────
    # Filter to figure strategies (keep only those present in results)
    all_strategies = list(lodo_result.strategy_mean_auc.keys())
    strategies = [s for s in LODO_FIGURE_STRATEGIES if s in all_strategies]
    if not strategies:
        strategies = all_strategies  # fallback: show all if none match
    mean_aucs = [lodo_result.strategy_mean_auc[s] for s in strategies]
    regrets = [lodo_result.strategy_regret[s] for s in strategies]
    win_rates = [lodo_result.win_rate[s] for s in strategies]

    fig, axes = plt.subplots(1, 3, figsize=(MDPI_WIDTH, 3.6))

    colors = [_STRATEGY_COLORS.get(s, "#607D8B") for s in strategies]
    labels = [_STRATEGY_LABELS.get(s, s) for s in strategies]

    def _bar_panel(ax, values, ylabel, title, fmt=".3f", ylim=None):
        bars = ax.bar(range(len(strategies)), values, color=colors, alpha=0.85,
                      edgecolor="white", linewidth=0.5)
        for i, s in enumerate(strategies):
            if s == "dynamic_learned_knn":
                bars[i].set_edgecolor("black")
                bars[i].set_linewidth(2)
        ax.set_xticks(range(len(strategies)))
        ax.set_xticklabels(labels, rotation=90, ha="center", fontsize=FS_SMALL)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.grid(True, alpha=0.3, axis="y")
        if ylim:
            ax.set_ylim(*ylim)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.002,
                    f"{val:{fmt}}", ha="center", va="bottom", fontsize=FS_SMALL)
        return bars

    _bar_panel(axes[0], mean_aucs, "Mean AUROC", "(a)",
               ylim=(max(0.4, min(mean_aucs) - 0.05), 1.0))
    _bar_panel(axes[1], regrets,   "Mean Regret", "(b)")
    _bar_panel(axes[2], win_rates, "Win Rate",    "(c)",
               fmt=".0%", ylim=(0, 1.05))

    plt.tight_layout()

    fig_path = output_dir / "FigureS_lodo_results"
    fig.savefig(str(fig_path) + ".pdf", dpi=MDPI_DPI, bbox_inches="tight")
    # PNG removed
    plt.close(fig)

    # ── Fig 5-9: Per-dataset heatmap (same filtered strategies) ──────────────
    _plot_per_dataset_heatmap(lodo_result, strategies, labels, output_dir)

    return fig_path.with_suffix(".pdf")


# ── LOBDO (Leave-One-Base-Dataset-Out) with augmented instances ────────────

_LOBDO_STRATEGY_LABELS = {
    "random": "Random",
    "always_grape": "Always-GRAPE",
    "always_mice_xgb": "Always-MICE+XGB",
    "always_missforest_xgb": "Always-MissForest",
    "always_gain_xgb": "Always-GAIN",
    "always_knn_imp_xgb": "Always-KNN-Imp",
    "always_ch4_ch3": "Always-Combined-B",
    "always_ch3_ch4": "Always-Combined-A",
    "always_gcnii": "Always-GCNII",
    "static_knn_aug": "Static-kNN-Aug",
    "phenograph_knn": "PhenoGraph-kNN",
    "dynamic_learned_knn": "Dynamic-Learned\nkNN (Ours)",
    "oracle": "Oracle",
}

_LOBDO_STRATEGY_COLORS = {
    "random": "#9E9E9E",
    "always_grape": "#4CAF50",
    "always_mice_xgb": "#2196F3",
    "always_missforest_xgb": "#00BCD4",
    "always_gain_xgb": "#8BC34A",
    "always_knn_imp_xgb": "#1565C0",
    "always_ch4_ch3": "#FF9800",
    "always_gcnii": "#3F51B5",
    "static_knn_aug": "#78909C",
    "phenograph_knn": "#F44336",
    "dynamic_learned_knn": "#D32F2F",
    "oracle": "#607D8B",
}

_TAG_LABELS = {
    "baseline_halflabel": "Baseline\n(lr=0.5)",
    "light_mcar": "Light\nMCAR",
    "moderate_mcar": "Moderate\nMCAR",
    "heavy_mcar": "Heavy\nMCAR",
    "moderate_mnar": "Moderate\nMNAR",
    "heavy_mnar": "Heavy\nMNAR",
}

_TAG_ORDER = [
    "baseline_halflabel", "light_mcar", "moderate_mcar",
    "heavy_mcar", "moderate_mnar", "heavy_mnar",
]


def plot_lobdo_results(
    summary_csv: Path,
    by_tag_csv: Path,
    output_dir: Optional[Path] = None,
) -> Path:
    """Fig 5-7: LOBDO cross-validation results with augmented instances.

    Top row: strategy comparison (AUROC, regret, win rate).
    Bottom: per-condition win rate breakdown for static_knn_aug.

    Returns
    -------
    Path to PDF.
    """
    import csv

    import matplotlib.pyplot as plt

    _apply_thesis_style(plt)
    output_dir = Path(output_dir or "results/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load summary ───────────────────────────────────────────────────────
    with open(summary_csv) as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    all_strategies = [r["strategy"] for r in rows]
    all_mean_aucs = [float(r["mean_auc"]) for r in rows]
    all_regrets = [float(r["mean_regret"]) for r in rows]
    all_win_rates = [float(r["win_rate"]) for r in rows]

    # Filter to figure strategies
    fig_set = set(LOBDO_FIGURE_STRATEGIES)
    keep = [i for i, s in enumerate(all_strategies) if s in fig_set]
    if not keep:
        keep = list(range(len(all_strategies)))  # fallback: show all
    strategies = [all_strategies[i] for i in keep]
    mean_aucs = [all_mean_aucs[i] for i in keep]
    regrets = [all_regrets[i] for i in keep]
    win_rates = [all_win_rates[i] for i in keep]

    # Sort by mean_auc ascending (horizontal bars bottom-to-top)
    order = sorted(range(len(strategies)), key=lambda i: mean_aucs[i])
    strategies = [strategies[i] for i in order]
    mean_aucs = [mean_aucs[i] for i in order]
    regrets = [regrets[i] for i in order]
    win_rates = [win_rates[i] for i in order]

    # ── Load per-tag breakdown ─────────────────────────────────────────────
    with open(by_tag_csv) as f:
        reader = csv.DictReader(f)
        tag_rows = {r["degradation_tag"]: r for r in reader}

    fig = plt.figure(figsize=(MDPI_WIDTH, 5.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.7], hspace=0.45, wspace=0.4)

    colors = [_LOBDO_STRATEGY_COLORS.get(s, "#607D8B") for s in strategies]
    labels = [_LOBDO_STRATEGY_LABELS.get(s, s) for s in strategies]

    # ── Top row: strategy comparison (horizontal bars) ─────────────────────
    def _hbar_panel(ax, values, xlabel, title, fmt=".3f", xlim=None,
                    show_yticklabels=True):
        y = np.arange(len(strategies))
        bars = ax.barh(y, values, color=colors, alpha=0.85,
                       edgecolor="white", linewidth=0.5, height=0.7)
        for i, s in enumerate(strategies):
            if s in ("dynamic_learned_knn", "static_knn_aug"):
                bars[i].set_edgecolor("black")
                bars[i].set_linewidth(1.5)
        ax.set_yticks(y)
        if show_yticklabels:
            ax.set_yticklabels(labels, fontsize=FS_SMALL)
        else:
            ax.set_yticklabels([])
        ax.set_xlabel(xlabel, fontsize=FS_TICK)
        ax.set_title(title, fontweight="bold", fontsize=FS_LABEL)
        ax.grid(True, alpha=0.3, axis="x")
        if xlim:
            ax.set_xlim(*xlim)
        for bar, val in zip(bars, values):
            ax.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height() / 2,
                    f"{val:{fmt}}", ha="left", va="center", fontsize=FS_SMALL)

    _hbar_panel(fig.add_subplot(gs[0, 0]), mean_aucs, "Mean AUROC", "(a)",
                xlim=(max(0.35, min(mean_aucs) - 0.05), max(mean_aucs) + 0.06),
                show_yticklabels=True)
    _hbar_panel(fig.add_subplot(gs[0, 1]), regrets, "Mean Regret", "(b)",
                xlim=(0, max(regrets) + 0.04),
                show_yticklabels=False)
    _hbar_panel(fig.add_subplot(gs[0, 2]), win_rates, "Top-3 Rate", "(c)",
                fmt=".0%", xlim=(0, 1.1),
                show_yticklabels=False)

    # ── Bottom row: per-condition breakdown ────────────────────────────────
    ax_tag = fig.add_subplot(gs[1, :])
    tags = [t for t in _TAG_ORDER if t in tag_rows]
    tag_labels_list = [_TAG_LABELS.get(t, t) for t in tags]
    tag_aucs = [float(tag_rows[t]["mean_auc"]) for t in tags]
    tag_wins = [float(tag_rows[t]["win_rate"]) for t in tags]

    x = np.arange(len(tags))
    width = 0.35
    bars1 = ax_tag.bar(x - width / 2, tag_aucs, width, label="AUROC",
                       color="#E91E63", alpha=0.8, edgecolor="white")
    ax2 = ax_tag.twinx()
    bars2 = ax2.bar(x + width / 2, tag_wins, width, label="Win Rate",
                    color="#3F51B5", alpha=0.7, edgecolor="white")

    ax_tag.set_xticks(x)
    ax_tag.set_xticklabels(tag_labels_list, fontsize=FS_SMALL)
    ax_tag.set_ylabel("AUROC", fontsize=FS_TICK, color="#E91E63")
    ax_tag.set_ylim(0.4, 0.85)
    ax_tag.tick_params(axis="y", labelcolor="#E91E63")
    ax2.set_ylabel("Win Rate", fontsize=FS_TICK, color="#3F51B5")
    ax2.set_ylim(0, 1.0)
    ax2.tick_params(axis="y", labelcolor="#3F51B5")
    ax_tag.set_title("(d)", fontweight="bold", fontsize=FS_LABEL)
    ax_tag.grid(True, alpha=0.2, axis="y")

    for bar, val in zip(bars1, tag_aucs):
        ax_tag.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=FS_SMALL,
                    color="#E91E63")
    for bar, val in zip(bars2, tag_wins):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                 f"{val:.0%}", ha="center", va="bottom", fontsize=FS_SMALL,
                 color="#3F51B5")

    ax_tag.legend([bars1[0], bars2[0]], ["AUROC", "Win Rate"],
                  loc="upper right", fontsize=FS_SMALL, framealpha=0.8)

    fig_path = output_dir / "Figure7_lobdo_results"
    fig.savefig(str(fig_path) + ".pdf", dpi=MDPI_DPI, bbox_inches="tight")
    plt.close(fig)
    return fig_path.with_suffix(".pdf")


def _plot_per_dataset_heatmap(
    lodo_result, strategies, labels, output_dir
):
    """Fig 5-9: Per-dataset AUC achieved by strategy."""
    import matplotlib.pyplot as plt

    _apply_thesis_style(plt)
    datasets = lodo_result.dataset_names
    if not datasets or not lodo_result.per_dataset_results:
        return

    # Build matrix: (datasets, strategies)
    matrix = np.zeros((len(datasets), len(strategies)))
    for i, ds in enumerate(datasets):
        for j, strat in enumerate(strategies):
            matrix[i, j] = lodo_result.per_dataset_results.get(ds, {}).get(strat, 0.5)

    fig, ax = plt.subplots(figsize=(MDPI_WIDTH, max(3.8, min(8.0, len(datasets) * 0.35 + 1.5))))
    im = ax.imshow(matrix, aspect="auto", cmap="RdYlGn", vmin=0.5, vmax=1.0)

    ax.set_xticks(range(len(strategies)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=FS_TICK)
    ax.set_yticks(range(len(datasets)))
    ax.set_yticklabels([d[:20] for d in datasets], fontsize=FS_SMALL)
    ax.set_xlabel("Strategy", fontsize=FS_LABEL)
    ax.set_ylabel("Dataset", fontsize=FS_LABEL)

    fig.colorbar(im, ax=ax, label="AUROC", fraction=0.03)

    # Annotate cells
    for i in range(len(datasets)):
        for j in range(len(strategies)):
            val = matrix[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=FS_TINY, color="black")

    plt.tight_layout()
    fig_path = output_dir / "Figure8_condition_stratified"
    fig.savefig(str(fig_path) + ".pdf", dpi=MDPI_DPI, bbox_inches="tight")
    # PNG removed
    plt.close(fig)
