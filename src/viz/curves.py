"""
viz/curves.py — Fig 5-4/5-5: AUC Degradation and Label Efficiency Curves
=========================================================================
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .mdpi_style import (
    FS_LABEL,
    FS_TICK,
    FS_TINY,
    MDPI_DPI,
    MDPI_WIDTH,
)
from .mdpi_style import (
    apply_mdpi_style as _apply_thesis_style,
)

_METHOD_COLORS = {
    "mean_lr": "#9E9E9E",
    "mean_xgb": "#757575",
    "mice_xgb": "#2196F3",
    "missforest_xgb": "#1565C0",
    "knn_imp_xgb": "#0D47A1",
    "gain_xgb": "#42A5F5",
    "softimpute_xgb": "#4DD0E1",
    "dae_xgb": "#AB47BC",
    "grape": "#4CAF50",
    "feat_prop": "#66BB6A",
    "graphsgan": "#FF9800",
    "ch4_ch3": "#F44336",
    "ch3_ch4": "#795548",
    "gin": "#00BCD4",
    "gcnii": "#3F51B5",
    "appnp": "#8BC34A",
    "h2gcn": "#FF5722",
    "xgb_native": "#455A64",
    "ft_transformer": "#E91E63",
    "missing_gct": "#009688",
    "saits_xgb": "#880E4F",
}

_METHOD_LINESTYLES = {
    "mean_lr": "--",
    "mean_xgb": "-.",
    "mice_xgb": "-",
    "missforest_xgb": "-.",
    "knn_imp_xgb": ":",
    "gain_xgb": "--",
    "softimpute_xgb": "-",
    "dae_xgb": ":",
    "grape": "-",
    "feat_prop": "--",
    "graphsgan": "-.",
    "ch4_ch3": "-",
    "ch3_ch4": "--",
    "gin": "-",
    "gcnii": "-",
    "appnp": "-.",
    "h2gcn": ":",
    "xgb_native": "-",
    "ft_transformer": "-.",
    "missing_gct": "-",
    "saits_xgb": "--",
}

_METHOD_DISPLAY_NAMES = {
    "mean_lr": "Mean+LR",
    "mean_xgb": "Mean+XGB",
    "mice_xgb": "MICE+XGB",
    "missforest_xgb": "MissForest+XGB",
    "knn_imp_xgb": "KNN-Imp+XGB",
    "gain_xgb": "GAIN+XGB",
    "softimpute_xgb": "SoftImpute+XGB",
    "dae_xgb": "DAE+XGB",
    "grape": "GRAPE",
    "feat_prop": "FeatureProp",
    "graphsgan": "PSN-SGAN",
    "ch4_ch3": "Combined-B",
    "ch3_ch4": "Combined-A",
    "gin": "GIN",
    "gcnii": "GCNII",
    "appnp": "APPNP",
    "h2gcn": "H2GCN",
    "xgb_native": "XGB-Native",
    "ft_transformer": "FT-Transformer",
    "missing_gct": "MA-GCT",
    "saits_xgb": "SAITS+XGB",
}

# Short abbreviations for heatmap cell annotations
_METHOD_ABBREVS = {
    "mean_lr": "M+LR",
    "mean_xgb": "M+XG",
    "mice_xgb": "MI+X",
    "missforest_xgb": "MF+X",
    "knn_imp_xgb": "KN+X",
    "gain_xgb": "GA+X",
    "softimpute_xgb": "SI+X",
    "dae_xgb": "DA+X",
    "grape": "GRP",
    "feat_prop": "FP",
    "graphsgan": "SGAN",
    "ch4_ch3": "CB",
    "ch3_ch4": "CA",
    "gin": "GIN",
    "gcnii": "GC2",
    "appnp": "APP",
    "h2gcn": "H2G",
    "xgb_native": "XGN",
    "ft_transformer": "FTT",
    "missing_gct": "GCT",
    "saits_xgb": "SAI",
}

METHODS_19 = [
    "mean_lr", "mean_xgb", "mice_xgb", "missforest_xgb",
    "knn_imp_xgb", "gain_xgb", "softimpute_xgb", "dae_xgb",
    "grape", "feat_prop", "graphsgan", "ch4_ch3", "ch3_ch4",
    "gin", "gcnii", "appnp", "h2gcn", "xgb_native", "ft_transformer",
]

_METHOD_GROUPS = {
    "Imputation-Based": [
        "mean_lr", "mean_xgb", "mice_xgb", "missforest_xgb",
        "knn_imp_xgb", "gain_xgb", "softimpute_xgb", "dae_xgb",
        "saits_xgb",
    ],
    "End-to-End": [
        "xgb_native", "ft_transformer", "missing_gct",
        "ch4_ch3", "ch3_ch4",
    ],
    "GNN": [
        "grape", "feat_prop", "graphsgan",
        "gin", "gcnii", "appnp", "h2gcn",
    ],
}


def _plot_method_on_ax(ax, method, curve_data, x_key, show_band=True):
    """Plot a single method's curve on the given axes.

    Parameters
    ----------
    show_band : bool
        If True, draw the ±std shaded band. If False, draw only the line.
    """
    x = curve_data[x_key]
    mean_auc = curve_data["mean"]
    std_auc = curve_data["std"]
    color = _METHOD_COLORS.get(method, "#607D8B")
    ls = _METHOD_LINESTYLES.get(method, "-")

    label_text = _METHOD_DISPLAY_NAMES.get(method, method)
    if "emd_score" in curve_data and curve_data["emd_score"] != 0.0:
        label_text += f" (EMD: {curve_data['emd_score']:+.3f})"

    ax.plot(x, mean_auc, color=color, linestyle=ls,
            linewidth=1.5, label=label_text, marker="o", markersize=3)
    if show_band:
        ax.fill_between(x, mean_auc - std_auc, mean_auc + std_auc,
                         color=color, alpha=0.12)


def plot_degradation_curves(
    curves: Dict[str, Dict[str, np.ndarray]],
    mechanism: str = "MCAR",
    label_rate: float = 0.2,
    output_dir: Optional[Path] = None,
    methods: Optional[List[str]] = None,
) -> Path:
    """Fig 5-4: AUC degradation curves vs missing rate (3-panel).

    Panels: (a) Imputation-Based, (b) End-to-End, (c) GNN.
    Each panel includes Mean+LR as a baseline reference.

    Parameters
    ----------
    curves : Dict[method_name, {"mean": arr, "std": arr, "miss_rates": arr}]
    mechanism : str
    label_rate : float
    output_dir : Path
    methods : List[str], optional — subset of methods to plot

    Returns
    -------
    Path to PDF.
    """
    import matplotlib.pyplot as plt

    _apply_thesis_style(plt)
    output_dir = Path(output_dir or "results/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    methods_to_plot = methods or list(curves.keys())
    available = set(methods_to_plot) & set(curves.keys())

    x_max = max(c["miss_rates"].max() for c in curves.values()) + 0.02

    n_panels = len(_METHOD_GROUPS)
    fig, axes = plt.subplots(1, n_panels, figsize=(MDPI_WIDTH, 4.5))

    for panel_idx, (group_name, group_methods) in enumerate(_METHOD_GROUPS.items()):
        ax = axes[panel_idx]
        panel_methods = [m for m in group_methods if m in available]

        # Collect all methods for this panel (including baseline)
        all_panel = list(panel_methods)
        if "mean_lr" in curves and "mean_lr" not in panel_methods:
            all_panel = ["mean_lr"] + all_panel

        # Compute overall envelope: upper/lower bounds across all methods
        x_ref = curves[all_panel[0]]["miss_rates"]
        upper = np.full_like(x_ref, -np.inf, dtype=float)
        lower = np.full_like(x_ref, np.inf, dtype=float)
        for m in all_panel:
            upper = np.maximum(upper, curves[m]["mean"] + curves[m]["std"])
            lower = np.minimum(lower, curves[m]["mean"] - curves[m]["std"])
        ax.fill_between(x_ref, lower, upper, color="#BDBDBD", alpha=0.18,
                         zorder=1, label="Overall ±1 s.d. range")

        # Plot lines without individual bands
        if "mean_lr" in curves and "mean_lr" not in panel_methods:
            _plot_method_on_ax(ax, "mean_lr", curves["mean_lr"], "miss_rates",
                               show_band=False)

        for method in panel_methods:
            _plot_method_on_ax(ax, method, curves[method], "miss_rates",
                               show_band=False)

        ax.set_xlabel("Missing Rate")
        if panel_idx == 0:
            ax.set_ylabel("AUROC")
        else:
            ax.set_yticklabels([])
        panel_letter = chr(ord("a") + panel_idx)
        ax.set_title(f"({panel_letter}) {group_name}", fontweight="bold",
                     fontsize=FS_TICK)
        ax.set_ylim(0.4, 1.0)
        ax.set_xlim(-0.02, x_max)
        ax.grid(True, alpha=0.3)
        ax.axhline(0.5, color="gray", linestyle=":", alpha=0.5)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
        # Per-panel legend below the panel, no box
        ax.legend(fontsize=FS_TINY, loc="upper center",
                  bbox_to_anchor=(0.5, -0.20), ncol=1, frameon=False,
                  handletextpad=0.4)

    plt.tight_layout()

    fig_path = output_dir / f"Figure5_degradation_{mechanism.lower()}"
    fig.savefig(str(fig_path) + ".pdf", dpi=MDPI_DPI, bbox_inches="tight")
    plt.close(fig)
    return fig_path.with_suffix(".pdf")


def plot_label_efficiency_curves(
    curves: Dict[str, Dict[str, np.ndarray]],
    miss_rate: float = 0.3,
    mechanism: str = "MCAR",
    output_dir: Optional[Path] = None,
    methods: Optional[List[str]] = None,
) -> Path:
    """Fig 5-5: AUC label efficiency curves vs label rate (2-panel).

    Parameters
    ----------
    curves : Dict[method_name, {"mean": arr, "std": arr, "label_rates": arr}]
    miss_rate : float
    mechanism : str
    output_dir : Path
    methods : List[str], optional

    Returns
    -------
    Path to PDF.
    """
    import matplotlib.pyplot as plt

    _apply_thesis_style(plt)
    output_dir = Path(output_dir or "results/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    methods_to_plot = methods or list(curves.keys())
    available = set(methods_to_plot) & set(curves.keys())

    all_lr = sorted({r for c in curves.values() for r in c["label_rates"].tolist()})

    n_panels = len(_METHOD_GROUPS)
    fig, axes = plt.subplots(1, n_panels, figsize=(MDPI_WIDTH, 4.5))

    for panel_idx, (group_name, group_methods) in enumerate(_METHOD_GROUPS.items()):
        ax = axes[panel_idx]
        panel_methods = [m for m in group_methods if m in available]

        # Collect all methods for this panel (including baseline)
        all_panel = list(panel_methods)
        if "mean_lr" in curves and "mean_lr" not in panel_methods:
            all_panel = ["mean_lr"] + all_panel

        # Compute overall envelope: upper/lower bounds across all methods
        x_ref = curves[all_panel[0]]["label_rates"]
        upper = np.full_like(x_ref, -np.inf, dtype=float)
        lower = np.full_like(x_ref, np.inf, dtype=float)
        for m in all_panel:
            upper = np.maximum(upper, curves[m]["mean"] + curves[m]["std"])
            lower = np.minimum(lower, curves[m]["mean"] - curves[m]["std"])
        ax.fill_between(x_ref, lower, upper, color="#BDBDBD", alpha=0.18,
                         zorder=1, label="Overall ±1 s.d. range")

        # Plot lines without individual bands
        if "mean_lr" in curves and "mean_lr" not in panel_methods:
            _plot_method_on_ax(ax, "mean_lr", curves["mean_lr"], "label_rates",
                               show_band=False)

        for method in panel_methods:
            _plot_method_on_ax(ax, method, curves[method], "label_rates",
                               show_band=False)

        ax.set_xlabel("Label Rate")
        if panel_idx == 0:
            ax.set_ylabel("AUROC")
        else:
            ax.set_yticklabels([])
        panel_letter = chr(ord("a") + panel_idx)
        ax.set_title(f"({panel_letter}) {group_name}", fontweight="bold",
                     fontsize=FS_TICK)
        ax.set_ylim(0.4, 1.0)
        ax.grid(True, alpha=0.3)
        ax.axhline(0.5, color="gray", linestyle=":", alpha=0.5)
        ax.set_xticks(all_lr)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
        ax.tick_params(axis="x", rotation=45)
        # Per-panel legend below the panel, multi-column, no box
        ax.legend(fontsize=FS_TINY, loc="upper center",
                  bbox_to_anchor=(0.5, -0.35), ncol=2, frameon=False,
                  columnspacing=0.8, handletextpad=0.4)

    plt.tight_layout()

    fig_path = output_dir / f"FigureS2_label_efficiency_{mechanism.lower()}"
    fig.savefig(str(fig_path) + ".pdf", dpi=MDPI_DPI, bbox_inches="tight")
    plt.close(fig)
    return fig_path.with_suffix(".pdf")


# ── Combined 2×3 figures (MCAR + MNAR) ────────────────────────────────────────

def _plot_panel(ax, curves, group_methods, available, x_key, show_band=False):
    """Plot one panel of a combined figure (envelope + lines, no legend)."""
    panel_methods = [m for m in group_methods if m in available]
    all_panel = list(panel_methods)
    if "mean_lr" in curves and "mean_lr" not in panel_methods:
        all_panel = ["mean_lr"] + all_panel

    # Envelope
    x_ref = curves[all_panel[0]][x_key]
    upper = np.full_like(x_ref, -np.inf, dtype=float)
    lower = np.full_like(x_ref, np.inf, dtype=float)
    for m in all_panel:
        upper = np.maximum(upper, curves[m]["mean"] + curves[m]["std"])
        lower = np.minimum(lower, curves[m]["mean"] - curves[m]["std"])
    ax.fill_between(x_ref, lower, upper, color="#BDBDBD", alpha=0.18, zorder=1)

    # Lines (no EMD in label — shared legend across rows)
    if "mean_lr" in curves and "mean_lr" not in panel_methods:
        c = curves["mean_lr"]
        color = _METHOD_COLORS.get("mean_lr", "#607D8B")
        ls = _METHOD_LINESTYLES.get("mean_lr", "-")
        ax.plot(c[x_key], c["mean"], color=color, linestyle=ls,
                linewidth=1.5, label=_METHOD_DISPLAY_NAMES.get("mean_lr", "mean_lr"),
                marker="o", markersize=3)
    for method in panel_methods:
        c = curves[method]
        color = _METHOD_COLORS.get(method, "#607D8B")
        ls = _METHOD_LINESTYLES.get(method, "-")
        ax.plot(c[x_key], c["mean"], color=color, linestyle=ls,
                linewidth=1.5, label=_METHOD_DISPLAY_NAMES.get(method, method),
                marker="o", markersize=3)

    ax.set_ylim(0.4, 1.0)
    ax.grid(True, alpha=0.3)
    ax.axhline(0.5, color="gray", linestyle=":", alpha=0.5)


def plot_degradation_curves_combined(
    curves_mcar: Dict[str, Dict[str, np.ndarray]],
    curves_mnar: Dict[str, Dict[str, np.ndarray]],
    output_dir: Optional[Path] = None,
    methods: Optional[List[str]] = None,
) -> Path:
    """2×3 degradation figure: top row MCAR, bottom row MNAR."""
    import matplotlib.pyplot as plt

    _apply_thesis_style(plt)
    output_dir = Path(output_dir or "results/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    avail_mcar = set(methods or curves_mcar.keys()) & set(curves_mcar.keys())
    avail_mnar = set(methods or curves_mnar.keys()) & set(curves_mnar.keys())

    x_max = max(
        max(c["miss_rates"].max() for c in curves_mcar.values()),
        max(c["miss_rates"].max() for c in curves_mnar.values()),
    ) + 0.02

    n_cols = len(_METHOD_GROUPS)
    fig, axes = plt.subplots(2, n_cols, figsize=(MDPI_WIDTH, 7.0))

    rows = [
        ("MCAR", curves_mcar, avail_mcar),
        ("MNAR", curves_mnar, avail_mnar),
    ]

    for row_idx, (mech, curves, available) in enumerate(rows):
        for col_idx, (group_name, group_methods) in enumerate(_METHOD_GROUPS.items()):
            ax = axes[row_idx, col_idx]
            _plot_panel(ax, curves, group_methods, available, "miss_rates")

            ax.set_xlim(-0.02, x_max)
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))

            # X label only on bottom row
            if row_idx == 1:
                ax.set_xlabel("Missing Rate")
            else:
                ax.tick_params(axis="x", labelbottom=False)

            # Y label: mechanism + AUROC on left column only
            if col_idx == 0:
                ax.set_ylabel(f"{mech}\nAUROC", fontsize=FS_LABEL)
            else:
                ax.set_yticklabels([])

            # Column titles only on top row
            if row_idx == 0:
                panel_letter = chr(ord("a") + col_idx)
                ax.set_title(f"({panel_letter}) {group_name}",
                             fontweight="bold", fontsize=FS_TICK)

    # Legends below bottom row (method names only, no EMD)
    for col_idx in range(n_cols):
        axes[1, col_idx].legend(
            fontsize=FS_TINY, loc="upper center",
            bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False,
            columnspacing=0.8, handletextpad=0.4)

    plt.tight_layout()

    fig_path = output_dir / "Figure5_degradation_combined"
    fig.savefig(str(fig_path) + ".pdf", dpi=MDPI_DPI, bbox_inches="tight")
    plt.close(fig)
    return fig_path.with_suffix(".pdf")


def plot_label_efficiency_curves_combined(
    curves_mcar: Dict[str, Dict[str, np.ndarray]],
    curves_mnar: Dict[str, Dict[str, np.ndarray]],
    output_dir: Optional[Path] = None,
    methods: Optional[List[str]] = None,
) -> Path:
    """2×3 label efficiency figure: top row MCAR, bottom row MNAR."""
    import matplotlib.pyplot as plt

    _apply_thesis_style(plt)
    output_dir = Path(output_dir or "results/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    avail_mcar = set(methods or curves_mcar.keys()) & set(curves_mcar.keys())
    avail_mnar = set(methods or curves_mnar.keys()) & set(curves_mnar.keys())

    all_lr = sorted({r for c in list(curves_mcar.values()) + list(curves_mnar.values())
                     for r in c["label_rates"].tolist()})

    n_cols = len(_METHOD_GROUPS)
    fig, axes = plt.subplots(2, n_cols, figsize=(MDPI_WIDTH, 7.0))

    rows = [
        ("MCAR", curves_mcar, avail_mcar),
        ("MNAR", curves_mnar, avail_mnar),
    ]

    for row_idx, (mech, curves, available) in enumerate(rows):
        for col_idx, (group_name, group_methods) in enumerate(_METHOD_GROUPS.items()):
            ax = axes[row_idx, col_idx]
            _plot_panel(ax, curves, group_methods, available, "label_rates")

            ax.set_xticks(all_lr)
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
            ax.tick_params(axis="x", rotation=45)

            # X label only on bottom row
            if row_idx == 1:
                ax.set_xlabel("Label Rate")
            else:
                ax.tick_params(axis="x", labelbottom=False)

            # Y label
            if col_idx == 0:
                ax.set_ylabel(f"{mech}\nAUROC", fontsize=FS_LABEL)
            else:
                ax.set_yticklabels([])

            # Column titles only on top row
            if row_idx == 0:
                panel_letter = chr(ord("a") + col_idx)
                ax.set_title(f"({panel_letter}) {group_name}",
                             fontweight="bold", fontsize=FS_TICK)

    # Legends below bottom row
    for col_idx in range(n_cols):
        axes[1, col_idx].legend(
            fontsize=FS_TINY, loc="upper center",
            bbox_to_anchor=(0.5, -0.35), ncol=2, frameon=False,
            columnspacing=0.8, handletextpad=0.4)

    plt.tight_layout()

    fig_path = output_dir / "Figure6_label_efficiency_combined"
    fig.savefig(str(fig_path) + ".pdf", dpi=MDPI_DPI, bbox_inches="tight")
    plt.close(fig)
    return fig_path.with_suffix(".pdf")
