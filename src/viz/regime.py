"""
viz/regime.py — Fig 5-9: Condition-Stratified Winners + Oracle Gap
===================================================================
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .mdpi_style import (
    FS_LABEL,
    FS_SMALL,
    FS_TINY,
    MDPI_DPI,
    MDPI_WIDTH,
)
from .mdpi_style import (
    apply_mdpi_style as _apply_thesis_style,
)

REGIMES = {
    "Easy":          lambda mr, lr: mr <= 0.2 and lr >= 0.4,
    "Label-scarce":  lambda mr, lr: mr <= 0.2 and lr < 0.2,
    "High-miss":     lambda mr, lr: mr >= 0.4 and lr >= 0.4,
    "Hard":          lambda mr, lr: mr >= 0.4 and lr < 0.2,
}
REGIME_ORDER = ["Easy", "Label-scarce", "High-miss", "Hard"]




def _classify_regime(mr: float, lr: float) -> Optional[str]:
    for regime, test in REGIMES.items():
        if test(mr, lr):
            return regime
    return None


def plot_condition_stratified(
    winner_map: Dict[Tuple, str],
    noise_regret: float = 0.016,
    selection_regret: float = 0.033,
    output_dir: Optional[Path] = None,
) -> Path:
    """Fig 5-9: Condition-stratified winner distribution + oracle gap.

    Parameters
    ----------
    winner_map : Dict[(miss_rate, label_rate, mechanism), method_name]
    noise_regret : float
    selection_regret : float
    output_dir : Path

    Returns
    -------
    Path to PDF.
    """
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    _apply_thesis_style(plt)
    output_dir = Path(output_dir or "results/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    from viz.curves import _METHOD_COLORS, _METHOD_DISPLAY_NAMES

    # ── Classify cells into regimes ──────────────────────────────────────
    regime_mech_winners: Dict[str, Dict[str, List[str]]] = {
        r: {"MCAR": [], "MNAR": []} for r in REGIME_ORDER
    }
    for (mr, lr, mech), method in winner_map.items():
        regime = _classify_regime(mr, lr)
        if regime and mech in ("MCAR", "MNAR"):
            regime_mech_winners[regime][mech].append(method)

    # ── Figure ───────────────────────────────────────────────────────────
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(MDPI_WIDTH, 3.8),
                                      gridspec_kw={"width_ratios": [2.2, 1]})

    # ── Panel (a): Stacked bar chart ─────────────────────────────────────
    # For each regime × mechanism, count method winners
    all_methods_seen = set()
    for regime in REGIME_ORDER:
        for mech in ["MCAR", "MNAR"]:
            all_methods_seen.update(regime_mech_winners[regime][mech])
    all_methods_sorted = sorted(all_methods_seen)

    x_labels = []
    x_positions = []
    bar_width = 0.35
    pos = 0
    for regime in REGIME_ORDER:
        x_positions.append(pos)
        x_labels.append(f"{regime}\nMCAR")
        pos += bar_width + 0.05
        x_positions.append(pos)
        x_labels.append(f"{regime}\nMNAR")
        pos += bar_width + 0.3

    # Build stacked bar data
    method_bottoms = np.zeros(len(x_positions))
    legend_patches = []

    for method in all_methods_sorted:
        heights = []
        for regime in REGIME_ORDER:
            for mech in ["MCAR", "MNAR"]:
                winners = regime_mech_winners[regime][mech]
                total = len(winners)
                if total == 0:
                    heights.append(0)
                else:
                    count = winners.count(method)
                    heights.append(count / total)
        heights = np.array(heights)
        color = _METHOD_COLORS.get(method, "#607D8B")
        disp = _METHOD_DISPLAY_NAMES.get(method, method)
        if heights.sum() > 0:
            ax_a.bar(x_positions, heights, bar_width, bottom=method_bottoms,
                     color=color, edgecolor="white", linewidth=0.3, label=disp)
            legend_patches.append(mpatches.Patch(color=color, label=disp))
            method_bottoms += heights

    ax_a.set_xticks(x_positions)
    ax_a.set_xticklabels(x_labels, fontsize=FS_SMALL, rotation=45, ha="right")
    ax_a.set_ylabel("Winner Fraction")
    ax_a.set_ylim(0, 1.05)
    ax_a.set_title("(a)", fontweight="bold", fontsize=FS_LABEL)
    ax_a.grid(True, alpha=0.2, axis="y")

    # ── Panel (b): Oracle gap decomposition ──────────────────────────────
    total = noise_regret + selection_regret
    categories = ["Noise\nRegret", "Selection\nRegret", "Total\nRegret"]
    values = [noise_regret, selection_regret, total]
    pcts = [noise_regret / total * 100 if total > 0 else 0,
            selection_regret / total * 100 if total > 0 else 0, 100]
    bar_colors = ["#42A5F5", "#FF7043", "#78909C"]

    bars = ax_b.bar(categories, values, color=bar_colors, alpha=0.85,
                    edgecolor="white", linewidth=0.5, width=0.6)
    for bar, val, pct in zip(bars, values, pcts):
        ax_b.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                  f"{val:.3f}\n({pct:.0f}%)", ha="center", va="bottom",
                  fontsize=FS_SMALL, fontweight="bold")

    ax_b.set_ylabel("Regret")
    ax_b.set_title("(b)", fontweight="bold", fontsize=FS_LABEL)
    ax_b.set_ylim(0, total * 1.4)
    ax_b.grid(True, alpha=0.2, axis="y")

    # Legend outside (below both panels)
    fig.legend(handles=legend_patches, loc="lower center",
               ncol=min(5, len(legend_patches)), fontsize=FS_TINY,
               bbox_to_anchor=(0.5, -0.10), framealpha=0.9)

    fig.tight_layout()

    fig_path = output_dir / "Figure8_condition_stratified"
    fig.savefig(str(fig_path) + ".pdf", dpi=MDPI_DPI, bbox_inches="tight")
    plt.close(fig)
    return fig_path.with_suffix(".pdf")
