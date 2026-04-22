"""
src/viz — Visualization Layer
===================================
Generates publication-quality figures (DPI=600, PDF format).

MDPI Bioengineering style: 10pt main / 8pt secondary, ≤18.46cm, Arial.
All modules import style from viz.mdpi_style.
"""

from .curves import plot_degradation_curves, plot_label_efficiency_curves
from .fahzu_viz import plot_fahzu_neighbours, plot_validation_comparison
from .heatmap import plot_decoupling_heatmap, plot_winner_map
from .lodo_results import plot_lobdo_results, plot_lodo_results
from .mdpi_style import MDPI_DPI, MDPI_WIDTH, apply_mdpi_style
from .pareto import plot_pareto_frontier
from .regime import plot_condition_stratified
from .tsne_fingerprint import plot_tsne_augmentation, plot_tsne_fingerprint

__all__ = [
    "plot_tsne_fingerprint",
    "plot_tsne_augmentation",
    "plot_decoupling_heatmap",
    "plot_winner_map",
    "plot_degradation_curves",
    "plot_label_efficiency_curves",
    "plot_pareto_frontier",
    "plot_lodo_results",
    "plot_lobdo_results",
    "plot_fahzu_neighbours",
    "plot_validation_comparison",
    "plot_condition_stratified",
]
