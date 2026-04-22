"""
viz/fahzu_viz.py — Fig 5-10: FAHZU Real-World Validation Visualization
======================================================================
Supports single query (kidney only) or dual query (kidney + CRC).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .mdpi_style import (
    FS_ANNOT,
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

# Canonical display names for external validation datasets
_DS_DISPLAY_NAMES: dict = {
    "fahzu_kidney": "FAHZU-KD",
    "fahzu_crc":    "SAHZU-CRC",
}



def _plot_tsne_panel(ax, coords, all_name_list, query_name, neighbour_names,
                     panel_label, neighbours=None, top3_methods=None):
    """Plot t-SNE panel for one query dataset.

    neighbours : list of dict with 'dataset_name' and 'best_method'
    top3_methods : list of method names (Rec #1, #2, #3)
    """
    _TOP3_COLORS = ["#F44336", "#FF9800", "#4CAF50"]

    # Map augmented neighbour names to base dataset names
    # e.g. "eicu_11__baseline_halflabel" → "eicu_11"
    neigh_to_base = {}
    neigh_color = {}
    if neighbours and top3_methods:
        for n in neighbours:
            full_name = n["dataset_name"]
            base_name = full_name.split("__")[0] if "__" in full_name else full_name
            neigh_to_base[base_name] = full_name
            bm = n.get("best_method", "")
            if bm in top3_methods:
                neigh_color[base_name] = _TOP3_COLORS[top3_methods.index(bm)]
            else:
                neigh_color[base_name] = "#78909C"
    elif neighbours:
        for n in neighbours:
            full_name = n["dataset_name"]
            base_name = full_name.split("__")[0] if "__" in full_name else full_name
            neigh_to_base[base_name] = full_name
            neigh_color[base_name] = "#FF9800"

    # Also accept original neighbour_names (mapped to base)
    base_neighbour_names = set()
    for nn in neighbour_names:
        base_neighbour_names.add(nn.split("__")[0] if "__" in nn else nn)
    base_neighbour_names.update(neigh_to_base.keys())

    query_xy = None
    neigh_xys = {}
    for i, (name, xy) in enumerate(zip(all_name_list, coords)):
        if name == query_name:
            query_xy = xy
            ax.scatter(xy[0], xy[1], c="#F44336", s=250, marker="*",
                       zorder=10, edgecolors="black", linewidths=1.5)
            _disp = _DS_DISPLAY_NAMES.get(name, name[:15])
            ax.annotate(f"[Q] {_disp}", xy, xytext=(8, 5),
                        textcoords="offset points", fontsize=FS_ANNOT, color="#F44336",
                        fontweight="bold")
        elif name in base_neighbour_names:
            color = neigh_color.get(name, "#FF9800")
            ax.scatter(xy[0], xy[1], c=color, s=150, marker="D",
                       zorder=8, edgecolors="black", linewidths=1)
            ax.annotate(name[:12], xy, xytext=(5, 3),
                        textcoords="offset points", fontsize=FS_SMALL, color=color)
            neigh_xys[name] = xy
        else:
            ax.scatter(xy[0], xy[1], c="#BDBDBD", s=50, marker="o",
                       zorder=2, alpha=0.6)

    # Arrows from query to each neighbour
    if query_xy is not None and neigh_xys:
        for nname, nxy in neigh_xys.items():
            color = neigh_color.get(nname, "#FF9800")
            ax.annotate("", xy=(nxy[0], nxy[1]), xytext=(query_xy[0], query_xy[1]),
                        arrowprops=dict(arrowstyle="->", color=color,
                                        lw=1.5, alpha=0.7),
                        zorder=5)

    # Legend for top-3 colors
    if top3_methods:
        import matplotlib.patches as mpatches

        from viz.curves import _METHOD_DISPLAY_NAMES as _MDN
        handles = []
        for rank, (m, c) in enumerate(zip(top3_methods, _TOP3_COLORS)):
            handles.append(mpatches.Patch(color=c, label=f"Rec #{rank+1}: {_MDN.get(m, m)}"))
        ax.legend(handles=handles, fontsize=FS_TINY, loc="lower left", framealpha=0.8)

    ax.set_title(f"({panel_label})", fontweight="bold", fontsize=FS_LABEL)
    ax.grid(True, alpha=0.2)


def _plot_recommendation_panel(ax, query_name, neighbours, recommendation, panel_label):
    """Plot recommendation info panel for one query dataset."""
    ax.axis("off")

    LINE = 0.062         # uniform line step
    SEC_GAP = 0.025      # extra gap between sections

    from viz.curves import _METHOD_DISPLAY_NAMES

    _disp_name = _DS_DISPLAY_NAMES.get(query_name, query_name[:20])
    y = 0.97
    ax.text(0.5, y, f"({panel_label}) Recommendation: {_disp_name}",
            ha="center", va="top", fontsize=FS_LABEL, fontweight="bold",
            transform=ax.transAxes)

    y -= 0.07
    conf_color = "#4CAF50" if recommendation.confidence > 0.7 else \
                 "#FF9800" if recommendation.confidence > 0.4 else "#F44336"
    ax.text(0.5, y, f"Confidence: {recommendation.confidence:.2f}",
            ha="center", va="top", fontsize=FS_LABEL, color=conf_color,
            fontweight="bold", transform=ax.transAxes)

    y -= 0.07
    ax.text(0.05, y, "Top-3 Recommended Methods:", fontsize=FS_TICK,
            transform=ax.transAxes, fontweight="bold")
    y -= LINE
    for rank, method in enumerate(recommendation.top_k_methods[:3]):
        score = recommendation.method_scores.get(method, 0.0)
        color = ["#F44336", "#FF9800", "#4CAF50"][rank]
        disp = _METHOD_DISPLAY_NAMES.get(method, method)
        ax.text(0.08, y, f"#{rank+1}: {disp}  (score={score:.3f})",
                fontsize=FS_TICK, transform=ax.transAxes, color=color)
        y -= LINE

    y -= SEC_GAP
    ax.text(0.05, y, f"k={len(neighbours)} Nearest Neighbours:",
            fontsize=FS_TICK, transform=ax.transAxes, fontweight="bold")
    y -= LINE
    for neigh in neighbours[:3]:
        ds_full = neigh["dataset_name"]
        # Clean display: "eicu_11__baseline_halflabel" → "eicu-11 (baseline)"
        if "__" in ds_full:
            base, tag = ds_full.split("__", 1)
            ds_disp = f"{base.replace('_', '-')} ({tag.replace('_', ' ')[:12]})"
        else:
            ds_disp = ds_full.replace("_", "-")
        dist = neigh["distance"]
        best = neigh["best_method"]
        best_disp = _METHOD_DISPLAY_NAMES.get(best, best)
        ax.text(0.08, y,
                f"\u2022 {ds_disp}  d={dist:.3f}  best={best_disp}",
                fontsize=FS_SMALL, transform=ax.transAxes, color="#424242")
        y -= LINE

    y -= SEC_GAP
    ax.text(0.05, y, "Top-3 Matching Dimensions:",
            fontsize=FS_TICK, transform=ax.transAxes, fontweight="bold")
    y -= LINE
    for dim_name, contrib in recommendation.dim_contributions[:3]:
        dim_disp = dim_name.replace("_", " ")
        ax.text(0.08, y,
                f"\u2022 {dim_disp}: {contrib:.3f}",
                fontsize=FS_SMALL, transform=ax.transAxes, color="#424242")
        y -= LINE

    if recommendation.warnings:
        y -= SEC_GAP
        for warn in recommendation.warnings[:1]:
            ax.text(0.05, y, f"[!] {warn[:55]}...", fontsize=FS_TINY,
                    transform=ax.transAxes, color="#FF5722")
            y -= LINE


def plot_fahzu_neighbours(
    query_fp: np.ndarray,
    query_name: str,
    neighbours: List[Dict],
    recommendation: "RecommendationResult",
    all_static_fps: Optional[np.ndarray] = None,
    all_names: Optional[List[str]] = None,
    output_dir: Optional[Path] = None,
    extra_queries: Optional[List[Dict]] = None,
) -> Path:
    """Fig 5-10: FAHZU real-world validation visualization.

    Supports single query (1 row) or multiple queries (1 row per query).

    Parameters
    ----------
    query_fp : np.ndarray, shape (10,)
    query_name : str
    neighbours : List[Dict]
    recommendation : RecommendationResult
    all_static_fps : np.ndarray, shape (D, 10), optional
    all_names : List[str], optional
    output_dir : Path
    extra_queries : List[Dict], optional
        Each dict has keys: query_fp, query_name, neighbours, recommendation.

    Returns
    -------
    Path to PDF.
    """
    import matplotlib.pyplot as plt

    _apply_thesis_style(plt)
    output_dir = Path(output_dir or "results/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build list of all queries
    queries = [{
        "query_fp": query_fp,
        "query_name": query_name,
        "neighbours": neighbours,
        "recommendation": recommendation,
    }]
    if extra_queries:
        queries.extend(extra_queries)

    n_rows = len(queries)
    fig, axes = plt.subplots(n_rows, 2, figsize=(MDPI_WIDTH, 4.0 * n_rows),
                              squeeze=False)

    # Compute shared t-SNE embedding (fit once with all queries)
    coords = None
    all_name_list = None
    if all_static_fps is not None and len(all_static_fps) >= 3:
        # Stack all query FPs that aren't already in the pool
        extra_fps = []
        extra_names_list = []
        existing_names = set(all_names or [])
        for q in queries:
            if q["query_name"] not in existing_names:
                extra_fps.append(q["query_fp"][np.newaxis])
                extra_names_list.append(q["query_name"])

        if extra_fps:
            all_fps = np.vstack([all_static_fps] + extra_fps)
        else:
            all_fps = all_static_fps
        all_name_list = list(all_names or [f"ds_{i}" for i in range(len(all_static_fps))]) + extra_names_list

        from sklearn.manifold import TSNE
        perp = min(15, len(all_fps) - 1)
        tsne = TSNE(n_components=2, perplexity=perp, random_state=42, max_iter=1000)
        coords = tsne.fit_transform(all_fps)

    for row_idx, q in enumerate(queries):
        panel_a = chr(ord("a") + row_idx * 2)
        panel_b = chr(ord("a") + row_idx * 2 + 1)
        neighbour_names = {n["dataset_name"] for n in q["neighbours"]}
        top3 = q["recommendation"].top_k_methods[:3] if hasattr(q["recommendation"], "top_k_methods") else []

        # Left: t-SNE
        ax_tsne = axes[row_idx, 0]
        if coords is not None and all_name_list is not None:
            _plot_tsne_panel(ax_tsne, coords, all_name_list,
                            q["query_name"], neighbour_names, panel_a,
                            neighbours=q["neighbours"], top3_methods=top3)
        else:
            dims = [f"f{i+1}" for i in range(len(q["query_fp"]))]
            ax_tsne.bar(dims, q["query_fp"], color="#F44336", alpha=0.8)
            ax_tsne.set_xlabel("Static Fingerprint Dimensions")
            ax_tsne.set_ylabel("Value")
            ax_tsne.set_title(f"({panel_a})", fontsize=FS_LABEL, fontweight="bold")

        # Right: Recommendation
        _plot_recommendation_panel(axes[row_idx, 1], q["query_name"],
                                    q["neighbours"], q["recommendation"], panel_b)

    plt.tight_layout()

    fig_path = output_dir / "Figure9_fahzu_neighbours"
    fig.savefig(str(fig_path) + ".pdf", dpi=MDPI_DPI, bbox_inches="tight")
    plt.close(fig)
    return fig_path.with_suffix(".pdf")


def plot_validation_comparison(
    validation_results: Dict[str, Any],
    output_dir: Optional[Path] = None,
) -> Path:
    """Fig 5-11: External validation — method AUROC comparison.

    Side-by-side horizontal bar charts for each external dataset,
    with recommended method highlighted.

    Parameters
    ----------
    validation_results : dict
        Keys are dataset names, values are the JSON dicts from
        07_fahzu_validation.py (with method_results, recommendation, etc.).
    output_dir : Path

    Returns
    -------
    Path to PDF.
    """
    import matplotlib.pyplot as plt

    _apply_thesis_style(plt)
    output_dir = Path(output_dir or "results/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    ds_names = list(validation_results.keys())
    n_ds = len(ds_names)
    fig, axes = plt.subplots(1, n_ds, figsize=(MDPI_WIDTH, 0.35 * 14 + 1.5),
                              squeeze=False)

    _DS_LABELS = _DS_DISPLAY_NAMES

    # Top-3 recommendation colors: red → yellow → green (matching schematic)
    _TOP3_COLORS = ["#F44336", "#FF9800", "#4CAF50"]
    _TOP3_LABELS = ["Rec. #1", "Rec. #2", "Rec. #3"]

    for col, ds_name in enumerate(ds_names):
        ax = axes[0, col]
        vr = validation_results[ds_name]
        method_results = vr["method_results"]
        rec = vr["recommendation"]
        top3 = rec.get("top_3", rec.get("top_k_methods", [rec["method"]]))[:3]

        # Filter out missing_gct and sort by AUROC ascending (bottom-to-top)
        from viz.curves import _METHOD_DISPLAY_NAMES
        method_results = {k: v for k, v in method_results.items()
                          if k != "missing_gct"}
        sorted_methods = sorted(method_results.items(),
                                key=lambda x: x[1]["mean_auroc"])
        raw_names = [m for m, _ in sorted_methods]
        names = [_METHOD_DISPLAY_NAMES.get(m, m) for m in raw_names]
        aucs = [r["mean_auroc"] for _, r in sorted_methods]
        stds = [r["std_auroc"] for _, r in sorted_methods]

        colors = []
        for m in raw_names:
            if m in top3:
                rank = top3.index(m)
                colors.append(_TOP3_COLORS[rank])
            else:
                colors.append("#78909C")

        y_pos = np.arange(len(names))
        ax.barh(y_pos, aucs, xerr=stds, height=0.7, color=colors,
                edgecolor="white", linewidth=0.5, capsize=2)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=FS_TICK)
        ax.set_xlabel("AUROC", fontsize=FS_LABEL)
        ax.set_xlim(min(aucs) - 0.05, max(aucs) + 0.03)

        panel_letter = chr(ord("a") + col)
        ax.set_title(f"({panel_letter})", fontweight="bold", fontsize=FS_LABEL)

    # Shared legend for top-3 colors
    import matplotlib.patches as mpatches
    legend_handles = [mpatches.Patch(color=c, label=l)
                      for c, l in zip(_TOP3_COLORS, _TOP3_LABELS)]
    legend_handles.append(mpatches.Patch(color="#78909C", label="Other"))
    fig.legend(handles=legend_handles, loc="lower center",
               ncol=4, fontsize=FS_SMALL, bbox_to_anchor=(0.5, -0.06),
               framealpha=0.9)

    plt.tight_layout()

    fig_path = output_dir / "Figure10_validation_comparison"
    fig.savefig(str(fig_path) + ".pdf", dpi=MDPI_DPI, bbox_inches="tight")
    plt.close(fig)
    return fig_path.with_suffix(".pdf")
