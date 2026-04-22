"""
viz/heatmap.py — Fig 5-2: Decoupling Heatmap, Fig 5-3: Winner Map
==================================================================
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .mdpi_style import (
    FS_LABEL,
    FS_SMALL,
    FS_TICK,
    FS_TINY,
    FS_TITLE,
    MDPI_DPI,
    MDPI_WIDTH,
)
from .mdpi_style import (
    apply_mdpi_style as _apply_thesis_style,
)

_STATIC_DISPLAY = {
    "global_missing_rate": "Global Missing Rate",
    "label_rate": "Label Rate",
    "feature_miss_rate_variance": "Feature Miss-Rate Variance",
    "max_feature_missing_rate": "Max Feature Missing Rate",
    "mean_missing_correlation": "Mean Missing Correlation",
    "max_missing_correlation": "Max Missing Correlation",
    "missing_label_correlation": "Missing\u2013Label Correlation",
    "class_imbalance_ratio": "Class Imbalance Ratio",
    "missing_pattern_diversity": "Pattern Diversity",
    "dominant_pattern_fraction": "Dominant Pattern Fraction",
}

_DYNAMIC_DISPLAY = {
    "baseline_composite_dispersion": "Baseline Dispersion",
    "stress_composite_dispersion": "Stress Dispersion",
    "mean_auc_degradation": "AUC Degradation",
    "mean_brier_degradation": "Brier Degradation",
    "mnar_mcar_gap": "MNAR\u2013MCAR Gap",
    "winner_stability": "Winner Stability",
    "winner_diversity": "Winner Diversity",
    "label_efficiency_spread": "Label Efficiency Spread",
    "pareto_frontier_size": "Pareto Frontier Size",
    "calibration_discordance": "Calibration Discordance",
}


def plot_decoupling_heatmap(
    base_static: np.ndarray,
    base_dynamic: np.ndarray,
    base_names: List[str],
    aug_static: np.ndarray,
    aug_meta: List[Any],
    output_dir: Optional[Path] = None,
) -> Path:
    """Fig 5-2: Decoupling triptych (static FP | dynamic FP | coupling).

    Three panels matching thesis fig5-8 layout:
      (a) Static fingerprint  — Spectral_r, min-max normalized
      (b) Dynamic fingerprint — RdBu_r, min-max normalized
      (c) Coupling correlation — PuOr_r, Spearman, top-15% annotated

    Parameters
    ----------
    base_static : (N_base, 10) static fingerprints for base datasets
    base_dynamic : (N_base, 10) dynamic fingerprints for base datasets
    base_names : list of N_base dataset names
    aug_static : (N_aug, 11) augmented static FPs — col 10 = Little's test
    aug_meta : list of N_aug dicts with 'dataset_name' and 'base_dataset'
    output_dir : Path

    Returns
    -------
    Path to PDF file.
    """
    import matplotlib.gridspec as gridspec
    import matplotlib.pyplot as plt
    import seaborn as sns
    from matplotlib.transforms import blended_transform_factory
    from scipy.stats import spearmanr

    _apply_thesis_style(plt)
    output_dir = Path(output_dir or "results/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Constants ─────────────────────────────────────────────
    DEAD_STATIC = [1, 6]   # f₂ ≡ 1, f₇ ≡ 0
    ACTIVE_STATIC = [i for i in range(10) if i not in DEAD_STATIC]

    # Full names for panels (a)/(b)
    _s_all = [
        "$f_1$ Global Missing Rate",
        "$f_2$ Label Rate",
        "$f_3$ Feature Miss\u2212Rate Variance",
        "$f_4$ Max Feature Missing Rate",
        "$f_5$ Mean Missing Correlation",
        "$f_6$ Max Missing Correlation",
        "$f_7$ Missing\u2212Label Correlation",
        "$f_8$ Class Imbalance Ratio",
        "$f_9$ Missing Pattern Diversity",
        "$f_{10}$ Dominant Pattern Fraction",
    ]
    static_labels = [_s_all[i] for i in ACTIVE_STATIC]
    dynamic_labels = [
        "$d_1$ Baseline Composite Dispersion",
        "$d_2$ Stress Composite Dispersion",
        "$d_3$ AUC Degradation",
        "$d_4$ Brier Degradation",
        "$d_5$ MNAR\u2212MCAR Gap",
        "$d_6$ Winner Stability",
        "$d_7$ Winner Diversity",
        "$d_8$ Label Efficiency Spread",
        "$d_9$ Pareto Frontier Size",
        "$d_{10}$ Calibration Discordance",
    ]
    # Short labels for panel (c)
    _s_short = ["$f_1$", "$f_2$", "$f_3$", "$f_4$", "$f_5$",
                "$f_6$", "$f_7$", "$f_8$", "$f_9$", "$f_{10}$"]
    static_labels_short = [_s_short[i] for i in ACTIVE_STATIC]
    dynamic_labels_short = ["$d_1$", "$d_2$", "$d_3$", "$d_4$", "$d_5$",
                            "$d_6$", "$d_7$", "$d_8$", "$d_9$", "$d_{10}$"]

    # ── Prep data ─────────────────────────────────────────────
    aug_static_raw = aug_static[:, :10]
    aug_littles = aug_static[:, 10]
    aug_names = [item["dataset_name"] for item in aug_meta]
    aug_bases = [item.get("base_dataset", item["dataset_name"])
                 for item in aug_meta]

    # Little's test for each eICU base
    base_littles: Dict[str, float] = {}
    for i, (an, ab) in enumerate(zip(aug_names, aug_bases)):
        if an.endswith("__baseline_halflabel"):
            base_littles[ab] = aug_littles[i]

    # Clean dynamic NaN
    base_dyn_clean = base_dynamic.copy().astype(float)
    for j in range(base_dyn_clean.shape[1]):
        m = np.isnan(base_dyn_clean[:, j])
        if m.any():
            base_dyn_clean[m, j] = np.nanmedian(base_dyn_clean[:, j])
    base_name2idx = {n: i for i, n in enumerate(base_names)}

    # ── Build combined rows, sorted by Little's test ──────────
    eicu_sorted = sorted(
        [n for n in base_names if n.startswith("eicu_")],
        key=lambda n: base_littles.get(n, 0.0),
    )
    s_rows, d_rows = [], []
    for en in eicu_sorted:
        bi = base_name2idx[en]
        s_rows.append(base_static[bi])
        d_rows.append(base_dyn_clean[bi])
        aug_for_base = [(i, aug_littles[i])
                        for i, (an, ab) in enumerate(zip(aug_names, aug_bases))
                        if ab == en and an != en]
        aug_for_base.sort(key=lambda x: x[1])
        for i, _ in aug_for_base:
            s_rows.append(aug_static_raw[i])
            d_rows.append(base_dyn_clean[bi])

    eicu_synth_boundary = len(s_rows)

    synth_sorted = sorted(
        [n for n in base_names if n.startswith("synthetic_")],
        key=lambda n: base_static[base_name2idx[n], 0],
    )
    for sn in synth_sorted:
        bi = base_name2idx[sn]
        s_rows.append(base_static[bi])
        d_rows.append(base_dyn_clean[bi])

    combined_static = np.array(s_rows)
    combined_dynamic = np.array(d_rows)
    N = len(s_rows)

    # ── Normalize per-column min-max ──────────────────────────
    def _mnorm(arr):
        o = arr.copy().astype(float)
        for j in range(arr.shape[1]):
            c = arr[:, j]
            lo, hi = np.nanmin(c), np.nanmax(c)
            o[:, j] = (c - lo) / (hi - lo) if hi - lo > 1e-12 else 0.5
        return o

    static_norm = _mnorm(combined_static[:, ACTIVE_STATIC])
    dynamic_norm = _mnorm(combined_dynamic)

    # ── Coupling matrix (f rows × d cols) ─────────────────────
    bs = base_static[:, ACTIVE_STATIC]
    bd = base_dyn_clean.copy()
    n_s, n_d = len(ACTIVE_STATIC), base_dyn_clean.shape[1]
    coupling = np.zeros((n_d, n_s))
    for di in range(n_d):
        for si in range(n_s):
            rho, _ = spearmanr(bs[:, si], bd[:, di])
            coupling[di, si] = rho if not np.isnan(rho) else 0.0
    coupling_T = coupling.T  # (n_s, n_d)

    # ── Figure ────────────────────────────────────────────────
    fig_w = MDPI_WIDTH
    fig_h = MDPI_WIDTH * 0.72
    fig = plt.figure(figsize=(fig_w, fig_h))

    gs_top = gridspec.GridSpec(1, 2, figure=fig,
        width_ratios=[n_s, n_d], wspace=0.12,
        left=0.12, right=0.98, top=0.86, bottom=0.58)
    gs_bot = gridspec.GridSpec(1, 3, figure=fig,
        width_ratios=[0.3, 5, 0.3], wspace=0.03,
        left=0.12, right=0.98, top=0.44, bottom=0.04)

    def _add_box(ax):
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.8)
            sp.set_color("black")

    # ── Panel (a): Static ─────────────────────────────────────
    ax_a = fig.add_subplot(gs_top[0])
    im_a = ax_a.imshow(static_norm, aspect="auto", cmap="Spectral_r",
                        vmin=0, vmax=1, interpolation="nearest")
    ax_a.set_xticks(range(len(static_labels)))
    ax_a.set_xticklabels(static_labels, fontsize=FS_TICK, rotation=45, ha="left")
    ax_a.xaxis.set_ticks_position("top")
    ax_a.tick_params(axis="x", length=0, pad=2)
    ax_a.set_yticks([])
    _add_box(ax_a)
    # Title placed via fig.text below after canvas.draw()
    ax_a.axhline(y=eicu_synth_boundary - 0.5, color="black", linewidth=0.6)
    mid_ea = eicu_synth_boundary / 2
    mid_s = eicu_synth_boundary + (N - eicu_synth_boundary) / 2
    trans_a = blended_transform_factory(ax_a.transAxes, ax_a.transData)
    ax_a.text(-0.06, mid_ea, "Baseline+Aug", ha="right", va="center",
              fontsize=FS_TICK + 1, rotation=90, transform=trans_a)
    ax_a.text(-0.06, mid_s, "Synthetic", ha="right", va="center",
              fontsize=FS_TICK + 1, rotation=90, transform=trans_a)

    # ── Panel (b): Dynamic ────────────────────────────────────
    ax_b = fig.add_subplot(gs_top[1])
    im_b = ax_b.imshow(dynamic_norm, aspect="auto", cmap="RdBu_r",
                        vmin=0, vmax=1, interpolation="nearest")
    ax_b.set_xticks(range(len(dynamic_labels)))
    ax_b.set_xticklabels(dynamic_labels, fontsize=FS_TICK, rotation=45, ha="left")
    ax_b.xaxis.set_ticks_position("top")
    ax_b.tick_params(axis="x", length=0, pad=2)
    ax_b.set_yticks([])
    _add_box(ax_b)
    # Title placed via fig.text below after canvas.draw()
    ax_b.axhline(y=eicu_synth_boundary - 0.5, color="black", linewidth=0.6)

    # ── Colorbars for (a)(b) ──────────────────────────────────
    fig.canvas.draw()

    def _pos(ax):
        return ax.get_position()

    pa = _pos(ax_a)
    pb = _pos(ax_b)

    # Titles at fixed y so (a) and (b) are aligned, above rotated labels
    title_y = 1.12
    fig.text(pa.x0 + pa.width / 2, title_y, "(a) Static Fingerprint",
             ha="center", va="bottom", fontsize=FS_TITLE)
    fig.text(pb.x0 + pb.width / 2, title_y, "(b) Dynamic Fingerprint",
             ha="center", va="bottom", fontsize=FS_TITLE)
    cb_h = 0.008
    cb_gap = 0.006

    cw_a = pa.width * 0.50
    cx_a = pa.x0 + (pa.width - cw_a) / 2
    cax_a = fig.add_axes([cx_a, pa.y0 - cb_gap - cb_h, cw_a, cb_h])
    cb_a = fig.colorbar(im_a, cax=cax_a, orientation="horizontal")
    cb_a.set_ticks([0, 0.5, 1.0])
    cb_a.set_label("Normalized Value", fontsize=FS_SMALL, labelpad=1)
    cb_a.ax.tick_params(labelsize=FS_SMALL, length=1.5)
    cb_a.outline.set_linewidth(0.4)

    cw_b = pb.width * 0.50
    cx_b = pb.x0 + (pb.width - cw_b) / 2
    cax_b = fig.add_axes([cx_b, pb.y0 - cb_gap - cb_h, cw_b, cb_h])
    cb_b = fig.colorbar(im_b, cax=cax_b, orientation="horizontal")
    cb_b.set_ticks([0, 0.5, 1.0])
    cb_b.set_label("Normalized Value", fontsize=FS_SMALL, labelpad=1)
    cb_b.ax.tick_params(labelsize=FS_SMALL, length=1.5)
    cb_b.outline.set_linewidth(0.4)

    # ── Panel (c): Coupling ───────────────────────────────────
    ax_c = fig.add_subplot(gs_bot[1])

    dyn_zero = np.all(np.abs(coupling) < 0.01, axis=1)
    mask_T = np.zeros_like(coupling_T, dtype=bool)
    for i in range(n_d):
        if dyn_zero[i]:
            mask_T[:, i] = True

    abs_vals = np.abs(coupling_T)
    abs_valid = abs_vals[~mask_T]
    threshold = np.percentile(abs_valid, 85) if abs_valid.size > 0 else 0.6
    annot_array = np.full_like(coupling_T, "", dtype=object)
    for ri in range(coupling_T.shape[0]):
        for ci in range(coupling_T.shape[1]):
            if not mask_T[ri, ci] and abs_vals[ri, ci] >= threshold:
                annot_array[ri, ci] = f"{coupling_T[ri, ci]:.2f}".replace("-", "\u2212")

    sns.heatmap(
        coupling_T, ax=ax_c, cmap="PuOr_r", center=0, vmin=-1, vmax=1,
        annot=annot_array, fmt="",
        annot_kws={"fontsize": FS_TINY, "fontweight": "bold"},
        mask=mask_T, linewidths=0.4, linecolor="white",
        xticklabels=dynamic_labels_short, yticklabels=static_labels_short,
        cbar=False, square=True,
    )
    ax_c.xaxis.set_ticks_position("top")
    ax_c.tick_params(axis="x", length=0, pad=2, labelsize=FS_TICK)
    ax_c.tick_params(axis="y", length=0, pad=2, labelsize=FS_TICK)
    ax_c.set_yticklabels(ax_c.get_yticklabels(), rotation=0)
    _add_box(ax_c)
    ax_c.set_title("(c) Static\u2013Dynamic Coupling", fontsize=FS_TITLE, pad=14)

    # (c) colorbar
    pc = _pos(ax_c)
    cw_c = pc.width * 0.50
    cx_c = pc.x0 + (pc.width - cw_c) / 2
    cax_c = fig.add_axes([cx_c, pc.y0 - cb_gap - cb_h, cw_c, cb_h])
    sm_c = plt.cm.ScalarMappable(cmap="PuOr_r", norm=plt.Normalize(-1, 1))
    sm_c.set_array([])
    cb_c = fig.colorbar(sm_c, cax=cax_c, orientation="horizontal")
    cb_c.set_ticks([-1, -0.5, 0, 0.5, 1])
    cb_c.ax.set_xticklabels(["\u22121.0", "\u22120.5", "0.0", "0.5", "1.0"])
    cb_c.set_label("Spearman $\\rho$", fontsize=FS_SMALL, labelpad=1)
    cb_c.ax.tick_params(labelsize=FS_SMALL, length=1.5)
    cb_c.outline.set_linewidth(0.4)

    fig_path = output_dir / "Figure4_decoupling_heatmap.pdf"
    fig.savefig(str(fig_path), dpi=MDPI_DPI, bbox_inches="tight")
    plt.close(fig)
    return fig_path


def plot_winner_map(
    winner_map: Dict[Tuple, str],
    miss_rates: List[float],
    label_rates: List[float],
    mechanisms: Optional[List[str]] = None,
    output_dir: Optional[Path] = None,
    suffix: str = "",
) -> Path:
    """Fig 5-3: Winner Map (method × missing_rate × label_rate).

    Parameters
    ----------
    winner_map : Dict[(miss_rate, label_rate, mechanism), method_name]
    miss_rates : List[float]
    label_rates : List[float]
    mechanisms : List[str], optional
    output_dir : Path

    Returns
    -------
    Path to PNG file.
    """
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    _apply_thesis_style(plt)
    output_dir = Path(output_dir or "results/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    all_methods = sorted(set(winner_map.values()))
    method_to_idx = {m: i for i, m in enumerate(all_methods)}
    n_methods = len(all_methods)

    mechs = mechanisms or ["MCAR", "MNAR"]
    n_mechs = len(mechs)

    fig, axes = plt.subplots(1, n_mechs, figsize=(MDPI_WIDTH, 3.8))
    if n_mechs == 1:
        axes = [axes]

    # Color palette
    cmap = plt.get_cmap("tab20", n_methods)

    for panel_idx, (ax, mech) in enumerate(zip(axes, mechs)):
        Z = np.zeros((len(label_rates), len(miss_rates)))
        for i, lr in enumerate(label_rates):
            for j, mr in enumerate(miss_rates):
                key = (mr, lr, mech)
                method = winner_map.get(key, all_methods[0] if all_methods else "mean_lr")
                Z[i, j] = method_to_idx.get(method, 0)

        im = ax.imshow(
            Z,
            aspect="auto",
            origin="lower",
            cmap=ListedColormap([cmap(i) for i in range(n_methods)]),
            vmin=-0.5,
            vmax=n_methods - 0.5,
        )

        # Add method abbreviation text in each cell
        from viz.curves import _METHOD_ABBREVS
        for i_lr in range(len(label_rates)):
            for j_mr in range(len(miss_rates)):
                m_idx = int(Z[i_lr, j_mr])
                m_name = all_methods[m_idx]
                abbrev = _METHOD_ABBREVS.get(m_name, m_name[:3])
                ax.text(j_mr, i_lr, abbrev, ha="center", va="center",
                        fontsize=FS_TINY, color="white", fontweight="bold")

        ax.set_xticks(range(len(miss_rates)))
        ax.set_xticklabels([f"{r:.0%}" for r in miss_rates], fontsize=FS_TICK)
        ax.set_yticks(range(len(label_rates)))
        ax.set_yticklabels([f"{r:.0%}" for r in label_rates], fontsize=FS_TICK)
        ax.set_xlabel("Missing Rate", fontsize=FS_LABEL)
        ax.set_ylabel("Label Rate", fontsize=FS_LABEL)
        # Count unique winners and dominant method
        unique_winners = len(set(
            winner_map.get((mr, lr, mech), "")
            for mr in miss_rates for lr in label_rates
            if winner_map.get((mr, lr, mech), "")
        ))
        from collections import Counter
        winner_counts = Counter(
            winner_map.get((mr, lr, mech), "")
            for mr in miss_rates for lr in label_rates
            if winner_map.get((mr, lr, mech), "")
        )
        from viz.curves import _METHOD_DISPLAY_NAMES
        panel_letter = chr(ord("a") + panel_idx)
        ax.set_title(f"({panel_letter})", fontweight="bold", fontsize=FS_LABEL)

    # Legend
    patches = [
        mpatches.Patch(color=cmap(i), label=_METHOD_DISPLAY_NAMES.get(m, m))
        for i, m in enumerate(all_methods)
    ]
    fig.legend(handles=patches, loc="lower center",
               ncol=min(4, n_methods), fontsize=FS_SMALL,
               title="Best Method", bbox_to_anchor=(0.5, -0.12))

    plt.tight_layout()

    fig_path = output_dir / f"Figure2_winner_map{suffix}"
    fig.savefig(str(fig_path) + ".pdf", dpi=MDPI_DPI, bbox_inches="tight")
    # PNG removed
    plt.close(fig)
    return fig_path.with_suffix(".pdf")


def _wrap_label(s: str, max_line: int = 14) -> str:
    """Wrap a long label with newline instead of truncating."""
    if len(s) <= max_line:
        return s
    parts = s.split("_")
    lines, current = [], ""
    for part in parts:
        candidate = f"{current}_{part}" if current else part
        if len(candidate) > max_line and current:
            lines.append(current)
            current = part
        else:
            current = candidate
    if current:
        lines.append(current)
    return "\n".join(lines)
