"""
viz/tsne_fingerprint.py — Fig 5-1: t-SNE of Static Fingerprints
================================================================
t-SNE visualisation of 10-dim static fingerprints coloured by:
- missingness mechanism (MCAR / MNAR / real)
- source (eICU / synthetic / FAHZU)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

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

_METHOD_MARKER = {
    "mean_lr": "o", "mice_xgb": "s", "grape": "^",
    "graphsgan": "D", "missing_gct": "P", "ch4_ch3": "*", "ch3_ch4": "X",
    "gin": "v", "gcnii": "<", "appnp": ">", "h2gcn": "h",
}

_SOURCE_COLORS = {
    "eicu": "#2196F3",
    "synthetic": "#4CAF50",
    "fahzu": "#FF9800",
    "sahzu": "#F44336",
    "unknown": "#9E9E9E",
}

_SOURCE_MARKERS = {
    "eicu": "o",
    "synthetic": "D",
    "fahzu": "*",
    "unknown": "o",
}

_MECHANISM_MARKERS = {
    "MCAR": "o",
    "MNAR": "^",
    "real": "s",
    "fully_observed": "D",
    "unknown": ".",
}

# ICU unit type inferred from eicu subset index
_UNIT_COLORS = {
    "MICU":        "#2196F3",  # blue
    "SICU":        "#FF9800",  # orange
    "CCU":         "#F44336",  # red
    "Cardiac":     "#E91E63",  # pink
    "Neuro ICU":   "#9C27B0",  # purple
    "MICU-large":  "#00BCD4",  # cyan
    "Cross-unit":  "#795548",  # brown
    "Rare":        "#607D8B",  # blue-grey
    "Synthetic":   "#4CAF50",  # green
    "FAHZU":       "#FF5722",  # deep orange (hospital)
    "Other":       "#9E9E9E",  # grey
}

# Canonical display names for external validation datasets
_DS_DISPLAY_NAMES: dict = {
    "fahzu_kidney": "FAHZU-KD",
    "fahzu_crc":    "SAHZU-CRC",
}


_UNIT_MARKERS = {
    "MICU":        "o",
    "SICU":        "s",
    "CCU":         "^",
    "Cardiac":     "D",
    "Neuro ICU":   "P",
    "MICU-large":  "v",
    "Cross-unit":  "X",
    "Rare":        "h",
    "Synthetic":   "o",
    "FAHZU":       "*",
    "Other":       "o",
}


def _shorten_dim_name(name: str) -> str:
    """Abbreviate dynamic dimension name for mini panel titles."""
    name = name.replace("mcar_slope_", "MCAR·")
    name = name.replace("mnar_slope_", "MNAR·")
    name = name.replace("label_slope_", "label·")
    name = name.replace("_slope", "·slope")
    name = name.replace("_breakpoint", "·brk")
    name = name.replace("mnar_mcar_gap", "MNAR-MCAR·gap")
    name = name.replace("best_method_advantage", "best·adv")
    name = name.replace("label_mean", "label·mean")
    return name


def _get_unit_type(name: str) -> str:
    """Infer ICU unit type from dataset name."""
    if "synthetic" in name:
        return "Synthetic"
    if "fahzu" in name:
        return "FAHZU"
    # Extract trailing index from eicu_XX
    import re
    m = re.search(r"eicu_(\d+)$", name)
    if m:
        idx = int(m.group(1))
        if idx <= 2:
            return "MICU"
        elif idx <= 5:
            return "SICU"
        elif idx <= 8:
            return "CCU"
        elif idx <= 10:
            return "Cardiac"
        elif idx <= 12:
            return "Neuro ICU"
        elif idx <= 14:
            return "MICU-large"
        elif idx <= 16:
            return "Cross-unit"
        elif idx <= 19:
            return "Rare"
    return "Other"


def plot_tsne_fingerprint(
    static_fingerprints: np.ndarray,
    dataset_names: List[str],
    metadata: Optional[List[Dict]] = None,
    output_dir: Optional[Path] = None,
    perplexity: float = 15.0,
    random_state: int = 42,
    fahzu_fp: Optional[np.ndarray] = None,
    dynamic_fingerprints: Optional[np.ndarray] = None,
    dynamic_dim_names: Optional[List[str]] = None,
    dataset_sizes: Optional[Dict[str, int]] = None,
    augmented_fps: Optional[np.ndarray] = None,
    augmented_names: Optional[List[str]] = None,
) -> Path:
    """Generate Fig 5-1: t-SNE of static fingerprints.

    Parameters
    ----------
    static_fingerprints : np.ndarray, shape (D, 10)
    dataset_names : List[str]
    metadata : List[Dict], optional
    output_dir : Path
    perplexity : float
    random_state : int
    fahzu_fp : np.ndarray, shape (10,), optional — FAHZU query fingerprint
    dynamic_fingerprints : np.ndarray, shape (D, 31), optional
        If provided, renders a second sub-figure: 31 mini panels on the same
        t-SNE landscape, each coloured by one dynamic dimension.
    dynamic_dim_names : List[str], optional — names for the 31 dims
    augmented_fps : np.ndarray, shape (A, 10), optional — augmented instance FPs
    augmented_names : List[str], optional — names like "eicu_00__heavy_mcar"

    Returns
    -------
    Path to saved figure.
    """
    import matplotlib.gridspec as gridspec
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE

    _apply_thesis_style(plt)
    output_dir = Path(output_dir or "results/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Compute point sizes from dataset N ────────────────────────────────
    if dataset_sizes:
        ns = np.array([dataset_sizes.get(n, 500) for n in dataset_names], dtype=float)
    else:
        ns = np.full(len(dataset_names), 500.0)
    # Normalize by 95th-percentile of non-FAHZU N to prevent outliers from
    # compressing the range. Then clamp: min=20 (tiny), max=250 (large FAHZU).
    is_fahzu = np.array(["fahzu" in n for n in dataset_names])
    ref_ns = ns[~is_fahzu] if is_fahzu.any() and (~is_fahzu).any() else ns
    ns_ref = float(np.percentile(ref_ns, 95)) if len(ref_ns) > 0 else 1.0
    if ns_ref <= 0:
        ns_ref = 1.0
    sizes_pt = np.clip(20 + 200 * (ns / ns_ref), 20, 250).astype(float)

    # ── Embed: static FPs + augmented + optional FAHZU into t-SNE ──────────
    all_fps = list(static_fingerprints)
    D_base = len(static_fingerprints)

    # Augmented instances (appended after base)
    aug_start_idx = len(all_fps)
    has_aug = augmented_fps is not None and len(augmented_fps) > 0
    if has_aug:
        for row in augmented_fps:
            all_fps.append(row)
    aug_end_idx = len(all_fps)

    fahzu_idx = None
    if fahzu_fp is not None:
        all_fps.append(fahzu_fp)
        fahzu_idx = len(all_fps) - 1

    all_fps = np.array(all_fps)
    D_all = len(all_fps)

    if D_all < 3:
        from sklearn.decomposition import PCA
        coords_all = PCA(n_components=2).fit_transform(all_fps)
        method_name = "PCA"
    else:
        actual_perplexity = min(perplexity, D_all - 1)
        tsne = TSNE(n_components=2, perplexity=actual_perplexity,
                    random_state=random_state, max_iter=1000)
        coords_all = tsne.fit_transform(all_fps)
        method_name = "t-SNE"

    coords = coords_all[:D_base]          # 30 base datasets
    aug_coords = coords_all[aug_start_idx:aug_end_idx] if has_aug else None
    fahzu_coord = coords_all[fahzu_idx] if fahzu_idx is not None else None

    # ── Figure layout ──────────────────────────────────────────────────────
    N_COLS = 6  # narrower at MDPI single-column width
    has_dynamic = dynamic_fingerprints is not None
    n_dyn = dynamic_fingerprints.shape[1] if has_dynamic else 0
    n_dyn_rows = (n_dyn + N_COLS - 1) // N_COLS if has_dynamic else 0

    # Row heights: top section (source + unit) = 2.8, each mini row = 1.6
    top_h = 2.8
    dyn_h = 1.6 * n_dyn_rows if has_dynamic else 0
    fig_h = top_h + dyn_h + (0.4 if has_dynamic else 0)
    fig_w = MDPI_WIDTH

    fig = plt.figure(figsize=(fig_w, fig_h))

    if has_dynamic:
        gs_outer = gridspec.GridSpec(
            2, 1, figure=fig,
            height_ratios=[top_h, dyn_h],
            hspace=0.45,
        )
        gs_top = gridspec.GridSpecFromSubplotSpec(
            1, 2, subplot_spec=gs_outer[0], wspace=0.35
        )
        gs_dyn = gridspec.GridSpecFromSubplotSpec(
            n_dyn_rows, N_COLS, subplot_spec=gs_outer[1],
            hspace=0.05, wspace=0.05
        )
    else:
        gs_top = gridspec.GridSpec(1, 2, figure=fig, wspace=0.35)

    ax_src = fig.add_subplot(gs_top[0, 0])
    ax_unit = fig.add_subplot(gs_top[0, 1])

    # ── (a) Colour by source — ALL circles, uniform size ──────────────────
    BASE_SZ = 40  # uniform base size for all points

    seen_sources = set()
    for i, (name, xy) in enumerate(zip(dataset_names, coords)):
        source = _get_source(name, metadata[i] if metadata else None)
        color = _SOURCE_COLORS.get(source, _SOURCE_COLORS["unknown"])
        ax_src.scatter(xy[0], xy[1], c=color, marker="o",
                       s=BASE_SZ, alpha=0.85,
                       edgecolors="white", linewidths=0.5, zorder=4)
        seen_sources.add(source)

    # Augmented instances: "+" marker, smaller size to distinguish from base eICU circles
    if has_aug and aug_coords is not None and augmented_names is not None:
        for j, (aname, axy) in enumerate(zip(augmented_names, aug_coords)):
            asource = _get_source(aname, None)
            acolor = _SOURCE_COLORS.get(asource, _SOURCE_COLORS["unknown"])
            ax_src.scatter(axy[0], axy[1], c=acolor, marker="+",
                           s=BASE_SZ * 0.25, alpha=0.5,
                           linewidths=0.8, zorder=2)

    # Text labels for hospital validation points
    for i, (name, xy) in enumerate(zip(dataset_names, coords)):
        label_txt, label_color = None, None
        if "kidney" in name:
            label_txt, label_color = "FAHZU-KD", _SOURCE_COLORS["fahzu"]
        elif "crc" in name:
            label_txt, label_color = "SAHZU-CRC", _SOURCE_COLORS["sahzu"]
        if label_txt:
            ax_src.annotate(label_txt, xy, xytext=(5, 3),
                            textcoords="offset points", fontsize=FS_SMALL,
                            fontweight="bold",
                            color=label_color, zorder=6)

    # Source colour legend — all circles
    _source_labels = {"eicu": "eICU", "synthetic": "Synthetic", "fahzu": "FAHZU-KD", "sahzu": "SAHZU-CRC"}
    for source, color in _SOURCE_COLORS.items():
        if source in seen_sources and source in _source_labels:
            ax_src.scatter([], [], c=color, marker="o",
                           label=_source_labels[source], s=BASE_SZ,
                           edgecolors="white", linewidths=0.5)
    if has_aug:
        ax_src.scatter([], [], c="#2196F3", marker="+", s=BASE_SZ * 0.25,
                       alpha=0.5, label="Augmented", linewidths=0.8)
    ax_src.legend(title="Source", fontsize=FS_SMALL, title_fontsize=FS_TICK,
                  ncol=1, handlelength=1.2)
    # KDE only for eICU/synthetic base points (not real-world validation datasets)
    _kde_mask = np.array([
        _get_source(n, metadata[i] if metadata else None) not in ("fahzu", "sahzu")
        for i, n in enumerate(dataset_names)
    ])
    try:
        import seaborn as sns
        if _kde_mask.sum() >= 3:
            _kde_coords = coords[_kde_mask]
            sns.kdeplot(x=_kde_coords[:, 0], y=_kde_coords[:, 1], ax=ax_src,
                        levels=5, color='#444444', linewidths=0.9, alpha=0.55,
                        bw_method='scott')
        if has_aug and aug_coords is not None and len(aug_coords) >= 3:
            sns.kdeplot(x=aug_coords[:, 0], y=aug_coords[:, 1], ax=ax_src,
                        levels=5, color='#90CAF9', linewidths=0.7, alpha=0.4,
                        bw_method='scott', linestyles='dashed')
    except Exception:
        pass
    ax_src.set_xlabel(f"{method_name} dim 1", fontsize=FS_TICK)
    ax_src.set_ylabel(f"{method_name} dim 2", fontsize=FS_TICK)
    ax_src.set_title("(a)", fontweight="bold", fontsize=FS_LABEL)

    # ── (b) Colour by overall missingness rate ────────────────────────────
    miss_vals = static_fingerprints[:, 0].astype(float)  # global_missing_rate (f1)
    # Compute vmax including augmented for consistent colorbar
    all_miss = miss_vals
    if has_aug and augmented_fps is not None:
        aug_miss = augmented_fps[:, 0].astype(float)
        all_miss = np.concatenate([miss_vals, aug_miss])
    vmax_miss = max(all_miss.max(), 0.01)

    sc_miss = ax_unit.scatter(
        coords[:, 0], coords[:, 1],
        c=miss_vals, cmap="YlOrRd",
        vmin=0.0, vmax=vmax_miss,
        s=BASE_SZ, alpha=0.88, marker="o",
        edgecolors="white", linewidths=0.4,
    )
    # Augmented in panel (b): color by their missingness
    if has_aug and aug_coords is not None and augmented_fps is not None:
        ax_unit.scatter(
            aug_coords[:, 0], aug_coords[:, 1],
            c=aug_miss, cmap="YlOrRd",
            vmin=0.0, vmax=vmax_miss,
            s=BASE_SZ * 0.25, alpha=0.5, marker="+",
            linewidths=0.8, zorder=2,
        )
    cbar = plt.colorbar(sc_miss, ax=ax_unit, shrink=0.85, pad=0.03)
    cbar.set_label("Overall missing rate", fontsize=FS_SMALL)
    cbar.ax.tick_params(labelsize=FS_TINY)

    # Text labels for external validation points
    for i, (name, xy) in enumerate(zip(dataset_names, coords)):
        label_txt = _DS_DISPLAY_NAMES.get(name)
        if label_txt is None:
            if "kidney" in name:
                label_txt = "FAHZU-KD"
            elif "crc" in name:
                label_txt = "SAHZU-CRC"
        if label_txt:
            ax_unit.annotate(label_txt, xy, xytext=(5, 3),
                             textcoords="offset points", fontsize=FS_SMALL,
                             fontweight="bold", color="#333333", zorder=6)

    try:
        import seaborn as sns
        if _kde_mask.sum() >= 3:
            _kde_coords_b = coords[_kde_mask]
            sns.kdeplot(x=_kde_coords_b[:, 0], y=_kde_coords_b[:, 1], ax=ax_unit,
                        levels=5, color='#444444', linewidths=0.9, alpha=0.55,
                        bw_method='scott')
        if has_aug and aug_coords is not None and len(aug_coords) >= 3:
            sns.kdeplot(x=aug_coords[:, 0], y=aug_coords[:, 1], ax=ax_unit,
                        levels=5, color='#90CAF9', linewidths=0.7, alpha=0.4,
                        bw_method='scott', linestyles='dashed')
    except Exception:
        pass
    ax_unit.set_xlabel(f"{method_name} dim 1", fontsize=FS_TICK)
    ax_unit.set_ylabel(f"{method_name} dim 2", fontsize=FS_TICK)
    ax_unit.set_title("(b)", fontweight="bold", fontsize=FS_LABEL)

    # ── (c) Dynamic FP mini panels — same landscape ─────────────────────────
    if has_dynamic:
        dim_names = dynamic_dim_names or [f"g{i+1}" for i in range(n_dyn)]
        short_names = [_shorten_dim_name(n) for n in dim_names]

        D_dyn_pts = dynamic_fingerprints.shape[0]  # datasets with dynamic FP

        for k in range(n_dyn):
            row, col = divmod(k, N_COLS)
            ax_k = fig.add_subplot(gs_dyn[row, col])

            vals = dynamic_fingerprints[:, k].astype(float)
            vmin, vmax = np.nanpercentile(vals, 5), np.nanpercentile(vals, 95)
            if abs(vmax - vmin) < 1e-9:
                vmin, vmax = vals.min() - 1e-6, vals.max() + 1e-6

            # First: plot ALL base points without dynamic FP as grey
            MINI_SZ = BASE_SZ * 0.35
            if D_dyn_pts < D_base:
                ax_k.scatter(coords[D_dyn_pts:, 0], coords[D_dyn_pts:, 1],
                             c="#CCCCCC", marker="o",
                             s=MINI_SZ, alpha=0.5,
                             edgecolors="none", zorder=1)

            # Augmented instances as light grey in mini panels
            if has_aug and aug_coords is not None:
                ax_k.scatter(aug_coords[:, 0], aug_coords[:, 1],
                             c="#DDDDDD", marker="o",
                             s=MINI_SZ * 0.6, alpha=0.3,
                             edgecolors="none", zorder=1)

            # Then: plot points WITH dynamic FP, colored by value
            sc = ax_k.scatter(coords[:D_dyn_pts, 0], coords[:D_dyn_pts, 1],
                              c=vals, cmap="RdBu_r",
                              vmin=vmin, vmax=vmax,
                              s=MINI_SZ, alpha=0.9, marker="o",
                              edgecolors="none", zorder=3)

            try:
                import seaborn as sns
                sns.kdeplot(x=coords[:, 0], y=coords[:, 1], ax=ax_k,
                            levels=3, color='#444444', linewidths=0.5, alpha=0.3,
                            bw_method='scott')
                if has_aug and aug_coords is not None and len(aug_coords) >= 3:
                    sns.kdeplot(x=aug_coords[:, 0], y=aug_coords[:, 1], ax=ax_k,
                                levels=3, color='#90CAF9', linewidths=0.4, alpha=0.25,
                                bw_method='scott', linestyles='dashed')
            except Exception:
                pass

            ax_k.set_xticks([]); ax_k.set_yticks([])
            for spine in ax_k.spines.values():
                spine.set_linewidth(0.4)

        # Hide unused slots
        for k in range(n_dyn, n_dyn_rows * N_COLS):
            row, col = divmod(k, N_COLS)
            fig.add_subplot(gs_dyn[row, col]).set_visible(False)

    fig_path = output_dir / "FigureS9_tsne_fingerprint.pdf"
    fig.savefig(str(fig_path), dpi=MDPI_DPI, bbox_inches="tight")
    plt.close(fig)

    return fig_path


def _get_source(name: str, meta: Optional[Dict]) -> str:
    if meta and "source" in meta:
        src = str(meta["source"])
        if "eicu" in src:
            return "eicu"
        if "synthetic" in src:
            return "synthetic"
        if "sahzu" in src or "crc" in src:
            return "sahzu"
        if "fahzu" in src or "kidney" in src:
            return "fahzu"
    if "eicu" in name:
        return "eicu"
    if "synthetic" in name:
        return "synthetic"
    if "sahzu" in name or "crc" in name:
        return "sahzu"
    if "fahzu" in name or "kidney" in name:
        return "fahzu"
    return "unknown"


def _get_mechanism(name: str, meta: Optional[Dict]) -> str:
    if meta and "missing_mechanism" in meta:
        return str(meta["missing_mechanism"])
    if "mcar" in name.lower():
        return "MCAR"
    if "mnar" in name.lower():
        return "MNAR"
    return "unknown"


# ── Tag colour scheme for augmented instances ────────────────────────────────
_TAG_COLORS = {
    "baseline_halflabel": "#78909C",  # blue-grey
    "light_mcar":         "#42A5F5",  # light blue
    "moderate_mcar":      "#1565C0",  # medium blue
    "heavy_mcar":         "#0D47A1",  # dark blue
    "moderate_mnar":      "#FF9800",  # orange
    "heavy_mnar":         "#E53935",  # red
}


def plot_tsne_augmentation(
    base_fps: np.ndarray,
    base_names: List[str],
    augmented_fps: np.ndarray,
    augmented_names: List[str],
    augmented_display_mask: Optional[List[bool]] = None,
    output_dir: Optional[Path] = None,
    perplexity: float = 15.0,
    random_state: int = 42,
    show_synthetic: bool = False,
) -> Path:
    """t-SNE before/after augmentation (two-panel figure).

    Panel (a): base datasets only (colored by source).
    Panel (b): base (grey) + augmented (colored by degradation tag).
    t-SNE is fit on ALL points to preserve the embedding structure.

    Parameters
    ----------
    base_fps : np.ndarray, shape (D_base, F)
        Static fingerprints for ALL base datasets (including synthetic).
    base_names : List[str]
        Names of ALL base datasets (including synthetic).
    augmented_fps : np.ndarray, shape (D_aug, F)
        Static fingerprints for ALL augmented instances (including filtered).
    augmented_names : List[str]
        Names like "eicu_00__heavy_mcar" for ALL augmented instances.
    augmented_display_mask : List[bool], optional
        Boolean mask for which augmented instances to display.
        If None, all are displayed.
    output_dir : Path, optional
    perplexity : float
    random_state : int

    Returns
    -------
    Path to saved PDF.
    """
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE

    _apply_thesis_style(plt)
    output_dir = Path(output_dir or "results/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Decide which base datasets to include in the t-SNE computation.
    # When show_synthetic=False, EXCLUDE synthetic from the embedding entirely
    # (not just from display) — their distant fingerprints distort the layout.
    if show_synthetic:
        base_display_mask = [True] * len(base_names)
        base_embed_fps = base_fps
        base_embed_names = list(base_names)
    else:
        base_display_mask = [("synthetic" not in n) for n in base_names]
        keep_idx = [i for i, n in enumerate(base_names) if "synthetic" not in n]
        base_embed_fps = base_fps[keep_idx]
        base_embed_names = [base_names[i] for i in keep_idx]

    D_base_all = len(base_embed_fps)
    D_aug_all = len(augmented_fps)

    # Trim augmented to same dims as base
    n_dims = base_embed_fps.shape[1]
    aug_trimmed = augmented_fps[:, :n_dims]

    # Fit t-SNE on base + augmented together so that both panels share the
    # same embedding and panel (b) shows how augmentation populates the
    # instance space around the base datasets.
    all_fps = np.vstack([base_embed_fps, aug_trimmed])
    D_all = len(all_fps)

    actual_perplexity = min(perplexity, D_all - 1)
    tsne = TSNE(n_components=2, perplexity=actual_perplexity,
                random_state=random_state, max_iter=1000)
    coords_all = tsne.fit_transform(all_fps)

    coords_base_all = coords_all[:D_base_all]
    coords_aug_all = coords_all[D_base_all:]

    # All embedded base datasets are displayed (filtering already done above)
    coords_base = coords_base_all
    display_base_names = base_embed_names
    D_base_display = D_base_all

    if augmented_display_mask is not None:
        display_aug_idx = [i for i, show in enumerate(augmented_display_mask) if show]
    else:
        display_aug_idx = list(range(D_aug_all))
    coords_aug = coords_aug_all[display_aug_idx]
    display_aug_names = [augmented_names[i] for i in display_aug_idx]
    D_aug_display = len(display_aug_idx)

    # ── Figure ───────────────────────────────────────────────────────────
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(MDPI_WIDTH, 3.2))

    BASE_SZ = 50

    # ── Panel (a): base datasets only, colored by source ─────────────────
    for i, (name, xy) in enumerate(zip(display_base_names, coords_base)):
        source = _get_source(name, None)
        color = _SOURCE_COLORS.get(source, _SOURCE_COLORS["unknown"])
        ax_a.scatter(xy[0], xy[1], c=color, marker="o",
                     s=BASE_SZ, alpha=0.9,
                     edgecolors="white", linewidths=0.5, zorder=4)

    # Source legend
    _source_labels = {"eicu": "eICU", "synthetic": "Synthetic",
                      "fahzu": "FAHZU-Kidney", "sahzu": "SAHZU-CRC"}
    seen = {_get_source(n, None) for n in display_base_names}
    for source in ["eicu", "synthetic", "fahzu", "sahzu"]:
        if source in seen:
            ax_a.scatter([], [], c=_SOURCE_COLORS[source], marker="o",
                         s=BASE_SZ, label=_source_labels[source],
                         edgecolors="white", linewidths=0.5)
    ax_a.legend(fontsize=FS_SMALL, loc="best")
    ax_a.set_xlabel("t-SNE dim 1", fontsize=FS_TICK)
    ax_a.set_ylabel("t-SNE dim 2", fontsize=FS_TICK)
    ax_a.set_title("(a)", fontweight="bold", fontsize=FS_LABEL)
    ax_a.grid(True, alpha=0.15)

    # ── Panel (b): base (grey) + augmented (colored by tag) ──────────────
    # Base as grey background
    ax_b.scatter(coords_base[:, 0], coords_base[:, 1],
                 c="#BDBDBD", marker="o", s=BASE_SZ * 0.7, alpha=0.5,
                 edgecolors="white", linewidths=0.3, zorder=2,
                 label=f"Base (N={D_base_display})")

    # Augmented colored by tag
    for j, (aname, axy) in enumerate(zip(display_aug_names, coords_aug)):
        tag = _extract_tag(aname)
        color = _TAG_COLORS.get(tag, "#9E9E9E")
        ax_b.scatter(axy[0], axy[1], c=color, marker="o",
                     s=BASE_SZ * 0.55, alpha=0.75,
                     edgecolors="white", linewidths=0.3, zorder=3)

    # Tag legend
    tag_labels = {
        "baseline_halflabel": "Baseline (50% label)",
        "light_mcar":         "Light MCAR",
        "moderate_mcar":      "Moderate MCAR",
        "heavy_mcar":         "Heavy MCAR",
        "moderate_mnar":      "Moderate MNAR",
        "heavy_mnar":         "Heavy MNAR",
    }
    handles = [mpatches.Patch(color="#BDBDBD", label=f"Base (N={D_base_display})")]
    seen_tags = {_extract_tag(n) for n in display_aug_names}
    for tag in ["baseline_halflabel", "light_mcar", "moderate_mcar",
                "heavy_mcar", "moderate_mnar", "heavy_mnar"]:
        if tag in seen_tags:
            handles.append(mpatches.Patch(color=_TAG_COLORS[tag],
                                          label=tag_labels[tag]))
    ax_b.legend(handles=handles, fontsize=FS_SMALL, loc="best", ncol=1)
    ax_b.set_xlabel("t-SNE dim 1", fontsize=FS_TICK)
    ax_b.set_ylabel("t-SNE dim 2", fontsize=FS_TICK)
    ax_b.set_title("(b)", fontweight="bold", fontsize=FS_LABEL)
    ax_b.grid(True, alpha=0.15)

    fig.tight_layout()

    fig_path = output_dir / "Figure3_tsne_augmentation.pdf"
    fig.savefig(str(fig_path), dpi=MDPI_DPI, bbox_inches="tight")
    plt.close(fig)
    return fig_path


def _extract_tag(instance_name: str) -> str:
    """Extract degradation tag from augmented instance name like 'eicu_00__heavy_mcar'."""
    if "__" in instance_name:
        return instance_name.split("__", 1)[1]
    return "unknown"
