#!/usr/bin/env python3
"""
Analysis: Static Fingerprint Dimension Redundancy Check (TASK-12)
=================================================================
Checks whether any of the 10 static fingerprint dimensions are redundant
(highly correlated or high VIF), which would justify using a lower-dimensional
subset for kNN matching.

Outputs
-------
  results/analysis/fingerprint_redundancy.json   — correlation matrix + VIF table
  results/analysis/fingerprint_correlation.png   — 10×10 heatmap
  results/analysis/fingerprint_vif.png           — bar chart of VIF values

Interpretation
--------------
  |r| > 0.9   : near-perfect linear redundancy; consider merging or dropping
  VIF > 5     : moderate multi-collinearity; dimension influenced by others
  VIF > 10    : high multi-collinearity; strong candidate for removal

Dependencies
------------
  results/fingerprints/static_fingerprints.npy  (Exp03 output)

Usage
-----
    python experiments/mf_main/analysis/fingerprint_redundancy.py
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import List, Tuple

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

# VIF thresholds for interpretation
VIF_MODERATE = 5.0
VIF_HIGH     = 10.0


# ── VIF computation ───────────────────────────────────────────────────────────

def compute_vif(X: "np.ndarray") -> "np.ndarray":
    """Compute Variance Inflation Factor for each column of X.

    VIF_j = 1 / (1 - R²_j)  where R²_j is from regressing column j on all others.

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)

    Returns
    -------
    vif : np.ndarray, shape (n_features,)
    """
    import numpy as np

    n, p = X.shape
    vif = np.zeros(p)

    for j in range(p):
        y_j = X[:, j]
        # Mean-center for numerical stability
        y_mean = y_j.mean()
        ss_tot = float(np.sum((y_j - y_mean) ** 2))

        if ss_tot < 1e-10:
            # Constant column → VIF undefined; mark as 0 (no variation to explain)
            vif[j] = 0.0
            continue

        # Regress y_j on all other columns + intercept
        others_idx = [k for k in range(p) if k != j]
        X_other = X[:, others_idx]
        # Add intercept column
        intercept = np.ones((n, 1))
        X_reg = np.hstack([intercept, X_other])

        try:
            # OLS via least-squares
            beta, _, _, _ = np.linalg.lstsq(X_reg, y_j, rcond=None)
            y_hat = X_reg @ beta
            ss_res = float(np.sum((y_j - y_hat) ** 2))
            r2 = max(0.0, 1.0 - ss_res / ss_tot)
        except np.linalg.LinAlgError:
            r2 = 0.0

        vif[j] = 1.0 / (1.0 - r2) if r2 < 1.0 - 1e-8 else 999.0

    return vif


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Static FP redundancy check")
    parser.add_argument(
        "--fp-dir",
        default=str(PROJECT_ROOT / "results" / "fingerprints"),
        help="Directory containing static_fingerprints.npy and dataset_names.json",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "results" / "analysis"),
    )
    args = parser.parse_args()

    import numpy as np
    from fingerprint.static import STATIC_DIM_NAMES

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 60)
    log.info("Analysis — Static FP Redundancy Check (TASK-12)")
    log.info("=" * 60)

    # ── Load static fingerprints ──────────────────────────────────────────────
    fp_dir = Path(args.fp_dir)
    fp_path = fp_dir / "static_fingerprints.npy"

    if not fp_path.exists():
        log.error(f"static_fingerprints.npy not found at {fp_dir}. Run Exp03 first.")
        sys.exit(1)

    X = np.load(fp_path)  # (D, 10)
    log.info(f"Loaded static fingerprints: shape {X.shape}")

    D, p = X.shape
    if p != len(STATIC_DIM_NAMES):
        log.warning(
            f"  Fingerprint has {p} dims but STATIC_DIM_NAMES has {len(STATIC_DIM_NAMES)}"
        )

    dim_names = STATIC_DIM_NAMES[:p]

    # ── Pearson correlation matrix ────────────────────────────────────────────
    log.info("\n  Computing 10×10 Pearson correlation matrix …")
    corr = np.corrcoef(X.T)  # (10, 10)

    # Identify pairs with |r| > 0.9 (excluding diagonal)
    high_corr_pairs: List[Tuple[str, str, float]] = []
    for i in range(p):
        for j in range(i + 1, p):
            r = float(corr[i, j])
            if abs(r) > 0.9:
                high_corr_pairs.append((dim_names[i], dim_names[j], round(r, 4)))

    if high_corr_pairs:
        log.info(f"\n  High-correlation pairs (|r| > 0.9): {len(high_corr_pairs)}")
        for d1, d2, r in high_corr_pairs:
            log.info(f"    {d1}  ↔  {d2}  r={r:.4f}")
    else:
        log.info("  No dimension pairs with |r| > 0.9 found")

    # ── VIF ───────────────────────────────────────────────────────────────────
    log.info("\n  Computing VIF for each dimension …")
    vif = compute_vif(X)

    log.info("\n  VIF table:")
    log.info(f"  {'Dimension':<30} {'VIF':>8}  Flag")
    log.info(f"  {'-'*50}")
    for name, v in zip(dim_names, vif):
        flag = ""
        if v >= VIF_HIGH:
            flag = " *** HIGH (>10)"
        elif v >= VIF_MODERATE:
            flag = " ** moderate (>5)"
        log.info(f"  {name:<30} {v:>8.2f}{flag}")

    high_vif = [(n, float(v)) for n, v in zip(dim_names, vif) if v >= VIF_HIGH]
    mod_vif  = [(n, float(v)) for n, v in zip(dim_names, vif)
                if VIF_MODERATE <= v < VIF_HIGH]

    log.info(f"\n  VIF >= {VIF_HIGH} (high multi-collinearity): {[n for n, _ in high_vif]}")
    log.info(f"  VIF >= {VIF_MODERATE} (moderate):              {[n for n, _ in mod_vif]}")

    # ── Summary ───────────────────────────────────────────────────────────────
    if high_corr_pairs or high_vif:
        log.info(
            "\n  RECOMMENDATION: The following dimensions show redundancy and "
            "are candidates for removal or merging:"
        )
        seen: set = set()
        for d1, d2, _ in high_corr_pairs:
            log.info(f"    - {d1} and {d2} (high correlation)")
            seen.update([d1, d2])
        for n, _ in high_vif:
            if n not in seen:
                log.info(f"    - {n} (high VIF)")
    else:
        log.info(
            "\n  CONCLUSION: No strong redundancy detected. All 10 dimensions "
            "contribute non-redundant information to the kNN recommender."
        )

    # ── Save JSON ─────────────────────────────────────────────────────────────
    output = {
        "n_datasets": D,
        "n_dimensions": p,
        "dim_names": dim_names,
        "correlation_matrix": corr.round(4).tolist(),
        "vif_table": [
            {
                "dimension": name,
                "vif": round(float(v), 4),
                "flag": (
                    "high" if v >= VIF_HIGH else
                    "moderate" if v >= VIF_MODERATE else
                    "ok"
                ),
            }
            for name, v in zip(dim_names, vif)
        ],
        "high_correlation_pairs": [
            {"dim1": d1, "dim2": d2, "r": r} for d1, d2, r in high_corr_pairs
        ],
        "thresholds": {"high_corr": 0.9, "vif_moderate": VIF_MODERATE, "vif_high": VIF_HIGH},
    }
    out_path = output_dir / "fingerprint_redundancy.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    log.info(f"\n  Results saved → {out_path}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    _plot_heatmap(corr, dim_names, output_dir)
    _plot_vif(vif, dim_names, output_dir)

    log.info("=" * 60)
    log.info("FP redundancy check complete.")


def _plot_heatmap(
    corr: "np.ndarray",
    dim_names: List[str],
    output_dir: Path,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        short_names = [
            n.replace("global_missing_rate", "miss_rate")
             .replace("label_rate", "label_rate")
             .replace("class_imbalance", "cls_imbal")
             .replace("N_log_norm", "N_log")
             .replace("mnar_score", "mnar")
             .replace("mnar_intensity", "mnar_int")
             .replace("monotone_pattern", "monotone")
             .replace("feature_correlation_mean", "feat_corr")
             .replace("missing_correlation", "miss_corr")
             .replace("block_structure", "block")
            for n in dim_names
        ]

        fig, ax = plt.subplots(figsize=(5.854, 5.854))
        im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
        plt.colorbar(im, ax=ax, label="Pearson r")

        ax.set_xticks(range(len(short_names)))
        ax.set_yticks(range(len(short_names)))
        ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=9)
        ax.set_yticklabels(short_names, fontsize=9)

        # Annotate cells
        for i in range(len(dim_names)):
            for j in range(len(dim_names)):
                r = corr[i, j]
                color = "white" if abs(r) > 0.6 else "black"
                ax.text(j, i, f"{r:.2f}", ha="center", va="center",
                        fontsize=7, color=color)

        ax.set_title("Static Fingerprint Dimension Correlation Matrix", fontsize=12)
        plt.tight_layout()

        fig_path = output_dir / "fingerprint_correlation.png"
        plt.savefig(fig_path, dpi=300, bbox_inches="tight")
        plt.close()
        log.info(f"  Heatmap saved → {fig_path}")

    except ImportError:
        log.warning("matplotlib not available; skipping correlation heatmap")


def _plot_vif(
    vif: "np.ndarray",
    dim_names: List[str],
    output_dir: Path,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        short_names = [n.split("_")[-1] if len(n) > 12 else n for n in dim_names]
        colors = [
            "#d62728" if v >= VIF_HIGH
            else "#ff7f0e" if v >= VIF_MODERATE
            else "#2ca02c"
            for v in vif
        ]

        fig, ax = plt.subplots(figsize=(5.854, 2.5))
        bars = ax.bar(range(len(dim_names)), vif, color=colors, edgecolor="black", alpha=0.85)
        ax.axhline(VIF_HIGH,     color="red",    linestyle="--", alpha=0.7,
                   label=f"High VIF ({VIF_HIGH})")
        ax.axhline(VIF_MODERATE, color="orange", linestyle="--", alpha=0.7,
                   label=f"Moderate VIF ({VIF_MODERATE})")

        ax.set_xticks(range(len(dim_names)))
        ax.set_xticklabels(dim_names, rotation=40, ha="right", fontsize=9)
        ax.set_ylabel("Variance Inflation Factor (VIF)")
        ax.set_title("Static Fingerprint — VIF per Dimension")
        ax.legend(fontsize=9)
        ax.grid(True, axis="y", alpha=0.3)

        # Annotate
        for i, (bar, v) in enumerate(zip(bars, vif)):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    v + 0.05, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=8)

        plt.tight_layout()

        fig_path = output_dir / "fingerprint_vif.png"
        plt.savefig(fig_path, dpi=300, bbox_inches="tight")
        plt.close()
        log.info(f"  VIF bar chart saved → {fig_path}")

    except ImportError:
        log.warning("matplotlib not available; skipping VIF bar chart")


if __name__ == "__main__":
    main()
