#!/usr/bin/env python3
"""
Analysis: Coupling Weight Scheme Comparison (TASK-10)
=====================================================
Compares three weighting strategies for the kNN recommender to validate
that the current coupling-weight scheme outperforms simpler alternatives.

Schemes
-------
1. coupling_rho       — current: |mean_rho_d|  (Spearman coupling weights)
2. mutual_information — MI(f_d, winner_method) per static dimension
3. uniform            — equal weight 1/10 for every dimension (baseline)

Output
------
  results/analysis/weight_comparison.json   — metric table
  results/analysis/weight_comparison.png    — bar chart

Dependencies
------------
  Full-sweep results + meta knowledge store (Exp05) + decoupling matrix (Exp04)

Usage
-----
    python experiments/mf_main/analysis/weight_comparison.py
"""

from __future__ import annotations

import json
import logging
import pickle
import sys
from pathlib import Path
from typing import Dict, Optional

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

N_STATIC_DIMS = 10


# ── Weight Computation ────────────────────────────────────────────────────────

def compute_mi_weights(
    store: "MetaKnowledgeStore",
    n_dims: int = N_STATIC_DIMS,
) -> "np.ndarray":
    """MI(f_d, winner_method) weight vector.

    Uses sklearn mutual_info_classif with the winner method as the target
    categorical label.  Falls back to variance-based weights if sklearn is
    unavailable.
    """
    import numpy as np

    entries = store._entries
    if not entries:
        return np.ones(n_dims, dtype=np.float32)

    static_fps = np.stack([e["static_fp"] for e in entries])          # (D, 10)
    winners = [e["best_method"] for e in entries]

    # Encode winner labels as integers
    unique_methods = sorted(set(winners))
    y = np.array([unique_methods.index(w) for w in winners], dtype=int)

    try:
        from sklearn.feature_selection import mutual_info_classif
        mi = mutual_info_classif(static_fps, y, random_state=42, n_neighbors=3)
        log.info("  MI weights computed via sklearn mutual_info_classif")
    except ImportError:
        log.warning("  sklearn unavailable — using feature variance as MI proxy")
        mi = static_fps.var(axis=0)

    # Normalise so weights sum to n_dims (same scale as coupling_rho)
    total = mi.sum()
    if total < 1e-10:
        mi = np.ones(n_dims, dtype=np.float64)
    mi = mi / mi.sum() * n_dims

    return mi.astype(np.float32)


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Coupling weight scheme comparison")
    parser.add_argument(
        "--meta-dir",
        default=str(PROJECT_ROOT / "results" / "meta"),
    )
    parser.add_argument(
        "--sweep-dir",
        default=str(PROJECT_ROOT / "results" / "sweep_results"),
    )
    parser.add_argument(
        "--decoupling-dir",
        default=str(PROJECT_ROOT / "results" / "decoupling"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "results" / "analysis"),
    )
    parser.add_argument("--k", type=int, default=3, help="k for kNN recommender")
    parser.add_argument("--eval-miss-rate", type=float, default=0.3)
    parser.add_argument("--eval-label-rate", type=float, default=0.2)
    parser.add_argument("--eval-mechanism", default="MCAR")
    args = parser.parse_args()

    import numpy as np
    from meta.knowledge_store import MetaKnowledgeStore
    from meta.lodo_cv import LODOCrossValidator

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 60)
    log.info("Analysis — Weight Scheme Comparison (TASK-10)")
    log.info(f"  k = {args.k}")
    log.info(f"  eval condition: miss={args.eval_miss_rate}, "
             f"label={args.eval_label_rate}, mech={args.eval_mechanism}")
    log.info("=" * 60)

    # ── Load artifacts ────────────────────────────────────────────────────────
    meta_dir = Path(args.meta_dir)
    if not (meta_dir / "knowledge_store_meta.json").exists():
        log.error(f"Knowledge store not found at {meta_dir}. Run Exp05 first.")
        sys.exit(1)

    store = MetaKnowledgeStore.load(meta_dir)
    log.info(f"Loaded knowledge store: {store.n_entries} datasets")

    sweep_dir = Path(args.sweep_dir)
    sweep_results = []
    for ds_name in store.dataset_names:
        pkl_path = sweep_dir / f"sweep_{ds_name}.pkl"
        if pkl_path.exists():
            with open(pkl_path, "rb") as f:
                sweep_results.append(pickle.load(f))

    log.info(f"Loaded {len(sweep_results)} sweep result files")
    if not sweep_results:
        log.error("No sweep results found. Run Exp02 first.")
        sys.exit(1)

    # ── Build weight schemes ──────────────────────────────────────────────────
    # Scheme 1: coupling_rho  |mean_rho_d|
    weights_path = Path(args.decoupling_dir) / "coupling_weights.npy"
    if weights_path.exists():
        coupling_weights = np.load(weights_path).astype(np.float32)
        log.info(f"  coupling_rho weights loaded: {coupling_weights.round(3)}")
    else:
        log.warning("  coupling_weights.npy not found — using uniform for scheme 1")
        coupling_weights = np.ones(N_STATIC_DIMS, dtype=np.float32)

    # Scheme 2: mutual information
    log.info("  Computing MI weights …")
    mi_weights = compute_mi_weights(store)
    log.info(f"  MI weights: {mi_weights.round(3)}")

    # Scheme 3: uniform
    uniform_weights = np.ones(N_STATIC_DIMS, dtype=np.float32)

    weight_schemes: Dict[str, np.ndarray] = {
        "coupling_rho":       coupling_weights,
        "mutual_information": mi_weights,
        "uniform":            uniform_weights,
    }

    eval_condition = (args.eval_miss_rate, args.eval_label_rate, args.eval_mechanism)

    # ── Run LODO-CV for each scheme ───────────────────────────────────────────
    scheme_results: Dict[str, dict] = {}

    for scheme_name, weights in weight_schemes.items():
        log.info(f"\n  --- scheme: {scheme_name} ---")

        validator = LODOCrossValidator(
            knowledge_store=store,
            sweep_results=sweep_results,
            weights=weights,
            k=args.k,
        )
        lodo_result = validator.run(eval_condition=eval_condition)

        sk_auc    = lodo_result.strategy_mean_auc.get("static_knn", 0.5)
        sk_regret = lodo_result.strategy_regret.get("static_knn", 0.0)
        sk_win    = lodo_result.win_rate.get("static_knn", 0.0)
        oracle_auc = lodo_result.strategy_mean_auc.get("dynamic_knn", sk_auc)
        perf_ret  = sk_auc / oracle_auc if oracle_auc > 1e-8 else 0.0

        scheme_results[scheme_name] = {
            "mean_auc":              round(float(sk_auc), 4),
            "mean_regret":           round(float(sk_regret), 4),
            "hit_rate":              round(float(sk_win), 4),
            "performance_retention": round(float(perf_ret), 4),
            "weights":               weights.tolist(),
        }
        log.info(
            f"    AUC={sk_auc:.4f}  regret={sk_regret:.4f}"
            f"  hit_rate={sk_win:.1%}  perf_ret={perf_ret:.4f}"
        )

    # ── Summary table ─────────────────────────────────────────────────────────
    log.info("")
    log.info("  Scheme               | Mean AUC | Mean Regret | Hit Rate | Perf Ret")
    log.info("  ---------------------|----------|-------------|----------|----------")
    for scheme, r in scheme_results.items():
        tag = " <-- current" if scheme == "coupling_rho" else ""
        log.info(
            f"  {scheme:<21}| {r['mean_auc']:.4f}   | {r['mean_regret']:.4f}      "
            f"| {r['hit_rate']:.3f}    | {r['performance_retention']:.4f}{tag}"
        )

    best_by_regret   = min(scheme_results, key=lambda s: scheme_results[s]["mean_regret"])
    best_by_hit_rate = max(scheme_results, key=lambda s: scheme_results[s]["hit_rate"])

    # ── Save JSON ─────────────────────────────────────────────────────────────
    output = {
        "k": args.k,
        "eval_condition": {
            "miss_rate": args.eval_miss_rate,
            "label_rate": args.eval_label_rate,
            "mechanism": args.eval_mechanism,
        },
        "schemes": scheme_results,
        "best_scheme_by_regret":   best_by_regret,
        "best_scheme_by_hit_rate": best_by_hit_rate,
    }
    out_path = output_dir / "weight_comparison.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    log.info(f"\n  Results saved → {out_path}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        scheme_names = list(scheme_results.keys())
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
        metrics = ["mean_auc", "mean_regret", "hit_rate"]
        ylabels = ["Mean AUC", "Mean Regret", "Hit Rate"]

        fig, axes = plt.subplots(1, 3, figsize=(5.854, 2.5))
        for ax, metric, ylabel in zip(axes, metrics, ylabels):
            vals = [scheme_results[s][metric] for s in scheme_names]
            bars = ax.bar(scheme_names, vals, color=colors, alpha=0.85, edgecolor="black")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{ylabel} by Weight Scheme")
            ax.set_xticks(range(len(scheme_names)))
            ax.set_xticklabels(
                [s.replace("_", "\n") for s in scheme_names], fontsize=9
            )
            # Annotate bars
            for bar, val in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.002,
                    f"{val:.4f}",
                    ha="center", va="bottom", fontsize=8,
                )
            ax.grid(True, axis="y", alpha=0.3)

        plt.suptitle("kNN Weight Scheme Comparison", fontsize=13, y=1.01)
        plt.tight_layout()

        fig_path = output_dir / "weight_comparison.png"
        plt.savefig(fig_path, dpi=300, bbox_inches="tight")
        plt.close()
        log.info(f"  Plot saved → {fig_path}")

    except ImportError:
        log.warning("matplotlib not available; skipping plot")

    log.info("")
    log.info(f"  Best scheme by regret   : {best_by_regret}")
    log.info(f"  Best scheme by hit_rate : {best_by_hit_rate}")
    log.info("=" * 60)
    log.info("Weight comparison analysis complete.")


if __name__ == "__main__":
    main()
