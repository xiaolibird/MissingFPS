#!/usr/bin/env python3
"""
Analysis: kNN Recommender k Sensitivity (TASK-09)
==================================================
Evaluates LODO-CV performance for k ∈ {1, 3, 5, 7, 9} to validate the
choice of k=3 for the weighted kNN recommender.

Metrics reported per k:
  - mean_auc           : static_knn mean AUC across all held-out datasets
  - mean_regret        : oracle_AUC - achieved_AUC (lower is better)
  - hit_rate           : fraction of datasets where recommended == oracle
  - performance_retention : static_knn_auc / dynamic_knn_auc (oracle upper bound)

Dependencies
------------
  Full-sweep results (30 repeats) + meta knowledge store (Exp05 output)

Usage
-----
    python experiments/mf_main/analysis/k_sensitivity.py [--k-values 1 3 5 7 9]
"""

from __future__ import annotations

import json
import logging
import pickle
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="kNN k sensitivity analysis")
    parser.add_argument(
        "--meta-dir",
        default=str(PROJECT_ROOT / "results" / "meta"),
        help="Directory with knowledge store (from Exp05)",
    )
    parser.add_argument(
        "--sweep-dir",
        default=str(PROJECT_ROOT / "results" / "sweep_results"),
        help="Directory with per-dataset sweep_*.pkl files",
    )
    parser.add_argument(
        "--decoupling-dir",
        default=str(PROJECT_ROOT / "results" / "decoupling"),
        help="Directory containing coupling_weights.npy",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "results" / "analysis"),
        help="Output directory for results and plot",
    )
    parser.add_argument(
        "--k-values",
        nargs="+",
        type=int,
        default=[1, 3, 5, 7, 9],
        metavar="K",
        help="List of k values to evaluate (default: 1 3 5 7 9)",
    )
    parser.add_argument(
        "--eval-miss-rate", type=float, default=0.3,
        help="Miss rate for LODO evaluation condition",
    )
    parser.add_argument(
        "--eval-label-rate", type=float, default=0.2,
        help="Label rate for LODO evaluation condition",
    )
    parser.add_argument(
        "--eval-mechanism", default="MCAR",
        help="Missing mechanism for LODO evaluation condition",
    )
    args = parser.parse_args()

    import numpy as np
    from meta.knowledge_store import MetaKnowledgeStore
    from meta.lodo_cv import LODOCrossValidator

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 60)
    log.info("Analysis — kNN k Sensitivity (TASK-09)")
    log.info(f"  k values: {args.k_values}")
    log.info(f"  eval condition: miss={args.eval_miss_rate}, "
             f"label={args.eval_label_rate}, mech={args.eval_mechanism}")
    log.info("=" * 60)

    # ── Load meta knowledge store ─────────────────────────────────────────────
    meta_dir = Path(args.meta_dir)
    if not (meta_dir / "knowledge_store_meta.json").exists():
        log.error(f"Knowledge store not found at {meta_dir}. Run Exp05 first.")
        sys.exit(1)

    store = MetaKnowledgeStore.load(meta_dir)
    log.info(f"Loaded knowledge store: {store.n_entries} datasets")

    # ── Load sweep results ────────────────────────────────────────────────────
    sweep_dir = Path(args.sweep_dir)
    sweep_results = []
    for ds_name in store.dataset_names:
        pkl_path = sweep_dir / f"sweep_{ds_name}.pkl"
        if pkl_path.exists():
            with open(pkl_path, "rb") as f:
                sweep_results.append(pickle.load(f))

    log.info(f"Loaded {len(sweep_results)} sweep result files")

    if not sweep_results:
        log.error("No sweep results found. Run experiment 02 first.")
        sys.exit(1)

    # ── Load coupling weights ─────────────────────────────────────────────────
    weights_path = Path(args.decoupling_dir) / "coupling_weights.npy"
    weights = np.load(weights_path) if weights_path.exists() else None
    log.info(f"Coupling weights: {'loaded' if weights is not None else 'uniform (fallback)'}")

    eval_condition = (args.eval_miss_rate, args.eval_label_rate, args.eval_mechanism)

    # ── Run LODO-CV for each k ────────────────────────────────────────────────
    k_results: dict[int, dict] = {}

    for k in args.k_values:
        log.info(f"\n  --- k = {k} ---")

        validator = LODOCrossValidator(
            knowledge_store=store,
            sweep_results=sweep_results,
            weights=weights,
            k=k,
        )
        lodo_result = validator.run(eval_condition=eval_condition)

        sk_auc    = lodo_result.strategy_mean_auc.get("static_knn", 0.5)
        sk_regret = lodo_result.strategy_regret.get("static_knn", 0.0)
        sk_win    = lodo_result.win_rate.get("static_knn", 0.0)
        oracle_auc = lodo_result.strategy_mean_auc.get("dynamic_knn", sk_auc)
        perf_ret  = sk_auc / oracle_auc if oracle_auc > 1e-8 else 0.0

        k_results[k] = {
            "mean_auc":             round(float(sk_auc), 4),
            "mean_regret":          round(float(sk_regret), 4),
            "hit_rate":             round(float(sk_win), 4),
            "performance_retention": round(float(perf_ret), 4),
        }
        log.info(
            f"    static_knn → AUC={sk_auc:.4f}  regret={sk_regret:.4f}"
            f"  hit_rate={sk_win:.1%}  perf_ret={perf_ret:.4f}"
        )

    # ── Summary table ─────────────────────────────────────────────────────────
    log.info("")
    log.info("  k    | Mean AUC | Mean Regret | Hit Rate | Perf Ret")
    log.info("  -----|----------|-------------|----------|----------")
    for k in args.k_values:
        r = k_results[k]
        tag = " <-- chosen" if k == 3 else ""
        log.info(
            f"  k={k:<2d} | {r['mean_auc']:.4f}   | {r['mean_regret']:.4f}      "
            f"| {r['hit_rate']:.3f}    | {r['performance_retention']:.4f}{tag}"
        )

    # ── Save JSON ─────────────────────────────────────────────────────────────
    best_k_regret   = min(k_results, key=lambda k: k_results[k]["mean_regret"])
    best_k_hit_rate = max(k_results, key=lambda k: k_results[k]["hit_rate"])

    output = {
        "k_values": args.k_values,
        "eval_condition": {
            "miss_rate": args.eval_miss_rate,
            "label_rate": args.eval_label_rate,
            "mechanism": args.eval_mechanism,
        },
        "results": {str(k): v for k, v in k_results.items()},
        "best_k_by_regret":   best_k_regret,
        "best_k_by_hit_rate": best_k_hit_rate,
    }

    out_path = output_dir / "k_sensitivity.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    log.info(f"\n  Results saved → {out_path}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ks      = args.k_values
        metrics = ["mean_auc", "mean_regret", "hit_rate", "performance_retention"]
        ylabels = ["Mean AUC", "Mean Regret", "Hit Rate", "Perf. Retention"]

        fig, axes = plt.subplots(1, 4, figsize=(5.854, 2.5))
        for ax, metric, ylabel in zip(axes, metrics, ylabels):
            values = [k_results[k][metric] for k in ks]
            ax.plot(ks, values, "o-", linewidth=2, markersize=8, color="#1f77b4")
            ax.axvline(x=3, color="red", linestyle="--", alpha=0.5, label="k=3 (chosen)")
            ax.set_xlabel("k  (# neighbours)")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{ylabel} vs k")
            ax.set_xticks(ks)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        plt.suptitle("kNN Recommender — k Sensitivity Analysis", fontsize=13, y=1.01)
        plt.tight_layout()

        fig_path = output_dir / "k_sensitivity.png"
        plt.savefig(fig_path, dpi=300, bbox_inches="tight")
        plt.close()
        log.info(f"  Plot saved → {fig_path}")

    except ImportError:
        log.warning("matplotlib not available; skipping plot")

    log.info("")
    log.info(f"  Best k by regret   : k = {best_k_regret}")
    log.info(f"  Best k by hit_rate : k = {best_k_hit_rate}")
    log.info("=" * 60)
    log.info("k sensitivity analysis complete.")


if __name__ == "__main__":
    main()
