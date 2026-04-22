#!/usr/bin/env python3
"""
Experiment 06 — LODO Cross-Validation
========================================
Evaluates the recommender against 7 baseline strategies using
Leave-One-Dataset-Out cross-validation.

Four cross-track variants are also run:
  within_eicu  — LODO restricted to eICU datasets
  within_gct   — LODO restricted to synthetic/GCT datasets
  eicu_to_gct  — KB=eICU, test=GCT (cross-track transfer)
  gct_to_eicu  — KB=GCT,  test=eICU (cross-track transfer)

Runtime: ~10–20 minutes (full LODO + 4 cross-track variants)

Usage:
    python experiments/mf_main/06_lodo_cv.py
    python experiments/mf_main/06_lodo_cv.py --skip-cross-track
"""

import csv
import json
import logging
import pickle
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="LODO-CV")
    parser.add_argument("--meta-dir", default=str(PROJECT_ROOT / "results" / "meta"))
    parser.add_argument("--sweep-dir", default=str(PROJECT_ROOT / "results" / "sweep_results"))
    parser.add_argument("--decoupling-dir", default=str(PROJECT_ROOT / "results" / "decoupling"))
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "results" / "lodo_cv"))
    parser.add_argument("--eval-miss-rate", type=float, default=0.2)
    parser.add_argument("--eval-label-rate", type=float, default=0.4)
    parser.add_argument("--eval-mechanism", default="MCAR")
    parser.add_argument("--skip-cross-track", action="store_true",
                        help="Skip cross-track LODO variants")
    args = parser.parse_args()

    meta_dir = Path(args.meta_dir)
    sweep_dir = Path(args.sweep_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    import numpy as np
    from meta.knowledge_store import MetaKnowledgeStore
    from meta.lodo_cv import LODOCrossValidator

    log.info("=" * 60)
    log.info("Experiment 06 — LODO Cross-Validation")
    log.info(f"  Eval condition: miss={args.eval_miss_rate}, "
             f"label={args.eval_label_rate}, mech={args.eval_mechanism}")
    log.info("=" * 60)

    # Load knowledge store
    store = MetaKnowledgeStore.load(meta_dir)
    log.info(f"  Loaded knowledge store: {store.n_entries} datasets")

    # Load sweep results
    # For augmented entries (e.g. "eicu_00__baseline_halflabel"), look up
    # sweep by base_dataset name ("eicu_00") and clone with augmented name.
    sweep_results = []
    _sweep_cache = {}  # base_name → SweepResult
    for ds_name in store.dataset_names:
        pkl_path = sweep_dir / f"sweep_{ds_name}.pkl"
        if pkl_path.exists():
            with open(pkl_path, "rb") as f:
                sr = pickle.load(f)
            sweep_results.append(sr)
        else:
            # Try base_dataset name for augmented entries
            entry = next((e for e in store._entries if e["dataset_name"] == ds_name), None)
            base = entry.get("base_dataset", ds_name) if entry else ds_name
            if base != ds_name:
                if base not in _sweep_cache:
                    base_pkl = sweep_dir / f"sweep_{base}.pkl"
                    if base_pkl.exists():
                        with open(base_pkl, "rb") as f:
                            _sweep_cache[base] = pickle.load(f)
                if base in _sweep_cache:
                    import copy
                    sr_clone = copy.deepcopy(_sweep_cache[base])
                    sr_clone.dataset_name = ds_name
                    sweep_results.append(sr_clone)

    log.info(f"  Loaded {len(sweep_results)} sweep results")

    if not sweep_results:
        log.error("No sweep results found. Run experiment 02 first.")
        sys.exit(1)

    # Load coupling weights
    weights_path = Path(args.decoupling_dir) / "coupling_weights.npy"
    weights = np.load(weights_path) if weights_path.exists() else None

    # Load fingerprints
    fp_dir = PROJECT_ROOT / "results" / "fingerprints"
    static_fps = np.load(fp_dir / "static_fingerprints.npy") if (fp_dir / "static_fingerprints.npy").exists() else None
    # v1: legacy 31-dim per-method slopes (for dynamic_v1_knn strategy)
    dynamic_fps_v1_path = fp_dir / "dynamic_fingerprints_v1.npy"
    dynamic_fps = np.load(dynamic_fps_v1_path) if dynamic_fps_v1_path.exists() else None
    # v2: 8-dim landscape descriptors (for dynamic_v2_knn and landscape_knn strategies)
    # LODOCrossValidator computes these internally from sweep_results via _build_landscape_cache
    landscape_fps = np.load(fp_dir / "dynamic_fingerprints.npy") if (fp_dir / "dynamic_fingerprints.npy").exists() else None

    # Run LODO-CV
    validator = LODOCrossValidator(
        knowledge_store=store,
        sweep_results=sweep_results,
        static_fingerprints=static_fps,
        dynamic_fingerprints=dynamic_fps,
        landscape_fingerprints=landscape_fps,
        weights=weights,
        k=3,
    )

    log.info("\n  Running LODO-CV...")
    lodo_result = validator.run(
        eval_condition=(args.eval_miss_rate, args.eval_label_rate, args.eval_mechanism)
    )

    # Save results
    with open(output_dir / "lodo_result.pkl", "wb") as f:
        pickle.dump(lodo_result, f)

    # Print summary
    log.info("\n  Results summary:")
    log.info(f"  {'Strategy':<25} {'Mean AUC':>8} {'Regret':>8} {'Win Rate':>8} {'Brier':>8} {'BrierReg':>9}")
    log.info(f"  {'-'*68}")
    for strategy in sorted(lodo_result.strategy_mean_auc,
                           key=lambda s: lodo_result.strategy_mean_auc[s], reverse=True):
        auc = lodo_result.strategy_mean_auc[strategy]
        reg = lodo_result.strategy_regret[strategy]
        win = lodo_result.win_rate[strategy]
        brier = lodo_result.strategy_mean_brier.get(strategy)
        brier_reg = lodo_result.strategy_mean_brier_regret.get(strategy)
        brier_str = f"{brier:.4f}" if brier is not None else "   N/A"
        brier_reg_str = f"{brier_reg:.4f}" if brier_reg is not None else "    N/A"
        marker = " ← OURS" if strategy == "dynamic_learned_knn" else ""
        log.info(f"  {strategy:<25} {auc:>8.4f} {reg:>8.4f} {win:>8.1%} {brier_str:>8} {brier_reg_str:>9}{marker}")

    # Save JSON summary
    summary = {
        "eval_condition": {
            "miss_rate": args.eval_miss_rate,
            "label_rate": args.eval_label_rate,
            "mechanism": args.eval_mechanism,
        },
        "strategy_results": {
            s: {
                "mean_auc": round(lodo_result.strategy_mean_auc[s], 4),
                "regret": round(lodo_result.strategy_regret[s], 4),
                "win_rate": round(lodo_result.win_rate[s], 4),
                "mean_brier": (
                    round(lodo_result.strategy_mean_brier[s], 4)
                    if lodo_result.strategy_mean_brier.get(s) is not None else None
                ),
                "mean_brier_regret": (
                    round(lodo_result.strategy_mean_brier_regret[s], 4)
                    if lodo_result.strategy_mean_brier_regret.get(s) is not None else None
                ),
            }
            for s in lodo_result.strategy_mean_auc
        },
        "n_datasets": len(lodo_result.dataset_names),
    }
    with open(output_dir / "lodo_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Export lodo_results.csv for paper Table 1
    csv_path = output_dir / "lodo_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "strategy", "mean_auroc", "mean_regret", "hit_rate",
            "mean_brier", "mean_brier_regret",
        ])
        writer.writeheader()
        for strat in sorted(lodo_result.strategy_mean_auc,
                            key=lambda s: lodo_result.strategy_mean_auc[s], reverse=True):
            brier = lodo_result.strategy_mean_brier.get(strat)
            brier_reg = lodo_result.strategy_mean_brier_regret.get(strat)
            writer.writerow({
                "strategy": strat,
                "mean_auroc": round(lodo_result.strategy_mean_auc[strat], 4),
                "mean_regret": round(lodo_result.strategy_regret[strat], 4),
                "hit_rate": round(lodo_result.win_rate[strat], 4),
                "mean_brier": round(brier, 4) if brier is not None else "",
                "mean_brier_regret": round(brier_reg, 4) if brier_reg is not None else "",
            })

    log.info(f"\n✓ LODO-CV complete. Results saved to {output_dir}")

    # ── Cross-track LODO variants ─────────────────────────────────────────────
    if not args.skip_cross_track:
        log.info("\n" + "=" * 60)
        log.info("  Cross-track LODO variants")
        log.info("=" * 60)
        cross_track_results = validator.run_cross_track_variants(
            eval_condition=(args.eval_miss_rate, args.eval_label_rate, args.eval_mechanism)
        )

        cross_track_summary = {}
        for variant_name, variant_result in cross_track_results.items():
            # Save pickle
            with open(output_dir / f"lodo_{variant_name}.pkl", "wb") as f:
                pickle.dump(variant_result, f)

            # Collect dynamic_learned_knn metrics for summary
            ours_auc = variant_result.strategy_mean_auc.get("dynamic_learned_knn", float("nan"))
            ours_reg = variant_result.strategy_regret.get("dynamic_learned_knn", float("nan"))
            ours_win = variant_result.win_rate.get("dynamic_learned_knn", float("nan"))
            cross_track_summary[variant_name] = {
                "n_test_datasets": len(variant_result.dataset_names),
                "dynamic_learned_knn": {
                    "mean_auc": round(ours_auc, 4),
                    "regret": round(ours_reg, 4),
                    "win_rate": round(ours_win, 4),
                },
                "all_strategies": {
                    s: {
                        "mean_auc": round(variant_result.strategy_mean_auc.get(s, 0.0), 4),
                        "regret": round(variant_result.strategy_regret.get(s, 0.0), 4),
                        "win_rate": round(variant_result.win_rate.get(s, 0.0), 4),
                    }
                    for s in variant_result.strategy_mean_auc
                },
            }

            log.info(f"\n  [{variant_name}]  n_test={len(variant_result.dataset_names)}")
            log.info(f"  {'Strategy':<25} {'AUC':>8} {'Regret':>8} {'Win%':>8}")
            log.info(f"  {'-'*52}")
            for strat in sorted(variant_result.strategy_mean_auc,
                                 key=lambda s: variant_result.strategy_mean_auc[s],
                                 reverse=True):
                auc = variant_result.strategy_mean_auc[strat]
                reg = variant_result.strategy_regret[strat]
                win = variant_result.win_rate[strat]
                marker = " ←" if strat == "dynamic_learned_knn" else ""
                log.info(f"  {strat:<25} {auc:>8.4f} {reg:>8.4f} {win:>8.1%}{marker}")

        with open(output_dir / "cross_track_summary.json", "w") as f:
            json.dump(cross_track_summary, f, indent=2)
        log.info(f"\n✓ Cross-track results saved to {output_dir}")

    log.info("=" * 60)


if __name__ == "__main__":
    main()
