#!/usr/bin/env python3
"""
Analysis: Decision-Tree Threshold Calibration (TASK-11)
=======================================================
Calibrates the five thresholds used by the DT baseline in LODOCrossValidator
from actual sweep data rather than relying on hand-picked constants.

Thresholds calibrated
---------------------
  miss_low  — f₁ < T  → mice_xgb  (low missingness)
  miss_mid  — f₁ > T  → grape     (moderate-high missingness)
  miss_high — f₁ > T (AND mnar > T_mnar) → missing_gct
  mnar_thr  — f₅ > T  (MNAR indicator)
  label_low — f₂ < T  → graphsgan (very few labels)

Search strategy
---------------
Candidate threshold values are the 10th / 25th / 50th / 75th percentiles of
each relevant static-FP dimension across all datasets.  All combinations are
evaluated using LOO (Leave-One-Dataset-Out) accuracy, i.e. the fraction of
datasets for which the DT recommendation matches the oracle best method.

The calibrated thresholds are saved to results/analysis/dt_thresholds.json.
Pass them to LODOCrossValidator via the ``dt_thresholds`` kwarg, or update
_DEFAULT_DT_THRESHOLDS in src/meta/lodo_cv.py.

Dependencies
------------
  Full-sweep results + meta knowledge store (Exp05)

Usage
-----
    python experiments/mf_main/analysis/threshold_calibration.py [--update-lodo-cv]
"""

from __future__ import annotations

import json
import logging
import pickle
import sys
from itertools import product
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

PERCENTILES = [10, 25, 50, 75]


# ── DT evaluation helper ──────────────────────────────────────────────────────

def apply_dt(
    miss_rate: float,
    label_rate: float,
    mnar_score: float,
    t: Dict[str, float],
) -> str:
    """Apply DT rules with the given threshold dict."""
    if miss_rate < t["miss_low"]:
        return "mice_xgb"
    elif miss_rate > t["miss_high"] and mnar_score > t["mnar_thr"]:
        return "missing_gct"
    elif label_rate < t["label_low"]:
        return "graphsgan"
    elif miss_rate > t["miss_mid"]:
        return "grape"
    else:
        return "mice_xgb"


def loo_accuracy(
    static_fps: "np.ndarray",          # (D, 10)
    oracle_methods: List[str],          # length D
    t: Dict[str, float],
) -> float:
    """LOO accuracy = fraction of datasets where DT == oracle."""
    n_correct = 0
    for fp, oracle in zip(static_fps, oracle_methods):
        pred = apply_dt(float(fp[0]), float(fp[1]), float(fp[4]), t)
        if pred == oracle:
            n_correct += 1
    return n_correct / len(oracle_methods) if oracle_methods else 0.0


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="DT threshold calibration")
    parser.add_argument(
        "--meta-dir",
        default=str(PROJECT_ROOT / "results" / "meta"),
    )
    parser.add_argument(
        "--sweep-dir",
        default=str(PROJECT_ROOT / "results" / "sweep_results"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "results" / "analysis"),
    )
    parser.add_argument(
        "--eval-miss-rate", type=float, default=0.3,
        help="Miss rate used to determine oracle best method",
    )
    parser.add_argument(
        "--eval-label-rate", type=float, default=0.2,
    )
    parser.add_argument("--eval-mechanism", default="MCAR")
    parser.add_argument(
        "--update-lodo-cv", action="store_true",
        help="If set, overwrite _DEFAULT_DT_THRESHOLDS in src/meta/lodo_cv.py",
    )
    args = parser.parse_args()

    import numpy as np
    from meta.knowledge_store import MetaKnowledgeStore

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 60)
    log.info("Analysis — DT Threshold Calibration (TASK-11)")
    log.info(f"  oracle condition: miss={args.eval_miss_rate}, "
             f"label={args.eval_label_rate}, mech={args.eval_mechanism}")
    log.info("=" * 60)

    # ── Load artifacts ────────────────────────────────────────────────────────
    meta_dir = Path(args.meta_dir)
    if not (meta_dir / "knowledge_store_meta.json").exists():
        log.error(f"Knowledge store not found at {meta_dir}. Run Exp05 first.")
        sys.exit(1)

    store = MetaKnowledgeStore.load(meta_dir)
    log.info(f"Loaded knowledge store: {store.n_entries} datasets")

    # ── Load sweep results and derive oracle best methods ────────────────────
    sweep_dir = Path(args.sweep_dir)
    eval_mr, eval_lr, eval_mech = (
        args.eval_miss_rate, args.eval_label_rate, args.eval_mechanism
    )

    oracle_methods: List[str] = []
    static_fps_list = []

    for entry in store._entries:
        ds_name = entry["dataset_name"]
        pkl_path = sweep_dir / f"sweep_{ds_name}.pkl"

        if not pkl_path.exists():
            log.warning(f"  No sweep file for {ds_name}, skipping")
            continue

        with open(pkl_path, "rb") as f:
            sweep_r = pickle.load(f)

        # Oracle = method with highest AUC near the eval condition
        best_auc = -1.0
        best_method = "mean_lr"
        for method in sweep_r.methods:
            best_key, best_dist = None, float("inf")
            for key in sweep_r.auc_mean:
                if key[0] != method or key[3] != eval_mech:
                    continue
                dist = abs(key[1] - eval_mr) + abs(key[2] - eval_lr)
                if dist < best_dist:
                    best_dist, best_key = dist, key
            if best_key and sweep_r.auc_mean[best_key] > best_auc:
                best_auc = sweep_r.auc_mean[best_key]
                best_method = method

        oracle_methods.append(best_method)
        static_fps_list.append(entry["static_fp"])

    if not oracle_methods:
        log.error("No oracle methods computed. Check sweep results directory.")
        sys.exit(1)

    static_fps = np.stack(static_fps_list)  # (D, 10)
    D = len(oracle_methods)
    log.info(f"  {D} datasets with oracle methods")

    # ── Compute candidate threshold values from data ──────────────────────────
    f1_vals = static_fps[:, 0]   # global_missing_rate
    f2_vals = static_fps[:, 1]   # label_rate
    f5_vals = static_fps[:, 4]   # mnar_score

    f1_percs = np.percentile(f1_vals, PERCENTILES)
    f2_percs = np.percentile(f2_vals, PERCENTILES)
    f5_percs = np.percentile(f5_vals, PERCENTILES)

    log.info(f"\n  f₁ (miss_rate) percentiles at {PERCENTILES}: {f1_percs.round(3)}")
    log.info(f"  f₂ (label_rate) percentiles at {PERCENTILES}: {f2_percs.round(3)}")
    log.info(f"  f₅ (mnar_score) percentiles at {PERCENTILES}: {f5_percs.round(3)}")

    # Current (default) accuracy as baseline
    from meta.lodo_cv import _DEFAULT_DT_THRESHOLDS
    baseline_acc = loo_accuracy(static_fps, oracle_methods, _DEFAULT_DT_THRESHOLDS)
    log.info(f"\n  Default threshold LOO accuracy: {baseline_acc:.3f} ({int(baseline_acc*D)}/{D})")

    # ── Grid search ───────────────────────────────────────────────────────────
    # Parameters: miss_low, miss_mid, miss_high (all from f1_percs, enforced order),
    #             mnar_thr (from f5_percs), label_low (from f2_percs).
    best_acc = baseline_acc
    best_t = dict(_DEFAULT_DT_THRESHOLDS)
    n_total = (
        len(f1_percs) ** 3  # miss_low, miss_mid, miss_high (with ordering filter)
        * len(f5_percs)     # mnar_thr
        * len(f2_percs)     # label_low
    )
    log.info(f"\n  Grid search: up to {n_total} threshold combinations …")

    n_evaluated = 0
    for miss_low, miss_mid, miss_high in product(f1_percs, f1_percs, f1_percs):
        if not (miss_low < miss_mid <= miss_high):
            continue        # enforce ordering constraint
        for mnar_thr in f5_percs:
            for label_low in f2_percs:
                t = {
                    "miss_low":  float(miss_low),
                    "miss_mid":  float(miss_mid),
                    "miss_high": float(miss_high),
                    "mnar_thr":  float(mnar_thr),
                    "label_low": float(label_low),
                }
                acc = loo_accuracy(static_fps, oracle_methods, t)
                n_evaluated += 1
                if acc > best_acc:
                    best_acc = acc
                    best_t = dict(t)

    log.info(f"  Evaluated {n_evaluated} valid threshold combinations")
    log.info(f"\n  Best LOO accuracy : {best_acc:.3f} ({int(best_acc*D)}/{D})")
    log.info(f"  Default accuracy  : {baseline_acc:.3f} ({int(baseline_acc*D)}/{D})")
    log.info(f"  Improvement       : {(best_acc - baseline_acc)*100:+.1f} pp")
    log.info("\n  Calibrated thresholds:")
    for k, v in best_t.items():
        default_v = _DEFAULT_DT_THRESHOLDS[k]
        marker = "" if abs(v - default_v) < 1e-6 else f"  (was {default_v:.3f})"
        log.info(f"    {k:<12} = {v:.4f}{marker}")

    # Distribution of oracle methods
    from collections import Counter
    oracle_counts = Counter(oracle_methods)
    log.info(f"\n  Oracle method distribution ({D} datasets):")
    for method, cnt in oracle_counts.most_common():
        log.info(f"    {method:<20} {cnt:3d}  ({cnt/D:.1%})")

    # ── Save JSON ─────────────────────────────────────────────────────────────
    output = {
        "calibrated_thresholds": {k: round(v, 5) for k, v in best_t.items()},
        "default_thresholds": {k: round(v, 5) for k, v in _DEFAULT_DT_THRESHOLDS.items()},
        "loo_accuracy": {
            "calibrated": round(best_acc, 4),
            "default":    round(baseline_acc, 4),
            "n_datasets": D,
        },
        "eval_condition": {
            "miss_rate":  eval_mr,
            "label_rate": eval_lr,
            "mechanism":  eval_mech,
        },
        "oracle_method_counts": dict(oracle_counts),
        "n_threshold_combinations_evaluated": n_evaluated,
    }
    out_path = output_dir / "dt_thresholds.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    log.info(f"\n  Results saved → {out_path}")

    # ── Optionally update lodo_cv.py ──────────────────────────────────────────
    if args.update_lodo_cv:
        _update_lodo_cv_thresholds(best_t)

    log.info("\n  To use the calibrated thresholds, either:")
    log.info("    a) Pass dt_thresholds=calibrated_t to LODOCrossValidator, or")
    log.info("    b) Re-run with --update-lodo-cv to patch _DEFAULT_DT_THRESHOLDS")
    log.info(f"\n  Example:")
    log.info(f"    import json")
    log.info(f"    with open('{out_path}') as f: data = json.load(f)")
    log.info(f"    validator = LODOCrossValidator(..., dt_thresholds=data['calibrated_thresholds'])")

    log.info("=" * 60)
    log.info("DT threshold calibration complete.")


# ── Helper: update _DEFAULT_DT_THRESHOLDS in lodo_cv.py ──────────────────────

def _update_lodo_cv_thresholds(best_t: Dict[str, float]) -> None:
    """Patch _DEFAULT_DT_THRESHOLDS in src/meta/lodo_cv.py with calibrated values."""
    lodo_path = PROJECT_ROOT / "src" / "meta" / "lodo_cv.py"
    src = lodo_path.read_text()

    import re

    new_block = "_DEFAULT_DT_THRESHOLDS: Dict[str, float] = {\n"
    descriptions = {
        "miss_low":  "f1 < miss_low                → mice_xgb (low missingness)",
        "miss_mid":  "f1 > miss_mid                → grape    (moderate-high)",
        "miss_high": "f1 > miss_high AND mnar high → missing_gct",
        "mnar_thr":  "f5 > mnar_thr  (MNAR indicator)",
        "label_low": "f2 < label_low               → graphsgan (few labels)",
    }
    for k, v in best_t.items():
        new_block += f'    "{k}": {v:.5f},   # {descriptions.get(k, "")}\n'
    new_block += "}"

    pattern = (
        r"_DEFAULT_DT_THRESHOLDS: Dict\[str, float\] = \{[^}]*\}"
    )
    new_src, n_subs = re.subn(pattern, new_block, src, flags=re.DOTALL)

    if n_subs == 0:
        log.warning("Could not find _DEFAULT_DT_THRESHOLDS pattern — lodo_cv.py NOT updated")
        return

    lodo_path.write_text(new_src)
    log.info(f"Updated _DEFAULT_DT_THRESHOLDS in {lodo_path}")


if __name__ == "__main__":
    main()
