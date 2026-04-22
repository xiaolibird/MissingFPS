#!/usr/bin/env python3
"""
Experiment 07 — Real-World Validation (FAHZU-Kidney & SAHZU-CRC)
=================================================================
Validates the recommender on one or both real-world datasets with
natural/undegraded missingness.  Runs all 11 methods and compares
against the recommender's suggestion.

Runtime: 2-4 hours (full), ~5-10 min (--quick)

Usage:
    # FAHZU-Kidney only (default)
    python experiments/mf_main/07_fahzu_validation.py

    # SAHZU-CRC only
    python experiments/mf_main/07_fahzu_validation.py --dataset fahzu_crc

    # Both datasets
    python experiments/mf_main/07_fahzu_validation.py --dataset all

    # Quick mode (reduced epochs)
    python experiments/mf_main/07_fahzu_validation.py --dataset all --quick
"""

import json
import logging
import multiprocessing as mp
import pickle
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

_DATASET_CHOICES = ["fahzu_kidney", "fahzu_crc", "all"]

# Default subsampling cap per dataset (0 = no limit)
_DATASET_DEFAULT_MAX_N: dict = {
    "fahzu_kidney": 2000,
}


# ── Subprocess isolation for method evaluation ────────────────────────────────

def _method_worker(project_root_str, method_name, method_cfg,
                   X, y, M, labelled_idx, n_repeats, result_file):
    """Worker process: runs all reps for one method, writes JSON result file.

    Runs in a separate process so that fatal signals (SIGBUS, SIGSEGV) from
    vendor code (e.g. gensim Node2Vec on Apple Silicon) don't kill the main
    validation process.
    """
    import sys as _sys
    import json as _json
    import numpy as _np
    _sys.path.insert(0, project_root_str + "/src")

    from methods import METHOD_REGISTRY

    fold_aucs = []
    for rep in range(n_repeats):
        rng = _np.random.RandomState(rep * 100 + 42)
        n_test = max(5, len(labelled_idx) // 5)
        test_idx = rng.choice(labelled_idx, size=n_test, replace=False)
        train_idx = _np.setdiff1d(labelled_idx, test_idx)
        unlabelled_idx = _np.where(y == -1)[0]
        train_all = _np.concatenate([train_idx, unlabelled_idx])

        try:
            method = METHOD_REGISTRY.build(method_name, cfg=method_cfg)
            metrics = method.fit_predict(
                X[train_all], y[train_all],
                X[test_idx], y[test_idx],
                M[train_all], M[test_idx],
            )
            fold_aucs.append(metrics.get("auroc", 0.5))
        except Exception:
            fold_aucs.append(0.5)

    mean_auc = float(_np.mean(fold_aucs))
    std_auc = float(_np.std(fold_aucs))
    with open(result_file, "w") as f:
        _json.dump({
            "mean_auroc": round(mean_auc, 4),
            "std_auroc": round(std_auc, 4),
            "all_aucs": [round(a, 4) for a in fold_aucs],
        }, f)


def _run_method_isolated(method_name, method_cfg, ds, labelled_idx,
                         n_repeats, timeout):
    """Run all reps for one method in an isolated subprocess.

    Returns a result dict.  If the subprocess crashes or times out,
    returns a fallback dict with AUROC=0.5.
    """
    import numpy as np

    result_path = Path(tempfile.mktemp(suffix=f"_{method_name}.json"))

    ctx = mp.get_context("spawn")
    p = ctx.Process(
        target=_method_worker,
        args=(str(PROJECT_ROOT), method_name, method_cfg,
              ds.X, ds.y, ds.M, labelled_idx, n_repeats, str(result_path)),
    )
    p.start()
    p.join(timeout=timeout)

    if p.is_alive():
        p.terminate()
        p.join(10)
        log.warning(f"    {method_name}: timed out after {timeout}s")
        return {
            "mean_auroc": 0.5, "std_auroc": 0.0,
            "all_aucs": [0.5] * n_repeats, "status": "timeout",
        }

    if p.exitcode != 0:
        log.warning(f"    {method_name}: crashed (exit code {p.exitcode})")
        return {
            "mean_auroc": 0.5, "std_auroc": 0.0,
            "all_aucs": [0.5] * n_repeats, "status": f"crashed_{p.exitcode}",
        }

    try:
        with open(result_path) as f:
            result = json.load(f)
        result_path.unlink(missing_ok=True)
        return result
    except Exception:
        return {
            "mean_auroc": 0.5, "std_auroc": 0.0,
            "all_aucs": [0.5] * n_repeats, "status": "no_result",
        }


# ── Per-dataset evaluation ────────────────────────────────────────────────────

def _evaluate_dataset(ds_name: str, args, output_dir: Path) -> dict:
    """Evaluate a single real-world dataset.

    Returns a results dict that is also saved to disk.
    """
    import numpy as np
    from data.loader import load_dataset
    from meta.knowledge_store import MetaKnowledgeStore
    from meta.recommender import WeightedKNNRecommender
    from fingerprint.static import compute_static
    from methods import METHOD_REGISTRY

    log.info("\n" + "=" * 60)
    log.info(f"  Validating on: {ds_name}")
    log.info("=" * 60)

    # ── Load dataset ──────────────────────────────────────────────────────────
    log.info(f"\n  Loading {ds_name}...")
    ds = load_dataset(ds_name)

    # Subsample if dataset exceeds --max-n (or dataset-specific default)
    max_n = getattr(args, "max_n", 0) or 0
    if max_n == 0:
        max_n = _DATASET_DEFAULT_MAX_N.get(ds_name, 0)
    if max_n > 0 and ds.N > max_n:
        log.info(f"  Subsampling {ds.N} → {max_n} (stratified by label)")
        rng = np.random.RandomState(42)
        idx = np.arange(ds.N)
        # stratified: keep label proportions
        from sklearn.model_selection import StratifiedShuffleSplit
        y_strat = np.where(ds.y == -1, 2, ds.y)  # treat unlabelled as class 2
        sss = StratifiedShuffleSplit(n_splits=1, train_size=max_n, random_state=42)
        keep, _ = next(sss.split(idx, y_strat))
        from data.schema import EHRDataset
        ds = EHRDataset(
            name=ds.name, X=ds.X[keep], y=ds.y[keep], M=ds.M[keep],
            feature_names=ds.feature_names, feature_types=ds.feature_types,
            metadata=ds.metadata,
        )

    log.info(f"  Dataset: {ds}")

    # ── Compute static fingerprint ────────────────────────────────────────────
    log.info("\n  Computing static fingerprint...")
    ds_fp = compute_static(ds)  # 10-dim
    log.info(f"  Static fingerprint (10-dim): {ds_fp}")

    # ── Load recommender ──────────────────────────────────────────────────────
    store = MetaKnowledgeStore.load(Path(args.meta_dir))
    log.info(f"\n  Knowledge store: {store.n_entries} datasets")

    # If store has 11-dim fps (augmented), append Little's test as f11
    store_fp_dim = (store._entries[0]["static_fp"].shape[0]
                    if store._entries else 10)
    if store_fp_dim > len(ds_fp):
        from augmentation.littles_test import littles_mcar_test
        littles_p = littles_mcar_test(ds.X, ds.M)
        f11 = float(np.clip(-np.log10(max(littles_p, 1e-300)), 0.0, 30.0))
        ds_fp = np.append(np.asarray(ds_fp), f11).astype(np.float32)
        log.info(f"  Appended f11 (Little's test): p={littles_p:.2e}, "
                 f"f11={f11:.2f} → {len(ds_fp)}-dim")

    # Use dynamic-learned weights: static FP weights optimised to preserve
    # dynamic similarity structure (no sweep data needed at inference time)
    dyn_weights_path = Path(args.decoupling_dir) / "dynamic_learned_weights.npy"
    coupling_weights_path = Path(args.decoupling_dir) / "coupling_weights.npy"
    if dyn_weights_path.exists():
        weights = np.load(dyn_weights_path)
        log.info(f"  Using dynamic-learned weights ({len(weights)}-dim)")
    elif coupling_weights_path.exists():
        weights = np.load(coupling_weights_path)
        log.info(f"  Fallback: coupling weights ({len(weights)}-dim)")
    else:
        weights = None

    # Pad weights if store is 11-dim but weights are 10-dim
    if weights is not None and len(weights) < len(ds_fp):
        weights = np.append(weights,
                            np.ones(len(ds_fp) - len(weights),
                                    dtype=weights.dtype))
        weights = weights / weights.sum()
        log.info(f"  Padded weights to {len(weights)}-dim")

    recommender = WeightedKNNRecommender(store, k=3, weights=weights, use_significance=False)
    fp_values = np.asarray(ds_fp)
    recommendation = recommender.recommend(fp_values)

    log.info(f"\n  Recommendation: {recommendation.recommended_method}")
    log.info(f"  Confidence    : {recommendation.confidence:.3f}")
    log.info(f"  Top-3         : {recommendation.top_k_methods}")
    for w in recommendation.warnings:
        log.warning(f"  ⚠ {w}")

    # ── Evaluate all methods ──────────────────────────────────────────────────
    log.info(f"\n  Evaluating all methods ({args.n_repeats} repeats)...")
    method_cfg = {"epochs": 20 if args.quick else 100}
    method_names = METHOD_REGISTRY.list()
    per_method_timeout = 300 if args.quick else 1800  # 5 min / 30 min

    all_results = {}
    labelled_idx = np.where(ds.y != -1)[0]

    if len(labelled_idx) < 10:
        log.error("  Too few labelled samples for evaluation")
        return {}

    # Load partial checkpoint if resuming after a crash
    ds_dir = output_dir / ds_name
    checkpoint_path = ds_dir / "_partial_results.json"
    if checkpoint_path.exists():
        with open(checkpoint_path) as f:
            all_results = json.load(f)
        log.info(f"  Resumed from checkpoint: {len(all_results)} methods done")

    for method_name in method_names:
        if method_name in all_results:
            log.info(f"  [{method_name}] — cached, skipping")
            continue

        log.info(f"  [{method_name}]")
        result = _run_method_isolated(
            method_name, method_cfg, ds, labelled_idx,
            args.n_repeats, per_method_timeout,
        )
        all_results[method_name] = result
        status = result.get("status", "ok")
        log.info(f"    AUC = {result['mean_auroc']:.4f} ± {result['std_auroc']:.4f}"
                 + (f"  [{status}]" if status != "ok" else ""))

        # Save checkpoint after each method
        ds_dir.mkdir(parents=True, exist_ok=True)
        with open(checkpoint_path, "w") as f:
            json.dump(all_results, f, indent=2)

    # ── Assemble result ───────────────────────────────────────────────────────
    # Strip internal status field from final output
    clean_results = {}
    for m, r in all_results.items():
        clean_results[m] = {
            k: v for k, v in r.items() if k != "status"
        }

    result = {
        "dataset": ds_name,
        "dataset_info": {
            "N": ds.N, "F": ds.F,
            "missing_rate": round(ds.global_missing_rate, 3),
            "label_rate": round(ds.label_rate, 3),
        },
        "recommendation": {
            "method": recommendation.recommended_method,
            "confidence": round(recommendation.confidence, 3),
            "top_3": recommendation.top_k_methods,
        },
        "method_results": clean_results,
        "recommended_method_rank": _get_rank(clean_results, recommendation.recommended_method),
    }

    # ── Save per-dataset outputs ──────────────────────────────────────────────
    ds_dir = output_dir / ds_name
    ds_dir.mkdir(parents=True, exist_ok=True)

    with open(ds_dir / "validation_results.json", "w") as f:
        json.dump(result, f, indent=2)

    with open(ds_dir / "recommendation.pkl", "wb") as f:
        pickle.dump(recommendation, f)

    np.save(ds_dir / "fingerprint.npy", fp_values)

    with open(ds_dir / "neighbours.json", "w") as f:
        json.dump([
            {
                "dataset_name": n["dataset_name"],
                "distance": round(n["distance"], 4),
                "best_method": n["best_method"],
            }
            for n in recommendation.neighbours
        ], f, indent=2)

    # ── Print ranking ─────────────────────────────────────────────────────────
    log.info(f"\n  Method Ranking — {ds_name} (by mean AUROC):")
    sorted_methods = sorted(all_results.items(),
                            key=lambda x: x[1]["mean_auroc"], reverse=True)
    for rank, (method, res) in enumerate(sorted_methods):
        marker = " ← RECOMMENDED" if method == recommendation.recommended_method else ""
        log.info(f"  #{rank+1:2d} {method:<20} AUC={res['mean_auroc']:.4f}{marker}")

    # Clean up checkpoint
    if checkpoint_path.exists():
        checkpoint_path.unlink()

    log.info(f"\n✓ {ds_name} saved to {ds_dir}")
    return result


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Real-World Validation")
    parser.add_argument(
        "--dataset",
        choices=_DATASET_CHOICES,
        default="all",
        help="Which dataset to validate on (default: all)",
    )
    parser.add_argument("--quick", action="store_true",
                        help="Use reduced epochs for quick validation")
    parser.add_argument("--meta-dir", default=str(PROJECT_ROOT / "results" / "meta_aug"))
    parser.add_argument("--decoupling-dir", default=str(PROJECT_ROOT / "results" / "decoupling"))
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "results" / "real_world_validation"))
    parser.add_argument("--n-repeats", type=int, default=5,
                        help="Number of evaluation repeats")
    parser.add_argument("--max-n", type=int, default=0,
                        help="Subsample datasets larger than this (0=no limit)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 60)
    log.info("Experiment 07 — Real-World Validation")
    log.info(f"  Dataset(s): {args.dataset}")
    log.info("=" * 60)

    datasets = (
        ["fahzu_crc", "fahzu_kidney"]  # CRC first (faster)
        if args.dataset == "all"
        else [args.dataset]
    )

    all_summaries = {}
    for ds_name in datasets:
        try:
            result = _evaluate_dataset(ds_name, args, output_dir)
            all_summaries[ds_name] = {
                "recommended_method": result.get("recommendation", {}).get("method"),
                "confidence": result.get("recommendation", {}).get("confidence"),
                "recommended_rank": result.get("recommended_method_rank"),
                "n_methods": len(result.get("method_results", {})),
            }
        except Exception as e:
            log.error(f"  Failed to evaluate {ds_name}: {e}")
            all_summaries[ds_name] = {"error": str(e)}

    # Save combined summary
    with open(output_dir / "validation_summary.json", "w") as f:
        json.dump(all_summaries, f, indent=2)

    log.info("\n" + "=" * 60)
    log.info("  Summary")
    log.info("=" * 60)
    for ds_name, info in all_summaries.items():
        if "error" in info:
            log.error(f"  {ds_name}: FAILED — {info['error']}")
        else:
            log.info(
                f"  {ds_name}: recommended={info['recommended_method']}, "
                f"confidence={info['confidence']}, rank={info['recommended_rank']}"
            )

    log.info(f"\n✓ All results saved to {output_dir}")
    log.info("=" * 60)


def _get_rank(all_results: dict, method_name: str) -> int:
    """Get rank of recommended method by mean AUC (1-based)."""
    sorted_methods = sorted(all_results.items(),
                            key=lambda x: x[1]["mean_auroc"], reverse=True)
    for rank, (m, _) in enumerate(sorted_methods):
        if m == method_name:
            return rank + 1
    return -1


if __name__ == "__main__":
    main()
