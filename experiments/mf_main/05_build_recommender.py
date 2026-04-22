#!/usr/bin/env python3
"""
Experiment 05 — Build Recommender
=====================================
Constructs the meta-knowledge store and weighted kNN recommender
using all 25 datasets as the knowledge base.

Runtime: ~5 minutes

Usage:
    python experiments/mf_main/05_build_recommender.py
"""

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
    parser = argparse.ArgumentParser(description="Build Recommender")
    parser.add_argument("--fp-dir", default=str(PROJECT_ROOT / "results" / "fingerprints"))
    parser.add_argument("--sweep-dir", default=str(PROJECT_ROOT / "results" / "sweep_results"))
    parser.add_argument("--decoupling-dir", default=str(PROJECT_ROOT / "results" / "decoupling"))
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "results" / "meta"))
    args = parser.parse_args()

    fp_dir = Path(args.fp_dir)
    sweep_dir = Path(args.sweep_dir)
    decoupling_dir = Path(args.decoupling_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    import numpy as np
    from meta.knowledge_store import MetaKnowledgeStore
    from meta.recommender import WeightedKNNRecommender

    _DEFAULT_EVAL_MR   = 0.2
    _DEFAULT_EVAL_LR   = 0.4
    _DEFAULT_EVAL_MECH = "MCAR"

    def _auc_at_condition(sweep_result, method, mr, lr, mech):
        """Return mean AUC at the grid point closest to (mr, lr, mech)."""
        best_key, best_dist = None, float("inf")
        for k in sweep_result.auc_mean:
            if k[0] != method or k[3] != mech:
                continue
            dist = abs(k[1] - mr) + abs(k[2] - lr)
            if dist < best_dist:
                best_dist, best_key = dist, k
        return sweep_result.auc_mean[best_key] if best_key else 0.5

    def _auc_std_at_condition(sweep_result, method, mr, lr, mech):
        """Return std of AUC samples at the grid point closest to (mr, lr, mech)."""
        if not hasattr(sweep_result, "auc_raw") or not sweep_result.auc_raw:
            return 0.05
        best_key, best_dist = None, float("inf")
        for k in sweep_result.auc_raw:
            if k[0] != method or k[3] != mech:
                continue
            dist = abs(k[1] - mr) + abs(k[2] - lr)
            if dist < best_dist:
                best_dist, best_key = dist, k
        if best_key is None:
            return 0.05
        samples = sweep_result.auc_raw[best_key]
        return float(np.std(samples)) if len(samples) >= 2 else 0.05

    log.info("=" * 60)
    log.info("Experiment 05 — Build Recommender")
    log.info("=" * 60)

    # ── Load fingerprints ─────────────────────────────────────────────────────
    static_fps = np.load(fp_dir / "static_fingerprints.npy")
    with open(fp_dir / "dataset_names.json") as f:
        dataset_names = json.load(f)

    dynamic_fps_path = fp_dir / "dynamic_fingerprints.npy"
    dynamic_fps = np.load(dynamic_fps_path) if dynamic_fps_path.exists() else None

    # Build name→row mapping for dynamic FPs (different ordering than static!)
    dyn_names_path = fp_dir / "dynamic_dataset_names.npy"
    if dynamic_fps is not None and dyn_names_path.exists():
        dyn_name_list = np.load(dyn_names_path, allow_pickle=True).tolist()
        dynamic_fp_map = {name: dynamic_fps[j] for j, name in enumerate(dyn_name_list)}
    elif dynamic_fps is not None:
        # Fallback: assume same order as dataset_names (unsafe, warn loudly)
        log.warning("dynamic_dataset_names.npy not found; assuming dynamic FP order "
                    "matches dataset_names — may cause index misalignment!")
        dynamic_fp_map = {dataset_names[j]: dynamic_fps[j]
                          for j in range(min(len(dataset_names), len(dynamic_fps)))}
    else:
        dynamic_fp_map = None

    log.info(f"  Loaded static fingerprints: {static_fps.shape}")
    if dynamic_fps is not None:
        log.info(f"  Loaded dynamic fingerprints: {dynamic_fps.shape} "
                 f"({len(dynamic_fp_map)} named)")

    # ── Load coupling weights ─────────────────────────────────────────────────
    weights_path = decoupling_dir / "coupling_weights.npy"
    weights = np.load(weights_path) if weights_path.exists() else None
    if weights is not None:
        log.info(f"  Loaded coupling weights: {weights}")

    # ── Load sweep results for method AUCs ────────────────────────────────────
    store = MetaKnowledgeStore(store_dir=output_dir)

    for i, ds_name in enumerate(dataset_names):
        sweep_pkl = sweep_dir / f"sweep_{ds_name}.pkl"

        if sweep_pkl.exists():
            with open(sweep_pkl, "rb") as f:
                sweep_result = pickle.load(f)

            if not sweep_result.auc_mean:
                log.warning(f"  Empty sweep for {ds_name}: SKIPPING (0 AUC entries)")
                continue

            # Compute AUC per method at the default eval condition (mr=0.2, lr=0.4, MCAR)
            method_aucs = {
                m: _auc_at_condition(
                    sweep_result, m,
                    _DEFAULT_EVAL_MR, _DEFAULT_EVAL_LR, _DEFAULT_EVAL_MECH
                )
                for m in sweep_result.methods
            }
            if not method_aucs:
                log.warning(f"  No methods for {ds_name}: SKIPPING")
                continue

            # Skip "dead" datasets where all methods score AUC=0.5
            # (caused by 0 positive samples at the eval condition)
            if all(abs(v - 0.5) < 1e-6 for v in method_aucs.values()):
                log.warning(f"  All methods AUC=0.5 for {ds_name}: SKIPPING (dead dataset)")
                continue

            # Compute AUC std per method for SARA significance weighting
            method_stds = {
                m: _auc_std_at_condition(
                    sweep_result, m,
                    _DEFAULT_EVAL_MR, _DEFAULT_EVAL_LR, _DEFAULT_EVAL_MECH
                )
                for m in sweep_result.methods
            }
        else:
            log.warning(f"  No sweep data for {ds_name}: SKIPPING (missing {sweep_pkl})")
            continue

        # Add to store
        sfp = static_fps[i]
        dfp = dynamic_fp_map.get(ds_name) if dynamic_fp_map is not None else None

        store.add(
            dataset_name=ds_name,
            static_fp=sfp,
            method_aucs=method_aucs,
            dynamic_fp=dfp,
            method_auc_stds=method_stds,
        )
        log.info(f"  [{i+1}/{len(dataset_names)}] Added: {ds_name} → best={store._entries[-1]['best_method']}")

    # ── Save store ────────────────────────────────────────────────────────────
    store.save(output_dir)
    log.info(f"\n  Knowledge store saved: {output_dir}")
    log.info(f"  Total entries: {store.n_entries}")

    # ── Discriminative weights (Levine Eq 5.5) ────────────────────────────────
    # Compute and save alongside coupling weights so experiment 04 can load them.
    if store.n_entries >= 6:
        from fingerprint.decoupling import discriminative_weights
        from fingerprint.static import STATIC_DIM_NAMES
        fps_store = store.all_static_fingerprints()
        labels = [e["best_method"] for e in store._entries]
        disc_w = discriminative_weights(fps_store, labels)
        decoupling_dir = Path(args.decoupling_dir)
        decoupling_dir.mkdir(parents=True, exist_ok=True)
        np.save(decoupling_dir / "discriminative_weights.npy", disc_w)
        log.info(f"\n  Discriminative weights (N={store.n_entries}, saved to {decoupling_dir}):")
        for name, dw in zip(STATIC_DIM_NAMES, disc_w):
            log.info(f"    {name:<35s}: {dw:.4f}")

    # ── Test recommender ──────────────────────────────────────────────────────
    recommender = WeightedKNNRecommender(store, k=3, weights=weights, use_significance=False)

    # Self-recommendation test (should have high confidence)
    log.info("\n  Testing recommender (self-recommendation):")
    for i, ds_name in enumerate(dataset_names[:3]):
        sfp = static_fps[i]
        rec = recommender.recommend(sfp, exclude_names=[ds_name])
        log.info(
            f"    {ds_name}: recommended={rec.recommended_method}, "
            f"confidence={rec.confidence:.3f}"
        )

    log.info("\n" + "=" * 60)
    log.info(f"✓ Recommender built with {store.n_entries} datasets")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
