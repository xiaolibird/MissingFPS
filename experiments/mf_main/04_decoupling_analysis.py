#!/usr/bin/env python3
"""
Experiment 04 — Decoupling Analysis
======================================
Computes 10×D_dynamic Spearman correlation matrix between static and dynamic
fingerprints (V2: 10×10). Identifies coupled/orthogonal dimension pairs and
computes coupling weights.

Runtime: ~1 minute

Usage:
    python experiments/mf_main/04_decoupling_analysis.py
"""

import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Decoupling Analysis")
    parser.add_argument("--fp-dir", default=str(PROJECT_ROOT / "results" / "fingerprints"))
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "results" / "decoupling"))
    args = parser.parse_args()

    fp_dir = Path(args.fp_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    import numpy as np
    from fingerprint.decoupling import (
        compute_decoupling_matrix, coupling_weights, discriminative_weights,
        identify_coupled_dimensions,
    )
    from fingerprint.static import STATIC_DIM_NAMES
    from fingerprint.dynamic import DYNAMIC_DIM_NAMES

    log.info("=" * 60)
    log.info("Experiment 04 — Decoupling Analysis")
    log.info("=" * 60)

    # Load fingerprints
    static_path = fp_dir / "static_fingerprints.npy"
    dynamic_path = fp_dir / "dynamic_fingerprints.npy"

    if not static_path.exists():
        log.error(f"Static fingerprints not found: {static_path}")
        log.error("Run experiment 03 first.")
        sys.exit(1)

    static_fps = np.load(static_path)  # (D, 10)
    log.info(f"  Static fingerprints: {static_fps.shape}")

    if dynamic_path.exists():
        dynamic_fps = np.load(dynamic_path)  # (D', D_dynamic)  V2: (D', 8)
        log.info(f"  Dynamic fingerprints: {dynamic_fps.shape}")

        # Align dimensions
        D_static = static_fps.shape[0]
        D_dynamic = dynamic_fps.shape[0]
        D_min = min(D_static, D_dynamic)
        static_aligned = static_fps[:D_min]
        dynamic_aligned = dynamic_fps[:D_min]
    else:
        log.error(
            "Dynamic fingerprints not found at %s. "
            "Run experiments 02 (sweep) and 03 (fingerprint extraction) first.",
            dynamic_path,
        )
        sys.exit(1)

    # Compute 10×D_dynamic Spearman correlation matrix (V2: 10×10)
    log.info("\n  Computing decoupling matrix...")
    corr_matrix = compute_decoupling_matrix(static_aligned, dynamic_aligned)
    log.info(f"  Correlation matrix: {corr_matrix.shape}")
    log.info(f"  Max |corr|: {np.abs(corr_matrix).max():.3f}")
    log.info(f"  Mean |corr|: {np.abs(corr_matrix).mean():.3f}")

    # Compute coupling weights
    weights = coupling_weights(corr_matrix)
    log.info(f"\n  Coupling weights: {weights}")

    # Identify coupled/orthogonal dimensions
    analysis = identify_coupled_dimensions(corr_matrix, threshold=0.3)
    log.info(f"\n  Coupled pairs (|r|>=0.3): {len(analysis['coupled'])}")
    log.info(f"  Orthogonal dims: {analysis['orthogonal']}")

    # ── Discriminative weights (Levine Eq 5.5) ───────────────────────────────
    # Requires the meta-knowledge store (built by experiment 05).
    # If the store is available, compute Kruskal-Wallis discriminative weights.
    meta_dir = Path(args.fp_dir).parent / "meta"
    store_json = meta_dir / "knowledge_store_meta.json"
    disc_w = None
    if store_json.exists():
        try:
            from meta.knowledge_store import MetaKnowledgeStore
            store = MetaKnowledgeStore.load(meta_dir)
            if store.n_entries >= 6:
                fps_store = store.all_static_fingerprints()  # (N, 10)
                labels = [e["best_method"] for e in store._entries]
                disc_w = discriminative_weights(fps_store, labels)
                np.save(output_dir / "discriminative_weights.npy", disc_w)
                log.info(f"\n  Discriminative weights (N={store.n_entries}):")
                for name, dw in zip(STATIC_DIM_NAMES, disc_w):
                    log.info(f"    {name:<35s}: {dw:.4f}")
            else:
                log.warning(
                    f"  Knowledge store too small ({store.n_entries} entries) "
                    "for discriminative weights — run experiment 05 first"
                )
        except Exception as exc:
            log.warning(f"  Could not compute discriminative weights: {exc}")
    else:
        log.info(
            "  Discriminative weights: skipped (meta store not yet built). "
            "Re-run after experiment 05."
        )

    # Save results
    np.save(output_dir / "decoupling_matrix.npy", corr_matrix)
    np.save(output_dir / "coupling_weights.npy", weights)

    results = {
        "coupled_pairs": [
            {"static": s, "dynamic": d, "corr": round(r, 4)}
            for s, d, r in analysis["coupled"][:20]  # top 20
        ],
        "orthogonal_dims": analysis["orthogonal"],
        "coupling_weights": {
            name: round(float(w), 4)
            for name, w in zip(STATIC_DIM_NAMES, weights)
        },
        "discriminative_weights": (
            {name: round(float(dw), 4) for name, dw in zip(STATIC_DIM_NAMES, disc_w)}
            if disc_w is not None else None
        ),
        "corr_stats": {
            "max_abs_corr": round(float(np.abs(corr_matrix).max()), 4),
            "mean_abs_corr": round(float(np.abs(corr_matrix).mean()), 4),
        },
    }
    with open(output_dir / "decoupling_analysis.json", "w") as f:
        json.dump(results, f, indent=2)

    log.info(f"\n✓ Results saved to {output_dir}")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
