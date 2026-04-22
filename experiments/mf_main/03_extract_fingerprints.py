#!/usr/bin/env python3
"""
Experiment 03 — Fingerprint Extraction
========================================
Extracts 10-dim static + 31-dim dynamic fingerprints from sweep results.

Runtime: ~5 minutes

Usage:
    python experiments/mf_main/03_extract_fingerprints.py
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
    parser = argparse.ArgumentParser(description="Fingerprint Extraction")
    parser.add_argument("--datasets-dir", default=str(PROJECT_ROOT / "results" / "datasets"))
    parser.add_argument("--sweep-dir", default=str(PROJECT_ROOT / "results" / "sweep_results"))
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "results" / "fingerprints"))
    args = parser.parse_args()

    datasets_dir = Path(args.datasets_dir)
    sweep_dir = Path(args.sweep_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 60)
    log.info("Experiment 03 — Fingerprint Extraction")
    log.info("=" * 60)

    from fingerprint.static import compute_static
    from fingerprint.dynamic import compute_dynamic, compute_dynamic_v1
    from data.loader import load_dataset
    import numpy as np

    static_fps = {}
    dynamic_fps = {}    # v2: 10-dim landscape descriptors (main)
    dynamic_fps_v1 = {}  # v1: 31-dim per-method slopes (legacy)

    # Collect all dataset names: from sweep PKLs + from datasets_dir PKLs
    sweep_pkls = {p.stem.replace("sweep_", ""): p for p in sweep_dir.glob("sweep_*.pkl")}
    dataset_pkls = {p.stem: p for p in datasets_dir.glob("*.pkl")}
    all_ds_names = sorted(set(sweep_pkls) | set(dataset_pkls))
    log.info(f"  Found {len(sweep_pkls)} sweep results, {len(dataset_pkls)} dataset PKLs → {len(all_ds_names)} total")

    for ds_name in all_ds_names:
        log.info(f"\n  Processing: {ds_name}")

        try:
            # Load dataset for static fingerprint
            ds = load_dataset(ds_name, results_dir=datasets_dir)
            static_fp = compute_static(ds)
            static_fps[ds_name] = static_fp
            log.info(f"    Static FP: mean={static_fp.mean():.3f}")

            # Load sweep result for dynamic fingerprint (if available)
            if ds_name in sweep_pkls:
                with open(sweep_pkls[ds_name], "rb") as f:
                    sweep_result = pickle.load(f)

                if sweep_result.auc_mean:
                    dynamic_fp = compute_dynamic(sweep_result)       # (10,) v2
                    dynamic_fp_v1 = compute_dynamic_v1(sweep_result) # (31,) v1
                    dynamic_fps[ds_name] = dynamic_fp
                    dynamic_fps_v1[ds_name] = dynamic_fp_v1
                    log.info(f"    Dynamic FP v2 (10-dim): mean={dynamic_fp.mean():.3f}")
                    log.info(f"    Dynamic FP v1 (31-dim): mean={dynamic_fp_v1.mean():.3f}")
                else:
                    log.warning(f"    No sweep data for dynamic FP")
            else:
                log.info(f"    No sweep PKL → static only")

        except Exception as e:
            log.error(f"    Failed: {e}")
            continue

    # Save fingerprints
    import numpy as np
    ds_names = sorted(static_fps.keys())

    if static_fps:
        static_matrix = np.stack([static_fps[n] for n in ds_names])
        np.save(output_dir / "static_fingerprints.npy", static_matrix)
        log.info(f"\n  Saved static fingerprints: {static_matrix.shape}")

    if dynamic_fps:
        dyn_names = [n for n in ds_names if n in dynamic_fps]
        # v2: 10-dim landscape descriptors (primary)
        dynamic_matrix = np.stack([dynamic_fps[n] for n in dyn_names])
        np.save(output_dir / "dynamic_fingerprints.npy", dynamic_matrix)
        np.save(output_dir / "dynamic_dataset_names.npy", np.array(dyn_names))
        log.info(f"  Saved dynamic fingerprints v2 (landscape): {dynamic_matrix.shape}")
        # v1: 31-dim per-method slopes (legacy, for A/B comparison)
        v1_names = [n for n in ds_names if n in dynamic_fps_v1]
        if v1_names:
            dynamic_matrix_v1 = np.stack([dynamic_fps_v1[n] for n in v1_names])
            np.save(output_dir / "dynamic_fingerprints_v1.npy", dynamic_matrix_v1)
            log.info(f"  Saved dynamic fingerprints v1 (legacy):    {dynamic_matrix_v1.shape}")

    # Save metadata
    meta = {
        "dataset_names": ds_names,
        "n_static": len(static_fps),
        "n_dynamic": len(dynamic_fps),
    }
    with open(output_dir / "fingerprint_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    with open(output_dir / "dataset_names.json", "w") as f:
        json.dump(ds_names, f, indent=2)

    log.info("\n" + "=" * 60)
    log.info(f"✓ Fingerprints extracted: {len(ds_names)} datasets")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
