#!/usr/bin/env python3
"""
Experiment 03b — Constructive Instance Augmentation
=====================================================
For each base dataset, generate 6 degraded versions as independent
augmented meta-instances. Each version re-computes an 11-dim static
fingerprint (10-dim original + Little's MCAR test). Method AUCs are
looked up from existing sweep results — no models are rerun.

Runtime: ~5 minutes (degradation + fingerprint only, no model training)

Usage:
    python experiments/mf_main/03b_augment_instances.py

Prerequisites:
    01_prepare_data.py  → results/datasets/*.pkl
    02_run_sweep.py     → results/sweep_results/sweep_*.pkl

Outputs:
    results/augmented/augmented_instances.pkl    — List[AugmentedInstance]
    results/augmented/augmented_fingerprints.npy — (N_aug, 11)
    results/augmented/augmented_meta.json        — summary metadata
"""

import json
import logging
import pickle
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


def main():
    import numpy as np
    from data.loader import load_dataset
    from augmentation.instance_augmentor import augment_dataset, AUGMENTATION_GRID

    datasets_dir = PROJECT_ROOT / "results" / "datasets"
    sweep_dir = PROJECT_ROOT / "results" / "sweep_results"
    output_dir = PROJECT_ROOT / "results" / "augmented"
    output_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 60)
    log.info("Experiment 03b — Constructive Instance Augmentation")
    log.info(f"  Augmentation grid: {len(AUGMENTATION_GRID)} conditions per dataset")
    log.info("=" * 60)

    # Map sweep pkl stems → paths
    sweep_pkls = {
        p.stem.replace("sweep_", ""): p
        for p in sorted(sweep_dir.glob("sweep_*.pkl"))
    }

    if not sweep_pkls:
        log.error(f"No sweep results found in {sweep_dir}")
        log.error("Run 02_run_sweep.py first.")
        sys.exit(1)

    # Collect base dataset pkls
    dataset_pkls = sorted(datasets_dir.glob("*.pkl"))
    if not dataset_pkls:
        log.error(f"No dataset pkls found in {datasets_dir}")
        log.error("Run 01_prepare_data.py first.")
        sys.exit(1)

    all_instances = []
    skipped = []

    for ds_pkl in dataset_pkls:
        ds_name = ds_pkl.stem

        if ds_name not in sweep_pkls:
            log.warning(f"  {ds_name}: no sweep result, skipping")
            skipped.append(ds_name)
            continue

        log.info(f"\n  Processing: {ds_name}")

        try:
            ds = load_dataset(ds_name, results_dir=datasets_dir)
        except Exception as e:
            log.warning(f"  {ds_name}: failed to load dataset: {e}")
            skipped.append(ds_name)
            continue

        with open(sweep_pkls[ds_name], "rb") as f:
            sweep_result = pickle.load(f)

        if not sweep_result.auc_mean:
            log.warning(f"  {ds_name}: empty sweep result, skipping")
            skipped.append(ds_name)
            continue

        instances = augment_dataset(ds, sweep_result, seed=42)
        all_instances.extend(instances)
        log.info(f"    → {len(instances)} augmented instances generated")

    log.info(f"\n  Total augmented instances: {len(all_instances)}")

    if not all_instances:
        log.error("No augmented instances generated. Check sweep results.")
        sys.exit(1)

    # Save full object list
    with open(output_dir / "augmented_instances.pkl", "wb") as f:
        pickle.dump(all_instances, f)

    # Save fingerprint matrix
    fp_matrix = np.stack([inst.static_fp for inst in all_instances])
    np.save(output_dir / "augmented_fingerprints.npy", fp_matrix)
    log.info(f"  Fingerprint matrix shape: {fp_matrix.shape}")

    # Summary metadata
    meta = {
        "n_instances": len(all_instances),
        "n_base_datasets": len(set(inst.base_dataset for inst in all_instances)),
        "fingerprint_dims": int(fp_matrix.shape[1]),
        "augmentation_grid": [
            {"mr": mr, "lr": lr, "mech": m, "tag": t}
            for mr, lr, m, t in AUGMENTATION_GRID
        ],
        "base_datasets": sorted(set(inst.base_dataset for inst in all_instances)),
        "instance_names": [inst.instance_name for inst in all_instances],
        "skipped": skipped,
    }
    with open(output_dir / "augmented_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    # Per-tag count
    log.info("\n  Augmentation summary by degradation tag:")
    tags = [g[3] for g in AUGMENTATION_GRID]
    for tag in tags:
        count = sum(1 for inst in all_instances if inst.degradation_tag == tag)
        log.info(f"    {tag:20s}: {count} instances")

    # Little's test distribution
    p_values = [inst.littles_test_pvalue for inst in all_instances]
    log.info(f"\n  Little's test p-value summary:")
    log.info(f"    median:              {np.median(p_values):.4f}")
    log.info(f"    p < 0.05 (reject):   {sum(1 for p in p_values if p < 0.05)}/{len(p_values)}")
    log.info(f"    p < 0.01 (strong):   {sum(1 for p in p_values if p < 0.01)}/{len(p_values)}")

    # MCAR vs MNAR Little's test comparison
    mcar_ps = [inst.littles_test_pvalue for inst in all_instances if inst.mechanism == "MCAR"]
    mnar_ps = [inst.littles_test_pvalue for inst in all_instances if inst.mechanism == "MNAR"]
    if mcar_ps:
        log.info(f"    MCAR median p:       {np.median(mcar_ps):.4f}")
    if mnar_ps:
        log.info(f"    MNAR median p:       {np.median(mnar_ps):.4f}")

    log.info("\n" + "=" * 60)
    log.info(
        f"Done: {len(all_instances)} augmented instances from "
        f"{meta['n_base_datasets']} base datasets"
    )
    log.info(f"  Output: {output_dir}")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
