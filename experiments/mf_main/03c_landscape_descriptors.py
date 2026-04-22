"""
experiments/mf_main/03c_landscape_descriptors.py
==================================================
Extract 8-dim landscape descriptors from existing sweep checkpoints.

Output
------
results/fingerprints/landscape_descriptors.npy  shape (N, 8)
results/fingerprints/landscape_meta.json        dataset names + dim names
"""

import json
import logging
import pickle
import sys
from pathlib import Path

import numpy as np

# ── path setup ────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from fingerprint.landscape import (  # noqa: E402
    LANDSCAPE_DIM_NAMES,
    compute_landscape_descriptors,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── paths ─────────────────────────────────────────────────────────────────────
RESULTS_DIR      = REPO_ROOT / "results"
FP_DIR           = RESULTS_DIR / "fingerprints"
SWEEP_DIR        = RESULTS_DIR / "sweep_results"
NAMES_FILE       = FP_DIR / "dataset_names.json"
OUT_DESCRIPTORS  = FP_DIR / "landscape_descriptors.npy"
OUT_META         = FP_DIR / "landscape_meta.json"


def main() -> None:
    # ── load dataset name ordering ─────────────────────────────────────────────
    if not NAMES_FILE.exists():
        log.error(f"dataset_names.json not found at {NAMES_FILE}")
        log.error("Run 03_extract_fingerprints.py first.")
        sys.exit(1)

    with open(NAMES_FILE) as f:
        dataset_names = json.load(f)

    log.info(f"Found {len(dataset_names)} dataset names from {NAMES_FILE}")

    # ── compute landscape descriptors per dataset ─────────────────────────────
    descriptors = []
    processed_names = []
    skipped = []

    for name in dataset_names:
        sweep_path = SWEEP_DIR / f"sweep_{name}.pkl"
        if not sweep_path.exists():
            log.warning(f"  [{name}] sweep checkpoint missing, skipping")
            skipped.append(name)
            continue

        with open(sweep_path, "rb") as f:
            sweep_result = pickle.load(f)

        if not sweep_result.auc_mean:
            log.warning(f"  [{name}] no AUC data in sweep checkpoint, skipping")
            skipped.append(name)
            continue

        try:
            desc = compute_landscape_descriptors(sweep_result)
            descriptors.append(desc)
            processed_names.append(name)
            log.info(
                f"  [{name}] landscape fp: "
                + " ".join(f"{v:.3f}" for v in desc)
            )
        except Exception as e:
            log.warning(f"  [{name}] failed to compute descriptors: {e}")
            skipped.append(name)

    if not descriptors:
        log.error("No landscape descriptors computed — aborting.")
        sys.exit(1)

    # ── save ──────────────────────────────────────────────────────────────────
    FP_DIR.mkdir(parents=True, exist_ok=True)

    arr = np.array(descriptors, dtype=np.float32)   # (N, 8)
    np.save(OUT_DESCRIPTORS, arr)
    log.info(f"Saved landscape_descriptors.npy  shape={arr.shape}  → {OUT_DESCRIPTORS}")

    meta = {
        "dataset_names": processed_names,
        "skipped": skipped,
        "n_datasets": len(processed_names),
        "n_dims": 8,
        "dim_names": LANDSCAPE_DIM_NAMES,
    }
    with open(OUT_META, "w") as f:
        json.dump(meta, f, indent=2)
    log.info(f"Saved landscape_meta.json → {OUT_META}")

    # ── summary stats ─────────────────────────────────────────────────────────
    log.info("\n── Landscape descriptor statistics ──")
    for i, name in enumerate(LANDSCAPE_DIM_NAMES):
        col = arr[:, i]
        log.info(
            f"  d{i+1} {name:30s}  "
            f"mean={col.mean():.3f}  std={col.std():.3f}  "
            f"[{col.min():.3f}, {col.max():.3f}]"
        )

    if skipped:
        log.warning(f"\nSkipped {len(skipped)} datasets: {skipped}")


if __name__ == "__main__":
    main()
