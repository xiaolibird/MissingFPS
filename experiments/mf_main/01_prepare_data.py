#!/usr/bin/env python3
"""
Experiment 01 — Data Preparation
==================================
Generates 20 eICU subsets (real data from ZIP or synthetic fallback)
plus 8-10 synthetic datasets, and optionally hospital-level subsets,
saved to results/datasets/.

Runtime: ~5-10 minutes (synthetic); ~15-30 minutes (real ZIP)

Usage:
    # Real eICU data (recommended):
    python experiments/mf_main/01_prepare_data.py \\
        --eicu-zip ~/Downloads/eicu-collaborative-research-database-2.0.zip

    # Synthetic fallback (no ZIP required):
    python experiments/mf_main/01_prepare_data.py

    # Also generate hospital-level subsets (Route A + B):
    python experiments/mf_main/01_prepare_data.py \\
        --eicu-zip ~/Downloads/eicu-collaborative-research-database-2.0.zip \\
        --hospital-subsets --hospital-mode both --max-hospitals 40

    # Custom options:
    python experiments/mf_main/01_prepare_data.py \\
        --eicu-zip ~/Downloads/eicu-collaborative-research-database-2.0.zip \\
        --n-synthetic 8 --output-dir /path/to/results/datasets
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add src to path
PROJECT_ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Data Preparation")
    parser.add_argument(
        "--eicu-zip",
        type=str,
        default=None,
        help=(
            "Path to eICU-CRD v2.0 ZIP file "
            "(e.g. ~/Downloads/eicu-collaborative-research-database-2.0.zip). "
            "If not provided, synthetic eICU-like data is generated instead."
        ),
    )
    parser.add_argument(
        "--n-synthetic",
        type=int,
        default=10,
        help="Number of synthetic datasets to generate (default: 10)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "results" / "datasets"),
    )
    parser.add_argument("--seed", type=int, default=42)
    # ── Hospital-subset options ────────────────────────────────────────────────
    parser.add_argument(
        "--hospital-subsets",
        action="store_true",
        help="Generate hospital-level eICU subsets (requires --eicu-zip).",
    )
    parser.add_argument(
        "--hospital-mode",
        choices=["A", "B", "both"],
        default="both",
        help=(
            "Route A = complete cases (inject MCAR+MNAR), "
            "B = real missingness (inject MCAR only), "
            "both = generate A and B. (default: both)"
        ),
    )
    parser.add_argument(
        "--max-hospitals",
        type=int,
        default=40,
        help="Top-N hospitals by patient count to use (default: 40).",
    )
    parser.add_argument(
        "--min-n-a",
        type=int,
        default=100,
        help="Min complete-case patients for a Route-A hospital subset (default: 100).",
    )
    parser.add_argument(
        "--min-n-b",
        type=int,
        default=150,
        help="Min all-case patients for a Route-B hospital subset (default: 150).",
    )
    parser.add_argument(
        "--max-n-hosp",
        type=int,
        default=500,
        help="Max patients per hospital subset (default: 500).",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    eicu_zip = Path(args.eicu_zip).expanduser() if args.eicu_zip else None

    log.info("=" * 60)
    log.info("Experiment 01 — Data Preparation")
    log.info("  eICU ZIP:         %s", eicu_zip or "(none — synthetic fallback)")
    log.info("  Synthetic:        %d", args.n_synthetic)
    log.info("  Hospital subsets: %s (mode=%s, max=%d)",
             args.hospital_subsets, args.hospital_mode, args.max_hospitals)
    log.info("  Output dir:       %s", output_dir)
    log.info("=" * 60)

    # ── Generate eICU subsets ─────────────────────────────────────────────────
    log.info("\n[1/2] Generating 20 eICU subsets...")
    from data.eicu_cutter import EICUCutter, _EICU_SUBSET_SPECS

    cutter_cfg: dict = {"seed": args.seed}
    if eicu_zip is not None:
        if eicu_zip.exists():
            cutter_cfg["eicu_zip"] = str(eicu_zip)
            log.info("  Using real eICU data from: %s", eicu_zip)
        else:
            log.warning(
                "  ZIP not found at %s — using synthetic fallback", eicu_zip
            )

    cutter = EICUCutter(cfg=cutter_cfg)
    eicu_datasets = []

    for i, spec in enumerate(_EICU_SUBSET_SPECS):
        name = spec["id"]
        log.info("  [%d/20] Generating %s (%s)...", i + 1, name, spec.get("desc", ""))
        ds = cutter.load_or_generate(name, output_dir)
        eicu_datasets.append(ds)
        log.info(
            "    → N=%d, miss=%.3f, source=%s",
            ds.N,
            ds.global_missing_rate,
            ds.metadata.get("source", "?"),
        )

    # ── Generate synthetic datasets ───────────────────────────────────────────
    log.info(f"\n[2/2] Generating {args.n_synthetic} synthetic datasets...")
    from data.gct_synthetic import SyntheticEHRGenerator, _SYNTHETIC_SPECS

    gen = SyntheticEHRGenerator(cfg={"seed": args.seed})
    synthetic_datasets = []

    for i, spec in enumerate(_SYNTHETIC_SPECS[: args.n_synthetic]):
        name = spec["name"]
        log.info("  [%d/%d] Generating %s...", i + 1, args.n_synthetic, name)
        ds = gen.load_or_generate(name, output_dir)
        synthetic_datasets.append(ds)
        log.info("    → %s", ds)

    # ── Generate hospital-level subsets (optional) ────────────────────────────
    hospital_datasets = []
    if args.hospital_subsets:
        if eicu_zip is None or not eicu_zip.exists():
            log.warning(
                "--hospital-subsets requires --eicu-zip with a valid ZIP path; skipping."
            )
        else:
            log.info("\n[3/3] Generating hospital-level eICU subsets "
                     "(mode=%s, max_hospitals=%d)...", args.hospital_mode, args.max_hospitals)
            hospital_datasets = cutter.generate_hospital_subsets(
                mode=args.hospital_mode,
                min_n_a=args.min_n_a,
                min_n_b=args.min_n_b,
                max_n=args.max_n_hosp,
                max_hospitals=args.max_hospitals,
                base_dir=output_dir,
            )
            log.info("  Generated %d hospital subsets.", len(hospital_datasets))

    # ── Summary ───────────────────────────────────────────────────────────────
    all_datasets = eicu_datasets + synthetic_datasets + hospital_datasets
    log.info("\n" + "=" * 60)
    log.info("Total datasets prepared: %d", len(all_datasets))
    log.info("  eICU (unittype):    %d", len(eicu_datasets))
    log.info("  Synthetic:          %d", len(synthetic_datasets))
    log.info("  Hospital subsets:   %d", len(hospital_datasets))

    # Save dataset index
    index = {
        "eicu": [],
        "synthetic": [],
        "hospital": [],
        "all": [],
    }
    for ds in eicu_datasets:
        entry = {
            "name": ds.name,
            "N": ds.N,
            "F": ds.F,
            "missing_rate": round(ds.global_missing_rate, 3),
            "label_rate": round(ds.label_rate, 3),
            "n_classes": ds.n_classes,
            "source": ds.metadata.get("source", "unknown"),
            "unittype": ds.metadata.get("unittype", []),
            "desc": ds.metadata.get("desc", ""),
        }
        index["eicu"].append(entry)
        index["all"].append(entry)

    for ds in synthetic_datasets:
        entry = {
            "name": ds.name,
            "N": ds.N,
            "F": ds.F,
            "missing_rate": round(ds.global_missing_rate, 3),
            "label_rate": round(ds.label_rate, 3),
            "n_classes": ds.n_classes,
            "source": ds.metadata.get("source", "unknown"),
        }
        index["synthetic"].append(entry)
        index["all"].append(entry)

    for ds in hospital_datasets:
        entry = {
            "name": ds.name,
            "N": ds.N,
            "F": ds.F,
            "missing_rate": round(ds.global_missing_rate, 3),
            "label_rate": round(ds.label_rate, 3),
            "n_classes": ds.n_classes,
            "source": ds.metadata.get("source", "unknown"),
            "hospital_id": ds.metadata.get("hospital_id"),
            "injection_mode": ds.metadata.get("injection_mode"),
            "allowed_mechanisms": ds.metadata.get("allowed_mechanisms", []),
            "desc": ds.metadata.get("desc", ""),
        }
        index["hospital"].append(entry)
        index["all"].append(entry)

    index_path = output_dir / "dataset_index.json"
    with open(index_path, "w") as f:
        json.dump(index, f, indent=2)
    log.info("Dataset index saved: %s", index_path)
    log.info("=" * 60)


if __name__ == "__main__":
    main()
