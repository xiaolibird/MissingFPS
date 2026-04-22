#!/usr/bin/env python3
"""
Experiment 02 — Degradation Sweep
====================================
Runs the full sweep: datasets × conditions × methods × repeats.

Runtime: 24-72h (full), ~2min (smoke test)

Usage:
    # Smoke test (quick validation)
    python experiments/mf_main/02_run_sweep.py --smoke-test

    # Full run (resume-safe)
    python experiments/mf_main/02_run_sweep.py

    # Specific datasets
    python experiments/mf_main/02_run_sweep.py --datasets eicu_micu_sepsis_d1 synthetic_gct_0

    # Parallel
    python experiments/mf_main/02_run_sweep.py --n-jobs 8
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Degradation Sweep")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Run minimal subset for validation")
    parser.add_argument("--datasets", nargs="*", default=None,
                        help="Specific dataset names to sweep")
    parser.add_argument("--methods", nargs="*", default=None,
                        help="Specific methods to run")
    parser.add_argument("--n-jobs", type=int, default=1,
                        help="Parallel workers")
    parser.add_argument("--n-repeats", type=int, default=30,
                        help="Repeats per condition (default: 30)")
    parser.add_argument("--miss-rates", type=float, nargs="+", default=None,
                        help="Custom missing rates (e.g. --miss-rates 0.0 0.1 0.3 0.5)")
    parser.add_argument("--label-rates", type=float, nargs="+", default=None,
                        help="Custom label rates (e.g. --label-rates 0.2 0.5)")
    parser.add_argument("--datasets-dir", type=str,
                        default=str(PROJECT_ROOT / "results" / "datasets"))
    parser.add_argument("--output-dir", type=str,
                        default=str(PROJECT_ROOT / "results" / "sweep_results"))
    parser.add_argument("--max-n", type=int, default=None,
                        help="Subsample each dataset to at most N rows before sweep")
    args = parser.parse_args()

    datasets_dir = Path(args.datasets_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 60)
    log.info("Experiment 02 — Degradation Sweep")
    if args.smoke_test:
        log.info("  MODE: SMOKE TEST (minimal grid)")
    log.info(f"  n_jobs: {args.n_jobs}")
    log.info(f"  n_repeats: {args.n_repeats}")
    log.info("=" * 60)

    # ── Load dataset list ─────────────────────────────────────────────────────
    index_path = datasets_dir / "dataset_index.json"
    if index_path.exists():
        with open(index_path) as f:
            dataset_index = json.load(f)
        all_entries = dataset_index.get("all", dataset_index) if isinstance(dataset_index, dict) else dataset_index
        dataset_names = [d["name"] for d in all_entries]
    else:
        # Fallback: scan directory for pkl files
        dataset_names = [p.stem for p in datasets_dir.glob("*.pkl")]

    if args.datasets:
        dataset_names = [n for n in dataset_names if n in args.datasets]

    if not dataset_names:
        log.error(f"No datasets found in {datasets_dir}")
        log.error("Run experiment 01 first: python experiments/mf_main/01_prepare_data.py")
        sys.exit(1)

    log.info(f"  Datasets to sweep: {len(dataset_names)}")
    for name in dataset_names:
        log.info(f"    - {name}")

    # ── Setup sweep config ─────────────────────────────────────────────────────
    from sweep.engine import SweepConfig, SweepEngine
    from data.loader import load_dataset

    config_kwargs = dict(
        n_repeats=2 if args.smoke_test else args.n_repeats,
        n_jobs=args.n_jobs,
    )
    if args.miss_rates:
        config_kwargs["missing_rates"] = args.miss_rates
        log.info(f"  Custom miss_rates: {args.miss_rates}")
    if args.label_rates:
        config_kwargs["label_rates"] = args.label_rates
        log.info(f"  Custom label_rates: {args.label_rates}")

    config = SweepConfig(**config_kwargs)

    engine = SweepEngine(output_dir=output_dir, config=config)

    # ── Run sweep per dataset ─────────────────────────────────────────────────
    total_t0 = time.time()
    all_results = []

    for i, ds_name in enumerate(dataset_names):
        log.info(f"\n[{i+1}/{len(dataset_names)}] Sweeping: {ds_name}")
        t0 = time.time()

        try:
            # Load dataset
            ds = load_dataset(ds_name, results_dir=datasets_dir)
            log.info(f"  Loaded: {ds}")

            # Subsample if requested
            if args.max_n is not None and ds.X.shape[0] > args.max_n:
                rng = np.random.RandomState(42)
                idx = rng.permutation(ds.X.shape[0])[:args.max_n]
                ds.X = ds.X[idx]
                ds.y = ds.y[idx]
                ds.M = ds.M[idx]
                log.info(f"  Subsampled to N={args.max_n}")

            # Run sweep
            result = engine.run(
                ds,
                methods=args.methods,
                smoke_test=args.smoke_test,
            )
            all_results.append(result)

            elapsed = time.time() - t0
            n_done = sum(len(v) for v in result.auc_raw.values())
            log.info(
                f"  ✓ Done: {n_done} AUC values in {elapsed:.1f}s"
            )

        except Exception as e:
            log.error(f"  ✗ Failed: {e}", exc_info=True)
            continue

    # ── Summary ───────────────────────────────────────────────────────────────
    total_elapsed = time.time() - total_t0
    log.info("\n" + "=" * 60)
    log.info(f"✓ Sweep complete: {len(all_results)}/{len(dataset_names)} datasets")
    log.info(f"  Total time: {total_elapsed/3600:.2f}h")

    # Save global summary
    summary = []
    for sr in all_results:
        n_entries = sum(len(v) for v in sr.auc_raw.values())
        best = sr.best_method()
        summary.append({
            "dataset": sr.dataset_name,
            "n_auc_entries": n_entries,
            "n_method_conditions": len(sr.auc_mean),
            "best_method_clean": best,
        })

    import json as _json
    summary_path = output_dir / "sweep_summary.json"
    with open(summary_path, "w") as f:
        _json.dump(summary, f, indent=2)
    log.info(f"  Summary saved: {summary_path}")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
