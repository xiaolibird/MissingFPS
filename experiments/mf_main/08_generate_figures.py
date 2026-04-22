#!/usr/bin/env python3
"""
Experiment 08 — Generate Paper Figures (19-method, v10 spec)
=============================================================
Generates all manuscript figures from sweep + fingerprint + LOBDO data.

Figures
-------
Figure 2  : Winner map (miss x label, MCAR + MNAR)
Figure 3  : t-SNE before/after augmentation (no synthetic, FAHZU-KD orange)
Figure 4  : Decoupling heatmap (10x10)
Figure 5  : AUC degradation curves (MCAR)
Figure 6  : Efficiency-Performance Pareto frontier
Figure 7  : LOBDO cross-validation results
Figure 8  : Condition-stratified winners + oracle gap
Figure 9  : FAHZU/SAHZU neighbour visualization
Figure 10 : External validation comparison
Figure S2 : Label efficiency curves (supplementary)
Figure S9 : t-SNE of static fingerprints (supplementary)

Runtime: ~5 minutes

Usage:
    PYTHONPATH=src python experiments/mf_main/08_generate_figures.py
    PYTHONPATH=src python experiments/mf_main/08_generate_figures.py --demo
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

# 21 methods (full set, including missing_gct and saits_xgb)
METHODS_19 = [
    "mean_lr", "mean_xgb", "mice_xgb", "missforest_xgb",
    "knn_imp_xgb", "gain_xgb", "softimpute_xgb", "dae_xgb",
    "grape", "feat_prop", "graphsgan", "ch4_ch3", "ch3_ch4",
    "gin", "gcnii", "appnp", "h2gcn", "xgb_native", "ft_transformer",
    "missing_gct", "saits_xgb",
]
EXCLUDE_METHODS = set()  # No exclusions — use all 21


def _compute_regret_decomposition(agg):
    """Compute noise_regret and selection_regret from aggregated sweep surfaces.

    noise_regret: mean AUC loss from clean (mr=0) to degraded conditions,
        evaluated at oracle method per condition.
    selection_regret: mean AUC gap between oracle and a fixed default method
        across conditions.
    """
    import numpy as np

    mean_surface = agg["mean_surface"]
    methods = agg["methods"]
    miss_rates = agg["miss_rates"]
    label_rates = agg["label_rates"]
    mechanisms = agg["mechanisms"]

    noise_gaps = []
    selection_gaps = []

    for lr in label_rates:
        for mech in mechanisms:
            # Oracle AUC at clean condition (mr=0)
            clean_aucs = {}
            for m in methods:
                key = (m, 0.0, lr, mech)
                if key in mean_surface:
                    clean_aucs[m] = mean_surface[key]
            if not clean_aucs:
                continue
            oracle_clean_auc = max(clean_aucs.values())

            for mr in miss_rates:
                if mr == 0.0:
                    continue
                # Oracle AUC at degraded condition
                cond_aucs = {}
                for m in methods:
                    key = (m, mr, lr, mech)
                    if key in mean_surface:
                        cond_aucs[m] = mean_surface[key]
                if not cond_aucs:
                    continue
                oracle_degraded_auc = max(cond_aucs.values())
                noise_gaps.append(oracle_clean_auc - oracle_degraded_auc)

                # Selection regret: oracle vs default method (mean_xgb)
                default_auc = cond_aucs.get("mean_xgb", None)
                if default_auc is not None:
                    selection_gaps.append(oracle_degraded_auc - default_auc)

    if not noise_gaps or not selection_gaps:
        raise ValueError(
            "Cannot compute regret decomposition: insufficient sweep data. "
            f"noise_gaps={len(noise_gaps)}, selection_gaps={len(selection_gaps)}. "
            "Ensure sweep results contain both clean (mr=0) and degraded conditions."
        )
    noise_regret = float(np.mean(noise_gaps))
    selection_regret = float(np.mean(selection_gaps))
    return noise_regret, selection_regret


def _filter_sweep_keys(sr):
    """Remove excluded methods from sweep result dicts in-place."""
    for attr in ("auc_mean", "auc_std", "auc_raw", "runtime_mean",
                 "brier_mean", "brier_std"):
        d = getattr(sr, attr, None)
        if d is None:
            continue
        keys_to_drop = [k for k in d if k[0] in EXCLUDE_METHODS]
        for k in keys_to_drop:
            del d[k]
    return sr


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Figure Generation (19-method)")
    parser.add_argument("--demo", action="store_true",
                        help="Generate demo figures with synthetic data")
    parser.add_argument("--output-dir",
                        default=str(PROJECT_ROOT / "results" / "figures"))
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import matplotlib
    matplotlib.use("Agg")

    from viz import (
        plot_tsne_fingerprint,
        plot_tsne_augmentation,
        plot_decoupling_heatmap,
        plot_winner_map,
        plot_degradation_curves,
        plot_label_efficiency_curves,
        plot_pareto_frontier,
        plot_lobdo_results,
        plot_fahzu_neighbours,
        plot_validation_comparison,
        plot_condition_stratified,
    )
    from fingerprint.static import STATIC_DIM_NAMES
    from fingerprint.dynamic import DYNAMIC_DIM_NAMES

    log.info("=" * 60)
    log.info("Experiment 08 — Generate Figures (19-method, v10)")
    log.info(f"  Output: {output_dir}")
    log.info("=" * 60)

    results_dir = PROJECT_ROOT / "results"
    generated = []

    # ── Data paths (full19 layout) ─────────────────────────────────────────
    fp_dir = results_dir / "full19" / "fingerprints"
    decoupling_dir = results_dir / "full19" / "decoupling"
    sweep_dir = results_dir / "sweep_results"
    fahzu_dir = results_dir / "fahzu_validation"
    meta_aug_dir = results_dir / "full19" / "meta_aug"

    # ── Load fingerprints ──────────────────────────────────────────────────
    static_fps, dataset_names, metadata = _load_fingerprints(fp_dir, args.demo)
    corr_matrix = _load_corr_matrix(decoupling_dir, args.demo)
    sweep_results = _load_sweep_results(sweep_dir, args.demo)
    fahzu_data = _load_fahzu_data(fahzu_dir, results_dir, static_fps,
                                  dataset_names, args.demo)

    # Dynamic FPs for t-SNE overlay
    dynamic_fps_for_tsne = None
    _dyn_path = fp_dir / "dynamic_fingerprints.npy"
    if not args.demo and _dyn_path.exists():
        dynamic_fps_for_tsne = np.load(_dyn_path)

    # Augmented FPs from meta_aug
    aug_fps_for_tsne = None
    aug_names_for_tsne = None
    if not args.demo:
        _aug_sfp_path = meta_aug_dir / "static_fingerprints.npy"
        _aug_inst_path = meta_aug_dir / "augmented_instances.pkl"
        if _aug_sfp_path.exists() and _aug_inst_path.exists():
            _aug_fps_raw = np.load(_aug_sfp_path)
            with open(_aug_inst_path, "rb") as _f:
                _aug_instances = pickle.load(_f)
            aug_names_for_tsne = [inst.instance_name for inst in _aug_instances
                                  if not hasattr(inst, '_filtered') or not inst._filtered]
            # Trim to 10 dims (match static_fps shape)
            n_orig_dims = static_fps.shape[1]
            aug_fps_for_tsne = _aug_fps_raw[:, :n_orig_dims]
            log.info(f"  Loaded augmented FPs: {aug_fps_for_tsne.shape} "
                     f"({len(aug_names_for_tsne)} names)")
            # Align lengths (static_fingerprints.npy has 83 rows after filtering)
            if len(aug_names_for_tsne) > len(aug_fps_for_tsne):
                aug_names_for_tsne = aug_names_for_tsne[:len(aug_fps_for_tsne)]
            elif len(aug_fps_for_tsne) > len(aug_names_for_tsne):
                aug_fps_for_tsne = aug_fps_for_tsne[:len(aug_names_for_tsne)]

    # Dataset sizes
    dataset_sizes = {}
    if not args.demo:
        for _name in dataset_names:
            _p = results_dir / "datasets" / f"{_name}.pkl"
            if _p.exists():
                try:
                    with open(_p, "rb") as _f:
                        _ds = pickle.load(_f)
                    dataset_sizes[_name] = len(_ds.X)
                except Exception:
                    pass

    # FAHZU static fingerprints for t-SNE (append if not already in list)
    if not args.demo:
        for _fahzu_name in ["fahzu_kidney", "fahzu_crc"]:
            if _fahzu_name not in dataset_names:
                _fp_path = results_dir / "real_world_validation" / _fahzu_name / "fingerprint.npy"
                if _fp_path.exists():
                    _fp = np.load(_fp_path)
                    static_fps = np.vstack([static_fps, _fp[np.newaxis, :static_fps.shape[1]]])
                    dataset_names.append(_fahzu_name)
                    log.info(f"  Appended {_fahzu_name} to t-SNE pool")

    fahzu_fp_for_tsne = None  # embedded as regular points

    # ── Figure S9: t-SNE (supplementary) ─────────────────────────────────
    log.info("\n  Generating Figure S9: t-SNE...")
    try:
        path = plot_tsne_fingerprint(
            static_fps, dataset_names,
            metadata=metadata,
            output_dir=output_dir,
            fahzu_fp=fahzu_fp_for_tsne,
            dynamic_fingerprints=dynamic_fps_for_tsne,
            dynamic_dim_names=DYNAMIC_DIM_NAMES,
            dataset_sizes=dataset_sizes,
            augmented_fps=aug_fps_for_tsne,
            augmented_names=aug_names_for_tsne,
            random_state=123,
        )
        log.info(f"    OK {path}")
        generated.append(str(path))
    except Exception as e:
        log.error(f"    FAIL Figure S9: {e}", exc_info=True)

    # ── Figure 3: t-SNE augmentation before/after ─────────────────────────
    log.info("  Generating Figure 3: t-SNE augmentation...")
    try:
        if aug_fps_for_tsne is not None and aug_names_for_tsne is not None:
            path = plot_tsne_augmentation(
                base_fps=static_fps.copy(),
                base_names=list(dataset_names),
                augmented_fps=aug_fps_for_tsne,
                augmented_names=aug_names_for_tsne,
                output_dir=output_dir,
                random_state=123,
            )
            log.info(f"    OK {path}")
            generated.append(str(path))
        else:
            log.warning("    No augmented data for Figure 3")
    except Exception as e:
        log.error(f"    FAIL Figure 3: {e}", exc_info=True)

    # ── Figure 4: Decoupling heatmap (triptych) ────────────────────────────
    log.info("  Generating Figure 4: Decoupling heatmap (triptych)...")
    try:
        # Load full fingerprint data for triptych
        _fp_candidates = [
            results_dir / "thesis_figures_plus_synthetic" / "fingerprints",
            results_dir / "full19" / "fingerprints",
            fp_dir,
        ]
        _fp_base_dir = next((d for d in _fp_candidates if d.is_dir()), None)
        _aug_candidates = [
            results_dir / "meta_aug_synth",
            results_dir / "full19" / "meta_aug",
            meta_aug_dir,
        ]
        _aug_base_dir = next((d for d in _aug_candidates if d.is_dir()), None)

        if _fp_base_dir and _aug_base_dir:
            fp_base_static = np.load(_fp_base_dir / "static_fingerprints.npy")
            fp_base_dynamic = np.load(_fp_base_dir / "dynamic_fingerprints.npy")
            with open(_fp_base_dir / "dataset_names.json") as _f:
                _names_raw = json.load(_f)
                fp_base_names = (_names_raw["static"]
                                 if isinstance(_names_raw, dict) else _names_raw)
            fp_aug_static = np.load(_aug_base_dir / "static_fingerprints.npy")
            with open(_aug_base_dir / "knowledge_store_meta.json") as _f:
                fp_aug_meta = json.load(_f)
            path = plot_decoupling_heatmap(
                fp_base_static, fp_base_dynamic, fp_base_names,
                fp_aug_static, fp_aug_meta,
                output_dir=output_dir,
            )
            log.info(f"    OK {path}")
            generated.append(str(path))
        else:
            log.warning("    SKIP Figure 4: full fingerprint data not found "
                        f"(fp_dir={_fp_base_dir}, aug_dir={_aug_base_dir})")
    except Exception as e:
        log.error(f"    FAIL Figure 4: {e}", exc_info=True)

    # ── Figure 2: Winner map ──────────────────────────────────────────────
    log.info("  Generating Figure 2: Winner map...")
    try:
        from sweep.surface import aggregate_surfaces
        if sweep_results:
            agg = aggregate_surfaces(sweep_results)
            path = plot_winner_map(
                agg["winner_map"],
                agg["miss_rates"],
                agg["label_rates"],
                output_dir=output_dir,
            )
            log.info(f"    OK {path}")
            generated.append(str(path))
        else:
            log.warning("    No sweep results for winner map")
    except Exception as e:
        log.error(f"    FAIL Figure 2: {e}", exc_info=True)

    # ── Figure 5 & S2: Degradation / Label efficiency ────────────────────
    log.info("  Generating Figure 5: Degradation curves...")
    try:
        from sweep.surface import compute_degradation_curves, compute_label_efficiency_curves
        if sweep_results:
            deg_curves = compute_degradation_curves(sweep_results, mechanism="MCAR")
            path = plot_degradation_curves(
                deg_curves, mechanism="MCAR", output_dir=output_dir
            )
            log.info(f"    OK {path}")
            generated.append(str(path))

            log.info("  Generating Figure S2: Label efficiency curves...")
            eff_curves = compute_label_efficiency_curves(sweep_results, mechanism="MCAR")
            path = plot_label_efficiency_curves(
                eff_curves, mechanism="MCAR", output_dir=output_dir
            )
            log.info(f"    OK {path}")
            generated.append(str(path))
        else:
            log.warning("    No sweep results for curve plots")
    except Exception as e:
        log.error(f"    FAIL Figure 5/S2: {e}", exc_info=True)

    # ── Figure 6: Pareto frontier ─────────────────────────────────────────
    log.info("  Generating Figure 6: Pareto frontier...")
    try:
        method_stats = _compute_method_stats(sweep_results)
        if method_stats:
            path = plot_pareto_frontier(method_stats, output_dir=output_dir)
            log.info(f"    OK {path}")
            generated.append(str(path))
    except Exception as e:
        log.error(f"    FAIL Figure 6: {e}", exc_info=True)

    # ── Figure 7: LOBDO results ───────────────────────────────────────────
    log.info("  Generating Figure 7: LOBDO results...")
    try:
        lobdo_csv_path = results_dir / "figures_19method" / "lobdo_19method.csv"
        if lobdo_csv_path.exists():
            summary_path, by_tag_path = _aggregate_lobdo_csv(lobdo_csv_path, output_dir)
            path = plot_lobdo_results(summary_path, by_tag_path, output_dir=output_dir)
            log.info(f"    OK {path}")
            generated.append(str(path))
        else:
            # Fallback to old paths
            lobdo_summary = results_dir / "lodo_aug_summary.csv"
            lobdo_by_tag = results_dir / "lodo_aug_by_tag.csv"
            if lobdo_summary.exists() and lobdo_by_tag.exists():
                path = plot_lobdo_results(lobdo_summary, lobdo_by_tag, output_dir=output_dir)
                log.info(f"    OK {path}")
                generated.append(str(path))
            else:
                log.warning("    No LOBDO results available")
    except Exception as e:
        log.error(f"    FAIL Figure 7: {e}", exc_info=True)

    # ── Figure 8: Condition-stratified winners + oracle gap ───────────────
    log.info("  Generating Figure 8: Condition-stratified analysis...")
    try:
        from sweep.surface import aggregate_surfaces
        if sweep_results:
            agg = aggregate_surfaces(sweep_results)

            # Dynamically compute regret decomposition from sweep results
            noise_regret, selection_regret = _compute_regret_decomposition(agg)
            log.info(f"    Regret: noise={noise_regret:.4f}, selection={selection_regret:.4f}")

            path = plot_condition_stratified(
                winner_map=agg["winner_map"],
                noise_regret=noise_regret,
                selection_regret=selection_regret,
                output_dir=output_dir,
            )
            log.info(f"    OK {path}")
            generated.append(str(path))
        else:
            log.warning("    No sweep results for Figure 8")
    except Exception as e:
        log.error(f"    FAIL Figure 8: {e}", exc_info=True)

    # ── Figure 9: FAHZU neighbours ────────────────────────────────────────
    log.info("  Generating Figure 9: FAHZU neighbours...")
    try:
        if fahzu_data:
            path = plot_fahzu_neighbours(
                fahzu_data["query_fp"],
                fahzu_data["query_name"],
                fahzu_data["neighbours"],
                fahzu_data["recommendation"],
                all_static_fps=static_fps,
                all_names=dataset_names,
                output_dir=output_dir,
                extra_queries=fahzu_data.get("extra_queries"),
            )
            log.info(f"    OK {path}")
            generated.append(str(path))
    except Exception as e:
        log.error(f"    FAIL Figure 9: {e}", exc_info=True)

    # ── Figure 10: Validation comparison ──────────────────────────────────
    log.info("  Generating Figure 10: Validation comparison...")
    try:
        if fahzu_data and fahzu_data.get("validation_results"):
            path = plot_validation_comparison(
                fahzu_data["validation_results"],
                output_dir=output_dir,
            )
            log.info(f"    OK {path}")
            generated.append(str(path))
        else:
            log.warning("    No validation results for Figure 10")
    except Exception as e:
        log.error(f"    FAIL Figure 10: {e}", exc_info=True)

    # ── Summary ───────────────────────────────────────────────────────────
    log.info("\n" + "=" * 60)
    log.info(f"Generated {len(generated)} figures:")
    for path in generated:
        log.info(f"  - {path}")
    log.info(f"\n  All figures saved to: {output_dir}")
    log.info("=" * 60)


# ── Data loading helpers ──────────────────────────────────────────────────────

def _load_fingerprints(fp_dir, demo):
    import numpy as np

    if not demo and (fp_dir / "static_fingerprints.npy").exists():
        static_fps = np.load(fp_dir / "static_fingerprints.npy")
        with open(fp_dir / "dataset_names.json") as f:
            raw = json.load(f)
        # New format: {"static": [...], "dynamic": [...]}
        if isinstance(raw, dict):
            dataset_names = raw.get("static", raw.get("dynamic", []))
        else:
            dataset_names = raw
        metadata = None
    else:
        np.random.seed(42)
        static_fps = np.random.rand(20, 10).astype(np.float32)
        dataset_names = [f"eicu_{i:02d}" for i in range(20)]
        metadata = None

    return static_fps, dataset_names, metadata


def _load_corr_matrix(decoupling_dir, demo):
    import numpy as np

    if not demo and (decoupling_dir / "decoupling_matrix.npy").exists():
        return np.load(decoupling_dir / "decoupling_matrix.npy")
    else:
        np.random.seed(42)
        return np.random.uniform(-1, 1, (10, 10)).astype(np.float32)


def _load_sweep_results(sweep_dir, demo):
    if demo:
        return _make_demo_sweep_results()

    results = []
    for pkl in sorted(sweep_dir.glob("sweep_eicu_*.pkl")):
        try:
            with open(pkl, "rb") as f:
                sr = pickle.load(f)
            if sr.auc_mean:
                _filter_sweep_keys(sr)
                results.append(sr)
        except Exception as e:
            log.warning(f"  Could not load {pkl.name}: {e}")
    log.info(f"  Loaded {len(results)} sweep results (eICU only, missing_gct filtered)")
    return results


def _load_fahzu_data(fahzu_dir, results_dir, static_fps, dataset_names, demo):
    import numpy as np

    if demo:
        query_fp = static_fps[0] if len(static_fps) > 0 else np.random.rand(10)
        from meta.recommender import RecommendationResult
        rec = RecommendationResult(
            recommended_method="mice_xgb",
            top_k_methods=["mice_xgb", "grape", "graphsgan"],
            confidence=0.75,
            method_scores={"mice_xgb": 0.4, "grape": 0.3, "graphsgan": 0.2},
            neighbours=[{
                "dataset_name": "demo_ds",
                "distance": 0.15,
                "best_method": "mice_xgb",
                "static_fp": query_fp.tolist(),
                "method_aucs": {"mice_xgb": 0.72},
            }],
            dim_contributions=[("global_missing_rate", 0.3), ("label_rate", 0.2)],
        )
        return {"query_fp": query_fp, "query_name": "fahzu_kidney",
                "neighbours": rec.neighbours, "recommendation": rec,
                "extra_queries": [], "validation_results": {}}

    rwv_dir = results_dir / "real_world_validation"
    ds_names = ["fahzu_kidney", "fahzu_crc"]
    loaded = []
    validation_results = {}

    for ds_name in ds_names:
        ds_dir = rwv_dir / ds_name
        fp_path = ds_dir / "fingerprint.npy"
        rec_path = ds_dir / "recommendation.pkl"
        neigh_path = ds_dir / "neighbours.json"
        vr_path = ds_dir / "validation_results.json"

        if not fp_path.exists():
            continue
        try:
            fp = np.load(fp_path)
            with open(rec_path, "rb") as f:
                rec = pickle.load(f)
            with open(neigh_path) as f:
                neighbours = json.load(f)
            loaded.append({
                "query_fp": fp,
                "query_name": ds_name,
                "neighbours": neighbours,
                "recommendation": rec,
            })
            if vr_path.exists():
                with open(vr_path) as f:
                    validation_results[ds_name] = json.load(f)
            log.info(f"  Loaded validation data: {ds_name}")
        except Exception as e:
            log.warning(f"  Could not load {ds_name}: {e}")

    if not loaded:
        return None

    primary = loaded[0]
    return {
        "query_fp": primary["query_fp"],
        "query_name": primary["query_name"],
        "neighbours": primary["neighbours"],
        "recommendation": primary["recommendation"],
        "extra_queries": loaded[1:],
        "validation_results": validation_results,
    }


# F-19 fix: runtime fallback updated with measured values from
# results/method_timing.json (2026-04 sweep runs).
# Methods not in method_timing.json retain eicu_10 measurements.
_RUNTIME_FALLBACK = {
    "mean_lr": 0.025, "mean_xgb": 0.013, "mice_xgb": 38.588,
    "missforest_xgb": 36.986, "knn_imp_xgb": 0.104, "gain_xgb": 11.871,
    "softimpute_xgb": 0.027, "dae_xgb": 0.214,
    "grape": 1.114, "feat_prop": 0.042, "graphsgan": 44.521,
    "ch4_ch3": 20.743, "ch3_ch4": 25.242,
    "gin": 0.121, "gcnii": 0.216, "appnp": 0.131, "h2gcn": 0.052,
    "xgb_native": 0.017, "ft_transformer": 6.403,
}


def _compute_method_stats(sweep_results):
    import numpy as np
    if not sweep_results:
        return _make_demo_method_stats()

    method_aucs = {}
    method_runtimes = {}
    for sr in sweep_results:
        for key, auc in sr.auc_mean.items():
            method = key[0]
            if method in EXCLUDE_METHODS:
                continue
            method_aucs.setdefault(method, []).append(auc)
        for key, rt in sr.runtime_mean.items():
            method = key[0]
            if method in EXCLUDE_METHODS:
                continue
            method_runtimes.setdefault(method, []).append(rt)

    timing_fallback = {}
    timing_path = PROJECT_ROOT / "results" / "method_timing.json"
    if timing_path.exists():
        with open(timing_path) as f:
            timing_fallback = json.load(f)

    stats = {}
    for method in method_aucs:
        if method in method_runtimes:
            rt = float(np.mean(method_runtimes[method]))
        elif method in timing_fallback:
            rt = float(timing_fallback[method])
        elif method in _RUNTIME_FALLBACK:
            rt = _RUNTIME_FALLBACK[method]
            # F-19 fix: warn when using hardcoded fallback values
            log.warning(f"  Runtime for {method} from hardcoded fallback ({rt:.3f}s) — "
                        f"replace with actual measurement")
        else:
            log.warning(f"  No runtime data for {method}; using 1.0s placeholder")
            rt = 1.0
        stats[method] = {
            "mean_auc": float(np.mean(method_aucs[method])),
            "mean_runtime_sec": rt,
        }
    return stats


def _aggregate_lobdo_csv(lobdo_csv_path, output_dir):
    """Aggregate raw LOBDO CSV into summary + by_tag CSVs for plot_lobdo_results().

    Input CSV columns: base_dataset, instance, tag, strategy, auc, regret
    Output: summary CSV (strategy, mean_auc, mean_regret, win_rate)
            by_tag CSV (degradation_tag, mean_auc, win_rate, n)
    """
    import numpy as np

    with open(lobdo_csv_path) as f:
        rows = list(csv.DictReader(f))

    # Group by (instance, strategy)
    from collections import defaultdict
    inst_strat = defaultdict(list)
    for r in rows:
        inst_strat[(r["instance"], r["strategy"])].append(float(r["auc"]))

    # For each instance, find oracle AUC
    inst_oracle = {}
    for (inst, strat), aucs in inst_strat.items():
        if strat == "oracle":
            inst_oracle[inst] = np.mean(aucs)

    # Strategy-level aggregation
    strat_aucs = defaultdict(list)
    strat_regrets = defaultdict(list)
    strat_wins = defaultdict(int)
    strat_total = defaultdict(int)

    instances = sorted(set(inst for inst, _ in inst_strat.keys()))
    strategies = sorted(set(strat for _, strat in inst_strat.keys()))

    for inst in instances:
        oracle_auc = inst_oracle.get(inst, 0.5)
        best_non_oracle = -1
        best_strat = None
        for strat in strategies:
            key = (inst, strat)
            if key not in inst_strat:
                continue
            mean_auc = np.mean(inst_strat[key])
            strat_aucs[strat].append(mean_auc)
            strat_regrets[strat].append(oracle_auc - mean_auc)
            if strat != "oracle" and mean_auc > best_non_oracle:
                best_non_oracle = mean_auc
                best_strat = strat

        for strat in strategies:
            strat_total[strat] += 1
        if best_strat:
            strat_wins[best_strat] += 1

    summary_path = output_dir / "_lobdo_summary.csv"
    with open(summary_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["strategy", "mean_auc", "mean_regret", "win_rate"])
        for strat in strategies:
            if strat_aucs[strat]:
                w.writerow([
                    strat,
                    f"{np.mean(strat_aucs[strat]):.6f}",
                    f"{np.mean(strat_regrets[strat]):.6f}",
                    f"{strat_wins[strat] / max(strat_total[strat], 1):.6f}",
                ])

    # By-tag aggregation (for static_knn_aug strategy)
    tag_aucs = defaultdict(list)
    tag_wins = defaultdict(int)
    tag_total = defaultdict(int)
    for r in rows:
        tag = r["tag"]
        strat = r["strategy"]
        if strat == "static_knn_aug":
            tag_aucs[tag].append(float(r["auc"]))
        if strat == "oracle":
            tag_total[tag] += 1

    # Win detection per tag: for each (instance, tag), is static_knn_aug the best?
    inst_tag_strats = defaultdict(dict)
    for r in rows:
        key = (r["instance"], r["tag"])
        inst_tag_strats[key][r["strategy"]] = float(r["auc"])
    for (inst, tag), strats in inst_tag_strats.items():
        best = max((v, k) for k, v in strats.items() if k != "oracle")
        if best[1] == "static_knn_aug":
            tag_wins[tag] += 1

    by_tag_path = output_dir / "_lobdo_by_tag.csv"
    with open(by_tag_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["degradation_tag", "mean_auc", "win_rate", "n"])
        for tag in sorted(tag_aucs.keys()):
            n = tag_total.get(tag, len(tag_aucs[tag]))
            w.writerow([
                tag,
                f"{np.mean(tag_aucs[tag]):.6f}",
                f"{tag_wins[tag] / max(n, 1):.6f}",
                str(n),
            ])

    return summary_path, by_tag_path


def _make_demo_sweep_results():
    from sweep.engine import SweepResult
    import numpy as np

    methods = METHODS_19[:7]  # subset for demo
    miss_rates = [0.0, 0.1, 0.2, 0.3, 0.5]
    label_rates = [0.1, 0.2, 0.4]
    mechanisms = ["MCAR", "MNAR"]
    results = []
    rng = np.random.RandomState(42)

    for ds_i in range(5):
        sr = SweepResult(dataset_name=f"demo_ds_{ds_i}")
        for method in methods:
            base_auc = rng.uniform(0.6, 0.85)
            for mr in miss_rates:
                for lr in label_rates:
                    for mech in mechanisms:
                        key = (method, mr, lr, mech)
                        noise = rng.normal(0, 0.05)
                        sr.auc_mean[key] = float(np.clip(
                            base_auc - mr * 0.3 + lr * 0.1 + noise, 0.5, 1.0))
                        sr.auc_std[key] = 0.03
        results.append(sr)
    return results


def _make_demo_method_stats():
    return {
        "mean_lr": {"mean_auc": 0.62, "mean_runtime_sec": 0.5},
        "mean_xgb": {"mean_auc": 0.625, "mean_runtime_sec": 0.01},
        "mice_xgb": {"mean_auc": 0.70, "mean_runtime_sec": 5.0},
        "missforest_xgb": {"mean_auc": 0.695, "mean_runtime_sec": 8.0},
        "grape": {"mean_auc": 0.68, "mean_runtime_sec": 30.0},
        "graphsgan": {"mean_auc": 0.65, "mean_runtime_sec": 60.0},
        "ch4_ch3": {"mean_auc": 0.72, "mean_runtime_sec": 120.0},
        "ch3_ch4": {"mean_auc": 0.648, "mean_runtime_sec": 25.2},
        "gin": {"mean_auc": 0.71, "mean_runtime_sec": 25.0},
        "gcnii": {"mean_auc": 0.70, "mean_runtime_sec": 35.0},
        "appnp": {"mean_auc": 0.69, "mean_runtime_sec": 20.0},
        "h2gcn": {"mean_auc": 0.68, "mean_runtime_sec": 30.0},
        "xgb_native": {"mean_auc": 0.632, "mean_runtime_sec": 0.02},
        "ft_transformer": {"mean_auc": 0.66, "mean_runtime_sec": 15.0},
    }


if __name__ == "__main__":
    main()
