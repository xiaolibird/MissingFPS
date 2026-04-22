"""
meta/lodo_cv.py — Leave-One-Dataset-Out Cross-Validation
=========================================================
Evaluates the recommender system using LODO-CV against 7 baseline strategies.

Baseline strategies
-------------------
1. Random                : randomly select a method
2. Always-GRAPE          : always recommend GRAPE
3. Always-MICE+XGB       : always recommend MICE+XGBoost
4. Always-MissForest+XGB : always recommend MissForest+XGBoost
5. Always-GAIN+XGB       : always recommend GAIN+XGBoost
6. Always-Ch4→Ch3        : always recommend the Ch4→Ch3 combined pipeline
7. Decision-Tree         : simple tree on (f₁=global_miss_rate, f₂=label_rate)
8. Static-kNN            : our recommender (this system)
9. Dynamic-kNN           : oracle using dynamic fingerprints (upper bound)

Cross-track LODO variants (run_cross_track_variants)
-----------------------------------------------------
within_eicu  : LODO within eICU datasets only
within_gct   : LODO within synthetic/GCT datasets only
eicu_to_gct  : KB=eICU, test=GCT  (cross-track transfer)
gct_to_eicu  : KB=GCT,  test=eICU (cross-track transfer)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)

# ── Default DT thresholds (calibrated via threshold_calibration.py) ───────────
# After running experiments/mf_main/analysis/threshold_calibration.py, update
# these values (or pass calibrated values to LODOCrossValidator via dt_thresholds).
_DEFAULT_DT_THRESHOLDS: Dict[str, float] = {
    "miss_low":  0.10,   # f₁ < miss_low                → mice_xgb (low missingness)
    "miss_mid":  0.30,   # f₁ > miss_mid                → grape    (moderate-high)
    "miss_high": 0.40,   # f₁ > miss_high AND mnar high → missing_gct
    "mnar_thr":  0.30,   # f₅ > mnar_thr  (MNAR indicator)
    "label_low": 0.10,   # f₂ < label_low               → graphsgan (few labels)
}


@dataclass
class LODOResult:
    """Results of LODO cross-validation.

    Attributes
    ----------
    dataset_names : List[str]
        Names of datasets used.
    per_dataset_results : Dict[str, Dict[str, float]]
        For each left-out dataset: strategy → actual AUC achieved.
    per_dataset_recommended : Dict[str, Dict[str, str]]
        For each left-out dataset: strategy → recommended method.
    per_dataset_oracle_best : Dict[str, str]
        Best method for each dataset (ground truth).
    strategy_mean_auc : Dict[str, float]
        Mean AUC across all datasets per strategy.
    strategy_regret : Dict[str, float]
        Mean regret (oracle_AUC - achieved_AUC) per strategy.
    win_rate : Dict[str, float]
        Fraction of datasets where strategy matched oracle method.
    """

    dataset_names: List[str] = field(default_factory=list)
    per_dataset_results: Dict[str, Dict[str, float]] = field(default_factory=dict)
    per_dataset_recommended: Dict[str, Dict[str, str]] = field(default_factory=dict)
    per_dataset_oracle_best: Dict[str, str] = field(default_factory=dict)
    strategy_mean_auc: Dict[str, float] = field(default_factory=dict)
    strategy_regret: Dict[str, float] = field(default_factory=dict)
    win_rate: Dict[str, float] = field(default_factory=dict)
    per_dataset_brier: Dict[str, Dict[str, Optional[float]]] = field(default_factory=dict)
    strategy_mean_brier: Dict[str, Optional[float]] = field(default_factory=dict)
    strategy_mean_brier_regret: Dict[str, Optional[float]] = field(default_factory=dict)


STRATEGIES = [
    "random",
    "always_grape",
    "always_mice_xgb",
    "always_missforest_xgb",
    "always_gain_xgb",
    "always_knn_imp_xgb",
    "always_ch4_ch3",
    "decision_tree",
    "static_knn",
    "dynamic_v1_knn",   # legacy 31-dim per-method slopes
    "dynamic_v2_knn",   # new 10-dim landscape descriptors direct kNN
    "landscape_knn",    # two-stage: static coarse + landscape fine
    "dynamic_learned_knn",  # learns static weights from dynamic FP structure
    "oracle",
]

# ── Multi-objective preference profiles ───────────────────────────────────────

PREFERENCE_PROFILES: Dict[str, Dict[str, float]] = {
    "balanced":   {"w_disc": 0.4, "w_cal": 0.4, "w_eff": 0.2},
    "screening":  {"w_disc": 0.6, "w_cal": 0.2, "w_eff": 0.2},
    "risk_strat": {"w_disc": 0.2, "w_cal": 0.6, "w_eff": 0.2},
}


def multi_objective_best(
    method_aucs: Dict[str, float],
    method_briers: Optional[Dict[str, float]] = None,
    method_runtimes: Optional[Dict[str, float]] = None,
    w_disc: float = 0.4,
    w_cal: float = 0.4,
    w_eff: float = 0.2,
) -> str:
    """Return the method with the highest multi-objective score.

    Objectives (all normalised to [0,1] via min-max):
    - Discrimination : AUROC  (higher is better)
    - Calibration    : 1 - Brier score (higher is better, fallback=0.5)
    - Efficiency     : 1 / log1p(runtime_sec) (higher is better, fallback=0.5)

    Parameters
    ----------
    method_aucs : Dict[method, float]
    method_briers : Dict[method, float], optional
    method_runtimes : Dict[method, float], optional
    w_disc, w_cal, w_eff : float
        Weights (should sum to 1).

    Returns
    -------
    str — method name with highest weighted score.
    """
    if not method_aucs:
        return "mean_lr"

    methods = list(method_aucs.keys())
    briers = method_briers or {}
    runtimes = method_runtimes or {}

    # Raw objective vectors
    aucs = np.array([method_aucs[m] for m in methods], dtype=np.float64)
    cal_raw = np.array(
        [1.0 - briers.get(m, 0.5) for m in methods], dtype=np.float64
    )
    eff_raw = np.array(
        [1.0 / (np.log1p(runtimes.get(m, 1.0)) + 1e-8) for m in methods],
        dtype=np.float64,
    )

    def _minmax(v: np.ndarray) -> np.ndarray:
        lo, hi = v.min(), v.max()
        if hi - lo < 1e-9:
            return np.ones_like(v) * 0.5
        return (v - lo) / (hi - lo)

    disc_n = _minmax(aucs)
    cal_n  = _minmax(cal_raw)
    eff_n  = _minmax(eff_raw)

    scores = w_disc * disc_n + w_cal * cal_n + w_eff * eff_n
    return methods[int(np.argmax(scores))]


class LODOCrossValidator:
    """Leave-One-Dataset-Out evaluator for the meta-learning recommender."""

    def __init__(
        self,
        knowledge_store: "MetaKnowledgeStore",
        sweep_results: List["SweepResult"],
        static_fingerprints: Optional[np.ndarray] = None,
        dynamic_fingerprints: Optional[np.ndarray] = None,
        landscape_fingerprints: Optional[np.ndarray] = None,
        weights: Optional[np.ndarray] = None,
        disc_weights: Optional[np.ndarray] = None,
        k: int = 3,
        random_seed: int = 42,
        dt_thresholds: Optional[Dict[str, float]] = None,
    ) -> None:
        self.store = knowledge_store
        self.sweep_results = {sr.dataset_name: sr for sr in sweep_results}
        self.static_fps = static_fingerprints  # (D, 10)
        self.dynamic_fps = dynamic_fingerprints  # (D, 31) v1 dynamic
        # landscape_fingerprints parameter kept for API compatibility; unused —
        # _landscape_fp_cache is rebuilt from sweep_results via _build_landscape_cache()
        self.weights = weights
        self.disc_weights = disc_weights  # discriminative weights for phenograph_knn
        self.composite_weights = None  # pre-computed composite (static+pert) weights
        self.dyn_learned_weights = None  # pre-computed dynamic-learned weights
        self.k = k
        self.rng = np.random.RandomState(random_seed)
        # Decision-tree thresholds — use calibrated values if provided
        self._dt_thresholds: Dict[str, float] = {
            **_DEFAULT_DT_THRESHOLDS,
            **(dt_thresholds or {}),
        }
        # Pre-compute landscape fp dict from sweep results for v2/landscape strategies
        self._landscape_fp_cache: Dict[str, np.ndarray] = {}
        self._build_landscape_cache()
        # Cache for dynamic_learned_knn: frozenset(exclude_names) → learned weights
        self._dynamic_learned_w_cache: Dict[frozenset, np.ndarray] = {}

    def run(
        self,
        eval_condition: Optional[Tuple[float, float, str]] = None,
    ) -> LODOResult:
        """Run full LODO-CV (all datasets, each left out once).

        Parameters
        ----------
        eval_condition : (miss_rate, label_rate, mechanism), optional
            Condition at which to evaluate AUC. Defaults to (0.3, 0.2, "MCAR").

        Returns
        -------
        LODOResult
        """
        return self.run_filtered(
            test_names=list(self.sweep_results.keys()),
            kb_filter=None,
            eval_condition=eval_condition,
        )

    def run_filtered(
        self,
        test_names: List[str],
        kb_filter: Optional[List[str]] = None,
        eval_condition: Optional[Tuple[float, float, str]] = None,
    ) -> LODOResult:
        """LODO-CV with optional knowledge-base restriction.

        Parameters
        ----------
        test_names : List[str]
            Datasets to evaluate (each left out once).
        kb_filter : List[str], optional
            If provided, restrict the knowledge base to exactly these dataset
            names (minus the current test dataset when it appears in both sets).
            If None, uses all datasets in the store except the test dataset
            (standard LODO).
        eval_condition : (miss_rate, label_rate, mechanism), optional
            Defaults to (0.3, 0.2, "MCAR").

        Returns
        -------
        LODOResult
        """
        if eval_condition is None:
            eval_condition = (0.3, 0.2, "MCAR")

        eval_mr, eval_lr, eval_mech = eval_condition
        all_store_names = self.store.dataset_names
        result = LODOResult(dataset_names=list(test_names))

        for i, target_ds in enumerate(test_names):
            log.info(f"[LODO] {i+1}/{len(test_names)}: leaving out {target_ds}")

            if target_ds not in self.sweep_results:
                log.warning(f"  No sweep results for {target_ds}, skipping")
                continue

            sweep_r = self.sweep_results[target_ds]
            oracle_method = self._get_oracle_method(sweep_r, eval_mr, eval_lr, eval_mech)
            result.per_dataset_oracle_best[target_ds] = oracle_method
            result.per_dataset_results[target_ds] = {}
            result.per_dataset_recommended[target_ds] = {}

            target_entry = next(
                (e for e in self.store._entries if e["dataset_name"] == target_ds),
                None,
            )
            # Fallback: if target_ds is a base name (e.g. "eicu_00") and KB has
            # augmented entries (e.g. "eicu_00__baseline_halflabel"), pick the
            # first augmented entry whose base_dataset matches target_ds.
            if target_entry is None:
                target_entry = next(
                    (e for e in self.store._entries
                     if e.get("base_dataset") == target_ds),
                    None,
                )
            if target_entry is None:
                log.warning(f"  No entry for {target_ds} in knowledge store")
                continue

            query_fp = target_entry["static_fp"]

            # Build the KB exclusion list — exclude all entries from this
            # base dataset (anti-leakage for augmented stores).
            base_name = target_entry.get("base_dataset", target_ds)
            if kb_filter is None:
                # Standard LODO: exclude the test dataset AND all its augmented siblings
                exclude_names = [
                    e["dataset_name"] for e in self.store._entries
                    if e.get("base_dataset", e["dataset_name"]) == base_name
                ]
            else:
                # Restrict KB to kb_filter, excluding the test base dataset
                effective_kb = {n for n in kb_filter
                                if n != target_ds and n != base_name}
                # Also exclude augmented siblings
                siblings = {e["dataset_name"] for e in self.store._entries
                            if e.get("base_dataset", e["dataset_name"]) == base_name}
                exclude_names = [n for n in all_store_names
                                 if n not in effective_kb or n in siblings]

            result.per_dataset_brier[target_ds] = {}
            for strategy in STRATEGIES:
                recommended = self._run_strategy(
                    strategy, query_fp, target_ds, sweep_r,
                    eval_mr, eval_lr, eval_mech,
                    exclude_names=exclude_names,
                )
                actual_auc = self._get_method_auc(
                    sweep_r, recommended, eval_mr, eval_lr, eval_mech
                )
                result.per_dataset_results[target_ds][strategy] = float(actual_auc)
                result.per_dataset_recommended[target_ds][strategy] = recommended
                result.per_dataset_brier[target_ds][strategy] = self._lookup_brier(
                    sweep_r, recommended, eval_mr, eval_lr, eval_mech
                )

        self._compute_aggregate_metrics(result, list(test_names), eval_mr, eval_lr, eval_mech)
        return result

    def run_cross_track_variants(
        self,
        eval_condition: Optional[Tuple[float, float, str]] = None,
    ) -> Dict[str, LODOResult]:
        """Run 4 cross-track LODO variants.

        Variants
        --------
        within_eicu  : LODO within eICU datasets only (KB ⊂ eICU)
        within_gct   : LODO within synthetic/GCT datasets only (KB ⊂ GCT)
        eicu_to_gct  : KB = all eICU, test = GCT (cross-track transfer)
        gct_to_eicu  : KB = all GCT,  test = eICU (cross-track transfer)

        Returns
        -------
        Dict[str, LODOResult]
            Keyed by variant name.  Missing variants (too few datasets) are
            omitted from the dict.
        """
        all_names = list(self.sweep_results.keys())
        eicu_names = [n for n in all_names if n.startswith("eicu_")]
        gct_names = [n for n in all_names if n.startswith("synthetic_")]

        log.info(
            f"[Cross-track] eICU: {len(eicu_names)} datasets, "
            f"GCT: {len(gct_names)} datasets"
        )

        results: Dict[str, LODOResult] = {}

        if len(eicu_names) >= 2:
            log.info("[Cross-track] within-eICU LODO...")
            results["within_eicu"] = self.run_filtered(
                test_names=eicu_names,
                kb_filter=eicu_names,
                eval_condition=eval_condition,
            )
        else:
            log.warning(
                f"[Cross-track] Skipping within-eICU: only {len(eicu_names)} dataset(s)"
            )

        if len(gct_names) >= 2:
            log.info("[Cross-track] within-GCT LODO...")
            results["within_gct"] = self.run_filtered(
                test_names=gct_names,
                kb_filter=gct_names,
                eval_condition=eval_condition,
            )
        else:
            log.warning(
                f"[Cross-track] Skipping within-GCT: only {len(gct_names)} dataset(s)"
            )

        if eicu_names and gct_names:
            log.info("[Cross-track] eICU→GCT transfer (KB=eICU, test=GCT)...")
            results["eicu_to_gct"] = self.run_filtered(
                test_names=gct_names,
                kb_filter=eicu_names,
                eval_condition=eval_condition,
            )
            log.info("[Cross-track] GCT→eICU transfer (KB=GCT, test=eICU)...")
            results["gct_to_eicu"] = self.run_filtered(
                test_names=eicu_names,
                kb_filter=gct_names,
                eval_condition=eval_condition,
            )
        else:
            log.warning("[Cross-track] Skipping cross-track: need both eICU and GCT datasets")

        return results

    def run_base_lodo(
        self,
        strategies: Optional[List[str]] = None,
        fp_mask: Optional[List[int]] = None,
    ) -> Dict[str, List[Dict]]:
        """Base-dataset-level Leave-One-Out CV on an augmented knowledge store.

        For each base dataset B:
          1. Exclude ALL entries derived from B (baseline + all degraded versions).
          2. Build recommender on remaining entries.
          3. Evaluate each of B's augmented versions.

        This prevents data leakage: the recommender never sees any degraded
        version of the test dataset's base dataset during training.

        Parameters
        ----------
        strategies : List[str], optional
            Which strategies to evaluate. Defaults to all supported strategies:
            random, always_*, static_knn_aug, oracle.
        fp_mask : List[int], optional
            Fingerprint dimension indices to zero out before kNN lookup.
            Used for ablation experiments (e.g. [0, 1, 10] to mask
            global_miss_rate, label_rate, Little's test).

        Returns
        -------
        Dict[str, List[Dict]]
            Keyed by base_dataset name. Each value is a list of per-instance
            result dicts (one per degradation version × strategy).
        """
        _default_strategies = [
            "random",
            "always_grape",
            "always_mice_xgb",
            "always_missforest_xgb",
            "always_gain_xgb",
            "always_knn_imp_xgb",
            "always_ch4_ch3",
            "always_gcnii",
            "static_knn_aug",
            "phenograph_knn",
            "dynamic_learned_knn",
            "perturbation_knn",
            "oracle",
        ]
        aug_strategies = strategies if strategies is not None else _default_strategies

        base_datasets = self.store.get_base_datasets()
        log.info(
            f"[Base-LODO] {len(base_datasets)} base datasets, "
            f"strategies: {aug_strategies}"
        )

        results_per_base: Dict[str, List[Dict]] = {}

        for bi, base_name in enumerate(base_datasets):
            store_minus = self.store.exclude_base(base_name)
            # v10 fix: slice static FPs to 10-dim (exclude f11 from distance)
            for e in store_minus._entries:
                e["static_fp"] = e["static_fp"][:10].copy()
            if store_minus.n_entries < 3:
                log.warning(
                    f"  [{bi+1}/{len(base_datasets)}] {base_name}: "
                    f"only {store_minus.n_entries} training entries, skipping"
                )
                continue

            base_entries = self.store.get_entries_by_base(base_name)
            log.info(
                f"  [{bi+1}/{len(base_datasets)}] {base_name}: "
                f"{len(base_entries)} versions, {store_minus.n_entries} training entries"
            )

            version_results: List[Dict] = []
            for entry in base_entries:
                query_fp = entry["static_fp"][:10].copy()  # v10 fix: 10-dim
                if fp_mask:
                    for dim in fp_mask:
                        if dim < len(query_fp):
                            query_fp[dim] = 0.0
                method_aucs: Dict[str, float] = entry["method_aucs"]

                if not method_aucs:
                    continue

                actual_best = entry["best_method"]
                best_auc = method_aucs[actual_best]

                for strategy in aug_strategies:
                    recommended = self._recommend_aug_strategy(
                        strategy, query_fp, store_minus, method_aucs,
                        fp_mask=fp_mask,
                    )
                    rec_auc = method_aucs.get(recommended, 0.5)

                    version_results.append({
                        "instance_name": entry["dataset_name"],
                        "degradation_tag": entry.get(
                            "degradation_tag",
                            entry.get("metadata", {}).get("degradation_tag", "unknown"),
                        ),
                        "strategy": strategy,
                        "recommended": recommended,
                        "actual_best": actual_best,
                        "hit": recommended == actual_best,
                        "rec_auc": rec_auc,
                        "best_auc": best_auc,
                        "regret": max(0.0, best_auc - rec_auc),
                    })

            results_per_base[base_name] = version_results

        return results_per_base

    def _recommend_aug_strategy(
        self,
        strategy: str,
        query_fp: np.ndarray,
        store: "MetaKnowledgeStore",
        method_aucs: Dict[str, float],
        fp_mask: Optional[List[int]] = None,
    ) -> str:
        """Recommend a method for augmented base-LODO strategies.

        Parameters
        ----------
        strategy : str
        query_fp : np.ndarray — (10,) sliced from augmented instances
        store : MetaKnowledgeStore — training store (base already excluded)
        method_aucs : Dict[str, float] — available methods and their AUCs for this instance
        fp_mask : List[int], optional — dims to zero out in store fps for ablation
        """
        from meta.recommender import WeightedKNNRecommender

        methods = list(method_aucs.keys())

        if strategy == "random":
            return self.rng.choice(methods) if methods else "mean_lr"
        elif strategy == "always_grape":
            return "grape"
        elif strategy == "always_mice_xgb":
            return "mice_xgb"
        elif strategy == "always_missforest_xgb":
            return "missforest_xgb"
        elif strategy == "always_gain_xgb":
            return "gain_xgb"
        elif strategy == "always_knn_imp_xgb":
            return "knn_imp_xgb"
        elif strategy == "always_ch4_ch3":
            return "ch4_ch3"
        elif strategy == "always_gcnii":
            return "gcnii"
        elif strategy == "oracle":
            return max(method_aucs, key=method_aucs.get)
        elif strategy == "static_knn_aug":
            if store.n_entries == 0:
                return methods[0] if methods else "mean_lr"

            # F-08 fix: recompute coupling weights per fold.
            # Build exclude_set from the full store minus the current
            # fold store so _compute_fold_coupling_weights knows what
            # to exclude.
            all_names = {e["dataset_name"] for e in self.store._entries}
            fold_names = {e["dataset_name"] for e in store._entries}
            exclude_set = all_names - fold_names
            w = self._compute_fold_coupling_weights(exclude_set)
            if fp_mask and w is not None:
                w = w.copy()
                for dim in fp_mask:
                    if dim < len(w):
                        w[dim] = 0.0

            recommender = WeightedKNNRecommender(
                knowledge_store=store, k=self.k, weights=w, use_significance=False,
            )
            rec = recommender.recommend(query_fp)
            return rec.recommended_method
        elif strategy == "phenograph_knn":
            if store.n_entries == 0:
                return methods[0] if methods else "mean_lr"

            # v10 fix: no padding — disc_weights and query_fp both 10-dim
            w = self.disc_weights
            if fp_mask and w is not None:
                w = w.copy()
                for dim in fp_mask:
                    if dim < len(w):
                        w[dim] = 0.0

            recommender = WeightedKNNRecommender(
                knowledge_store=store, k=self.k, weights=w, use_significance=True,
            )
            rec = recommender.recommend(query_fp)
            return rec.recommended_method
        elif strategy == "dynamic_learned_knn":
            from fingerprint.decoupling import learn_dynamic_weights

            if store.n_entries == 0:
                return methods[0] if methods else "mean_lr"

            # Collect training entries with dynamic FPs from the store
            train_entries = [
                e for e in store._entries
                if e.get("dynamic_fp") is not None
            ]
            if len(train_entries) >= 4:
                # Learn weights from in-store dynamic FPs
                train_static = np.array([e["static_fp"] for e in train_entries])
                train_dynamic = np.array([e["dynamic_fp"] for e in train_entries])
                train_best = [e["best_method"] for e in train_entries]
                learned_w = learn_dynamic_weights(train_static, train_dynamic, train_best)
            elif self.dyn_learned_weights is not None:
                # Fallback: use uniform weights to avoid leaking left-out
                # dataset info through globally precomputed weights (F-09 fix).
                learned_w = np.ones(len(store._entries[0]["static_fp"]),
                                    dtype=np.float32) if store._entries else None
            else:
                # Final fallback: uniform weights (no global leak)
                learned_w = None

            # v10 fix: no padding — learned_w and query_fp both 10-dim
            if learned_w is not None and fp_mask:
                learned_w = learned_w.copy()
                for dim in fp_mask:
                    if dim < len(learned_w):
                        learned_w[dim] = 0.0

            recommender = WeightedKNNRecommender(
                knowledge_store=store, k=self.k, weights=learned_w, use_significance=False,
            )
            rec = recommender.recommend(query_fp)
            return rec.recommended_method
        elif strategy == "perturbation_knn":
            # Levine-style composite fingerprint:
            # static_fp (10-dim) + top-K perturbation SARA dims.
            # Uses pre-computed composite discriminative weights to select
            # the most informative perturbation dimensions, then kNN in
            # the reduced composite space.
            from meta.knowledge_store import MetaKnowledgeStore

            if store.n_entries == 0:
                return methods[0] if methods else "mean_lr"

            train_with_pert = [
                e for e in store._entries
                if e.get("perturbation_fp") is not None
            ]
            if len(train_with_pert) < 3:
                return self._recommend_aug_strategy(
                    "static_knn_aug", query_fp, store, method_aucs,
                    fp_mask=fp_mask,
                )

            full_pert_dim = len(train_with_pert[0]["perturbation_fp"])
            static_dim = len(query_fp)

            # Select top-K perturbation dims by discriminative weight
            n_pert_keep = min(8, full_pert_dim)
            comp_w_full = self.composite_weights
            if comp_w_full is not None and len(comp_w_full) == static_dim + full_pert_dim:
                pert_weights = comp_w_full[static_dim:]
                top_pert_idx = np.argsort(pert_weights)[::-1][:n_pert_keep]
            else:
                # Fallback: use first N dims
                top_pert_idx = np.arange(n_pert_keep)

            # Build reduced composite weights
            if comp_w_full is not None and len(comp_w_full) == static_dim + full_pert_dim:
                reduced_w = np.concatenate([
                    comp_w_full[:static_dim],
                    pert_weights[top_pert_idx],
                ]).astype(np.float32)
            else:
                reduced_w = np.ones(static_dim + n_pert_keep, dtype=np.float32)

            # Build temporary store with reduced composite fingerprints
            composite_store = MetaKnowledgeStore()
            for entry in train_with_pert:
                pert_fp = entry["perturbation_fp"][top_pert_idx]
                comp_fp = np.concatenate([entry["static_fp"], pert_fp])
                composite_store.add(
                    dataset_name=entry["dataset_name"],
                    static_fp=comp_fp,
                    method_aucs=entry["method_aucs"],
                    base_dataset=entry.get("base_dataset"),
                    method_auc_stds=entry.get("method_auc_stds"),
                )

            # Look up perturbation_fp for the query from the full store
            query_pert_full = self._get_query_perturbation_fp(
                query_fp, store, full_pert_dim,
            )
            query_pert = query_pert_full[top_pert_idx]
            composite_query = np.concatenate([query_fp, query_pert])

            recommender = WeightedKNNRecommender(
                knowledge_store=composite_store, k=self.k,
                weights=reduced_w, use_significance=False,
            )
            rec = recommender.recommend(composite_query)
            return rec.recommended_method
        else:
            return methods[0] if methods else "mean_lr"

    def _get_query_perturbation_fp(
        self,
        query_fp: np.ndarray,
        store: "MetaKnowledgeStore",
        pert_dim: int,
    ) -> np.ndarray:
        """Get perturbation FP for a query instance.

        Since perturbation FP is shared per base dataset, we look for
        any entry in the full (pre-exclusion) store that shares the same
        base_dataset as the query and has a perturbation_fp.

        Falls back to the mean perturbation FP of training entries.
        """
        # In base-LODO, the query's base is excluded from `store`.
        # But the query entry itself (from self.store) has the perturbation_fp.
        # Search the full store for entries with matching base_dataset.
        # Since run_base_lodo passes store_minus, we need to check self.store.
        if hasattr(self, "store") and self.store is not None:
            # Try to find the query's perturbation_fp in the full store
            # by matching the static_fp (which is unique per instance)
            for entry in self.store._entries:
                if (entry.get("perturbation_fp") is not None
                        and np.allclose(entry["static_fp"][:len(query_fp)], query_fp, atol=1e-6)):
                    return entry["perturbation_fp"]

        # Fallback: mean perturbation FP of training entries
        pert_fps = [
            e["perturbation_fp"] for e in store._entries
            if e.get("perturbation_fp") is not None
        ]
        if pert_fps:
            return np.mean(pert_fps, axis=0).astype(np.float32)
        return np.zeros(pert_dim, dtype=np.float32)

    def _lookup_brier(
        self,
        sweep_r: "SweepResult",
        method: str,
        mr: float,
        lr: float,
        mech: str,
    ) -> Optional[float]:
        """Return Brier score for a method at the nearest grid point, or None."""
        if not hasattr(sweep_r, "brier_mean") or not sweep_r.brier_mean:
            return None
        best_key, best_dist = None, float("inf")
        for key in sweep_r.brier_mean:
            if key[0] != method or key[3] != mech:
                continue
            dist = abs(key[1] - mr) + abs(key[2] - lr)
            if dist < best_dist:
                best_dist, best_key = dist, key
        return sweep_r.brier_mean[best_key] if best_key else None

    def _run_strategy(
        self,
        strategy: str,
        query_fp: np.ndarray,
        target_ds: str,
        sweep_r: "SweepResult",
        eval_mr: float,
        eval_lr: float,
        eval_mech: str,
        exclude_names: Optional[List[str]] = None,
    ) -> str:
        """Return recommended method for a given strategy.

        Parameters
        ----------
        exclude_names : List[str], optional
            Dataset names excluded from the knowledge base for this query.
            Defaults to ``[target_ds]`` (standard LODO).
        """
        from meta.recommender import WeightedKNNRecommender

        if exclude_names is None:
            exclude_names = [target_ds]
        exclude_set = set(exclude_names)

        if strategy == "random":
            methods = sweep_r.methods
            return self.rng.choice(methods) if methods else "mean_lr"

        elif strategy == "always_grape":
            return "grape"

        elif strategy == "always_mice_xgb":
            return "mice_xgb"

        elif strategy == "always_missforest_xgb":
            return "missforest_xgb"

        elif strategy == "always_gain_xgb":
            return "gain_xgb"

        elif strategy == "always_knn_imp_xgb":
            return "knn_imp_xgb"

        elif strategy == "always_ch4_ch3":
            return "ch4_ch3"

        elif strategy == "decision_tree":
            return self._decision_tree_strategy(query_fp)

        elif strategy == "static_knn":
            # F-08 fix: recompute coupling weights per fold using only
            # in-fold entries (excluding left-out dataset).
            fold_weights = self._compute_fold_coupling_weights(exclude_set)
            recommender = WeightedKNNRecommender(
                knowledge_store=self.store,
                k=self.k,
                weights=fold_weights,
                use_significance=False,
            )
            rec = recommender.recommend(query_fp, exclude_names=list(exclude_set))
            return rec.recommended_method

        elif strategy == "dynamic_v1_knn":
            target_entry = next(
                (e for e in self.store._entries if e["dataset_name"] == target_ds),
                None,
            )
            if target_entry is None or target_entry.get("dynamic_fp") is None:
                recommender = WeightedKNNRecommender(self.store, k=self.k, use_significance=False)
                rec = recommender.recommend(query_fp, exclude_names=list(exclude_set))
                return rec.recommended_method

            query_dyn_fp = target_entry["dynamic_fp"]
            candidates = [
                e for e in self.store._entries
                if e["dataset_name"] not in exclude_set
                and e.get("dynamic_fp") is not None
            ]
            if not candidates:
                return "mean_lr"

            dists = [
                np.linalg.norm(query_dyn_fp - e["dynamic_fp"])
                for e in candidates
            ]
            sorted_pairs = sorted(zip(dists, candidates), key=lambda x: x[0])
            top_k = sorted_pairs[:self.k]
            vote_scores: dict = {}
            for d, cand in top_k:
                w = 1.0 / (d + 1e-8)
                m = cand["best_method"]
                vote_scores[m] = vote_scores.get(m, 0.0) + w
            return max(vote_scores, key=vote_scores.get)

        elif strategy == "dynamic_v2_knn":
            query_landscape_fp = self._landscape_fp_cache.get(target_ds)
            if query_landscape_fp is None:
                # fallback to static kNN
                recommender = WeightedKNNRecommender(self.store, k=self.k, use_significance=False)
                rec = recommender.recommend(query_fp, exclude_names=list(exclude_set))
                return rec.recommended_method

            candidates = [
                e for e in self.store._entries
                if e["dataset_name"] not in exclude_set
                and e["dataset_name"] in self._landscape_fp_cache
            ]
            if not candidates:
                return "mean_lr"

            dists = [
                np.linalg.norm(query_landscape_fp - self._landscape_fp_cache[e["dataset_name"]])
                for e in candidates
            ]
            sorted_pairs = sorted(zip(dists, candidates), key=lambda x: x[0])
            top_k = sorted_pairs[:self.k]
            vote_scores: dict = {}
            for d, cand in top_k:
                w = 1.0 / (d + 1e-8)
                m = cand["best_method"]
                vote_scores[m] = vote_scores.get(m, 0.0) + w
            return max(vote_scores, key=vote_scores.get)

        elif strategy == "landscape_knn":
            query_landscape_fp = self._landscape_fp_cache.get(target_ds)
            # F-08 fix: recompute coupling weights per fold
            fold_weights = self._compute_fold_coupling_weights(exclude_set)
            if query_landscape_fp is None or fold_weights is None:
                # fallback to static kNN (also per-fold)
                recommender = WeightedKNNRecommender(self.store, k=self.k, use_significance=False)
                rec = recommender.recommend(query_fp, exclude_names=list(exclude_set))
                return rec.recommended_method

            candidates = [
                e for e in self.store._entries
                if e["dataset_name"] not in exclude_set
                and e["dataset_name"] in self._landscape_fp_cache
            ]
            if not candidates:
                return "mean_lr"

            store_static_fps = np.array([e["static_fp"] for e in candidates])
            store_landscape_fps = np.array([
                self._landscape_fp_cache[e["dataset_name"]] for e in candidates
            ])
            store_best_methods = [e["best_method"] for e in candidates]

            return self._recommend_landscape_knn(
                query_static_fp=query_fp,
                query_landscape_fp=query_landscape_fp,
                store_static_fps=store_static_fps,
                store_landscape_fps=store_landscape_fps,
                store_best_methods=store_best_methods,
                coupling_weights=fold_weights,
            )

        elif strategy == "dynamic_learned_knn":
            from fingerprint.decoupling import learn_dynamic_weights

            # Collect training entries with dynamic fingerprints
            train_entries = [
                e for e in self.store._entries
                if e["dataset_name"] not in exclude_set
                and e.get("dynamic_fp") is not None
            ]

            if len(train_entries) < 4:
                # Not enough data to learn; fall back to coupling-weighted kNN (per-fold)
                fold_weights = self._compute_fold_coupling_weights(exclude_set)
                recommender = WeightedKNNRecommender(
                    self.store, k=self.k, weights=fold_weights, use_significance=False,
                )
                rec = recommender.recommend(query_fp, exclude_names=list(exclude_set))
                return rec.recommended_method

            # Cache learned weights per exclude set (same across strategies in a fold)
            cache_key = frozenset(exclude_set)
            if cache_key not in self._dynamic_learned_w_cache:
                train_static = np.array([e["static_fp"] for e in train_entries])
                train_dynamic = np.array([e["dynamic_fp"] for e in train_entries])
                train_best = [e["best_method"] for e in train_entries]
                self._dynamic_learned_w_cache[cache_key] = learn_dynamic_weights(
                    train_static, train_dynamic, train_best,
                )

            learned_w = self._dynamic_learned_w_cache[cache_key]
            recommender = WeightedKNNRecommender(
                knowledge_store=self.store,
                k=self.k,
                weights=learned_w,
                use_significance=False,
            )
            rec = recommender.recommend(query_fp, exclude_names=list(exclude_set))
            return rec.recommended_method

        elif strategy == "oracle":
            return self._get_oracle_method(sweep_r, eval_mr, eval_lr, eval_mech)

        else:
            return "mean_lr"

    def _build_landscape_cache(self) -> None:
        """Pre-compute 10-dim landscape fps from sweep results for all datasets."""
        from fingerprint.dynamic import compute_dynamic as _compute_v2
        for ds_name, sweep_r in self.sweep_results.items():
            if sweep_r.auc_mean:
                try:
                    self._landscape_fp_cache[ds_name] = _compute_v2(sweep_r)
                except Exception as e:
                    log.warning(f"  Failed to compute landscape fp for {ds_name}: {e}")

    def _recommend_landscape_knn(
        self,
        query_static_fp: np.ndarray,
        query_landscape_fp: np.ndarray,
        store_static_fps: np.ndarray,
        store_landscape_fps: np.ndarray,
        store_best_methods: List[str],
        coupling_weights: np.ndarray,
        k_coarse: int = 5,
        k_fine: int = 3,
    ) -> str:
        """Two-stage recommendation: static coarse filter + landscape fine ranking.

        Stage 1: Weighted Euclidean distance on 10-dim static fingerprints → top k_coarse.
        Stage 2: Euclidean distance on 10-dim landscape descriptors → top k_fine.
        Final:   Inverse-distance weighted vote among k_fine neighbours.
        """
        # Stage 1: static coarse filter
        w = coupling_weights / (coupling_weights.sum() + 1e-8)
        static_dists = np.sqrt(np.sum(w * (store_static_fps - query_static_fp) ** 2, axis=1))
        n_coarse = min(k_coarse, len(store_static_fps))
        coarse_indices = np.argsort(static_dists)[:n_coarse]

        # Stage 2: landscape fine ranking within coarse candidates
        landscape_dists = np.sqrt(np.sum(
            (store_landscape_fps[coarse_indices] - query_landscape_fp) ** 2, axis=1
        ))
        n_fine = min(k_fine, len(coarse_indices))
        fine_order = np.argsort(landscape_dists)[:n_fine]
        fine_indices = coarse_indices[fine_order]
        fine_dists = landscape_dists[fine_order]

        # Inverse-distance weighted vote
        eps = 1e-8
        inv_dists = 1.0 / (fine_dists + eps)
        method_scores: Dict[str, float] = {}
        for idx, weight in zip(fine_indices, inv_dists):
            m = store_best_methods[idx]
            method_scores[m] = method_scores.get(m, 0.0) + weight

        return max(method_scores, key=method_scores.get)

    def _compute_fold_coupling_weights(
        self, exclude_set: set
    ) -> Optional[np.ndarray]:
        """Recompute coupling weights using only in-fold entries (F-08 fix).

        Excludes left-out dataset entries so that coupling weights do not
        leak information from the test fold.
        """
        from fingerprint.decoupling import compute_decoupling_matrix, coupling_weights

        in_fold = [
            e for e in self.store._entries
            if e["dataset_name"] not in exclude_set
        ]

        # Need both static and dynamic FPs to compute coupling weights
        paired = [
            e for e in in_fold
            if e.get("static_fp") is not None and e.get("dynamic_fp") is not None
        ]
        if len(paired) < 5:
            # Too few entries to compute meaningful correlations; use uniform
            return None

        static_fps = np.stack([e["static_fp"] for e in paired])
        dynamic_fps = np.stack([e["dynamic_fp"] for e in paired])

        corr_matrix = compute_decoupling_matrix(static_fps, dynamic_fps)
        return coupling_weights(corr_matrix)

    def _decision_tree_strategy(self, query_fp: np.ndarray) -> str:
        """Rule-based strategy using f₁ (miss rate), f₂ (label rate), f₅ (MNAR).

        Thresholds are taken from ``self._dt_thresholds`` (calibrated or default).
        Run experiments/mf_main/analysis/threshold_calibration.py to calibrate
        thresholds from sweep data and pass them via the ``dt_thresholds``
        constructor argument.
        """
        # f₁ = query_fp[0] (global_missing_rate)
        # f₂ = query_fp[1] (label_rate)
        # f₅ = query_fp[4] (mnar_score)
        miss_rate  = float(query_fp[0])
        label_rate = float(query_fp[1])
        mnar_score = float(query_fp[4])

        t = self._dt_thresholds
        if miss_rate < t["miss_low"]:
            return "mice_xgb"                   # low missingness → standard imputation
        elif miss_rate > t["miss_high"] and mnar_score > t["mnar_thr"]:
            return "missing_gct"                # heavy MNAR → GCT
        elif label_rate < t["label_low"]:
            return "graphsgan"                  # very few labels → semi-supervised
        elif miss_rate > t["miss_mid"]:
            return "grape"                      # moderate-high missingness → graph
        else:
            return "mice_xgb"                   # default

    def _get_oracle_method(
        self,
        sweep_r: "SweepResult",
        eval_mr: float,
        eval_lr: float,
        eval_mech: str,
    ) -> str:
        """Get best method for given conditions."""
        best_auc = -1.0
        best_method = "mean_lr"
        for method in sweep_r.methods:
            key = self._closest_key(sweep_r, method, eval_mr, eval_lr, eval_mech)
            if key and key in sweep_r.auc_mean:
                auc = sweep_r.auc_mean[key]
                if auc > best_auc:
                    best_auc = auc
                    best_method = method
        return best_method

    def _get_method_auc(
        self,
        sweep_r: "SweepResult",
        method: str,
        eval_mr: float,
        eval_lr: float,
        eval_mech: str,
    ) -> float:
        """Get AUC for a specific method at given conditions."""
        key = self._closest_key(sweep_r, method, eval_mr, eval_lr, eval_mech)
        if key and key in sweep_r.auc_mean:
            return sweep_r.auc_mean[key]
        # Fallback: any AUC for this method
        for k, v in sweep_r.auc_mean.items():
            if k[0] == method:
                return v
        return 0.5

    def _closest_key(
        self,
        sweep_r: "SweepResult",
        method: str,
        target_mr: float,
        target_lr: float,
        target_mech: str,
    ) -> Optional[Tuple]:
        """Find closest grid key to target conditions."""
        best_key = None
        best_dist = float("inf")
        for key in sweep_r.auc_mean.keys():
            if key[0] != method:
                continue
            if key[3] != target_mech:
                continue
            dist = abs(key[1] - target_mr) + abs(key[2] - target_lr)
            if dist < best_dist:
                best_dist = dist
                best_key = key
        return best_key

    def _compute_aggregate_metrics(
        self,
        result: LODOResult,
        dataset_names: List[str],
        eval_mr: float,
        eval_lr: float,
        eval_mech: str,
    ) -> None:
        """Compute strategy-level aggregates."""
        for strategy in STRATEGIES:
            aucs = []
            regrets = []
            wins = []
            for ds in dataset_names:
                if ds not in result.per_dataset_results:
                    continue
                achieved_auc = result.per_dataset_results[ds].get(strategy, 0.5)
                oracle_method = result.per_dataset_oracle_best.get(ds, "mean_lr")
                rec_method = result.per_dataset_recommended[ds].get(strategy, "mean_lr")

                # Oracle AUC at the eval condition (not max over all conditions)
                sweep_r = self.sweep_results[ds]
                oracle_auc = self._get_method_auc(sweep_r, oracle_method, eval_mr, eval_lr, eval_mech)

                aucs.append(achieved_auc)
                regrets.append(max(0.0, oracle_auc - achieved_auc))
                wins.append(1.0 if rec_method == oracle_method else 0.0)

            result.strategy_mean_auc[strategy] = float(np.mean(aucs)) if aucs else 0.5
            result.strategy_regret[strategy] = float(np.mean(regrets)) if regrets else 0.0
            result.win_rate[strategy] = float(np.mean(wins)) if wins else 0.0

        # Brier aggregation per strategy
        for strategy in STRATEGIES:
            briers = []
            brier_regrets = []
            for ds in dataset_names:
                if ds not in result.per_dataset_brier:
                    continue
                rec_brier = result.per_dataset_brier[ds].get(strategy)
                oracle_brier = result.per_dataset_brier[ds].get("oracle")
                if rec_brier is not None:
                    briers.append(rec_brier)
                if rec_brier is not None and oracle_brier is not None:
                    # Lower Brier is better; regret = how much worse than oracle
                    brier_regrets.append(max(0.0, rec_brier - oracle_brier))
            result.strategy_mean_brier[strategy] = (
                float(np.mean(briers)) if briers else None
            )
            result.strategy_mean_brier_regret[strategy] = (
                float(np.mean(brier_regrets)) if brier_regrets else None
            )

    def run_multiobjective_lodo(
        self,
        profiles: Optional[Dict[str, Dict[str, float]]] = None,
        eval_condition: Optional[Tuple[float, float, str]] = None,
    ) -> Dict[str, LODOResult]:
        """Run LODO for each preference profile using multi-objective method selection.

        For each profile, the oracle (best_method) in each KB entry is temporarily
        overridden by ``multi_objective_best()`` so that all strategies are
        evaluated against the multi-objective winner rather than pure AUC.

        Parameters
        ----------
        profiles : dict of profile_name → {w_disc, w_cal, w_eff}, optional
            Defaults to PREFERENCE_PROFILES.
        eval_condition : (miss_rate, label_rate, mechanism), optional
            Passed through to run_filtered().

        Returns
        -------
        Dict[str, LODOResult] keyed by profile_name.
        """
        if profiles is None:
            profiles = PREFERENCE_PROFILES

        results: Dict[str, LODOResult] = {}
        original_entries = [e.copy() for e in self.store._entries]

        for profile_name, weights in profiles.items():
            log.info(f"[Multi-obj LODO] profile={profile_name} weights={weights}")
            # Override best_method in each KB entry with multi-objective winner
            for entry in self.store._entries:
                ds_name = entry["dataset_name"]
                sweep_r = self.sweep_results.get(ds_name)
                if sweep_r is None:
                    continue
                method_aucs = entry.get("method_aucs", {})
                method_briers = entry.get("method_briers", {})
                method_runtimes = entry.get("method_runtimes", {})
                if method_aucs:
                    entry["best_method"] = multi_objective_best(
                        method_aucs, method_briers, method_runtimes,
                        w_disc=weights.get("w_disc", 0.4),
                        w_cal=weights.get("w_cal", 0.4),
                        w_eff=weights.get("w_eff", 0.2),
                    )

            try:
                lodo_r = self.run_filtered(
                    test_names=list(self.sweep_results.keys()),
                    kb_filter=None,
                    eval_condition=eval_condition,
                )
                # Replace AUC oracle with multi-obj oracle so that regret and
                # win_rate are measured against the correct multi-obj target.
                self._recompute_mo_aggregates(
                    lodo_r,
                    list(self.sweep_results.keys()),
                    eval_condition or (0.3, 0.2, "MCAR"),
                    weights,
                )
                results[profile_name] = lodo_r
            finally:
                # Restore original entries regardless of errors
                for orig, entry in zip(original_entries, self.store._entries):
                    entry["best_method"] = orig["best_method"]

        return results

    def _recompute_mo_aggregates(
        self,
        result: LODOResult,
        dataset_names: List[str],
        eval_condition: Tuple[float, float, str],
        weights: Dict[str, float],
    ) -> None:
        """Override per_dataset_oracle_best with multi-obj winner and recompute aggregates.

        This ensures that strategy_regret and win_rate in multi-obj LODO results
        are measured against the multi-objective oracle, not the pure-AUC oracle.
        """
        eval_mr, eval_lr, eval_mech = eval_condition
        w_disc = weights.get("w_disc", 0.4)
        w_cal  = weights.get("w_cal",  0.4)
        w_eff  = weights.get("w_eff",  0.2)

        for ds in dataset_names:
            sweep_r = self.sweep_results.get(ds)
            if sweep_r is None or not sweep_r.methods:
                continue
            method_aucs = {
                m: self._get_method_auc(sweep_r, m, eval_mr, eval_lr, eval_mech)
                for m in sweep_r.methods
            }
            method_briers = {
                m: b for m in sweep_r.methods
                for b in [self._lookup_brier(sweep_r, m, eval_mr, eval_lr, eval_mech)]
                if b is not None
            }
            method_runtimes: Dict[str, float] = {}
            if hasattr(sweep_r, "runtime_mean") and sweep_r.runtime_mean:
                for (m, mr, lr, mech), rt in sweep_r.runtime_mean.items():
                    if mech == eval_mech:
                        method_runtimes.setdefault(m, []).append(rt)  # type: ignore[arg-type]
                method_runtimes = {
                    m: float(np.mean(v)) for m, v in method_runtimes.items()  # type: ignore[arg-type]
                }

            result.per_dataset_oracle_best[ds] = multi_objective_best(
                method_aucs, method_briers, method_runtimes,
                w_disc=w_disc, w_cal=w_cal, w_eff=w_eff,
            )

        # Recompute all strategy-level aggregates with updated oracle
        self._compute_aggregate_metrics(result, dataset_names, eval_mr, eval_lr, eval_mech)
