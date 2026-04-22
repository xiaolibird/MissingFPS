"""
meta/cascade.py — FrugalMethod Budget-Aware Cascade
====================================================
Implements the FrugalMethod cascade recommender:
  1. Evaluate base_method confidence via MethodScorer
  2. If confident → accept base_method (cheap)
  3. If not → escalate to kNN-recommended addon method (expensive)

Inspired by:
- FrugalML (Chen et al., NeurIPS 2020) — per-label cascade with budget
- FrugalGPT (Chen et al., TMLR 2024) — LLM quality scorer + cascade

Adapted for clinical ML method selection with N=22 datasets.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class CascadeConfig:
    """Configuration for a cascade strategy."""
    base_method: str            # cheap method (e.g., "mean_xgb")
    threshold: float = 0.5     # escalation threshold on scorer confidence
    scorer_type: str = "knn"   # "knn" or "logistic"
    margin: float = 0.02       # regret margin for "good enough"
    addon_method: Optional[str] = None  # fixed addon (None=use kNN recommender)
    budget: Optional[float] = None  # max expected cost in seconds (None=no limit)
    name: Optional[str] = None  # strategy display name

    def __post_init__(self):
        if self.name is None:
            addon_str = self.addon_method or "knn"
            self.name = f"cascade_{self.scorer_type}_{self.base_method}_to_{addon_str}"


@dataclass
class CascadeResult:
    """Result of a single cascade recommendation."""
    recommended_method: str
    escalated: bool
    confidence: float
    base_method: str
    addon_method: Optional[str]  # None if not escalated
    expected_cost: float

    def __repr__(self) -> str:
        if self.escalated:
            return (f"CascadeResult({self.base_method}→{self.addon_method}, "
                    f"conf={self.confidence:.3f}, cost={self.expected_cost:.1f}s)")
        return (f"CascadeResult({self.base_method}, "
                f"conf={self.confidence:.3f}, cost={self.expected_cost:.1f}s)")


class FrugalMethod:
    """Budget-aware cascade recommender.

    Algorithm:
      1. scorer.predict(fp, base_method) → confidence
      2. if confidence > threshold → return base_method
      3. else → return knn_recommender.recommend(fp).recommended_method
    """

    def __init__(
        self,
        config: CascadeConfig,
        scorer: "MethodScorer",
        recommender: "WeightedKNNRecommender",
        method_costs: Dict[str, float],
    ) -> None:
        self.config = config
        self.scorer = scorer
        self.recommender = recommender
        self.costs = method_costs

    def recommend(
        self,
        static_fp: np.ndarray,
        exclude_names: Optional[List[str]] = None,
    ) -> CascadeResult:
        """Return cascade recommendation for a dataset fingerprint.

        Parameters
        ----------
        static_fp : (D,) static fingerprint of target dataset.
        exclude_names : datasets to exclude from kNN (for LODO).

        Returns
        -------
        CascadeResult
        """
        # Step 1: evaluate base method confidence
        score_result = self.scorer.predict(
            static_fp=static_fp,
            base_method=self.config.base_method,
            threshold=self.config.threshold,
            recommender=self.recommender,
            exclude_names=exclude_names,
        )

        base_cost = self.costs.get(self.config.base_method, 1.0)

        if score_result.accept:
            # Accept base method
            return CascadeResult(
                recommended_method=self.config.base_method,
                escalated=False,
                confidence=score_result.confidence,
                base_method=self.config.base_method,
                addon_method=None,
                expected_cost=base_cost,
            )

        # Step 2: escalate
        if self.config.addon_method:
            # Fixed addon method
            addon = self.config.addon_method
        else:
            # Use kNN recommender
            rec = self.recommender.recommend(
                static_fp, exclude_names=exclude_names,
            )
            addon = rec.recommended_method
        addon_cost = self.costs.get(addon, 10.0)

        # Cost is addon only — scorer predicts from fingerprints,
        # base method is not actually run before escalating.
        return CascadeResult(
            recommended_method=addon,
            escalated=True,
            confidence=score_result.confidence,
            base_method=self.config.base_method,
            addon_method=addon,
            expected_cost=addon_cost,
        )


# ─── LODO helpers (standalone, not modifying lodo_cv.py) ────────────────────

def _closest_key(
    auc_mean: dict,
    method: str,
    target_mr: float,
    target_lr: float,
    target_mech: str,
) -> Optional[Tuple]:
    """Find closest grid key to target conditions for a given method."""
    best_key, best_dist = None, float("inf")
    for key in auc_mean:
        if key[0] != method or key[3] != target_mech:
            continue
        dist = abs(key[1] - target_mr) + abs(key[2] - target_lr)
        if dist < best_dist:
            best_dist, best_key = dist, key
    return best_key


def get_method_auc(
    sweep_result: Any,
    method: str,
    eval_mr: float,
    eval_lr: float,
    eval_mech: str,
) -> float:
    """Get AUC for a specific method at given conditions."""
    key = _closest_key(sweep_result.auc_mean, method, eval_mr, eval_lr, eval_mech)
    if key and key in sweep_result.auc_mean:
        return sweep_result.auc_mean[key]
    for k, v in sweep_result.auc_mean.items():
        if k[0] == method:
            return v
    return 0.5


def get_oracle_method(
    sweep_result: Any,
    eval_mr: float,
    eval_lr: float,
    eval_mech: str,
) -> str:
    """Get best method for given conditions."""
    best_auc, best_method = -1.0, "mean_lr"
    for method in sweep_result.methods:
        auc = get_method_auc(sweep_result, method, eval_mr, eval_lr, eval_mech)
        if auc > best_auc:
            best_auc, best_method = auc, method
    return best_method


class CascadeOptimizer:
    """Optimize cascade parameters via grid search over LODO-CV.

    For each candidate configuration, runs full 22-fold LODO and tracks
    the Pareto frontier of (AUC, cost).

    Parameters
    ----------
    knowledge_store : MetaKnowledgeStore
    sweep_results : Dict[str, SweepResult]
    method_costs : Dict[str, float]
    eval_condition : (miss_rate, label_rate, mechanism)
    coupling_weights : np.ndarray, optional
        Per-dimension coupling weights for kNN.
    k : int
        kNN k parameter.
    """

    def __init__(
        self,
        knowledge_store: Any,
        sweep_results: Dict[str, Any],
        method_costs: Dict[str, float],
        eval_condition: Tuple[float, float, str] = (0.2, 0.4, "MCAR"),
        coupling_weights: Optional[np.ndarray] = None,
        k: int = 3,
    ) -> None:
        self.store = knowledge_store
        self.sweeps = sweep_results
        self.costs = method_costs
        self.eval_cond = eval_condition
        self.weights = coupling_weights
        self.k = k

    def lodo_evaluate(
        self,
        config: CascadeConfig,
    ) -> Dict[str, Any]:
        """Run LODO-CV for a single cascade configuration.

        Returns
        -------
        dict with keys: mean_auc, mean_regret, mean_cost, escalation_rate,
                        per_dataset (list of per-dataset results).
        """
        from meta.recommender import WeightedKNNRecommender
        from meta.scorer import MethodScorer

        eval_mr, eval_lr, eval_mech = self.eval_cond
        per_dataset = []

        for entry in self.store._entries:
            ds_name = entry["dataset_name"]
            if ds_name not in self.sweeps:
                continue

            sweep_r = self.sweeps[ds_name]
            base_name = entry.get("base_dataset", ds_name)

            # Build training store (exclude test dataset's base)
            train_store = self.store.exclude_base(base_name)
            if train_store.n_entries == 0:
                continue

            # Train scorer
            scorer = MethodScorer(margin=config.margin, model_type=config.scorer_type)
            if config.scorer_type == "logistic":
                train_fps = np.array([e["static_fp"] for e in train_store._entries])
                train_aucs = [e["method_aucs"] for e in train_store._entries]
                scorer.fit(train_fps, train_aucs, config.base_method)
            else:
                scorer.fit(None, None, config.base_method)

            # Build fold-specific coupling weights
            fold_weights = self._compute_fold_weights(train_store)

            # Build kNN recommender on training store
            recommender = WeightedKNNRecommender(
                knowledge_store=train_store,
                k=self.k,
                weights=fold_weights,
                use_significance=False,
            )

            # Build cascade
            cascade = FrugalMethod(config, scorer, recommender, self.costs)

            # Get recommendation
            exclude = [e["dataset_name"] for e in self.store._entries
                       if e.get("base_dataset", e["dataset_name"]) == base_name]
            result = cascade.recommend(entry["static_fp"], exclude_names=exclude)

            # Look up actual AUC
            actual_auc = get_method_auc(sweep_r, result.recommended_method,
                                        eval_mr, eval_lr, eval_mech)
            oracle = get_oracle_method(sweep_r, eval_mr, eval_lr, eval_mech)
            oracle_auc = get_method_auc(sweep_r, oracle, eval_mr, eval_lr, eval_mech)

            per_dataset.append({
                "dataset": ds_name,
                "recommended": result.recommended_method,
                "auc": float(actual_auc),
                "oracle_method": oracle,
                "oracle_auc": float(oracle_auc),
                "regret": float(oracle_auc - actual_auc),
                "escalated": result.escalated,
                "confidence": float(result.confidence),
                "cost": float(result.expected_cost),
            })

        if not per_dataset:
            return {"mean_auc": 0.5, "mean_regret": 0.5, "mean_cost": 0.0,
                    "escalation_rate": 0.0, "per_dataset": []}

        aucs = [r["auc"] for r in per_dataset]
        regrets = [r["regret"] for r in per_dataset]
        costs = [r["cost"] for r in per_dataset]
        escalated = [r["escalated"] for r in per_dataset]

        return {
            "config": {
                "base_method": config.base_method,
                "threshold": config.threshold,
                "scorer_type": config.scorer_type,
                "margin": config.margin,
                "addon_method": config.addon_method,
                "name": config.name,
            },
            "mean_auc": float(np.mean(aucs)),
            "mean_regret": float(np.mean(regrets)),
            "mean_cost": float(np.mean(costs)),
            "escalation_rate": float(np.mean(escalated)),
            "win_rate": float(np.mean([
                r["recommended"] == r["oracle_method"] for r in per_dataset
            ])),
            "per_dataset": per_dataset,
        }

    def optimize(
        self,
        base_candidates: List[str],
        threshold_grid: Optional[np.ndarray] = None,
        margin_candidates: Optional[List[float]] = None,
        budget: Optional[float] = None,
        scorer_type: str = "knn",
    ) -> Tuple[CascadeConfig, Dict[str, Any]]:
        """Grid search for best cascade config.

        Parameters
        ----------
        base_candidates : list of base method names.
        threshold_grid : array of thresholds to search.
        margin_candidates : list of margin values (logistic only).
        budget : max expected cost (None=no constraint).
        scorer_type : "knn" or "logistic".

        Returns
        -------
        (best_config, best_result)
        """
        if threshold_grid is None:
            threshold_grid = np.linspace(0.1, 0.9, 17)
        if margin_candidates is None:
            margin_candidates = [0.02]

        best_config, best_result = None, None
        best_auc = -1.0
        all_results = []

        total = len(base_candidates) * len(threshold_grid) * len(margin_candidates)
        log.info(f"  Grid search: {total} configurations "
                 f"({len(base_candidates)} bases × {len(threshold_grid)} thresholds"
                 f" × {len(margin_candidates)} margins)")

        for base in base_candidates:
            for margin in margin_candidates:
                for threshold in threshold_grid:
                    config = CascadeConfig(
                        base_method=base,
                        threshold=float(threshold),
                        scorer_type=scorer_type,
                        margin=margin,
                        budget=budget,
                    )
                    result = self.lodo_evaluate(config)
                    all_results.append(result)

                    # Budget constraint
                    if budget is not None and result["mean_cost"] > budget:
                        continue

                    if result["mean_auc"] > best_auc:
                        best_auc = result["mean_auc"]
                        best_config = config
                        best_result = result

        if best_config is None:
            # No config satisfied budget — return cheapest
            log.warning("  No config satisfied budget, returning cheapest base")
            cheapest_base = min(base_candidates, key=lambda b: self.costs.get(b, 999))
            best_config = CascadeConfig(
                base_method=cheapest_base, threshold=1.0,
                scorer_type=scorer_type, margin=0.02, budget=budget,
            )
            best_result = self.lodo_evaluate(best_config)

        log.info(f"  Best config: base={best_config.base_method}, "
                 f"threshold={best_config.threshold:.2f}, "
                 f"AUC={best_result['mean_auc']:.4f}, "
                 f"cost={best_result['mean_cost']:.1f}s, "
                 f"escalation={best_result['escalation_rate']:.2f}")

        return best_config, best_result

    def _compute_fold_weights(self, train_store: Any) -> Optional[np.ndarray]:
        """Compute coupling weights for a LODO fold's training store."""
        fps = train_store.all_static_fingerprints()
        fp_dim = fps.shape[1] if fps is not None else 10

        if self.weights is not None:
            w = self.weights
            # Pad if FP dimensionality exceeds weight dimensionality
            if len(w) < fp_dim:
                w = np.concatenate([w, np.ones(fp_dim - len(w)) * w.mean()])
            return w[:fp_dim]

        if fps is None or fps.shape[0] < 3:
            return None

        # Simple variance-based weights (proxy for coupling)
        variances = np.var(fps, axis=0)
        weights = variances / (variances.sum() + 1e-8)
        return weights
