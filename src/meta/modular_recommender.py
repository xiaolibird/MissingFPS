"""
meta/modular_recommender.py — Modular Pipeline Assembly Recommender
===================================================================
Two-layer method recommendation:
  Layer 1: fingerprint → {xgb_family, e2e_family}
  Layer 2a (if xgb): fingerprint → best imputer
  Layer 2b (if e2e): fingerprint → best E2E architecture

Replaces monolithic kNN recommender with learned RF classifiers
that exploit the imputer×classifier decomposition of the method space.

Design rationale (ROADMAP_phase2_modular.md §6):
- RF handles heterogeneous feature scales (static vs pymfe dims)
- RF outputs probabilities for soft family routing
- Built-in feature importance replaces coupling analysis
- Shallow trees (max_depth ≤ 5) to avoid overfitting with N ≈ 22
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)

# ─── Method taxonomy ────────────────────────────────────────────────────

XGB_IMPUTERS = {
    "mean_xgb":       "mean",
    "mice_xgb":       "mice",
    "missforest_xgb": "missforest",
    "knn_imp_xgb":    "knn",
    "softimpute_xgb": "softimpute",
    "gain_xgb":       "gain",
    "dae_xgb":        "dae",
    "saits_xgb":      "saits",
}

E2E_METHODS = {
    "missing_gct":    "GCT Transformer",
    "grape":          "GRAPE GNN",
    "ft_transformer": "FT-Transformer",
    "gin":            "GIN",
    "gcnii":          "GCNII",
    "appnp":          "APPNP",
    "h2gcn":          "H2GCN",
    "feat_prop":      "Feature Propagation",
    "graphsgan":      "GraphSGAN",
    "ch4_ch3":        "GCT→GraphSGAN",
    "ch3_ch4":        "GraphSGAN→GCT",
}

OTHER_METHODS = {
    "mean_lr":     "mean + LogisticRegression",
    "xgb_native":  "XGBoost native missing",
}

ALL_XGB_NAMES = set(XGB_IMPUTERS.keys())
ALL_E2E_NAMES = set(E2E_METHODS.keys())


def classify_method(method_name: str) -> str:
    """Return 'xgb', 'e2e', or 'other' for a method name."""
    if method_name in ALL_XGB_NAMES:
        return "xgb"
    if method_name in ALL_E2E_NAMES:
        return "e2e"
    return "other"


# ─── Result dataclasses ─────────────────────────────────────────────────

@dataclass
class ModularResult:
    """Result of a modular recommendation."""
    recommended_method: str
    family: str                        # "xgb" or "e2e"
    family_proba: Dict[str, float]     # {"xgb": p, "e2e": 1-p}
    layer2_proba: Dict[str, float]     # class probabilities within family
    expected_cost: float = 0.0

    def __repr__(self) -> str:
        return (f"ModularResult({self.recommended_method}, "
                f"family={self.family}@{self.family_proba.get(self.family, 0):.2f})")


# ─── Core recommender ───────────────────────────────────────────────────

class ModularRecommender:
    """Two-layer modular recommender: family → specific method.

    Parameters
    ----------
    family_max_depth : int
        Max tree depth for family RF (2-class).
    layer2_max_depth : int
        Max tree depth for imputer / e2e RF.
    n_estimators : int
        Number of trees for all RF classifiers.
    random_state : int
        Random seed.
    include_other : bool
        Whether to include 'other' methods (mean_lr, xgb_native) as a
        third family class. If False, 'other' is merged into 'xgb'.
    """

    def __init__(
        self,
        family_max_depth: int = 4,
        layer2_max_depth: int = 3,
        n_estimators: int = 100,
        random_state: int = 42,
        include_other: bool = False,
    ) -> None:
        self.family_max_depth = family_max_depth
        self.layer2_max_depth = layer2_max_depth
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.include_other = include_other

        self.family_clf_ = None
        self.imputer_clf_ = None
        self.e2e_clf_ = None
        self._fitted = False

        # Store fitted label encodings
        self._family_classes: List[str] = []
        self._imputer_classes: List[str] = []
        self._e2e_classes: List[str] = []

    def fit(
        self,
        fps: np.ndarray,
        method_aucs_list: List[Dict[str, float]],
        method_costs: Optional[Dict[str, float]] = None,
    ) -> "ModularRecommender":
        """Train three RF classifiers from fingerprints and method AUCs.

        Parameters
        ----------
        fps : (N, D) fingerprint matrix (normalized).
        method_aucs_list : list of N dicts, each mapping method_name → AUC.
        method_costs : optional dict mapping method_name → runtime seconds.
        """
        from sklearn.ensemble import RandomForestClassifier

        N = len(fps)
        assert N == len(method_aucs_list), "fps and method_aucs_list must have same length"

        self._method_costs = method_costs or {}

        # ── Step 1: determine oracle family per sample ──
        family_labels = []      # "xgb" or "e2e" (or "other")
        oracle_methods = []     # best method name per sample
        for aucs in method_aucs_list:
            best = max(aucs, key=lambda m: aucs[m])
            oracle_methods.append(best)
            fam = classify_method(best)
            if not self.include_other and fam == "other":
                fam = "xgb"  # merge into xgb family
            family_labels.append(fam)

        # ── Step 2: train family classifier ──
        unique_families = sorted(set(family_labels))
        if len(unique_families) < 2:
            # Degenerate: only one family seen
            log.warning(f"Only one family in training data: {unique_families}")
            self._family_classes = unique_families
            self.family_clf_ = None
        else:
            self._family_classes = unique_families
            fam_y = np.array([unique_families.index(f) for f in family_labels])
            self.family_clf_ = RandomForestClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.family_max_depth,
                max_features="sqrt",
                min_samples_leaf=2,
                random_state=self.random_state,
                class_weight="balanced",
            )
            self.family_clf_.fit(fps, fam_y)

        # ── Step 3: train imputer classifier (xgb samples only) ──
        xgb_mask = np.array([f == "xgb" for f in family_labels])
        if xgb_mask.sum() >= 2:
            xgb_fps = fps[xgb_mask]
            xgb_labels = [oracle_methods[i] for i in range(N) if family_labels[i] == "xgb"]
            unique_imputers = sorted(set(xgb_labels))
            self._imputer_classes = unique_imputers
            if len(unique_imputers) >= 2:
                imp_y = np.array([unique_imputers.index(m) for m in xgb_labels])
                self.imputer_clf_ = RandomForestClassifier(
                    n_estimators=self.n_estimators,
                    max_depth=self.layer2_max_depth,
                    max_features="sqrt",
                    min_samples_leaf=2,
                    random_state=self.random_state,
                    class_weight="balanced",
                )
                self.imputer_clf_.fit(xgb_fps, imp_y)
            else:
                self.imputer_clf_ = None  # always same imputer
        else:
            self._imputer_classes = []
            self.imputer_clf_ = None

        # ── Step 4: train E2E classifier (e2e samples only) ──
        e2e_mask = np.array([f == "e2e" for f in family_labels])
        if e2e_mask.sum() >= 2:
            e2e_fps = fps[e2e_mask]
            e2e_labels = [oracle_methods[i] for i in range(N) if family_labels[i] == "e2e"]
            unique_e2es = sorted(set(e2e_labels))
            self._e2e_classes = unique_e2es
            if len(unique_e2es) >= 2:
                e2e_y = np.array([unique_e2es.index(m) for m in e2e_labels])
                self.e2e_clf_ = RandomForestClassifier(
                    n_estimators=self.n_estimators,
                    max_depth=self.layer2_max_depth,
                    max_features="sqrt",
                    min_samples_leaf=2,
                    random_state=self.random_state,
                    class_weight="balanced",
                )
                self.e2e_clf_.fit(e2e_fps, e2e_y)
            else:
                self.e2e_clf_ = None  # always same e2e
        else:
            self._e2e_classes = []
            self.e2e_clf_ = None

        self._fitted = True
        log.info(f"ModularRecommender fitted: {N} samples, "
                 f"families={unique_families}, "
                 f"n_xgb={int(xgb_mask.sum())}, n_e2e={int(e2e_mask.sum())}, "
                 f"imputer_classes={len(self._imputer_classes)}, "
                 f"e2e_classes={len(self._e2e_classes)}")
        return self

    def recommend(self, fp: np.ndarray) -> ModularResult:
        """Recommend a method for a single dataset fingerprint.

        Parameters
        ----------
        fp : (D,) fingerprint vector (normalized, same dim as training).

        Returns
        -------
        ModularResult
        """
        if not self._fitted:
            raise RuntimeError("Call fit() before recommend()")

        fp2d = fp.reshape(1, -1)

        # ── Layer 1: family prediction ──
        if self.family_clf_ is not None:
            fam_proba_arr = self.family_clf_.predict_proba(fp2d)[0]
            family_proba = {c: float(p) for c, p in
                           zip(self._family_classes, fam_proba_arr)}
            predicted_family = self._family_classes[int(np.argmax(fam_proba_arr))]
        else:
            predicted_family = self._family_classes[0]
            family_proba = {predicted_family: 1.0}

        # ── Layer 2: within-family prediction ──
        if predicted_family == "xgb":
            method, layer2_proba = self._recommend_xgb(fp2d)
        elif predicted_family == "e2e":
            method, layer2_proba = self._recommend_e2e(fp2d)
        else:
            # 'other' fallback — use best xgb
            method, layer2_proba = self._recommend_xgb(fp2d)

        cost = self._method_costs.get(method, 1.0)

        return ModularResult(
            recommended_method=method,
            family=predicted_family,
            family_proba=family_proba,
            layer2_proba=layer2_proba,
            expected_cost=cost,
        )

    def _recommend_xgb(self, fp2d: np.ndarray) -> Tuple[str, Dict[str, float]]:
        """Layer 2a: select best imputer within XGB family."""
        if self.imputer_clf_ is not None:
            proba = self.imputer_clf_.predict_proba(fp2d)[0]
            layer2_proba = {c: float(p) for c, p in
                           zip(self._imputer_classes, proba)}
            method = self._imputer_classes[int(np.argmax(proba))]
        elif self._imputer_classes:
            method = self._imputer_classes[0]
            layer2_proba = {method: 1.0}
        else:
            method = "mean_xgb"
            layer2_proba = {method: 1.0}
        return method, layer2_proba

    def _recommend_e2e(self, fp2d: np.ndarray) -> Tuple[str, Dict[str, float]]:
        """Layer 2b: select best E2E architecture."""
        if self.e2e_clf_ is not None:
            proba = self.e2e_clf_.predict_proba(fp2d)[0]
            layer2_proba = {c: float(p) for c, p in
                           zip(self._e2e_classes, proba)}
            method = self._e2e_classes[int(np.argmax(proba))]
        elif self._e2e_classes:
            method = self._e2e_classes[0]
            layer2_proba = {method: 1.0}
        else:
            method = "ch4_ch3"
            layer2_proba = {method: 1.0}
        return method, layer2_proba

    def feature_importances(self) -> Dict[str, Optional[np.ndarray]]:
        """Return RF feature importances for each layer."""
        result = {}
        if self.family_clf_ is not None:
            result["family"] = self.family_clf_.feature_importances_
        if self.imputer_clf_ is not None:
            result["imputer"] = self.imputer_clf_.feature_importances_
        if self.e2e_clf_ is not None:
            result["e2e"] = self.e2e_clf_.feature_importances_
        return result


# ─── Flat recommender (ablation baseline: no two-layer split) ────────────

class FlatRecommender:
    """Single-layer RF: fingerprint → best method (all 21 classes).

    Ablation baseline for ModularRecommender — tests whether the two-layer
    decomposition actually helps vs direct multi-class classification.
    """

    def __init__(
        self,
        max_depth: int = 4,
        n_estimators: int = 100,
        random_state: int = 42,
    ) -> None:
        self.max_depth = max_depth
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.clf_ = None
        self._classes: List[str] = []
        self._method_costs: Dict[str, float] = {}
        self._fitted = False

    def fit(
        self,
        fps: np.ndarray,
        method_aucs_list: List[Dict[str, float]],
        method_costs: Optional[Dict[str, float]] = None,
    ) -> "FlatRecommender":
        from sklearn.ensemble import RandomForestClassifier

        self._method_costs = method_costs or {}
        oracle_methods = [max(aucs, key=lambda m: aucs[m]) for aucs in method_aucs_list]
        self._classes = sorted(set(oracle_methods))

        if len(self._classes) < 2:
            self.clf_ = None
        else:
            y = np.array([self._classes.index(m) for m in oracle_methods])
            self.clf_ = RandomForestClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                max_features="sqrt",
                min_samples_leaf=2,
                random_state=self.random_state,
                class_weight="balanced",
            )
            self.clf_.fit(fps, y)
        self._fitted = True
        return self

    def recommend(self, fp: np.ndarray) -> ModularResult:
        if not self._fitted:
            raise RuntimeError("Call fit() before recommend()")
        fp2d = fp.reshape(1, -1)
        if self.clf_ is not None:
            proba = self.clf_.predict_proba(fp2d)[0]
            method = self._classes[int(np.argmax(proba))]
            layer2_proba = {c: float(p) for c, p in zip(self._classes, proba)}
        else:
            method = self._classes[0]
            layer2_proba = {method: 1.0}
        family = classify_method(method)
        return ModularResult(
            recommended_method=method,
            family=family,
            family_proba={family: 1.0},
            layer2_proba=layer2_proba,
            expected_cost=self._method_costs.get(method, 1.0),
        )


# ─── LODO evaluation ────────────────────────────────────────────────────

def lodo_evaluate_modular(
    store: Any,
    sweep_results: Dict[str, Any],
    method_costs: Dict[str, float],
    eval_condition: Tuple[float, float, str] = (0.0, 1.0, "MCAR"),
    recommender_cls: type = ModularRecommender,
    recommender_kwargs: Optional[Dict] = None,
    fp_builder: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run LODO-CV for a modular (or flat) recommender.

    Parameters
    ----------
    store : MetaKnowledgeStore with static_fp entries (N, D).
    sweep_results : {dataset_name: SweepResult}.
    method_costs : {method_name: runtime_seconds}.
    eval_condition : (miss_rate, label_rate, mechanism).
    recommender_cls : ModularRecommender or FlatRecommender.
    recommender_kwargs : extra kwargs for the recommender constructor.
    fp_builder : optional callable(entry) → fp override.

    Returns
    -------
    dict with mean_auc, mean_regret, win_rate, family_accuracy,
    per_dataset details, and feature importances.
    """
    from meta.cascade import get_method_auc, get_oracle_method

    eval_mr, eval_lr, eval_mech = eval_condition
    kwargs = recommender_kwargs or {}
    per_dataset = []

    for entry in store._entries:
        ds_name = entry["dataset_name"]
        if ds_name not in sweep_results:
            continue

        sweep_r = sweep_results[ds_name]
        base_name = entry.get("base_dataset", ds_name)

        # Build training store (exclude test dataset's base family)
        train_store = store.exclude_base(base_name)
        if train_store.n_entries < 3:
            continue

        # Training data
        train_fps = np.array([e["static_fp"] for e in train_store._entries])
        train_aucs = [e["method_aucs"] for e in train_store._entries]

        # Train recommender
        rec = recommender_cls(**kwargs)
        rec.fit(train_fps, train_aucs, method_costs)

        # Test fingerprint
        test_fp = fp_builder(entry) if fp_builder else entry["static_fp"]

        # Recommend
        result = rec.recommend(test_fp)

        # Ground truth
        oracle = get_oracle_method(sweep_r, eval_mr, eval_lr, eval_mech)
        oracle_auc = get_method_auc(sweep_r, oracle, eval_mr, eval_lr, eval_mech)
        actual_auc = get_method_auc(sweep_r, result.recommended_method,
                                     eval_mr, eval_lr, eval_mech)
        oracle_family = classify_method(oracle)

        per_dataset.append({
            "dataset": ds_name,
            "recommended": result.recommended_method,
            "recommended_family": result.family,
            "oracle_method": oracle,
            "oracle_family": oracle_family,
            "family_correct": result.family == oracle_family,
            "auc": float(actual_auc),
            "oracle_auc": float(oracle_auc),
            "regret": float(oracle_auc - actual_auc),
            "exact_match": result.recommended_method == oracle,
            "family_proba": result.family_proba,
            "cost": result.expected_cost,
        })

    if not per_dataset:
        return {"mean_auc": 0.5, "mean_regret": 0.5, "win_rate": 0.0,
                "family_accuracy": 0.0, "per_dataset": []}

    aucs = [r["auc"] for r in per_dataset]
    regrets = [r["regret"] for r in per_dataset]
    family_correct = [r["family_correct"] for r in per_dataset]

    return {
        "mean_auc": float(np.mean(aucs)),
        "mean_regret": float(np.mean(regrets)),
        "win_rate": float(np.mean([r["exact_match"] for r in per_dataset])),
        "family_accuracy": float(np.mean(family_correct)),
        "mean_cost": float(np.mean([r["cost"] for r in per_dataset])),
        "n_datasets": len(per_dataset),
        "per_dataset": per_dataset,
    }
