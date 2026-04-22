"""
meta/recommender.py — Weighted kNN Recommender
===============================================
Recommends the best clinical method for a new dataset using k=3 weighted
nearest neighbour search in static fingerprint space.

Confidence score based on consistency among top-k neighbours.
Dimension contribution analysis identifies which static features drove the match.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.stats


@dataclass
class RecommendationResult:
    """Result of a method recommendation query.

    Attributes
    ----------
    recommended_method : str
        Top recommended method.
    top_k_methods : List[str]
        Ranked list of recommended methods (best first).
    confidence : float
        Confidence score in [0, 1]. > 0.8 = high, < 0.4 = low.
    method_scores : Dict[str, float]
        Weighted vote score per method.
    neighbours : List[Dict]
        k nearest neighbour entries (with distance).
    dim_contributions : List[Tuple[str, float]]
        Top static fingerprint dimensions by contribution to matching.
    warnings : List[str]
        Warning messages (e.g. low confidence).
    """

    recommended_method: str
    top_k_methods: List[str]
    confidence: float
    method_scores: Dict[str, float]
    neighbours: List[Dict[str, Any]]
    dim_contributions: List[Tuple[str, float]]
    warnings: List[str] = field(default_factory=list)

    def __repr__(self) -> str:
        return (
            f"RecommendationResult("
            f"method={self.recommended_method!r}, "
            f"confidence={self.confidence:.3f}, "
            f"k_neighbours={len(self.neighbours)})"
        )


class WeightedKNNRecommender:
    """Weighted k-NN recommender for clinical method selection.

    Uses static fingerprint space with per-dimension weights derived from
    the decoupling analysis (coupling_weights or discriminative_weights).

    Parameters
    ----------
    knowledge_store : MetaKnowledgeStore
        The meta-knowledge base.
    k : int
        Number of neighbours (default: 3).
    weights : np.ndarray, shape (10,), optional
        Per-dimension weights. If None, uses uniform weights.
    use_significance : bool
        If True, apply SARA significance weighting to votes: each method's
        AUC vote is multiplied by (1 - p_val) where p_val is the one-sided
        p-value from a z-test of AUC > 0.5 using the stored AUC std. This
        amplifies methods that are significantly better than chance and
        dampens borderline methods. Default: True.
    n_reps : int
        Number of sweep repeats used for significance z-test denominator.
        Default: 30 (matches the standard sweep config).
    """

    LOW_CONFIDENCE_THRESHOLD = 0.4
    HIGH_CONFIDENCE_THRESHOLD = 0.8

    def __init__(
        self,
        knowledge_store: "MetaKnowledgeStore",
        k: int = 3,
        weights: Optional[np.ndarray] = None,
        use_significance: bool = True,
        n_reps: int = 30,
    ) -> None:
        self.store = knowledge_store
        self.k = k
        self.weights = weights
        self.use_significance = use_significance
        self.n_reps = n_reps

    def recommend(
        self,
        static_fp: np.ndarray,
        exclude_names: Optional[List[str]] = None,
        top_n: int = 3,
    ) -> RecommendationResult:
        """Recommend methods for a new dataset given its static fingerprint.

        Parameters
        ----------
        static_fp : np.ndarray, shape (10,)
            Static fingerprint of the query dataset.
        exclude_names : List[str], optional
            Datasets to exclude (for LODO-CV).
        top_n : int
            Number of top methods to return.

        Returns
        -------
        RecommendationResult
        """
        from fingerprint.static import STATIC_DIM_NAMES

        if self.store.n_entries == 0:
            return RecommendationResult(
                recommended_method="mean_lr",
                top_k_methods=["mean_lr"],
                confidence=0.0,
                method_scores={"mean_lr": 1.0},
                neighbours=[],
                dim_contributions=[],
                warnings=["Knowledge store is empty"],
            )

        # Query k nearest neighbours
        neighbours = self.store.query(
            static_fp,
            k=self.k,
            weights=self.weights,
            exclude_names=exclude_names,
        )

        if not neighbours:
            return RecommendationResult(
                recommended_method="mean_lr",
                top_k_methods=["mean_lr"],
                confidence=0.0,
                method_scores={"mean_lr": 1.0},
                neighbours=[],
                dim_contributions=[],
                warnings=["No neighbours found after exclusion"],
            )

        # ── Weighted voting ───────────────────────────────────────────────────
        # Weight each neighbour by inverse distance (L1 normalisation)
        distances = np.array([n["distance"] for n in neighbours])
        inv_distances = 1.0 / (distances + 1e-8)
        inv_distances_norm = inv_distances / inv_distances.sum()

        # Collect method scores
        method_scores: Dict[str, float] = {}
        for w, neighbour in zip(inv_distances_norm, neighbours):
            method_aucs = neighbour["method_aucs"]
            method_stds = neighbour.get("method_auc_stds", {})

            if self.use_significance and method_stds:
                # SARA significance-weighted AUC (Levine Eq 5.4):
                # sig_auc = auc * (1 - p_val) where p_val is one-sided z-test AUC > 0.5.
                # Methods significantly better than chance get amplified;
                # borderline methods get dampened.
                sig_aucs: Dict[str, float] = {}
                for method, auc in method_aucs.items():
                    std = method_stds.get(method, 0.05)
                    se = max(std / np.sqrt(self.n_reps), 1e-6)
                    z = (auc - 0.5) / se
                    p_val = float(1.0 - scipy.stats.norm.cdf(z))  # one-sided
                    significance = max(0.0, 1.0 - p_val)           # SARA (1-p) factor
                    sig_aucs[method] = auc * significance
                total = sum(sig_aucs.values()) + 1e-8
                for method, sig_auc in sig_aucs.items():
                    vote = float(w) * (sig_auc / total)
                    method_scores[method] = method_scores.get(method, 0.0) + vote
            else:
                # Plain soft voting: weighted by AUC rank only
                total_auc = sum(method_aucs.values()) + 1e-8
                for method, auc in method_aucs.items():
                    vote = float(w) * (auc / total_auc)
                    method_scores[method] = method_scores.get(method, 0.0) + vote

        # Rank methods
        ranked_methods = sorted(method_scores, key=lambda m: method_scores[m], reverse=True)
        top_methods = ranked_methods[:top_n]
        recommended = top_methods[0]

        # ── Confidence score ─────────────────────────────────────────────────
        # High confidence when:
        # 1. Neighbours agree (same best method) — weighted by proximity
        # 2. Nearest neighbour is close (small distance)
        # 3. Margin between top-1 and top-2 is large
        # Weighted agreement: closer neighbours count more
        agreement = float(sum(
            float(inv_distances_norm[i])
            for i, n in enumerate(neighbours)
            if n["best_method"] == recommended
        ))

        # Distance factor: confidence decreases with distance
        min_dist = distances.min()
        # Normalise: distance = 0 → 1.0, distance = 1 → 0.5
        dist_factor = 1.0 / (1.0 + min_dist * 2)

        # Margin factor
        scores_arr = np.array(list(method_scores.values()))
        if len(scores_arr) >= 2:
            scores_sorted = np.sort(scores_arr)[::-1]
            margin = float(scores_sorted[0] - scores_sorted[1]) / (scores_sorted[0] + 1e-8)
        else:
            margin = 1.0

        confidence = float(
            0.4 * agreement + 0.3 * dist_factor + 0.3 * min(1.0, margin * 2)
        )
        confidence = np.clip(confidence, 0.0, 1.0)

        # ── Dimension contributions ───────────────────────────────────────────
        dim_contribs = self._compute_dim_contributions(
            static_fp, neighbours, STATIC_DIM_NAMES
        )

        # ── Warnings ─────────────────────────────────────────────────────────
        warnings = []
        if confidence < self.LOW_CONFIDENCE_THRESHOLD:
            warnings.append(
                f"Low confidence ({confidence:.2f}): query dataset may be "
                f"out-of-distribution. Consider running a quick sweep."
            )
        if distances.min() > 0.5:
            warnings.append(
                f"Nearest neighbour distance is large ({distances.min():.3f}). "
                f"Recommendation reliability may be limited."
            )

        # Per-dimension P95 OOD check: flag if ≥3 dimensions exceed
        # the 95th percentile of the knowledge base fingerprints.
        ood_dims = self._check_ood_percentile(static_fp, exclude_names)
        if ood_dims is not None and len(ood_dims) >= 3:
            dim_labels = [STATIC_DIM_NAMES[d] if d < len(STATIC_DIM_NAMES)
                          else f"dim{d}" for d in ood_dims]
            warnings.append(
                f"OOD alert: {len(ood_dims)} fingerprint dimensions exceed "
                f"P95 of knowledge base ({', '.join(dim_labels)}). "
                f"Query may be out-of-distribution."
            )

        return RecommendationResult(
            recommended_method=recommended,
            top_k_methods=top_methods,
            confidence=confidence,
            method_scores=method_scores,
            neighbours=neighbours,
            dim_contributions=dim_contribs,
            warnings=warnings,
        )

    def _compute_dim_contributions(
        self,
        query_fp: np.ndarray,
        neighbours: List[Dict],
        dim_names: List[str],
    ) -> List[Tuple[str, float]]:
        """Compute contribution of each dimension to the nearest-neighbour matching.

        Contribution = weight × |query_fp[i] - mean(neighbour_fp[i])|
        (higher = query differs more from neighbours in this dimension)
        """
        if not neighbours:
            return []

        w = self.weights if self.weights is not None else np.ones(len(query_fp))
        w = np.array(w, dtype=np.float32)

        # Mean fingerprint of neighbours
        neigh_fps = np.stack([n["static_fp"] for n in neighbours])
        mean_neigh_fp = neigh_fps.mean(axis=0)

        contributions = []
        for i, name in enumerate(dim_names):
            contrib = float(w[i]) * abs(float(query_fp[i]) - float(mean_neigh_fp[i]))
            contributions.append((name, contrib))

        # Sort by contribution (descending)
        contributions.sort(key=lambda x: x[1], reverse=True)
        return contributions

    def _check_ood_percentile(
        self,
        query_fp: np.ndarray,
        exclude_names: Optional[List[str]] = None,
        percentile: float = 95.0,
    ) -> Optional[List[int]]:
        """Check if query fingerprint has dimensions exceeding the P95 of the KB.

        Returns list of dimension indices that exceed the percentile threshold,
        or None if the knowledge base is empty.
        """
        fps = []
        for entry in self.store._entries:
            if exclude_names and entry.get("dataset_name") in exclude_names:
                continue
            fp = entry.get("static_fp")
            if fp is not None:
                fps.append(np.asarray(fp, dtype=np.float32))

        if not fps:
            return None

        fp_matrix = np.stack(fps)  # (n_entries, n_dims)
        p95 = np.percentile(fp_matrix, percentile, axis=0)

        ood_dims = [i for i in range(len(query_fp)) if query_fp[i] > p95[i]]
        return ood_dims
