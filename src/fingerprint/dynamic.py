"""
fingerprint/dynamic.py — Dynamic Fingerprint (V1: 31-dim, V2: 10-dim)
=====================================================================
V1 (legacy): 31-dim per-method degradation slopes, kept for A/B comparison.
V2 (current): 10-dim method-agnostic landscape descriptors.

V1 dimensions g₁–g₃₁
---------------------
g₁–g₁₁  : Missing-rate degradation scores (one per method, MCAR, 11 methods)
g₁₂–g₂₂ : Missing-rate degradation scores (one per method, MNAR, 11 methods)
g₂₃–g₂₇ : Label-rate efficiency scores (AUC gain per label-rate step)
g₂₈–g₂₉ : Break-point detection (MCAR/MNAR: miss_rate at AUC drops > 0.05)
g₃₀     : MNAR–MCAR gap (mean AUC diff between mechanisms at 50% missing)
g₃₁     : Best method relative advantage (max_AUC - mean_AUC at clean)

V2 dimensions d₁–d₁₀ (method-agnostic landscape descriptors)
------------------------------------------------------------
d₁  : baseline_composite_dispersion — std of composite(AUC,Brier) at baseline/MCAR
d₂  : stress_composite_dispersion   — std of composite(AUC,Brier) at stress conditions
d₃  : mean_auc_degradation          — mean slope of AUC vs miss_rate (all methods)
d₃b : mean_brier_degradation        — mean slope of Brier vs miss_rate (all methods)
d₄  : mnar_mcar_gap                 — mean(AUC_MNAR - AUC_MCAR) at miss≈0.3
d₅  : winner_stability              — fraction of grid cells where baseline winner wins
d₆  : winner_diversity              — fraction of methods that win at least one cell
d₇  : label_efficiency_spread       — std of label-rate slopes across methods
d₈  : pareto_frontier_size          — fraction of methods on AUC-vs-runtime Pareto front
d₉  : calibration_discordance       — 1 - |spearmanr(AUC, -Brier)| at eval condition
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional

import numpy as np

if TYPE_CHECKING:
    from sweep.engine import SweepResult

# ── V1: per-method metadata (kept for compute_dynamic_v1) ─────────────────────

# Methods included in v1 dynamic fingerprint.
DYNAMIC_FP_METHODS = [
    "mean_lr", "mice_xgb", "grape", "graphsgan",
    "missing_gct", "ch4_ch3", "ch3_ch4",
]

# Method ordering for v1 fingerprint dimensions (11 methods).
_METHOD_ORDER = [
    "mean_lr", "mice_xgb", "grape", "graphsgan",
    "missing_gct", "ch4_ch3", "ch3_ch4",
    "gin", "gcnii", "appnp", "h2gcn",
]

# V1 dim names (private — used by DynamicFingerprint dataclass only)
_DYNAMIC_DIM_NAMES_V1: List[str] = [
    *[f"mcar_slope_{m}" for m in _METHOD_ORDER],   # g1-g11
    *[f"mnar_slope_{m}" for m in _METHOD_ORDER],   # g12-g22
    "label_slope_0.05", "label_slope_0.10",
    "label_slope_0.20", "label_slope_0.40", "label_slope_mean",  # g23-g27
    "mcar_breakpoint", "mnar_breakpoint",           # g28-g29
    "mnar_mcar_gap", "best_method_advantage",       # g30-g31
]

# ── V2: 10-dim method-agnostic landscape descriptor names (public export) ─────

DYNAMIC_DIM_NAMES: List[str] = [
    "baseline_composite_dispersion",    # d1
    "stress_composite_dispersion",      # d2
    "mean_auc_degradation",             # d3
    "mean_brier_degradation",           # d3b
    "mnar_mcar_gap",                    # d4
    "winner_stability",                 # d5
    "winner_diversity",                 # d6
    "label_efficiency_spread",          # d7
    "pareto_frontier_size",             # d8
    "calibration_discordance",          # d9
]


# ── DynamicFingerprint dataclass (v1, legacy) ─────────────────────────────────

@dataclass
class DynamicFingerprint:
    """31-dimensional dynamic fingerprint (v1, legacy)."""

    values: np.ndarray  # shape (31,)

    @property
    def dim_names(self) -> List[str]:
        return _DYNAMIC_DIM_NAMES_V1

    def __repr__(self) -> str:
        return (f"DynamicFingerprint(shape={self.values.shape}, "
                f"mean={self.values.mean():.3f})")

    def __len__(self) -> int:
        return 31


# ── V2 helpers: Brier lookup and composite score ──────────────────────────────

def brier_at(
    method: str,
    mr: float,
    lr: float,
    mech: str,
    sweep_result: "SweepResult",
) -> Optional[float]:
    """Return Brier score for a method at the nearest grid point, or None.

    Returns None if the sweep result has no brier_mean data.
    """
    if not hasattr(sweep_result, "brier_mean") or not sweep_result.brier_mean:
        return None
    best_key, best_dist = None, float("inf")
    for k in sweep_result.brier_mean:
        if k[0] != method or k[3] != mech:
            continue
        dist = abs(k[1] - mr) + abs(k[2] - lr)
        if dist < best_dist:
            best_dist, best_key = dist, k
    return sweep_result.brier_mean[best_key] if best_key else None


def _composite_score(
    auc: float,
    brier: Optional[float],
    weight_auc: float = 0.5,
    weight_cal: float = 0.5,
) -> float:
    """Composite score: weighted combination of discrimination and calibration.

    If brier is None, falls back to AUC alone (weight_auc=1.0).
    """
    if brier is None:
        return auc
    return weight_auc * auc + weight_cal * (1.0 - brier)


# ── V2: compute_dynamic — 10-dim landscape descriptors (main public API) ──────

def compute_dynamic(sweep_result: "SweepResult") -> np.ndarray:
    """Compute 10-dim method-agnostic landscape descriptor from sweep results.

    Each dimension describes the shape of the performance landscape, not the
    behaviour of any specific method. Adding or removing methods changes the
    inputs to the statistics but not the output dimensionality.

    Parameters
    ----------
    sweep_result : SweepResult
        Contains:
          auc_mean: dict[(method, miss_rate, label_rate, mechanism)] → float
          brier_mean: dict[(method, ...)] → float  (optional, graceful fallback)
          runtime_mean: dict[(method, ...)] → float  (optional)

    Returns
    -------
    np.ndarray of shape (10,)
    """
    auc_mean = sweep_result.auc_mean

    # Extract methods (fallback when sweep_result.methods not available)
    if hasattr(sweep_result, "methods") and sweep_result.methods:
        methods = list(sweep_result.methods)
    else:
        methods = sorted(set(k[0] for k in auc_mean))

    if not methods:
        return np.full(10, 0.5, dtype=np.float64)

    # ── Grid axes ──────────────────────────────────────────────────────────────
    miss_rates = sorted(set(k[1] for k in auc_mean))
    label_rates = sorted(set(k[2] for k in auc_mean))
    mechanisms  = sorted(set(k[3] for k in auc_mean))

    # ── Helper: nearest-grid AUC lookup (float-safe) ──────────────────────────
    def auc_at(method: str, mr: float, lr: float, mech: str) -> float:
        best_key, best_dist = None, float("inf")
        for k in auc_mean:
            if k[0] != method or k[3] != mech:
                continue
            dist = abs(k[1] - mr) + abs(k[2] - lr)
            if dist < best_dist:
                best_dist, best_key = dist, k
        return auc_mean[best_key] if best_key else 0.5

    def all_aucs_at(mr: float, lr: float, mech: str) -> List[float]:
        return [auc_at(m, mr, lr, mech) for m in methods]

    # ── d1: baseline composite dispersion ────────────────────────────────────
    # Std of composite(AUC, Brier) across methods at clean/MCAR conditions.
    min_mr = min(miss_rates)
    max_lr = max(label_rates)
    baseline_composites = [
        _composite_score(
            auc_at(m, min_mr, max_lr, "MCAR"),
            brier_at(m, min_mr, max_lr, "MCAR", sweep_result),
        )
        for m in methods
    ]
    baseline_aucs = [auc_at(m, min_mr, max_lr, "MCAR") for m in methods]
    d1 = float(np.std(baseline_composites))

    # ── d2: stress composite dispersion ──────────────────────────────────────
    # Std of composite(AUC, Brier) across methods at stress conditions.
    stress_mr = min((r for r in miss_rates if r >= 0.3), default=max(miss_rates))
    stress_lr = max((r for r in label_rates if r <= 0.2), default=min(label_rates))
    stress_composites = [
        _composite_score(
            auc_at(m, stress_mr, stress_lr, "MCAR"),
            brier_at(m, stress_mr, stress_lr, "MCAR", sweep_result),
        )
        for m in methods
    ]
    d2 = float(np.std(stress_composites))

    # ── d3: mean AUC degradation (SARA EMD) ──────────────────────────────────
    # sign(Δmedian)*(1-p)*EMD between low-miss and high-miss AUC distributions,
    # averaged across methods and label rates (MCAR only).
    ref_lr = max((r for r in label_rates if r <= 0.2), default=label_rates[len(label_rates) // 2])
    auc_raw = getattr(sweep_result, "auc_raw", {})
    mr_lo = min(miss_rates)
    mr_hi = max(miss_rates)
    d3_scores = []
    for m in methods:
        for lr in label_rates:
            key_lo = (m, mr_lo, lr, "MCAR")
            key_hi = (m, mr_hi, lr, "MCAR")
            if key_lo in auc_raw and key_hi in auc_raw:
                a_lo = np.array(auc_raw[key_lo], dtype=float)
                a_hi = np.array(auc_raw[key_hi], dtype=float)
                if len(a_lo) >= 2 and len(a_hi) >= 2:
                    d3_scores.append(_emd_score(a_lo, a_hi))
    d3 = float(np.mean(d3_scores)) if d3_scores else 0.0

    # ── d3b: mean Brier degradation (SARA EMD) ────────────────────────────────
    # sign(Δmedian)*(1-p)*EMD between low-miss and high-miss Brier distributions.
    # Falls back to 0.0 if brier_raw unavailable or insufficient samples.
    brier_raw = getattr(sweep_result, "brier_raw", {})
    d3b_scores = []
    for m in methods:
        for lr in label_rates:
            key_lo = (m, mr_lo, lr, "MCAR")
            key_hi = (m, mr_hi, lr, "MCAR")
            if key_lo in brier_raw and key_hi in brier_raw:
                b_lo = np.array(brier_raw[key_lo], dtype=float)
                b_hi = np.array(brier_raw[key_hi], dtype=float)
                if len(b_lo) >= 2 and len(b_hi) >= 2:
                    d3b_scores.append(_emd_score(b_lo, b_hi))
    d3b = float(np.mean(d3b_scores)) if d3b_scores else 0.0

    # ── d4: MNAR-MCAR gap (SARA EMD) ──────────────────────────────────────────
    # sign(Δmedian)*(1-p)*EMD between MCAR and MNAR AUC distributions at miss≈0.3.
    eval_mr = min((r for r in miss_rates if r >= 0.3), default=miss_rates[len(miss_rates) // 2])
    if "MNAR" in mechanisms and "MCAR" in mechanisms:
        d4_scores = []
        for m in methods:
            for lr in label_rates:
                key_mcar = (m, eval_mr, lr, "MCAR")
                key_mnar = (m, eval_mr, lr, "MNAR")
                if key_mcar in auc_raw and key_mnar in auc_raw:
                    a_mcar = np.array(auc_raw[key_mcar], dtype=float)
                    a_mnar = np.array(auc_raw[key_mnar], dtype=float)
                    if len(a_mcar) >= 2 and len(a_mnar) >= 2:
                        d4_scores.append(_emd_score(a_mcar, a_mnar))
        d4 = float(np.mean(d4_scores)) if d4_scores else 0.0
    else:
        d4 = 0.0

    # ── d5: winner stability ──────────────────────────────────────────────────
    # Fraction of grid cells where the baseline winner remains optimal.
    baseline_winner = int(np.argmax(baseline_aucs))
    n_cells = 0
    n_stable = 0
    for mr in miss_rates:
        for lr in label_rates:
            for mech in mechanisms:
                cell_aucs = all_aucs_at(mr, lr, mech)
                n_cells += 1
                if int(np.argmax(cell_aucs)) == baseline_winner:
                    n_stable += 1
    d5 = n_stable / max(n_cells, 1)

    # ── d6: winner diversity ──────────────────────────────────────────────────
    # Fraction of distinct methods that win at least one grid cell.
    winners: set = set()
    for mr in miss_rates:
        for lr in label_rates:
            for mech in mechanisms:
                cell_aucs = all_aucs_at(mr, lr, mech)
                winners.add(int(np.argmax(cell_aucs)))
    d6 = len(winners) / max(len(methods), 1)

    # ── d7: label efficiency spread ───────────────────────────────────────────
    # Std of label-rate slopes AUC ~ β₁·label_rate across methods.
    label_slopes = []
    for m in methods:
        aucs_by_lr = [auc_at(m, eval_mr, lr, "MCAR") for lr in label_rates]
        if len(label_rates) >= 2:
            label_slopes.append(float(np.polyfit(label_rates, aucs_by_lr, 1)[0]))
    d7 = float(np.std(label_slopes)) if label_slopes else 0.0

    # ── d8: Pareto frontier size ──────────────────────────────────────────────
    # Fraction of methods on the AUC-vs-runtime Pareto front.
    if hasattr(sweep_result, "runtime_mean") and sweep_result.runtime_mean:
        mean_aucs, mean_times = [], []
        for m in methods:
            m_aucs  = [v for k, v in auc_mean.items() if k[0] == m]
            m_times = [v for k, v in sweep_result.runtime_mean.items() if k[0] == m]
            if m_aucs and m_times:
                mean_aucs.append(float(np.mean(m_aucs)))
                mean_times.append(float(np.mean(m_times)))

        if len(mean_aucs) >= 2:
            d8 = _count_pareto(mean_aucs, mean_times) / max(len(methods), 1)
        else:
            d8 = 1.0 / max(len(methods), 1)
    else:
        d8 = 0.5  # neutral fallback when runtime data unavailable

    # ── d9: calibration discordance ───────────────────────────────────────────
    # 1 - |spearmanr(AUC, -Brier)| at eval_mr=0.3, ref_lr=0.2, MCAR.
    # If AUC and Brier rank the same methods identically, d9 → 0 (concordant).
    # If rankings disagree, d9 → 1 (discordant → calibration matters more).
    eval_aucs = [auc_at(m, eval_mr, ref_lr, "MCAR") for m in methods]
    eval_briers = [brier_at(m, eval_mr, ref_lr, "MCAR", sweep_result) for m in methods]
    valid_pairs_d9 = [
        (a, b) for a, b in zip(eval_aucs, eval_briers) if b is not None
    ]
    if len(valid_pairs_d9) >= 3:
        from scipy.stats import spearmanr as _spearmanr
        vaucs, vbriers = zip(*valid_pairs_d9)
        try:
            rho, _ = _spearmanr(vaucs, [-b for b in vbriers])
            d9 = float(1.0 - abs(rho))
        except Exception:
            d9 = 0.0
    else:
        d9 = 0.0

    return np.array([d1, d2, d3, d3b, d4, d5, d6, d7, d8, d9], dtype=np.float64)


def _count_pareto(aucs: List[float], times: List[float]) -> int:
    """Count points on Pareto front (maximise AUC, minimise time)."""
    n = len(aucs)
    is_pareto = [True] * n
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            # j dominates i: at least as good in both, strictly better in one
            if aucs[j] >= aucs[i] and times[j] <= times[i]:
                if aucs[j] > aucs[i] or times[j] < times[i]:
                    is_pareto[i] = False
                    break
    return sum(is_pareto)


# ── V1: compute_dynamic_v1 — 31-dim per-method slopes (legacy) ────────────────

def compute_dynamic_v1(sweep_result: "SweepResult") -> np.ndarray:
    """Compute 31-dim dynamic fingerprint (v1, legacy). Kept for A/B comparison.

    Parameters
    ----------
    sweep_result : SweepResult
        Contains auc_mean and auc_raw dicts.

    Returns
    -------
    np.ndarray, shape (31,)
    """
    g = np.zeros(31, dtype=np.float32)

    auc_surface = sweep_result.auc_mean  # dict[(method, mr, lr, mech)] → float
    auc_raw = sweep_result.auc_raw       # dict[(method, mr, lr, mech)] → List[float]

    # Get grid axes
    methods    = sorted(set(k[0] for k in auc_surface.keys()))
    miss_rates = sorted(set(k[1] for k in auc_surface.keys()))
    label_rates = sorted(set(k[2] for k in auc_surface.keys()))

    # g₁–g₁₁: MCAR degradation scores (11 methods)
    for idx, method in enumerate(_METHOD_ORDER):
        if idx >= 11:
            break
        g[idx] = _degradation_score(
            auc_raw, method, miss_rates, label_rates, mechanism="MCAR"
        )

    # g₁₂–g₂₂: MNAR degradation scores (11 methods)
    for idx, method in enumerate(_METHOD_ORDER):
        if idx >= 11:
            break
        g[11 + idx] = _degradation_score(
            auc_raw, method, miss_rates, label_rates, mechanism="MNAR"
        )

    # g₂₃–g₂₇: label efficiency scores at representative miss rates
    representative_miss = [0.0, 0.1, 0.2, 0.3, 0.5]
    for idx, target_mr in enumerate(representative_miss):
        actual_mr = _nearest(miss_rates, target_mr)
        g[22 + idx] = _label_efficiency_score(
            auc_raw, methods, actual_mr, label_rates
        )

    # g₂₈–g₂₉: break-points (miss_rate where AUC drops > 0.05)
    best_method = _find_best_method(auc_surface, methods, label_rates)
    g[27] = _find_breakpoint(auc_surface, best_method, miss_rates, label_rates, "MCAR")
    g[28] = _find_breakpoint(auc_surface, best_method, miss_rates, label_rates, "MNAR")

    # g₃₀: MNAR–MCAR gap at 50% missing
    g[29] = _compute_mechanism_gap(auc_surface, methods, miss_rates, label_rates, 0.5)

    # g₃₁: best method relative advantage at clean (0% missing)
    g[30] = _compute_best_method_advantage(auc_surface, methods, miss_rates, label_rates)

    return np.clip(g, -1.0, 1.0).astype(np.float32)


# ── V1 helpers ────────────────────────────────────────────────────────────────

def _emd_score(a: np.ndarray, b: np.ndarray) -> float:
    """sign(Δmedian) × (1−p) × EMD between two AUC sample arrays."""
    from scipy.stats import mannwhitneyu, wasserstein_distance

    if len(a) == 0 or len(b) == 0:
        return 0.0

    delta_median = float(np.median(b) - np.median(a))
    sign = np.sign(delta_median) if delta_median != 0.0 else 0.0
    emd = float(wasserstein_distance(a, b))

    if len(a) >= 4 and len(b) >= 4:
        try:
            _, p = mannwhitneyu(a, b, alternative="two-sided")
            weight = max(0.0, 1.0 - float(p))
        except Exception:
            weight = 1.0
    else:
        weight = 1.0

    return float(np.clip(sign * weight * emd, -1.0, 1.0))


def _degradation_score(
    auc_raw: Dict,
    method: str,
    miss_rates: List[float],
    label_rates: List[float],
    mechanism: str,
) -> float:
    """sign(Δmedian) × (1−p) × EMD: highest vs lowest miss_rate, per label_rate then averaged."""
    if len(miss_rates) < 2:
        return 0.0
    mr_lo = min(miss_rates)
    mr_hi = max(miss_rates)

    scores = []
    for lr in label_rates:
        key_lo = (method, mr_lo, lr, mechanism)
        key_hi = (method, mr_hi, lr, mechanism)
        if key_lo not in auc_raw or key_hi not in auc_raw:
            continue
        a_lo = np.array(auc_raw[key_lo], dtype=float)
        a_hi = np.array(auc_raw[key_hi], dtype=float)
        scores.append(_emd_score(a_lo, a_hi))

    return float(np.clip(np.mean(scores), -1.0, 1.0)) if scores else 0.0


def _label_efficiency_score(
    auc_raw: Dict,
    methods: List[str],
    miss_rate: float,
    label_rates: List[float],
) -> float:
    """sign(Δmedian) × (1−p) × EMD: highest vs lowest label_rate, averaged over methods."""
    if len(label_rates) < 2:
        return 0.0
    lr_lo = min(label_rates)
    lr_hi = max(label_rates)

    scores = []
    for method in methods:
        for mech in ("MCAR", "MNAR"):
            key_lo = (method, miss_rate, lr_lo, mech)
            key_hi = (method, miss_rate, lr_hi, mech)
            if key_lo not in auc_raw or key_hi not in auc_raw:
                continue
            a_lo = np.array(auc_raw[key_lo], dtype=float)
            a_hi = np.array(auc_raw[key_hi], dtype=float)
            scores.append(_emd_score(a_lo, a_hi))
            break  # use first available mechanism

    return float(np.clip(np.mean(scores), -1.0, 1.0)) if scores else 0.0


def _find_breakpoint(
    auc_surface: Dict,
    method: str,
    miss_rates: List[float],
    label_rates: List[float],
    mechanism: str,
) -> float:
    """Find miss_rate where AUC first drops > 0.05 below baseline."""
    aucs = {}
    for mr in miss_rates:
        vals = [auc_surface[(method, mr, lr, mechanism)]
                for lr in label_rates
                if (method, mr, lr, mechanism) in auc_surface]
        if vals:
            aucs[mr] = np.mean(vals)

    if not aucs:
        return 0.5

    sorted_mrs = sorted(aucs.keys())
    baseline = aucs.get(0.0, aucs[sorted_mrs[0]])
    for mr in sorted_mrs:
        if aucs[mr] < baseline - 0.05:
            return float(mr)
    return 1.0


def _find_best_method(
    auc_surface: Dict,
    methods: List[str],
    label_rates: List[float],
) -> str:
    """Find method with highest mean AUC at clean conditions."""
    best_auc = -1.0
    best_method = methods[0] if methods else "mean_lr"
    for method in methods:
        vals = [auc_surface[k] for k in auc_surface
                if k[0] == method and k[1] == 0.0]
        if vals:
            mean_auc = np.mean(vals)
            if mean_auc > best_auc:
                best_auc = mean_auc
                best_method = method
    return best_method


def _compute_mechanism_gap(
    auc_surface: Dict,
    methods: List[str],
    miss_rates: List[float],
    label_rates: List[float],
    target_mr: float,
) -> float:
    """MNAR AUC - MCAR AUC at target missing rate, averaged over methods."""
    mr = _nearest(miss_rates, target_mr)
    gaps = []
    for method in methods:
        mcar_vals = [auc_surface[(method, mr, lr, "MCAR")]
                     for lr in label_rates
                     if (method, mr, lr, "MCAR") in auc_surface]
        mnar_vals = [auc_surface[(method, mr, lr, "MNAR")]
                     for lr in label_rates
                     if (method, mr, lr, "MNAR") in auc_surface]
        if mcar_vals and mnar_vals:
            gaps.append(np.mean(mcar_vals) - np.mean(mnar_vals))
    return float(np.clip(np.mean(gaps), -1.0, 1.0)) if gaps else 0.0


def _compute_best_method_advantage(
    auc_surface: Dict,
    methods: List[str],
    miss_rates: List[float],
    label_rates: List[float],
) -> float:
    """Best method AUC - mean AUC at clean conditions."""
    mr = _nearest(miss_rates, 0.0)
    aucs = []
    for method in methods:
        vals = [auc_surface[(method, mr, lr, "MCAR")]
                for lr in label_rates
                if (method, mr, lr, "MCAR") in auc_surface]
        if vals:
            aucs.append(np.mean(vals))
    if not aucs:
        return 0.0
    return float(np.clip(max(aucs) - np.mean(aucs), 0.0, 1.0))


def _nearest(values: List[float], target: float) -> float:
    """Return the value in list closest to target."""
    if not values:
        return target
    return min(values, key=lambda v: abs(v - target))
