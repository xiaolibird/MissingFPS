"""Calibration and Decision Curve Analysis utilities.

Inspired by Chi 2019 (doi:10.1016/j.jbi.2019.103117) which showed that
semi-supervised learning on the SAHZU colorectal cancer cohort achieves
better calibration than supervised baselines.

Functions:
    calibration_metrics: ECE, MCE, Brier score, calibration slope/intercept
    decision_curve_analysis: Net benefit at threshold range
    plot_calibration: Calibration curve with perfect-calibration diagonal
    plot_dca: Decision curve (model vs treat-all vs treat-none)
"""

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss


def calibration_metrics(y_true, y_prob, n_bins=10):
    """Compute calibration metrics.

    Args:
        y_true: Binary ground truth labels (0/1).
        y_prob: Predicted probabilities for the positive class.
        n_bins: Number of bins for calibration curve.

    Returns:
        dict with keys:
            ece: Expected Calibration Error (weighted mean bin error)
            mce: Maximum Calibration Error (worst bin)
            brier: Brier Score
            intercept: Calibration intercept (logistic recalibration)
            slope: Calibration slope
            fraction_of_positives: Per-bin observed positive fraction
            mean_predicted_value: Per-bin mean predicted probability
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)

    # Calibration curve (sklearn)
    fraction_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")

    # ECE and MCE: bin-weighted calibration error
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_counts = np.histogram(y_prob, bins=bin_edges)[0]
    # Only use bins that have samples (same bins as calibration_curve)
    nonempty = bin_counts > 0
    bin_counts_nonempty = bin_counts[nonempty]

    # Align bin counts with fraction_pos (calibration_curve may skip empty bins)
    if len(bin_counts_nonempty) != len(fraction_pos):
        # Fallback: compute ECE from available bins with equal weight
        abs_errors = np.abs(fraction_pos - mean_pred)
        ece = float(np.mean(abs_errors))
        mce = float(np.max(abs_errors))
    else:
        abs_errors = np.abs(fraction_pos - mean_pred)
        total = bin_counts_nonempty.sum()
        ece = float(np.sum(abs_errors * bin_counts_nonempty) / total)
        mce = float(np.max(abs_errors))

    # Brier score
    brier = float(brier_score_loss(y_true, y_prob))

    # Calibration slope and intercept via logistic recalibration
    # (Platt scaling: fit logistic regression of y_true on logit(y_prob))
    y_prob_clipped = np.clip(y_prob, 1e-8, 1 - 1e-8)
    logit_prob = np.log(y_prob_clipped / (1 - y_prob_clipped)).reshape(-1, 1)
    try:
        lr = LogisticRegression(solver="lbfgs", max_iter=1000)
        lr.fit(logit_prob, y_true)
        slope = float(lr.coef_[0, 0])
        intercept = float(lr.intercept_[0])
    except Exception:
        slope = np.nan
        intercept = np.nan

    return {
        "ece": ece,
        "mce": mce,
        "brier": brier,
        "intercept": intercept,
        "slope": slope,
        "fraction_of_positives": fraction_pos,
        "mean_predicted_value": mean_pred,
    }


def decision_curve_analysis(y_true, y_prob, thresholds=None):
    """Decision Curve Analysis (Vickers & Elkin, 2006).

    Computes net benefit for the model, treat-all, and treat-none strategies
    across a range of threshold probabilities.

    Args:
        y_true: Binary ground truth labels (0/1).
        y_prob: Predicted probabilities for the positive class.
        thresholds: Array of threshold probabilities. Default: 0.01 to 0.99.

    Returns:
        dict with keys:
            thresholds: array of threshold values
            net_benefit_model: net benefit of the model at each threshold
            net_benefit_all: net benefit of treat-all strategy
            net_benefit_none: net benefit of treat-none (always 0)
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    prevalence = y_true.mean()

    if thresholds is None:
        thresholds = np.arange(0.01, 1.00, 0.01)
    thresholds = np.asarray(thresholds)

    net_benefit_model = np.zeros_like(thresholds, dtype=float)
    net_benefit_all = np.zeros_like(thresholds, dtype=float)

    for i, pt in enumerate(thresholds):
        # Model: predict positive if y_prob >= pt
        pred_pos = y_prob >= pt
        tp = np.sum(pred_pos & (y_true == 1))
        fp = np.sum(pred_pos & (y_true == 0))

        # Net benefit = TP/n - FP/n * (pt / (1 - pt))
        weight = pt / (1 - pt)
        net_benefit_model[i] = tp / n - fp / n * weight

        # Treat all: everyone is predicted positive
        net_benefit_all[i] = prevalence - (1 - prevalence) * weight

    return {
        "thresholds": thresholds,
        "net_benefit_model": net_benefit_model,
        "net_benefit_all": net_benefit_all,
        "net_benefit_none": np.zeros_like(thresholds),
    }


def plot_calibration(y_true, y_prob, ax=None, label="Model", n_bins=10):
    """Plot calibration curve with perfect-calibration diagonal.

    Args:
        y_true: Binary ground truth labels.
        y_prob: Predicted probabilities.
        ax: matplotlib Axes. If None, creates new figure.
        label: Legend label for the model curve.
        n_bins: Number of calibration bins.

    Returns:
        ax: matplotlib Axes
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))

    cal = calibration_metrics(y_true, y_prob, n_bins=n_bins)

    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect calibration")
    ax.plot(
        cal["mean_predicted_value"],
        cal["fraction_of_positives"],
        "s-",
        linewidth=2,
        label=f'{label} (ECE={cal["ece"]:.3f})',
    )
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Calibration Curve")
    ax.legend(loc="lower right")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal")

    return ax


def plot_dca(y_true, y_prob, ax=None, label="Model", thresholds=None):
    """Plot Decision Curve Analysis.

    Args:
        y_true: Binary ground truth labels.
        y_prob: Predicted probabilities.
        ax: matplotlib Axes. If None, creates new figure.
        label: Legend label for the model curve.
        thresholds: Array of threshold probabilities.

    Returns:
        ax: matplotlib Axes
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))

    dca = decision_curve_analysis(y_true, y_prob, thresholds=thresholds)

    # Determine y-axis range: show full useful range
    prevalence = np.mean(y_true)
    y_upper = max(prevalence * 1.3, 0.1)
    # Auto y_lower: show down to where curves are still informative
    # Use the 5th percentile of model net benefit (ignore extreme dips)
    nb_model_arr = dca["net_benefit_model"]
    y_lower = min(
        -0.1,
        (
            np.percentile(nb_model_arr[nb_model_arr < 0], 10) * 0.8
            if np.any(nb_model_arr < 0)
            else -0.1
        ),
    )
    y_lower = max(y_lower, -0.5)  # never go below -0.5

    # Clip curves to y_lower so they don't disappear
    nb_model = np.clip(nb_model_arr, y_lower, None)
    nb_all = np.clip(dca["net_benefit_all"], y_lower, None)

    ax.plot(dca["thresholds"], nb_model, linewidth=2, label=label)
    ax.plot(dca["thresholds"], nb_all, "k--", linewidth=1, alpha=0.7, label="Treat All")
    ax.plot(
        dca["thresholds"], dca["net_benefit_none"], "k:", linewidth=1, alpha=0.5, label="Treat None"
    )

    ax.set_xlabel("Threshold Probability")
    ax.set_ylabel("Net Benefit")
    ax.set_title("Decision Curve Analysis")
    ax.legend(loc="upper right")
    ax.set_xlim(0, 1)
    ax.set_ylim(y_lower * 1.05, y_upper)

    return ax
