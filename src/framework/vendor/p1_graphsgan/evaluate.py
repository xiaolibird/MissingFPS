"""Evaluation utilities for multi-experiment runs."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    """Compute standard classification metrics.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        y_prob: Predicted probabilities (for AUC)

    Returns:
        dict with accuracy, precision, recall, f1, auc
    """
    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="binary", zero_division=0)
    recall = recall_score(y_true, y_pred, average="binary", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="binary", zero_division=0)

    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc = 0.0

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc,
    }


def summarize_experiments(results: list) -> pd.DataFrame:
    """Summarize results across multiple experiments.

    Args:
        results: list of dicts, each with 'label_rate', 'repeat', and metric keys

    Returns:
        DataFrame with one row per experiment
    """
    return pd.DataFrame(results)


def compute_summary_stats(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean/std per label rate across repeats.

    Args:
        summary_df: DataFrame from summarize_experiments

    Returns:
        DataFrame with mean, std, min, max per label_rate per metric
    """
    metric_cols = ["accuracy", "precision", "recall", "f1", "auc"]
    metric_cols = [c for c in metric_cols if c in summary_df.columns]

    stats = summary_df.groupby("label_rate")[metric_cols].agg(["mean", "std", "min", "max"])
    # Flatten multi-index columns
    stats.columns = ["_".join(col) for col in stats.columns]
    return stats.reset_index()
