"""Fraud‑detection metrics and plotting utilities.

Provides convenience wrappers around scikit‑learn metrics that are
tailored to the binary *illicit / licit* classification task on the
Elliptic dataset, plus Matplotlib helpers for PR curves, ROC curves,
and confusion matrices.

Typical usage::

    from nexusguard.utils.metrics import compute_all_metrics, plot_precision_recall_curve

    results = compute_all_metrics(y_true, y_pred_proba)
    plot_precision_recall_curve(y_true, y_pred_proba, 'GAT‑v1', save_path='pr.png')
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Aggregate metrics
# ---------------------------------------------------------------------------


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute the standard suite of fraud‑detection metrics.

    Args:
        y_true: Ground‑truth binary labels (``1`` = illicit,
            ``0`` = licit).
        y_pred_proba: Predicted probability of the *illicit* class.
        threshold: Decision threshold for hard predictions.

    Returns:
        Dictionary with keys:

        * ``auc_roc``
        * ``auc_pr`` (average precision)
        * ``f1_illicit``
        * ``precision_illicit``
        * ``recall_illicit``
        * ``accuracy``

    Raises:
        ValueError: If *y_true* contains values other than 0 and 1,
            or if arrays have mismatched lengths.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred_proba = np.asarray(y_pred_proba, dtype=np.float64)

    if y_true.shape[0] != y_pred_proba.shape[0]:
        raise ValueError(
            f"Length mismatch: y_true has {y_true.shape[0]} elements, "
            f"y_pred_proba has {y_pred_proba.shape[0]}."
        )

    unique_labels = set(np.unique(y_true))
    if not unique_labels.issubset({0, 1}):
        raise ValueError(
            f"y_true must contain only 0 and 1 but found: {unique_labels}"
        )

    y_pred = (y_pred_proba >= threshold).astype(np.int64)

    # Probability‑based metrics require both classes present
    if len(unique_labels) < 2:
        logger.warning("ROC‑AUC and AP undefined (only one class present). Setting to 0.0.")
        auc_roc = 0.0
        auc_pr = 0.0
    else:
        auc_roc = float(roc_auc_score(y_true, y_pred_proba))
        auc_pr = float(average_precision_score(y_true, y_pred_proba))

    metrics: Dict[str, float] = {
        "auc_roc": auc_roc,
        "auc_pr": auc_pr,
        "f1_illicit": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "precision_illicit": float(
            precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "recall_illicit": float(
            recall_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "accuracy": float((y_pred == y_true).mean()),
    }

    logger.info(
        "Metrics — AUC‑ROC: %.4f  AP: %.4f  F1: %.4f  P: %.4f  R: %.4f",
        metrics["auc_roc"],
        metrics["auc_pr"],
        metrics["f1_illicit"],
        metrics["precision_illicit"],
        metrics["recall_illicit"],
    )
    return metrics


def find_optimal_threshold(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    metric: str = "f1",
) -> Tuple[float, float]:
    """Find the classification threshold that maximises F1.

    Sweeps the thresholds returned by the precision‑recall curve and
    picks the one yielding the highest F1 score.

    Args:
        y_true: Ground‑truth binary labels.
        y_pred_proba: Predicted probability of the *illicit* class.
        metric: Currently only ``'f1'`` is supported.

    Returns:
        A ``(best_threshold, best_f1)`` tuple.
    """
    precisions, recalls, thresholds = precision_recall_curve(
        y_true, y_pred_proba,
    )
    # precision_recall_curve returns one more precision/recall than
    # thresholds; drop the last entry.
    precisions = precisions[:-1]
    recalls = recalls[:-1]

    f1_scores = 2 * precisions * recalls / (precisions + recalls + 1e-8)
    best_idx = int(np.argmax(f1_scores))

    best_thresh = float(thresholds[best_idx])
    best_f1 = float(f1_scores[best_idx])

    logger.info(
        "Optimal threshold search — best_threshold=%.4f  best_F1=%.4f",
        best_thresh,
        best_f1,
    )
    return best_thresh, best_f1


def compute_alert_triage_metrics(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    k_list: Tuple[int, ...] = (50, 100, 250, 500),
) -> Dict[str, Dict[str, float]]:
    """Evaluate ranking quality under a fixed analyst alert-review budget.

    Returns ``Precision@K`` and ``Recall@K`` for each budget ``K`` in ``k_list``.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred_proba = np.asarray(y_pred_proba, dtype=np.float64)
    order = np.argsort(y_pred_proba)[::-1]
    total_pos = int((y_true == 1).sum())

    results: Dict[str, Dict[str, float]] = {}
    for k in k_list:
        k_eff = min(int(k), len(y_true))
        if k_eff == 0:
            continue
        top_y = y_true[order[:k_eff]]
        tp = int((top_y == 1).sum())
        results[f"top_{k}"] = {
            "k": float(k_eff),
            "true_positives": float(tp),
            "precision_at_k": float(tp / k_eff),
            "recall_at_k": float(tp / total_pos) if total_pos > 0 else 0.0,
        }
    return results


def compute_cost_analysis(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    threshold: float = 0.5,
    fn_cost: float = 10.0,
    fp_cost: float = 1.0,
) -> Dict[str, float]:
    """Compute operational AML cost comparing missed fraud (FN) vs false alarms (FP)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = (np.asarray(y_pred_proba, dtype=np.float64) >= threshold).astype(np.int64)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())

    total_cost = fp * fp_cost + fn * fn_cost
    baseline_no_alert_cost = (tp + fn) * fn_cost
    savings = baseline_no_alert_cost - total_cost

    return {
        "threshold": float(threshold),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
        "total_cost": float(total_cost),
        "no_model_cost": float(baseline_no_alert_cost),
        "cost_savings": float(savings),
    }


# ---------------------------------------------------------------------------
# Precision‑Recall curve
# ---------------------------------------------------------------------------


def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    model_name: str,
    save_path: Optional[str] = None,
) -> None:
    """Plot (and optionally save) a Precision‑Recall curve.

    Args:
        y_true: Ground‑truth binary labels.
        y_pred_proba: Predicted probability of illicit class.
        model_name: Label for the legend.
        save_path: If provided, save figure to this path.
    """
    precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
    ap = average_precision_score(y_true, y_pred_proba)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall, precision, lw=2, label=f"{model_name} (AP = {ap:.4f})")
    ax.set_xlabel("Recall (Illicit)", fontsize=12)
    ax.set_ylabel("Precision (Illicit)", fontsize=12)
    ax.set_title("Precision‑Recall Curve", fontsize=14)
    ax.legend(loc="upper right", fontsize=11)
    ax.set_xlim([0.0, 1.05])
    ax.set_ylim([0.0, 1.05])
    ax.grid(alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("PR curve saved to %s", save_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# ROC curve
# ---------------------------------------------------------------------------


def plot_roc_curve(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    model_name: str,
    save_path: Optional[str] = None,
) -> None:
    """Plot (and optionally save) an ROC curve.

    Args:
        y_true: Ground‑truth binary labels.
        y_pred_proba: Predicted probability of illicit class.
        model_name: Label for the legend.
        save_path: If provided, save figure to this path.
    """
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    auc = roc_auc_score(y_true, y_pred_proba)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, lw=2, label=f"{model_name} (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curve", fontsize=14)
    ax.legend(loc="lower right", fontsize=11)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.grid(alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("ROC curve saved to %s", save_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    save_path: Optional[str] = None,
) -> None:
    """Plot a confusion‑matrix heatmap.

    Args:
        y_true: Ground‑truth binary labels.
        y_pred: Hard predicted labels.
        model_name: Title suffix for the plot.
        save_path: If provided, save figure to this path.
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    tick_labels = ["Licit (0)", "Illicit (1)"]
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=tick_labels,
        yticklabels=tick_labels,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=f"Confusion Matrix — {model_name}",
    )

    # Annotate cells
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=14,
            )

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Confusion matrix saved to %s", save_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Multi‑model comparison
# ---------------------------------------------------------------------------


def compare_models(
    results: Dict[str, Dict[str, float]],
    save_path: Optional[str] = None,
) -> pd.DataFrame:
    """Create a comparison DataFrame from multiple model results.

    Args:
        results: ``{model_name: metrics_dict}`` where each
            *metrics_dict* follows the schema returned by
            :func:`compute_all_metrics`.
        save_path: If provided, save the table as CSV.

    Returns:
        A :class:`pandas.DataFrame` sorted by ``f1_illicit`` descending.
    """
    df = pd.DataFrame.from_dict(results, orient="index")
    df.index.name = "model"
    df = df.sort_values("f1_illicit", ascending=False)

    if save_path:
        df.to_csv(save_path)
        logger.info("Model comparison table saved to %s", save_path)

    return df


def plot_multi_pr_curves(
    all_results: Dict[str, Tuple[np.ndarray, np.ndarray]],
    save_path: Optional[str] = None,
) -> None:
    """Plot Precision‑Recall curves for multiple models on the same axes.

    Args:
        all_results: ``{model_name: (y_true, y_pred_proba)}``.
        save_path: If provided, save figure to this path.
    """
    fig, ax = plt.subplots(figsize=(9, 7))

    for name, (y_true, y_proba) in all_results.items():
        precision, recall, _ = precision_recall_curve(y_true, y_proba)
        ap = average_precision_score(y_true, y_proba)
        ax.plot(recall, precision, lw=2, label=f"{name} (AP = {ap:.4f})")

    ax.set_xlabel("Recall (Illicit)", fontsize=12)
    ax.set_ylabel("Precision (Illicit)", fontsize=12)
    ax.set_title("Precision‑Recall Curves — Model Comparison", fontsize=14)
    ax.legend(loc="upper right", fontsize=10)
    ax.set_xlim([0.0, 1.05])
    ax.set_ylim([0.0, 1.05])
    ax.grid(alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Multi‑model PR curves saved to %s", save_path)
    plt.close(fig)
