#!/usr/bin/env python3
"""
===========================================================================
NexusGuard — 02 Baseline Training: MLP vs GCN on Elliptic Bitcoin Dataset
===========================================================================

Trains a feed‑forward MLP baseline (no graph structure) and a 2‑layer
Graph Convolutional Network (GCN) on the Elliptic Bitcoin fraud‑detection
dataset, then compares the two using precision‑recall metrics, confusion
matrices, ROC curves, and training‑loss curves.

Outputs
-------
  Checkpoints:
    ../checkpoints/mlp_best.pt
    ../checkpoints/gcn_best.pt

  Figures:
    ../results/figures/02_training_loss.png
    ../results/figures/02_pr_curves.png
    ../results/figures/02_confusion_matrices.png
    ../results/figures/02_roc_curves.png

  Tables:
    ../results/figures/02_model_comparison.csv

  Logs:
    ../experiments/experiment_log.csv

Usage
-----
    cd notebooks/
    python 02_baseline.py                      # default: ../data/
    python 02_baseline.py --data-dir /path/to/data

Requires the nexusguard package to be installed in editable mode
(``pip install -e .``).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import textwrap
import warnings
from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib
matplotlib.use("Agg")                       # headless — no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore", category=FutureWarning)

# ──────────────────────────────────────────────────────────────────────
# NexusGuard imports
# ──────────────────────────────────────────────────────────────────────
from nexusguard.data.loader import EllipticDataset
from nexusguard.data.preprocessing import create_temporal_masks, normalize_features
from nexusguard.models.mlp import FraudMLP
from nexusguard.models.gcn import FraudGCN
from nexusguard.models.trainer import Trainer
from nexusguard.utils.metrics import compute_all_metrics, find_optimal_threshold
from nexusguard.utils.experiment_log import ExperimentLogger
import math

# ──────────────────────────────────────────────────────────────────────
# Reproducibility
# ──────────────────────────────────────────────────────────────────────
torch.manual_seed(42)
np.random.seed(42)

# ──────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-30s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("nexusguard.02_baseline")

# ──────────────────────────────────────────────────────────────────────
# Global plot style (dark aesthetic matching 01_eda.py)
# ──────────────────────────────────────────────────────────────────────
plt.style.use("dark_background")
plt.rcParams.update({
    "figure.dpi":        150,
    "savefig.dpi":       150,
    "savefig.bbox":      "tight",
    "font.family":       "sans-serif",
    "font.size":         11,
    "axes.titlesize":    14,
    "axes.labelsize":    12,
    "axes.edgecolor":    "#555555",
    "axes.linewidth":    0.8,
    "xtick.color":       "#cccccc",
    "ytick.color":       "#cccccc",
    "text.color":        "#eeeeee",
    "legend.fontsize":   10,
    "legend.framealpha": 0.6,
    "grid.alpha":        0.25,
    "grid.color":        "#444444",
})

# Colour palette
CLR_MLP = "#3498db"    # blue
CLR_GCN = "#e67e22"    # orange
CLR_ILLICIT = "#e74c3c"
CLR_LICIT = "#2ecc71"


# ====================================================================
# HELPERS
# ====================================================================

def _print_header(title: str) -> None:
    width = 70
    print()
    print("=" * width)
    print(f"  {title}")
    print("=" * width)


def _safe_mkdir(path: Path) -> None:
    """Create directory (and parents) if it does not exist."""
    path.mkdir(parents=True, exist_ok=True)


# ====================================================================
# §1  SETUP & DATA LOADING
# ====================================================================

def load_and_prepare_data(data_dir: str) -> Tuple[Any, Any, torch.Tensor]:
    """Load the Elliptic dataset, normalise features, and create masks.

    Returns:
        (data, dataset, pos_weight)
    """
    _print_header("§1  SETUP & DATA LOADING")

    dataset = EllipticDataset(data_dir)
    data = dataset.get_full_dataset()

    print(f"  Nodes:    {data.num_nodes:,}")
    print(f"  Edges:    {data.edge_index.size(1):,}")
    print(f"  Features: {data.x.size(1)}")

    # --- Temporal masks (train / val / test) ---------------------------
    masks = create_temporal_masks(data.time_step, data.y)
    data.train_mask = masks["train_mask"]
    data.val_mask = masks["val_mask"]
    data.test_mask = masks["test_mask"]

    print(f"\n  Temporal split:")
    print(f"    Train nodes (t 1-20):  {int(data.train_mask.sum()):,}")
    print(f"    Val   nodes (t 21-25): {int(data.val_mask.sum()):,}")
    print(f"    Test  nodes (t 26-43): {int(data.test_mask.sum()):,}")

    # --- Feature normalisation ----------------------------------------
    data.x = normalize_features(data.x, method="standard")
    print(f"  Applied standard (z-score) feature normalisation.")

    # --- Class weights -------------------------------------------------
    raw_pos_weight = dataset.compute_class_weights(data.train_mask, data.y)
    # Use sqrt(ratio) instead of raw ratio to avoid over-predicting illicit
    pos_weight = torch.tensor(math.sqrt(raw_pos_weight.item()), dtype=torch.float32)
    print(f"  pos_weight raw:   {raw_pos_weight.item():.4f}")
    print(f"  pos_weight sqrt:  {pos_weight.item():.4f}  (used for training)")

    # --- Label summary -------------------------------------------------
    train_y = data.y[data.train_mask]
    print(f"\n  Train label distribution:")
    print(f"    Illicit: {int((train_y == 1).sum()):,}")
    print(f"    Licit:   {int((train_y == 0).sum()):,}")

    return data, dataset, pos_weight


# ====================================================================
# §2  MLP BASELINE
# ====================================================================

def train_mlp(
    data: Any,
    pos_weight: torch.Tensor,
    checkpoint_dir: str,
    exp_logger: ExperimentLogger,
) -> Tuple[Dict[str, Any], Trainer]:
    """Train the MLP baseline and return results + trainer."""
    _print_header("§2  MLP BASELINE")

    model = FraudMLP(in_channels=data.x.size(1), hidden_channels=128, dropout=0.5)
    print(f"  Model: {model}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    trainer = Trainer(
        model=model,
        data=data,
        pos_weight=pos_weight.item(),
        lr=1e-3,
        weight_decay=5e-4,
        device="cpu",
    )

    results = trainer.train(
        epochs=300,
        early_stopping_patience=40,
        early_stopping_metric="auc_pr",
        checkpoint_dir=checkpoint_dir,
        model_name="mlp",
        verbose=True,
    )

    # Log experiment
    exp_logger.log(
        model_type="MLP",
        hyperparams={
            "hidden_dim": 128,
            "dropout": 0.5,
            "lr": 1e-3,
            "epochs_trained": results["epochs_trained"],
            "train_timesteps": "1-20",
            "test_timesteps": "26-43",
        },
        metrics=results["test_metrics"],
        notes="MLP baseline — no graph structure (4-layer + BN)",
    )

    # --- Optimal threshold search on validation set ---
    val_labels, val_probs = trainer.predict(data.val_mask)
    opt_thresh, opt_f1 = find_optimal_threshold(val_labels, val_probs)
    print(f"\n  Optimal threshold (val): {opt_thresh:.4f}  →  F1={opt_f1:.4f}")

    # Recompute test metrics at optimal threshold
    test_labels, test_probs = trainer.predict(data.test_mask)
    results["test_metrics_optimal"] = compute_all_metrics(
        test_labels, test_probs, threshold=opt_thresh,
    )
    results["optimal_threshold"] = opt_thresh
    print(f"  Test F1 at t=0.5:    {results['test_metrics'].get('f1_illicit', 0):.4f}")
    print(f"  Test F1 at t={opt_thresh:.3f}: {results['test_metrics_optimal'].get('f1_illicit', 0):.4f}")

    return results, trainer


# ====================================================================
# §3  GCN MODEL
# ====================================================================

def train_gcn(
    data: Any,
    pos_weight: torch.Tensor,
    checkpoint_dir: str,
    exp_logger: ExperimentLogger,
) -> Tuple[Dict[str, Any], Trainer]:
    """Train the GCN model and return results + trainer."""
    _print_header("§3  GCN MODEL")

    model = FraudGCN(in_channels=data.x.size(1), hidden_channels=128, dropout=0.5)
    print(f"  Model: {model}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    trainer = Trainer(
        model=model,
        data=data,
        pos_weight=pos_weight.item(),
        lr=1e-3,
        weight_decay=5e-4,
        device="cpu",
    )

    results = trainer.train(
        epochs=300,
        early_stopping_patience=30,
        early_stopping_metric="auc_pr",
        checkpoint_dir=checkpoint_dir,
        model_name="gcn",
        verbose=True,
    )

    # Log experiment
    exp_logger.log(
        model_type="GCN",
        hyperparams={
            "hidden_dim": 128,
            "dropout": 0.5,
            "lr": 1e-3,
            "epochs_trained": results["epochs_trained"],
            "train_timesteps": "1-20",
            "test_timesteps": "26-43",
        },
        metrics=results["test_metrics"],
        notes="3-layer GCN — skip + residual connections",
    )

    # --- Optimal threshold search on validation set ---
    val_labels, val_probs = trainer.predict(data.val_mask)
    opt_thresh, opt_f1 = find_optimal_threshold(val_labels, val_probs)
    print(f"\n  Optimal threshold (val): {opt_thresh:.4f}  →  F1={opt_f1:.4f}")

    # Recompute test metrics at optimal threshold
    test_labels, test_probs = trainer.predict(data.test_mask)
    results["test_metrics_optimal"] = compute_all_metrics(
        test_labels, test_probs, threshold=opt_thresh,
    )
    results["optimal_threshold"] = opt_thresh
    print(f"  Test F1 at t=0.5:    {results['test_metrics'].get('f1_illicit', 0):.4f}")
    print(f"  Test F1 at t={opt_thresh:.3f}: {results['test_metrics_optimal'].get('f1_illicit', 0):.4f}")

    return results, trainer


# ====================================================================
# §4  MODEL COMPARISON
# ====================================================================

def build_comparison_table(
    mlp_results: Dict[str, Any],
    gcn_results: Dict[str, Any],
    fig_dir: Path,
) -> pd.DataFrame:
    """Build and save a comparison table of MLP vs GCN metrics."""
    _print_header("§4  MODEL COMPARISON")

    rows = []
    for name, res in [("MLP", mlp_results), ("GCN", gcn_results)]:
        m = res["test_metrics"]
        rows.append({
            "Model": name,
            "AUC-ROC": m.get("auc_roc", 0.0),
            "AUC-PR": m.get("auc_pr", 0.0),
            "F1 (Illicit)": m.get("f1_illicit", 0.0),
            "Precision": m.get("precision_illicit", 0.0),
            "Recall": m.get("recall_illicit", 0.0),
            "Epochs": res["epochs_trained"],
        })

    df = pd.DataFrame(rows)
    df = df.set_index("Model")

    # Print formatted table
    print()
    print(df.to_string(float_format="%.4f"))
    print()

    # Highlight winner
    for col in ["AUC-ROC", "AUC-PR", "F1 (Illicit)", "Precision", "Recall"]:
        winner = df[col].idxmax()
        delta = df.loc[winner, col] - df.loc[df.index != winner, col].values[0]
        print(f"  {col:<15s}: {winner} wins (+{delta:.4f})")

    # Save CSV
    csv_path = fig_dir / "02_model_comparison.csv"
    df.to_csv(csv_path)
    print(f"\n  Saved comparison table → {csv_path}")

    return df


# ====================================================================
# §5  VISUALIZATION
# ====================================================================

def plot_training_loss(
    mlp_results: Dict[str, Any],
    gcn_results: Dict[str, Any],
    fig_dir: Path,
) -> None:
    """Plot training loss curves for both models on the same axes."""
    fig, ax = plt.subplots(figsize=(10, 5))

    mlp_losses = mlp_results["train_losses"]
    gcn_losses = gcn_results["train_losses"]

    ax.plot(range(1, len(mlp_losses) + 1), mlp_losses,
            color=CLR_MLP, linewidth=1.5, alpha=0.85, label="MLP")
    ax.plot(range(1, len(gcn_losses) + 1), gcn_losses,
            color=CLR_GCN, linewidth=1.5, alpha=0.85, label="GCN")

    # Mark best epochs
    mlp_best_ep = mlp_results["epochs_trained"]
    gcn_best_ep = gcn_results["epochs_trained"]
    if mlp_best_ep <= len(mlp_losses):
        ax.axvline(x=mlp_best_ep, color=CLR_MLP, linestyle="--",
                   alpha=0.5, linewidth=1)
        ax.annotate(f"MLP best (ep {mlp_best_ep})",
                    xy=(mlp_best_ep, mlp_losses[mlp_best_ep - 1]),
                    fontsize=8, color=CLR_MLP)
    if gcn_best_ep <= len(gcn_losses):
        ax.axvline(x=gcn_best_ep, color=CLR_GCN, linestyle="--",
                   alpha=0.5, linewidth=1)
        ax.annotate(f"GCN best (ep {gcn_best_ep})",
                    xy=(gcn_best_ep, gcn_losses[gcn_best_ep - 1]),
                    fontsize=8, color=CLR_GCN)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training Loss (BCE)")
    ax.set_title("Training Loss — MLP vs GCN", pad=12)
    ax.legend(loc="upper right")
    ax.grid(axis="both", linestyle="--")
    ax.set_axisbelow(True)

    out = fig_dir / "02_training_loss.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  ✔ Training loss curves → {out}")


def plot_pr_curves(
    predictions: Dict[str, Tuple[np.ndarray, np.ndarray]],
    fig_dir: Path,
) -> None:
    """Plot Precision‑Recall curves for both models."""
    from sklearn.metrics import precision_recall_curve, average_precision_score

    colours = {"MLP": CLR_MLP, "GCN": CLR_GCN}

    fig, ax = plt.subplots(figsize=(8, 6))

    for name, (y_true, y_proba) in predictions.items():
        # Filter out unknown labels (-1)
        known = y_true != -1
        y_t, y_p = y_true[known], y_proba[known]

        precision, recall, _ = precision_recall_curve(y_t, y_p)
        ap = average_precision_score(y_t, y_p)
        ax.plot(recall, precision, lw=2, color=colours.get(name, "#ffffff"),
                label=f"{name} (AP = {ap:.4f})")

    ax.set_xlabel("Recall (Illicit)")
    ax.set_ylabel("Precision (Illicit)")
    ax.set_title("Precision–Recall Curves — MLP vs GCN", pad=12)
    ax.legend(loc="upper right", fontsize=11)
    ax.set_xlim([0.0, 1.05])
    ax.set_ylim([0.0, 1.05])
    ax.grid(alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)

    out = fig_dir / "02_pr_curves.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  ✔ Precision‑Recall curves → {out}")


def plot_roc_curves(
    predictions: Dict[str, Tuple[np.ndarray, np.ndarray]],
    fig_dir: Path,
) -> None:
    """Plot ROC curves for both models."""
    from sklearn.metrics import roc_curve, roc_auc_score

    colours = {"MLP": CLR_MLP, "GCN": CLR_GCN}

    fig, ax = plt.subplots(figsize=(8, 6))

    for name, (y_true, y_proba) in predictions.items():
        known = y_true != -1
        y_t, y_p = y_true[known], y_proba[known]

        fpr, tpr, _ = roc_curve(y_t, y_p)
        auc = roc_auc_score(y_t, y_p)
        ax.plot(fpr, tpr, lw=2, color=colours.get(name, "#ffffff"),
                label=f"{name} (AUC = {auc:.4f})")

    ax.plot([0, 1], [0, 1], "--", color="#888888", lw=1, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — MLP vs GCN", pad=12)
    ax.legend(loc="lower right", fontsize=11)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.grid(alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)

    out = fig_dir / "02_roc_curves.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  ✔ ROC curves → {out}")


def plot_confusion_matrices(
    predictions: Dict[str, Tuple[np.ndarray, np.ndarray]],
    fig_dir: Path,
) -> None:
    """Plot side‑by‑side confusion matrices for both models."""
    from sklearn.metrics import confusion_matrix

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    colours_map = {"MLP": CLR_MLP, "GCN": CLR_GCN}

    for ax, (name, (y_true, y_proba)) in zip(axes, predictions.items()):
        known = y_true != -1
        y_t = y_true[known]
        y_pred = (y_proba[known] >= 0.5).astype(np.int64)

        cm = confusion_matrix(y_t, y_pred, labels=[0, 1])

        # Use a custom dark‑friendly colourmap
        cmap = plt.cm.Blues

        im = ax.imshow(cm, interpolation="nearest", cmap=cmap, alpha=0.85)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        tick_labels = ["Licit (0)", "Illicit (1)"]
        ax.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=tick_labels,
            yticklabels=tick_labels,
            ylabel="True Label",
            xlabel="Predicted Label",
            title=f"Confusion Matrix — {name}",
        )

        # Annotate cells
        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                ax.text(
                    j, i, f"{cm[i, j]:,}",
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=14, fontweight="bold",
                )

    fig.suptitle("Confusion Matrices — MLP vs GCN", fontsize=14,
                 y=1.02, fontweight="bold")
    fig.tight_layout()

    out = fig_dir / "02_confusion_matrices.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  ✔ Confusion matrices → {out}")


def create_visualizations(
    mlp_results: Dict[str, Any],
    gcn_results: Dict[str, Any],
    predictions: Dict[str, Tuple[np.ndarray, np.ndarray]],
    fig_dir: Path,
) -> None:
    """Generate all comparison visualizations."""
    _print_header("§5  VISUALIZATION")

    plot_training_loss(mlp_results, gcn_results, fig_dir)
    plot_pr_curves(predictions, fig_dir)
    plot_roc_curves(predictions, fig_dir)
    plot_confusion_matrices(predictions, fig_dir)


# ====================================================================
# §6  SUMMARY
# ====================================================================

def print_summary(
    mlp_results: Dict[str, Any],
    gcn_results: Dict[str, Any],
    comparison_df: pd.DataFrame,
) -> None:
    """Print a final summary with key findings."""
    _print_header("§6  SUMMARY")

    mlp_m = mlp_results["test_metrics"]
    gcn_m = gcn_results["test_metrics"]

    print("  ┌─────────────────────────────────────────────────────┐")
    print("  │            NexusGuard — Baseline Results            │")
    print("  ├─────────────────────────────────────────────────────┤")
    print(f"  │  MLP  → AUC-PR: {mlp_m.get('auc_pr', 0):.4f}  "
          f"F1: {mlp_m.get('f1_illicit', 0):.4f}  "
          f"Epochs: {mlp_results['epochs_trained']:<4}  │")
    print(f"  │  GCN  → AUC-PR: {gcn_m.get('auc_pr', 0):.4f}  "
          f"F1: {gcn_m.get('f1_illicit', 0):.4f}  "
          f"Epochs: {gcn_results['epochs_trained']:<4}  │")
    print("  ├─────────────────────────────────────────────────────┤")

    # Determine winner
    gcn_better = gcn_m.get("f1_illicit", 0) > mlp_m.get("f1_illicit", 0)
    if gcn_better:
        delta_f1 = gcn_m["f1_illicit"] - mlp_m["f1_illicit"]
        delta_ap = gcn_m.get("auc_pr", 0) - mlp_m.get("auc_pr", 0)
        print(f"  │  ✔ GCN beats MLP: +{delta_f1:.4f} F1, +{delta_ap:.4f} AP   │")
        print("  │  Graph structure provides useful signal for fraud  │")
        print("  │  detection — neighbourhood aggregation helps.      │")
    else:
        delta_f1 = mlp_m["f1_illicit"] - gcn_m.get("f1_illicit", 0)
        print(f"  │  ⚠ MLP beats GCN by +{delta_f1:.4f} F1            │")
        print("  │  Graph structure may need deeper models (GAT).     │")

    print("  ├─────────────────────────────────────────────────────┤")
    print("  │  Next: 03_gat.py — GAT with attention‑based         │")
    print("  │  aggregation should further improve performance.    │")
    print("  └─────────────────────────────────────────────────────┘")
    print()


# ====================================================================
# MAIN
# ====================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="NexusGuard — MLP vs GCN Baseline Training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Trains an MLP baseline and a GCN on the Elliptic Bitcoin dataset.
            Compares the two models and saves all results.

            Requires data CSVs in --data-dir (default: ../data/).
        """),
    )
    parser.add_argument(
        "--data-dir", type=str, default="../data",
        help="Path to directory containing the Elliptic CSV files (default: ../data)",
    )
    args = parser.parse_args()

    # --- Directories --------------------------------------------------
    data_dir = args.data_dir
    base_dir = Path(data_dir).parent
    fig_dir = base_dir / "results" / "figures"
    checkpoint_dir = str(base_dir / "checkpoints")
    experiment_log_path = str(base_dir / "experiments" / "experiment_log.csv")

    _safe_mkdir(fig_dir)
    _safe_mkdir(Path(checkpoint_dir))
    _safe_mkdir(Path(experiment_log_path).parent)

    # --- §1 Setup & Data Loading --------------------------------------
    data, dataset, pos_weight = load_and_prepare_data(data_dir)

    # --- Experiment logger --------------------------------------------
    exp_logger = ExperimentLogger(experiment_log_path)

    # --- §2 MLP Baseline ----------------------------------------------
    mlp_results, mlp_trainer = train_mlp(data, pos_weight, checkpoint_dir, exp_logger)

    # Get MLP predictions for later plotting
    mlp_y_true, mlp_y_proba = mlp_trainer.predict(data.test_mask)

    # --- §3 GCN Model -------------------------------------------------
    gcn_results, gcn_trainer = train_gcn(data, pos_weight, checkpoint_dir, exp_logger)

    # Get GCN predictions for later plotting
    gcn_y_true, gcn_y_proba = gcn_trainer.predict(data.test_mask)

    # --- Store predictions dict ---------------------------------------
    predictions: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        "MLP": (mlp_y_true, mlp_y_proba),
        "GCN": (gcn_y_true, gcn_y_proba),
    }

    # --- §4 Model Comparison ------------------------------------------
    comparison_df = build_comparison_table(mlp_results, gcn_results, fig_dir)

    # --- §5 Visualization ---------------------------------------------
    create_visualizations(mlp_results, gcn_results, predictions, fig_dir)

    # --- §6 Summary ---------------------------------------------------
    print_summary(mlp_results, gcn_results, comparison_df)

    # --- Save raw predictions for Part 3 (GAT comparison) -------------
    pred_path = fig_dir / "02_predictions.npz"
    np.savez(
        pred_path,
        mlp_y_true=mlp_y_true,
        mlp_y_proba=mlp_y_proba,
        gcn_y_true=gcn_y_true,
        gcn_y_proba=gcn_y_proba,
    )
    print(f"  Saved raw predictions → {pred_path}")

    _print_header("DONE")
    print(f"  All figures saved to: {fig_dir.resolve()}")
    print(f"  Experiment log:       {Path(experiment_log_path).resolve()}")
    print()


if __name__ == "__main__":
    main()
