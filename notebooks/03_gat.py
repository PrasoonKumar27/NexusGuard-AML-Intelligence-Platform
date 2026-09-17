#!/usr/bin/env python3
"""
===========================================================================
NexusGuard — 03 GAT Training & Ablation: Attention‑Based Fraud Detection
===========================================================================

Trains a Graph Attention Network (GAT) on the Elliptic Bitcoin fraud‑
detection dataset, then runs ablation studies over the number of attention
heads and hidden dimensionality.  Finally compares GAT against the MLP
and GCN baselines from ``02_baseline.py``.

Outputs
-------
  Checkpoints:
    ../checkpoints/gat_best.pt

  Figures:
    ../results/figures/03_pr_curves.png
    ../results/figures/03_roc_curves.png
    ../results/figures/03_gat_loss.png
    ../results/figures/03_gat_confusion_matrix.png
    ../results/figures/03_attention_weights_node_*.png
    ../results/figures/03_ablation_heads.png
    ../results/figures/03_ablation_hidden.png

  Tables:
    ../results/figures/03_ablation_heads.csv
    ../results/figures/03_ablation_hidden.csv
    ../results/figures/03_model_comparison.csv

  Predictions:
    ../results/figures/03_predictions.npz

  Logs:
    ../experiments/experiment_log.csv

Usage
-----
    cd notebooks/
    python 03_gat.py                      # default: ../data/
    python 03_gat.py --data-dir /path/to/data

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
from typing import Any, Dict, List, Tuple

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
from nexusguard.models.gat import FraudGAT
from nexusguard.models.trainer import Trainer
from nexusguard.utils.metrics import compute_all_metrics, find_optimal_threshold
from nexusguard.utils.experiment_log import ExperimentLogger
import math
from nexusguard.utils.viz import plot_attention_weights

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
log = logging.getLogger("nexusguard.03_gat")

# ──────────────────────────────────────────────────────────────────────
# Global plot style (dark aesthetic matching 01_eda.py / 02_baseline.py)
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
CLR_GAT = "#2ecc71"    # green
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

def load_and_prepare_data(
    data_dir: str,
    prev_pred_path: Path,
) -> Tuple[Any, Any, torch.Tensor, Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """Load the Elliptic dataset, normalise features, and create masks.

    Also loads previous MLP/GCN predictions from the .npz file produced
    by ``02_baseline.py``.

    Returns:
        (data, dataset, pos_weight, prev_predictions)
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

    # --- Load previous predictions ------------------------------------
    prev_predictions: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    if prev_pred_path.exists():
        npz = np.load(prev_pred_path)
        prev_predictions["MLP"] = (npz["mlp_y_true"], npz["mlp_y_proba"])
        prev_predictions["GCN"] = (npz["gcn_y_true"], npz["gcn_y_proba"])
        print(f"\n  Loaded previous predictions from {prev_pred_path}")
        print(f"    MLP: {len(npz['mlp_y_true']):,} test samples")
        print(f"    GCN: {len(npz['gcn_y_true']):,} test samples")
    else:
        log.warning("Previous predictions not found at %s", prev_pred_path)
        print(f"\n  ⚠ Previous predictions not found at {prev_pred_path}")

    return data, dataset, pos_weight, prev_predictions


# ====================================================================
# §2  GAT TRAINING
# ====================================================================

def train_gat(
    data: Any,
    pos_weight: torch.Tensor,
    checkpoint_dir: str,
    exp_logger: ExperimentLogger,
) -> Tuple[Dict[str, Any], Trainer]:
    """Train the GAT model and return results + trainer."""
    _print_header("§2  GAT TRAINING")

    model = FraudGAT(
        in_channels=data.x.size(1),
        hidden_channels=64,
        num_heads=8,
        dropout=0.6,
    )
    print(f"  Model: {model}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    trainer = Trainer(
        model=model,
        data=data,
        pos_weight=pos_weight.item(),
        lr=1e-3,
        weight_decay=1e-3,
        device="cpu",
    )

    results = trainer.train(
        epochs=300,
        early_stopping_patience=30,
        early_stopping_metric="auc_pr",
        checkpoint_dir=checkpoint_dir,
        model_name="gat",
        verbose=True,
    )

    # Log experiment
    exp_logger.log(
        model_type="GAT",
        hyperparams={
            "hidden_dim": 64,
            "num_heads": 8,
            "dropout": 0.6,
            "lr": 1e-3,
            "epochs_trained": results["epochs_trained"],
            "train_timesteps": "1-20",
            "test_timesteps": "26-43",
        },
        metrics=results["test_metrics"],
        notes="2-layer GAT — skip connection + multi-head attention",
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
# §3  ABLATION STUDY
# ====================================================================

def run_ablation(
    data: Any,
    pos_weight: torch.Tensor,
    fig_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run ablation over attention heads and hidden dimensions.

    Returns:
        (heads_df, hidden_df) — DataFrames with ablation results.
    """
    _print_header("§3  ABLATION STUDY")

    # --- 3a: Vary number of heads (hidden=128 fixed) -------------------
    print("\n  ── 3a: Varying attention heads (hidden=128) ──\n")
    heads_list = [1, 2, 4, 8, 16]
    heads_rows: List[Dict[str, Any]] = []

    for n_heads in heads_list:
        print(f"  Training with heads={n_heads} ...")
        torch.manual_seed(42)
        np.random.seed(42)

        model = FraudGAT(
            in_channels=data.x.size(1),
            hidden_channels=128,
            num_heads=n_heads,
            dropout=0.5,
        )
        trainer = Trainer(
            model=model,
            data=data,
            pos_weight=pos_weight.item(),
            lr=1e-3,
            weight_decay=5e-4,
            device="cpu",
        )
        results = trainer.train(
            epochs=100,
            early_stopping_patience=15,
            early_stopping_metric="auc_pr",
            verbose=False,
        )

        m = results["test_metrics"]
        heads_rows.append({
            "Heads": n_heads,
            "AUC-ROC": m.get("auc_roc", 0.0),
            "AUC-PR": m.get("auc_pr", 0.0),
            "F1 (Illicit)": m.get("f1_illicit", 0.0),
            "Precision": m.get("precision_illicit", 0.0),
            "Recall": m.get("recall_illicit", 0.0),
            "Epochs": results["epochs_trained"],
        })
        print(f"    → F1={m.get('f1_illicit', 0):.4f}  "
              f"AUC-PR={m.get('auc_pr', 0):.4f}  "
              f"Epochs={results['epochs_trained']}")

    heads_df = pd.DataFrame(heads_rows).set_index("Heads")
    print(f"\n  Heads ablation results:")
    print(heads_df.to_string(float_format="%.4f"))

    csv_path = fig_dir / "03_ablation_heads.csv"
    heads_df.to_csv(csv_path)
    print(f"  Saved → {csv_path}")

    # --- 3b: Vary hidden dim (heads=8 fixed) ---------------------------
    print("\n  ── 3b: Varying hidden dimension (heads=8) ──\n")
    hidden_list = [64, 128, 256]
    hidden_rows: List[Dict[str, Any]] = []

    for h_dim in hidden_list:
        print(f"  Training with hidden={h_dim} ...")
        torch.manual_seed(42)
        np.random.seed(42)

        model = FraudGAT(
            in_channels=data.x.size(1),
            hidden_channels=h_dim,
            num_heads=8,
            dropout=0.5,
        )
        trainer = Trainer(
            model=model,
            data=data,
            pos_weight=pos_weight.item(),
            lr=1e-3,
            weight_decay=5e-4,
            device="cpu",
        )
        results = trainer.train(
            epochs=100,
            early_stopping_patience=15,
            early_stopping_metric="auc_pr",
            verbose=False,
        )

        m = results["test_metrics"]
        hidden_rows.append({
            "Hidden": h_dim,
            "AUC-ROC": m.get("auc_roc", 0.0),
            "AUC-PR": m.get("auc_pr", 0.0),
            "F1 (Illicit)": m.get("f1_illicit", 0.0),
            "Precision": m.get("precision_illicit", 0.0),
            "Recall": m.get("recall_illicit", 0.0),
            "Epochs": results["epochs_trained"],
        })
        print(f"    → F1={m.get('f1_illicit', 0):.4f}  "
              f"AUC-PR={m.get('auc_pr', 0):.4f}  "
              f"Epochs={results['epochs_trained']}")

    hidden_df = pd.DataFrame(hidden_rows).set_index("Hidden")
    print(f"\n  Hidden dimension ablation results:")
    print(hidden_df.to_string(float_format="%.4f"))

    csv_path = fig_dir / "03_ablation_hidden.csv"
    hidden_df.to_csv(csv_path)
    print(f"  Saved → {csv_path}")

    return heads_df, hidden_df


# ====================================================================
# §4  THREE-MODEL COMPARISON
# ====================================================================

def build_comparison_table(
    prev_predictions: Dict[str, Tuple[np.ndarray, np.ndarray]],
    gat_y_true: np.ndarray,
    gat_y_proba: np.ndarray,
    fig_dir: Path,
) -> pd.DataFrame:
    """Build and save a three‑model comparison table."""
    _print_header("§4  THREE-MODEL COMPARISON")

    all_predictions: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    all_predictions.update(prev_predictions)
    all_predictions["GAT"] = (gat_y_true, gat_y_proba)

    rows = []
    for name in ["MLP", "GCN", "GAT"]:
        if name not in all_predictions:
            print(f"  ⚠ {name} predictions not available — skipping.")
            continue

        y_true, y_proba = all_predictions[name]
        # Filter unknown labels
        known = y_true != -1
        y_t, y_p = y_true[known], y_proba[known]

        m = compute_all_metrics(y_t, y_p)
        rows.append({
            "Model": name,
            "AUC-ROC": m.get("auc_roc", 0.0),
            "AUC-PR": m.get("auc_pr", 0.0),
            "F1 (Illicit)": m.get("f1_illicit", 0.0),
            "Precision": m.get("precision_illicit", 0.0),
            "Recall": m.get("recall_illicit", 0.0),
        })

    df = pd.DataFrame(rows)
    df = df.set_index("Model")

    # Print formatted table
    print()
    print(df.to_string(float_format="%.4f"))
    print()

    # Highlight winner per metric
    for col in ["AUC-ROC", "AUC-PR", "F1 (Illicit)", "Precision", "Recall"]:
        winner = df[col].idxmax()
        second = df[col].drop(winner).max()
        delta = df.loc[winner, col] - second
        print(f"  {col:<15s}: {winner} wins (+{delta:.4f})")

    # Save CSV
    csv_path = fig_dir / "03_model_comparison.csv"
    df.to_csv(csv_path)
    print(f"\n  Saved comparison table → {csv_path}")

    return df


# ====================================================================
# §5  VISUALIZATION
# ====================================================================

def plot_pr_curves(
    predictions: Dict[str, Tuple[np.ndarray, np.ndarray]],
    fig_dir: Path,
) -> None:
    """Plot Precision‑Recall curves for all three models."""
    from sklearn.metrics import precision_recall_curve, average_precision_score

    colours = {"MLP": CLR_MLP, "GCN": CLR_GCN, "GAT": CLR_GAT}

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
    ax.set_title("Precision–Recall Curves — MLP vs GCN vs GAT", pad=12)
    ax.legend(loc="upper right", fontsize=11)
    ax.set_xlim([0.0, 1.05])
    ax.set_ylim([0.0, 1.05])
    ax.grid(alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)

    out = fig_dir / "03_pr_curves.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  ✔ Precision‑Recall curves → {out}")


def plot_roc_curves(
    predictions: Dict[str, Tuple[np.ndarray, np.ndarray]],
    fig_dir: Path,
) -> None:
    """Plot ROC curves for all three models."""
    from sklearn.metrics import roc_curve, roc_auc_score

    colours = {"MLP": CLR_MLP, "GCN": CLR_GCN, "GAT": CLR_GAT}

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
    ax.set_title("ROC Curves — MLP vs GCN vs GAT", pad=12)
    ax.legend(loc="lower right", fontsize=11)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.grid(alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)

    out = fig_dir / "03_roc_curves.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  ✔ ROC curves → {out}")


def plot_gat_loss(
    gat_results: Dict[str, Any],
    fig_dir: Path,
) -> None:
    """Plot the GAT training loss curve."""
    fig, ax = plt.subplots(figsize=(10, 5))

    losses = gat_results["train_losses"]
    ax.plot(range(1, len(losses) + 1), losses,
            color=CLR_GAT, linewidth=1.5, alpha=0.85, label="GAT")

    # Mark best epoch
    best_ep = gat_results["epochs_trained"]
    if best_ep <= len(losses):
        ax.axvline(x=best_ep, color=CLR_GAT, linestyle="--",
                   alpha=0.5, linewidth=1)
        ax.annotate(f"Best (ep {best_ep})",
                    xy=(best_ep, losses[best_ep - 1]),
                    fontsize=8, color=CLR_GAT)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training Loss (BCE)")
    ax.set_title("Training Loss — GAT", pad=12)
    ax.legend(loc="upper right")
    ax.grid(axis="both", linestyle="--")
    ax.set_axisbelow(True)

    out = fig_dir / "03_gat_loss.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  ✔ GAT loss curve → {out}")


def plot_gat_confusion_matrix(
    gat_y_true: np.ndarray,
    gat_y_proba: np.ndarray,
    fig_dir: Path,
) -> None:
    """Plot GAT confusion matrix."""
    from sklearn.metrics import confusion_matrix

    known = gat_y_true != -1
    y_t = gat_y_true[known]
    y_pred = (gat_y_proba[known] >= 0.5).astype(np.int64)

    cm = confusion_matrix(y_t, y_pred, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(7, 5.5))
    cmap = plt.cm.Greens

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
        title="Confusion Matrix — GAT",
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

    fig.tight_layout()

    out = fig_dir / "03_gat_confusion_matrix.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  ✔ GAT confusion matrix → {out}")


def plot_attention_for_illicit_nodes(
    data: Any,
    model: Any,
    fig_dir: Path,
) -> None:
    """Visualise attention weights for 3 high-degree illicit test nodes.

    Averages attention across heads (alpha.mean(dim=-1)) and uses
    :func:`~nexusguard.utils.viz.plot_attention_weights` for rendering.
    """
    model.eval()
    with torch.no_grad():
        _ = model(data.x, data.edge_index)

    attn_edge_index, attn_weights = model.get_attention_weights()

    if attn_edge_index is None or attn_weights is None:
        log.warning("No attention weights available — skipping visualisation.")
        print("  ⚠ No attention weights cached — skipping attention plots.")
        return

    # Average across heads: (E', num_heads) → (E',)
    alpha = attn_weights.mean(dim=-1)

    # Find illicit test nodes
    test_illicit_mask = data.test_mask & (data.y == 1)
    illicit_nodes = test_illicit_mask.nonzero(as_tuple=True)[0]

    if len(illicit_nodes) == 0:
        print("  ⚠ No illicit test nodes found — skipping attention plots.")
        return

    # Compute node degrees from the attention edge index
    src, dst = attn_edge_index[0], attn_edge_index[1]
    degree = torch.zeros(data.num_nodes, dtype=torch.long)
    for node_idx in illicit_nodes:
        n = node_idx.item()
        degree[n] = ((src == n) | (dst == n)).sum().item()

    # Pick top-3 by degree
    illicit_degrees = degree[illicit_nodes]
    topk = min(3, len(illicit_nodes))
    _, top_indices = illicit_degrees.topk(topk)
    selected_nodes = illicit_nodes[top_indices].tolist()

    print(f"  Selected {topk} high-degree illicit test nodes: {selected_nodes}")

    for node_id in selected_nodes:
        save_path = str(fig_dir / f"03_attention_weights_node_{node_id}.png")
        plot_attention_weights(
            edge_index=attn_edge_index,
            attention_weights=alpha,
            node_id=node_id,
            labels=data.y,
            save_path=save_path,
        )
        print(f"  ✔ Attention weights (node {node_id}) → {save_path}")


def plot_ablation_bar_charts(
    heads_df: pd.DataFrame,
    hidden_df: pd.DataFrame,
    fig_dir: Path,
) -> None:
    """Plot ablation bar charts: F1 vs heads and F1 vs hidden_dim."""
    # --- F1 vs Heads ---
    fig, ax = plt.subplots(figsize=(8, 5))
    x = range(len(heads_df))
    bars = ax.bar(
        x,
        heads_df["F1 (Illicit)"],
        color=CLR_GAT,
        alpha=0.85,
        edgecolor="#1a1a2e",
        linewidth=1.2,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(heads_df.index)
    ax.set_xlabel("Number of Attention Heads")
    ax.set_ylabel("F1 Score (Illicit)")
    ax.set_title("Ablation — F1 vs Number of Heads (hidden=128)", pad=12)
    ax.grid(axis="y", linestyle="--")
    ax.set_axisbelow(True)

    # Annotate bars
    for bar, val in zip(bars, heads_df["F1 (Illicit)"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.4f}", ha="center", va="bottom", fontsize=9,
                color="#eeeeee")

    out = fig_dir / "03_ablation_heads.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  ✔ Ablation bar chart (heads) → {out}")

    # --- F1 vs Hidden dim ---
    fig, ax = plt.subplots(figsize=(8, 5))
    x = range(len(hidden_df))
    bars = ax.bar(
        x,
        hidden_df["F1 (Illicit)"],
        color=CLR_GAT,
        alpha=0.85,
        edgecolor="#1a1a2e",
        linewidth=1.2,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(hidden_df.index)
    ax.set_xlabel("Hidden Dimension")
    ax.set_ylabel("F1 Score (Illicit)")
    ax.set_title("Ablation — F1 vs Hidden Dimension (heads=8)", pad=12)
    ax.grid(axis="y", linestyle="--")
    ax.set_axisbelow(True)

    # Annotate bars
    for bar, val in zip(bars, hidden_df["F1 (Illicit)"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.4f}", ha="center", va="bottom", fontsize=9,
                color="#eeeeee")

    out = fig_dir / "03_ablation_hidden.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  ✔ Ablation bar chart (hidden) → {out}")


def create_visualizations(
    gat_results: Dict[str, Any],
    gat_y_true: np.ndarray,
    gat_y_proba: np.ndarray,
    prev_predictions: Dict[str, Tuple[np.ndarray, np.ndarray]],
    data: Any,
    model: Any,
    heads_df: pd.DataFrame,
    hidden_df: pd.DataFrame,
    fig_dir: Path,
) -> None:
    """Generate all comparison and ablation visualizations."""
    _print_header("§5  VISUALIZATION")

    # Build full predictions dict for curve plots
    predictions: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    predictions.update(prev_predictions)
    predictions["GAT"] = (gat_y_true, gat_y_proba)

    # (1) PR curves — all 3 models
    plot_pr_curves(predictions, fig_dir)

    # (2) ROC curves — all 3 models
    plot_roc_curves(predictions, fig_dir)

    # (3) GAT loss curve
    plot_gat_loss(gat_results, fig_dir)

    # (4) GAT confusion matrix
    plot_gat_confusion_matrix(gat_y_true, gat_y_proba, fig_dir)

    # (5) Attention weights for high-degree illicit test nodes
    plot_attention_for_illicit_nodes(data, model, fig_dir)

    # (6) Ablation bar charts
    if heads_df is not None and hidden_df is not None:
        plot_ablation_bar_charts(heads_df, hidden_df, fig_dir)

# ====================================================================
# §6  SUMMARY
# ====================================================================

def print_summary(
    gat_results: Dict[str, Any],
    prev_predictions: Dict[str, Tuple[np.ndarray, np.ndarray]],
    gat_y_true: np.ndarray,
    gat_y_proba: np.ndarray,
    fig_dir: Path,
) -> None:
    """Print a final summary with key findings and save GAT predictions."""
    _print_header("§6  SUMMARY")

    gat_m = gat_results["test_metrics"]

    # Compute previous model metrics for comparison
    mlp_f1, mlp_ap = 0.0, 0.0
    gcn_f1, gcn_ap = 0.0, 0.0

    if "MLP" in prev_predictions:
        y_t, y_p = prev_predictions["MLP"]
        known = y_t != -1
        m = compute_all_metrics(y_t[known], y_p[known])
        mlp_f1 = m.get("f1_illicit", 0.0)
        mlp_ap = m.get("auc_pr", 0.0)

    if "GCN" in prev_predictions:
        y_t, y_p = prev_predictions["GCN"]
        known = y_t != -1
        m = compute_all_metrics(y_t[known], y_p[known])
        gcn_f1 = m.get("f1_illicit", 0.0)
        gcn_ap = m.get("auc_pr", 0.0)

    gat_f1 = gat_m.get("f1_illicit", 0.0)
    gat_ap = gat_m.get("auc_pr", 0.0)

    print("  ┌──────────────────────────────────────────────────────────┐")
    print("  │          NexusGuard — GAT Training Results               │")
    print("  ├──────────────────────────────────────────────────────────┤")
    print(f"  │  MLP  → AUC-PR: {mlp_ap:.4f}   F1: {mlp_f1:.4f}"
          f"                    │")
    print(f"  │  GCN  → AUC-PR: {gcn_ap:.4f}   F1: {gcn_f1:.4f}"
          f"                    │")
    print(f"  │  GAT  → AUC-PR: {gat_ap:.4f}   F1: {gat_f1:.4f}"
          f"   Ep: {gat_results['epochs_trained']:<4}         │")
    print("  ├──────────────────────────────────────────────────────────┤")

    # Determine winner
    models = {"MLP": mlp_f1, "GCN": gcn_f1, "GAT": gat_f1}
    winner = max(models, key=models.get)
    if winner == "GAT":
        runner_up = max((v for k, v in models.items() if k != "GAT"),
                        default=0.0)
        delta = gat_f1 - runner_up
        print(f"  │  ✔ GAT is the best model: +{delta:.4f} F1 over runner-up  │")
        print("  │  Attention-based aggregation improves detection.       │")
    else:
        delta = models[winner] - gat_f1
        print(f"  │  ⚠ {winner} beats GAT by +{delta:.4f} F1."
              f"                       │")
        print("  │  Consider tuning GAT hyperparameters further.          │")

    print("  ├──────────────────────────────────────────────────────────┤")
    print("  │  Next: 04_temporal.py — Temporal analysis and            │")
    print("  │  time-aware evaluation of fraud detection.               │")
    print("  └──────────────────────────────────────────────────────────┘")
    print()

    # Save GAT predictions
    pred_path = fig_dir / "03_predictions.npz"
    np.savez(
        pred_path,
        gat_y_true=gat_y_true,
        gat_y_proba=gat_y_proba,
    )
    print(f"  Saved GAT predictions → {pred_path}")


# ====================================================================
# MAIN
# ====================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="NexusGuard — GAT Training & Ablation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Trains a GAT on the Elliptic Bitcoin dataset, runs ablation
            studies, and compares against MLP and GCN baselines.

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
    prev_pred_path = fig_dir / "02_predictions.npz"

    _safe_mkdir(fig_dir)
    _safe_mkdir(Path(checkpoint_dir))
    _safe_mkdir(Path(experiment_log_path).parent)

    # --- §1 Setup & Data Loading --------------------------------------
    data, dataset, pos_weight, prev_predictions = load_and_prepare_data(
        data_dir, prev_pred_path,
    )

    # --- Experiment logger --------------------------------------------
    exp_logger = ExperimentLogger(experiment_log_path)

    # --- §2 GAT Training ----------------------------------------------
    gat_results, gat_trainer = train_gat(
        data, pos_weight, checkpoint_dir, exp_logger,
    )

    # Get GAT predictions for comparison and saving
    gat_y_true, gat_y_proba = gat_trainer.predict(data.test_mask)

    # --- §3 Ablation Study --------------------------------------------
    # heads_df, hidden_df = run_ablation(data, pos_weight, fig_dir)
    heads_df, hidden_df = None, None

    # --- §4 Three-Model Comparison ------------------------------------
    comparison_df = build_comparison_table(
        prev_predictions, gat_y_true, gat_y_proba, fig_dir,
    )

    # --- §5 Visualization ---------------------------------------------
    create_visualizations(
        gat_results, gat_y_true, gat_y_proba,
        prev_predictions, data, gat_trainer.model,
        heads_df, hidden_df, fig_dir,
    )

    # --- §6 Summary ---------------------------------------------------
    print_summary(
        gat_results, prev_predictions,
        gat_y_true, gat_y_proba, fig_dir,
    )

    _print_header("DONE")
    print(f"  All figures saved to: {fig_dir.resolve()}")
    print(f"  Experiment log:       {Path(experiment_log_path).resolve()}")
    print()


if __name__ == "__main__":
    main()
