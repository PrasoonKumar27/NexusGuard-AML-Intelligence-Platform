"""Phase 6 — Temporal Generalization & Concept Drift Analysis.

Evaluates the trained MLP, GCN, and GAT models across every held-out
test timestep (26–43) to measure how performance evolves over time
under concept drift — a critical requirement for real-world AML systems.

Usage::

    PYTHONPATH=src python3 notebooks/06_temporal.py
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from nexusguard.data.loader import EllipticDataset
from nexusguard.data.preprocessing import create_temporal_masks, normalize_features
from nexusguard.models.gat import FraudGAT
from nexusguard.models.gcn import FraudGCN
from nexusguard.models.mlp import FraudMLP
from nexusguard.utils.metrics import compute_all_metrics, find_optimal_threshold

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CKPT_DIR = PROJECT_ROOT / "checkpoints"
FIG_DIR = PROJECT_ROOT / "results" / "figures"


def _load_model(model_name: str, in_channels: int) -> torch.nn.Module:
    """Load a trained model checkpoint, inferring hidden dims from weights."""
    ckpt_path = CKPT_DIR / f"{model_name.lower()}_best.pt"
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    sd = ckpt["model_state_dict"]

    if model_name == "MLP":
        hidden = int(sd["lin1.weight"].shape[0])
        model = FraudMLP(in_channels=in_channels, hidden_channels=hidden)
    elif model_name == "GCN":
        hidden = int(sd["conv1.lin.weight"].shape[0])
        model = FraudGCN(in_channels=in_channels, hidden_channels=hidden)
    elif model_name == "GAT":
        hidden = int(sd["conv1.bias"].shape[0])
        heads = int(sd["conv1.att_src"].shape[1])
        model = FraudGAT(
            in_channels=in_channels, hidden_channels=hidden, num_heads=heads
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    model.load_state_dict(sd)
    model.eval()
    return model


def evaluate_temporal_drift() -> pd.DataFrame:
    """Evaluate all trained models per timestep on the test window (26–43)."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    dataset = EllipticDataset(str(DATA_DIR))
    data = dataset.get_full_dataset()
    masks = create_temporal_masks(data.time_step, data.y)
    data.val_mask = masks["val_mask"]
    data.test_mask = masks["test_mask"]
    data.labeled_mask = masks["labeled_mask"]
    data.x = normalize_features(data.x, method="standard")

    val_labeled = data.val_mask & data.labeled_mask
    test_labeled = data.test_mask & data.labeled_mask
    test_steps = sorted(data.time_step[test_labeled].unique().tolist())

    logger.info("Evaluating temporal drift across %d test timesteps: %s", len(test_steps), test_steps)

    rows: List[Dict] = []
    model_names = ["MLP", "GCN", "GAT"]
    opt_thresholds: Dict[str, float] = {}

    for name in model_names:
        model = _load_model(name, in_channels=data.x.size(1))
        with torch.no_grad():
            probs = torch.sigmoid(model(data.x, data.edge_index)).cpu().numpy()

        y_all = data.y.cpu().numpy()
        val_idx = val_labeled.cpu().numpy()
        opt_thresh, _ = find_optimal_threshold(y_all[val_idx], probs[val_idx])
        opt_thresholds[name] = opt_thresh

        # Overall test metrics at optimal threshold
        test_idx = test_labeled.cpu().numpy()
        overall = compute_all_metrics(y_all[test_idx], probs[test_idx], threshold=opt_thresh)
        logger.info(
            "%s overall test (opt_thresh=%.3f): AUC-ROC=%.4f, AUC-PR=%.4f, F1=%.4f, P=%.4f, R=%.4f",
            name,
            opt_thresh,
            overall["auc_roc"],
            overall["auc_pr"],
            overall["f1_illicit"],
            overall["precision_illicit"],
            overall["recall_illicit"],
        )

        for t in test_steps:
            t_mask = ((data.time_step == t) & data.labeled_mask).cpu().numpy()
            y_t = y_all[t_mask]
            p_t = probs[t_mask]
            n_total = int(t_mask.sum())
            n_illicit = int((y_t == 1).sum())

            metrics_t = compute_all_metrics(y_t, p_t, threshold=opt_thresh)
            rows.append({
                "model": name,
                "timestep": int(t),
                "n_labeled": n_total,
                "n_illicit": n_illicit,
                "illicit_rate": n_illicit / max(n_total, 1),
                "opt_threshold": opt_thresh,
                "auc_roc": metrics_t["auc_roc"],
                "auc_pr": metrics_t["auc_pr"],
                "f1_illicit": metrics_t["f1_illicit"],
                "precision_illicit": metrics_t["precision_illicit"],
                "recall_illicit": metrics_t["recall_illicit"],
            })

    df = pd.DataFrame(rows)
    csv_path = FIG_DIR / "06_temporal_metrics.csv"
    df.to_csv(csv_path, index=False)
    logger.info("Saved temporal metrics to %s", csv_path)

    # Summary by early vs late test window
    print("\n=== Temporal Drift Summary (Early: 26-34 vs Late: 35-43) ===")
    for name in model_names:
        sub = df[df["model"] == name]
        early = sub[sub["timestep"] <= 34]
        late = sub[sub["timestep"] >= 35]
        print(
            f"{name} (t*={opt_thresholds[name]:.3f}) | "
            f"Early AUC-ROC={early['auc_roc'].mean():.3f}, F1={early['f1_illicit'].mean():.3f} | "
            f"Late AUC-ROC={late['auc_roc'].mean():.3f}, F1={late['f1_illicit'].mean():.3f} | "
            f"Drift ΔF1={late['f1_illicit'].mean() - early['f1_illicit'].mean():+.3f}"
        )

    # Plot temporal drift figure
    _plot_temporal_drift(df, opt_thresholds)
    return df


def _plot_temporal_drift(df: pd.DataFrame, opt_thresholds: Dict[str, float]) -> None:
    """Create a 3-panel plot showing AUC-ROC, AUC-PR, and F1 over time."""
    colors = {"MLP": "#3498db", "GCN": "#2ecc71", "GAT": "#e74c3c"}
    metrics = [
        ("auc_roc", "AUC-ROC"),
        ("auc_pr", "AUC-PR (Average Precision)"),
        ("f1_illicit", "F1 Score (Illicit @ Val-Optimal Threshold)"),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    for ax, (col, title) in zip(axes, metrics):
        for model_name in ["MLP", "GCN", "GAT"]:
            sub = df[df["model"] == model_name].sort_values("timestep")
            label = f"{model_name} (t*={opt_thresholds[model_name]:.2f})"
            ax.plot(
                sub["timestep"],
                sub[col],
                marker="o",
                linewidth=2,
                markersize=5,
                color=colors[model_name],
                label=label,
            )
        ax.set_ylabel(title, fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0.0, 1.05)
        ax.legend(loc="lower left", ncol=3, fontsize=9)

    axes[0].set_title(
        "NexusGuard — Temporal Generalization & Concept Drift (Timesteps 26–43)",
        fontsize=13,
        fontweight="bold",
    )
    axes[-1].set_xlabel("Timestep", fontsize=11)
    plt.tight_layout()

    out_path = FIG_DIR / "06_temporal_drift.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved temporal drift figure to %s", out_path)


if __name__ == "__main__":
    evaluate_temporal_drift()
