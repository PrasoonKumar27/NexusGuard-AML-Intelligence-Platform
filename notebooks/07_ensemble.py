"""Phase 7 — Ensemble (MLP + GCN), Alert Triage & PSI Drift Analysis.

Combines the strongest tabular baseline (MLP, best AUC-PR) with the
strongest graph model (GCN, best AUC-ROC and drift stability) via a
validation-tuned probability blend:

    p_ens = alpha * p_gcn + (1 - alpha) * p_mlp

All hyperparameters (``alpha`` and classification threshold ``t*``) are
selected **strictly on the validation set** (timesteps 21–25) to avoid
test leakage. Also reports fixed-budget alert triage (``Precision@K``)
and label-free PSI feature drift.

Usage::

    PYTHONPATH=src python3 notebooks/07_ensemble.py
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from nexusguard.data.loader import EllipticDataset
from nexusguard.data.preprocessing import create_temporal_masks, normalize_features
from nexusguard.models.gat import FraudGAT
from nexusguard.models.gcn import FraudGCN
from nexusguard.models.mlp import FraudMLP
from nexusguard.risk.drift import compute_feature_drift_report
from nexusguard.utils.metrics import (
    compute_alert_triage_metrics,
    compute_all_metrics,
    compute_cost_analysis,
    find_optimal_threshold,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CKPT_DIR = PROJECT_ROOT / "checkpoints"
FIG_DIR = PROJECT_ROOT / "results" / "figures"


def _load_model(name: str, in_channels: int) -> torch.nn.Module:
    ckpt = torch.load(str(CKPT_DIR / f"{name.lower()}_best.pt"), map_location="cpu", weights_only=True)
    sd = ckpt["model_state_dict"]
    if name == "MLP":
        model = FraudMLP(in_channels=in_channels, hidden_channels=int(sd["lin1.weight"].shape[0]))
    elif name == "GCN":
        model = FraudGCN(in_channels=in_channels, hidden_channels=int(sd["conv1.lin.weight"].shape[0]))
    elif name == "GAT":
        model = FraudGAT(
            in_channels=in_channels,
            hidden_channels=int(sd["conv1.bias"].shape[0]),
            num_heads=int(sd["conv1.att_src"].shape[1]),
        )
    else:
        raise ValueError(name)
    model.load_state_dict(sd)
    model.eval()
    return model


def run_ensemble_and_triage() -> pd.DataFrame:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    dataset = EllipticDataset(str(DATA_DIR))
    data = dataset.get_full_dataset()
    masks = create_temporal_masks(data.time_step, data.y)
    data.x = normalize_features(data.x, method="standard")

    train_idx = masks["train_mask"].cpu().numpy()
    val_idx = (masks["val_mask"] & masks["labeled_mask"]).cpu().numpy()
    test_idx = (masks["test_mask"] & masks["labeled_mask"]).cpu().numpy()
    y_all = data.y.cpu().numpy()

    probs: Dict[str, np.ndarray] = {}
    for name in ["MLP", "GCN", "GAT"]:
        model = _load_model(name, data.x.size(1))
        with torch.no_grad():
            probs[name] = torch.sigmoid(model(data.x, data.edge_index)).cpu().numpy()

    # Sweep alpha strictly on validation set (maximize AUC-PR)
    alphas = np.linspace(0.0, 1.0, 21)
    best_alpha, best_val_ap = 0.5, -1.0
    for a in alphas:
        blend_val = a * probs["GCN"][val_idx] + (1.0 - a) * probs["MLP"][val_idx]
        ap = float(average_precision_score(y_all[val_idx], blend_val))
        if ap > best_val_ap:
            best_val_ap = ap
            best_alpha = float(a)

    probs["Ensemble (MLP+GCN)"] = (
        best_alpha * probs["GCN"] + (1.0 - best_alpha) * probs["MLP"]
    )
    logger.info(
        "Validation-optimal blend: alpha_GCN=%.2f, alpha_MLP=%.2f (val AUC-PR=%.4f)",
        best_alpha,
        1.0 - best_alpha,
        best_val_ap,
    )

    rows = []
    print("\n=== Final Model & Ensemble Comparison (Test Timesteps 26–43) ===")
    for name, p in probs.items():
        t_opt, _ = find_optimal_threshold(y_all[val_idx], p[val_idx])
        m = compute_all_metrics(y_all[test_idx], p[test_idx], threshold=t_opt)
        triage = compute_alert_triage_metrics(y_all[test_idx], p[test_idx], k_list=(100, 250, 500))
        cost = compute_cost_analysis(y_all[test_idx], p[test_idx], threshold=t_opt, fn_cost=10.0, fp_cost=1.0)

        row = {
            "model": name,
            "opt_threshold": round(t_opt, 4),
            "auc_roc": round(m["auc_roc"], 4),
            "auc_pr": round(m["auc_pr"], 4),
            "f1_opt": round(m["f1_illicit"], 4),
            "precision_opt": round(m["precision_illicit"], 4),
            "recall_opt": round(m["recall_illicit"], 4),
            "precision_at_100": round(triage["top_100"]["precision_at_k"], 4),
            "precision_at_250": round(triage["top_250"]["precision_at_k"], 4),
            "precision_at_500": round(triage["top_500"]["precision_at_k"], 4),
            "cost_savings": round(cost["cost_savings"], 1),
        }
        rows.append(row)
        print(
            f"{name:19s} | AUC-ROC={row['auc_roc']:.4f} | AUC-PR={row['auc_pr']:.4f} | "
            f"F1@t*={row['f1_opt']:.4f} | P@100={row['precision_at_100']:.2%} | "
            f"P@500={row['precision_at_500']:.2%} | Savings={row['cost_savings']:.0f}"
        )

    df = pd.DataFrame(rows)
    csv_path = FIG_DIR / "07_ensemble_results.csv"
    df.to_csv(csv_path, index=False)
    logger.info("Saved ensemble & triage results to %s", csv_path)

    # Label-free PSI drift check (train 1-20 vs late test 35-43)
    x_np = data.x.cpu().numpy()
    t_all = data.time_step.cpu().numpy()
    late_mask = (t_all >= 35) & (t_all <= 43)
    drift_report = compute_feature_drift_report(x_np[train_idx], x_np[late_mask], top_k=5)
    print(
        f"\n=== PSI Feature Drift (Train 1–20 vs Late Test 35–43) ===\n"
        f"Overall Status: {drift_report['overall_status']} | "
        f"Mean PSI={drift_report['mean_psi']:.4f} | Max PSI={drift_report['max_psi']:.4f} | "
        f"Significant Drifted Features={drift_report['significant_drift_count']}/{drift_report['n_features']}"
    )

    # Bar chart comparison
    _plot_comparison(df, best_alpha)
    return df


def _plot_comparison(df: pd.DataFrame, best_alpha: float) -> None:
    metrics = ["auc_roc", "auc_pr", "f1_opt", "precision_at_250"]
    labels = ["AUC-ROC", "AUC-PR", "F1 @ t*", "Precision @ 250"]

    x = np.arange(len(metrics))
    width = 0.2
    colors = ["#3498db", "#2ecc71", "#e74c3c", "#9b59b6"]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for i, (_, row) in enumerate(df.iterrows()):
        vals = [row[m] for m in metrics]
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=row["model"], color=colors[i])
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.015,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title(
        f"NexusGuard — Model vs Ensemble Comparison (alpha_GCN={best_alpha:.2f})",
        fontsize=13,
        fontweight="bold",
    )
    ax.legend(loc="upper right", ncol=2)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    out_path = FIG_DIR / "07_ensemble_comparison.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved ensemble comparison figure to %s", out_path)


if __name__ == "__main__":
    run_ensemble_and_triage()
