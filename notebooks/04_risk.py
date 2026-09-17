#!/usr/bin/env python3
"""
===========================================================================
NexusGuard — 04 Risk Contagion Index & Community Detection
===========================================================================

Loads the trained GAT model from ``03_gat.py``, computes the Risk
Contagion Index (RCI) to propagate fraud risk through the transaction
graph, and runs Louvain community detection to identify clusters of
coordinated illicit activity.

Outputs
-------
  Figures:
    ../results/figures/04_rci_distribution.png
    ../results/figures/04_rci_heatmap.png
    ../results/figures/04_community_graph.png
    ../results/figures/04_gat_vs_rci.png
    ../results/figures/04_community_risk_dist.png
    ../results/figures/04_top_communities.png

  Data:
    ../results/figures/04_rci_scores.npz

  Logs:
    ../experiments/experiment_log.csv

Usage
-----
    cd notebooks/
    python 04_risk.py                      # default: ../data/
    python 04_risk.py --data-dir /path/to/data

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
from nexusguard.data.preprocessing import (
    create_temporal_masks,
    normalize_features,
    get_edge_index_for_timestep,
)
from nexusguard.models.gat import FraudGAT
from nexusguard.risk.rci import RiskContagionIndex
from nexusguard.risk.community import CommunityDetector
from nexusguard.utils.metrics import compute_all_metrics
from nexusguard.utils.viz import plot_rci_heatmap, plot_community_graph
from nexusguard.utils.experiment_log import ExperimentLogger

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
log = logging.getLogger("nexusguard.04_risk")

# ──────────────────────────────────────────────────────────────────────
# Global plot style (dark aesthetic matching previous notebooks)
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
CLR_GAT = "#2ecc71"    # green
CLR_RCI = "#9b59b6"    # purple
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
    checkpoint_path: Path,
    prev_pred_path: Path,
) -> Tuple[Any, Any, Any, np.ndarray, np.ndarray, torch.Tensor]:
    """Load dataset, trained GAT model, and compute GNN predictions.

    Returns:
        (data, dataset, model, gnn_probs, prev_gat_y_true, labeled_mask)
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
    data.labeled_mask = masks["labeled_mask"]

    print(f"\n  Temporal split:")
    print(f"    Train nodes (t 1-20):  {int(data.train_mask.sum()):,}")
    print(f"    Val   nodes (t 21-25): {int(data.val_mask.sum()):,}")
    print(f"    Test  nodes (t 26-43): {int(data.test_mask.sum()):,}")
    print(f"    Labeled total:         {int(data.labeled_mask.sum()):,}")

    # --- Feature normalisation ----------------------------------------
    data.x = normalize_features(data.x, method="standard")
    print(f"  Applied standard (z-score) feature normalisation.")

    # --- Load trained GAT model ---------------------------------------
    print(f"\n  Loading GAT checkpoint from {checkpoint_path} ...")
    model = FraudGAT(
        in_channels=data.x.size(1),
        hidden_channels=128,
        num_heads=8,
    )
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"  ✔ GAT model loaded ({sum(p.numel() for p in model.parameters()):,} params)")

    # --- Get GNN predictions for ALL nodes ----------------------------
    print(f"  Computing GNN predictions for all {data.num_nodes:,} nodes ...")
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        gnn_probs = torch.sigmoid(logits).squeeze().numpy()
    print(f"  GNN prob stats: mean={gnn_probs.mean():.4f}, "
          f"std={gnn_probs.std():.4f}, max={gnn_probs.max():.4f}")

    # --- Load previous GAT predictions for comparison -----------------
    prev_gat_y_true = None
    if prev_pred_path.exists():
        npz = np.load(prev_pred_path)
        prev_gat_y_true = npz["gat_y_true"]
        print(f"  Loaded previous GAT predictions from {prev_pred_path}")
        print(f"    Test samples: {len(prev_gat_y_true):,}")
    else:
        log.warning("Previous predictions not found at %s", prev_pred_path)
        print(f"  ⚠ Previous predictions not found at {prev_pred_path}")

    return data, dataset, model, gnn_probs, prev_gat_y_true, data.labeled_mask


# ====================================================================
# §2  RISK CONTAGION INDEX
# ====================================================================

def compute_rci(
    data: Any,
    gnn_probs: np.ndarray,
    fig_dir: Path,
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Compute RCI scores with ablation over alpha and iterations.

    Returns:
        (rci_scores, ablation_df)
    """
    _print_header("§2  RISK CONTAGION INDEX")

    # --- Default RCI computation --------------------------------------
    rci_engine = RiskContagionIndex(alpha=0.6, iterations=3)
    print(f"  {rci_engine}")

    gnn_tensor = torch.from_numpy(gnn_probs).float()
    rci_result = rci_engine.compute_with_stats(
        data.edge_index, gnn_tensor, data.num_nodes,
    )
    rci_scores = rci_result["rci_scores"].numpy()

    print(f"\n  RCI Statistics (alpha=0.6, iterations=3):")
    print(f"    Mean:  {rci_result['mean']:.4f}")
    print(f"    Std:   {rci_result['std']:.4f}")
    print(f"    Max:   {rci_result['max']:.4f}")
    print(f"    Min:   {rci_result['min']:.4f}")
    print(f"    High risk  (>0.7): {rci_result['high_risk_count']:,}")
    print(f"    Medium risk (0.4–0.7): {rci_result['medium_risk_count']:,}")
    print(f"    Low risk   (≤0.4): {rci_result['low_risk_count']:,}")

    # --- Ablation: alpha × iterations ---------------------------------
    print(f"\n  ── RCI Ablation Study ──\n")

    alpha_values = [0.3, 0.5, 0.6, 0.7, 0.9]
    iter_values = [1, 2, 3, 5, 10]

    # Evaluate on test set: intersection of test_mask and labeled_mask
    test_labeled_mask = data.test_mask & data.labeled_mask
    test_idx = test_labeled_mask.nonzero(as_tuple=True)[0].numpy()
    test_y = data.y[test_labeled_mask].numpy()

    # Filter out any remaining -1 labels (safety)
    known = test_y != -1
    test_idx_known = test_idx[known]
    test_y_known = test_y[known]

    # Baseline: raw GAT AUC-PR on test
    gat_test_probs = gnn_probs[test_idx_known]
    gat_test_metrics = compute_all_metrics(test_y_known, gat_test_probs)
    gat_aucpr = gat_test_metrics.get("auc_pr", 0.0)
    gat_f1 = gat_test_metrics.get("f1_illicit", 0.0)
    print(f"  Baseline GAT on test: AUC-PR={gat_aucpr:.4f}  F1={gat_f1:.4f}")

    ablation_rows: List[Dict[str, Any]] = []
    for alpha in alpha_values:
        for n_iter in iter_values:
            engine = RiskContagionIndex(alpha=alpha, iterations=n_iter)
            rci_t = engine.compute(data.edge_index, gnn_tensor, data.num_nodes)
            rci_np = rci_t.numpy()

            rci_test = rci_np[test_idx_known]
            rci_metrics = compute_all_metrics(test_y_known, rci_test)
            rci_aucpr = rci_metrics.get("auc_pr", 0.0)
            rci_f1 = rci_metrics.get("f1_illicit", 0.0)

            ablation_rows.append({
                "Alpha": alpha,
                "Iterations": n_iter,
                "RCI AUC-PR": rci_aucpr,
                "RCI F1": rci_f1,
                "GAT AUC-PR": gat_aucpr,
                "Δ AUC-PR": rci_aucpr - gat_aucpr,
            })

    ablation_df = pd.DataFrame(ablation_rows)

    print(f"\n  Ablation Results (test set, {len(test_y_known):,} labeled nodes):")
    print(f"  {'Alpha':<7} {'Iters':<7} {'RCI AUC-PR':<12} {'RCI F1':<10} {'Δ AUC-PR':<10}")
    print(f"  {'-'*55}")
    for _, row in ablation_df.iterrows():
        delta_str = f"{row['Δ AUC-PR']:+.4f}"
        print(f"  {row['Alpha']:<7.1f} {int(row['Iterations']):<7d} "
              f"{row['RCI AUC-PR']:<12.4f} {row['RCI F1']:<10.4f} {delta_str:<10}")

    # Best ablation config
    best_row = ablation_df.loc[ablation_df["RCI AUC-PR"].idxmax()]
    print(f"\n  Best config: alpha={best_row['Alpha']:.1f}, "
          f"iters={int(best_row['Iterations'])}")
    print(f"    RCI AUC-PR={best_row['RCI AUC-PR']:.4f}  "
          f"(Δ={best_row['Δ AUC-PR']:+.4f} vs GAT)")

    # --- Compare test metrics: GAT raw vs RCI-enhanced ----------------
    print(f"\n  ── GAT Raw vs RCI-Enhanced (test set) ──\n")
    rci_test_scores = rci_scores[test_idx_known]
    rci_test_metrics = compute_all_metrics(test_y_known, rci_test_scores)

    print(f"  {'Metric':<20} {'GAT Raw':<12} {'RCI (α=0.6, K=3)':<18} {'Δ':<10}")
    print(f"  {'-'*60}")
    for metric_key, metric_name in [
        ("auc_pr", "AUC-PR"),
        ("auc_roc", "AUC-ROC"),
        ("f1_illicit", "F1 (Illicit)"),
        ("precision_illicit", "Precision"),
        ("recall_illicit", "Recall"),
    ]:
        gat_val = gat_test_metrics.get(metric_key, 0.0)
        rci_val = rci_test_metrics.get(metric_key, 0.0)
        delta = rci_val - gat_val
        print(f"  {metric_name:<20} {gat_val:<12.4f} {rci_val:<18.4f} {delta:+.4f}")

    return rci_scores, ablation_df


# ====================================================================
# §3  COMMUNITY DETECTION
# ====================================================================

def detect_communities(
    data: Any,
    rci_scores: np.ndarray,
) -> Tuple[np.ndarray, Dict[int, Dict[str, float]], np.ndarray, Dict[int, Dict[str, float]]]:
    """Run community detection on per-timestep subgraphs.

    Returns:
        (ts1_labels, ts1_stats, subset_labels, subset_stats)
        where ts1_* is for timestep 1 demo, and subset_* is for
        test timesteps 26-30.
    """
    _print_header("§3  COMMUNITY DETECTION")

    detector = CommunityDetector(risk_threshold=0.4)
    print(f"  {detector}")

    # --- Demo: single timestep (timestep 1, ~8K nodes) ----------------
    print(f"\n  ── Demo: Timestep 1 ──\n")

    ts1_mask = data.time_step == 1
    ts1_nodes = ts1_mask.nonzero(as_tuple=True)[0]
    ts1_edge_index = get_edge_index_for_timestep(
        data.edge_index, data.time_step, timestep=1,
    )

    # Remap edges to local indices for the subgraph
    node_map = {int(n): i for i, n in enumerate(ts1_nodes.tolist())}
    n_ts1 = len(ts1_nodes)

    ts1_edges_local = []
    for s, d in zip(ts1_edge_index[0].tolist(), ts1_edge_index[1].tolist()):
        if s in node_map and d in node_map:
            ts1_edges_local.append((node_map[s], node_map[d]))

    if ts1_edges_local:
        ts1_local_edge_index = torch.tensor(ts1_edges_local, dtype=torch.long).t()
    else:
        ts1_local_edge_index = torch.zeros((2, 0), dtype=torch.long)

    ts1_labels = detector.detect_communities(ts1_local_edge_index, n_ts1)
    ts1_rci = rci_scores[ts1_nodes.numpy()]
    ts1_stats = detector.compute_community_risk(ts1_labels, ts1_rci)

    n_ts1_communities = len(ts1_stats)
    n_ts1_flagged = sum(1 for s in ts1_stats.values() if s["is_flagged"])
    print(f"  Timestep 1: {n_ts1:,} nodes, {ts1_local_edge_index.size(1):,} edges")
    print(f"  Communities: {n_ts1_communities}, Flagged: {n_ts1_flagged}")
    print()
    print(detector.get_community_summary(ts1_stats))

    # --- Subset: test timesteps 26-30 ---------------------------------
    print(f"\n  ── Test Timesteps 26–30 ──\n")

    subset_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    for ts in range(26, 31):
        subset_mask |= (data.time_step == ts)

    subset_nodes = subset_mask.nonzero(as_tuple=True)[0]
    n_subset = len(subset_nodes)

    # Collect edges for timesteps 26-30
    subset_edges_list = []
    for ts in range(26, 31):
        ts_edges = get_edge_index_for_timestep(
            data.edge_index, data.time_step, timestep=ts,
        )
        subset_edges_list.append(ts_edges)

    if subset_edges_list:
        subset_edge_index = torch.cat(subset_edges_list, dim=1)
    else:
        subset_edge_index = torch.zeros((2, 0), dtype=torch.long)

    # Remap to local indices
    subset_node_map = {int(n): i for i, n in enumerate(subset_nodes.tolist())}
    subset_edges_local = []
    for s, d in zip(subset_edge_index[0].tolist(), subset_edge_index[1].tolist()):
        if s in subset_node_map and d in subset_node_map:
            subset_edges_local.append((subset_node_map[s], subset_node_map[d]))

    if subset_edges_local:
        subset_local_edge_index = torch.tensor(subset_edges_local, dtype=torch.long).t()
    else:
        subset_local_edge_index = torch.zeros((2, 0), dtype=torch.long)

    subset_labels = detector.detect_communities(subset_local_edge_index, n_subset)
    subset_rci = rci_scores[subset_nodes.numpy()]
    subset_stats = detector.compute_community_risk(subset_labels, subset_rci)

    n_subset_communities = len(subset_stats)
    n_subset_flagged = sum(1 for s in subset_stats.values() if s["is_flagged"])
    print(f"  Timesteps 26-30: {n_subset:,} nodes, "
          f"{subset_local_edge_index.size(1):,} edges")
    print(f"  Communities: {n_subset_communities}, Flagged: {n_subset_flagged}")

    # Print top 10 riskiest
    ranked = sorted(
        subset_stats.items(),
        key=lambda kv: kv[1]["mean_risk"],
        reverse=True,
    )[:10]

    print(f"\n  Top 10 Riskiest Communities (t26-30):")
    print(f"  {'ID':>4}  {'Size':>6}  {'Mean':>6}  {'Max':>6}  {'#High':>5}  {'Flag':>4}")
    print(f"  {'-'*42}")
    for cid, s in ranked:
        flag_str = " ✓" if s["is_flagged"] else ""
        print(f"  {cid:>4}  {int(s['size']):>6}  "
              f"{s['mean_risk']:>6.3f}  {s['max_risk']:>6.3f}  "
              f"{int(s['high_risk_count']):>5}{flag_str:>5}")

    return ts1_labels, ts1_stats, subset_labels, subset_stats


# ====================================================================
# §4  RCI + COMMUNITY ANALYSIS
# ====================================================================

def cross_reference_analysis(
    data: Any,
    rci_scores: np.ndarray,
    gnn_probs: np.ndarray,
    subset_labels: np.ndarray,
    subset_stats: Dict[int, Dict[str, float]],
) -> pd.DataFrame:
    """Cross-reference communities with RCI scores; evaluate detection.

    Returns:
        top_communities_df: DataFrame of top 10 communities by mean RCI.
    """
    _print_header("§4  RCI + COMMUNITY ANALYSIS")

    # --- Which communities contain the most high-RCI nodes? -----------
    print(f"  ── Cross-reference: Communities × RCI ──\n")

    # Work on test timesteps 26-30 subset
    subset_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    for ts in range(26, 31):
        subset_mask |= (data.time_step == ts)
    subset_nodes = subset_mask.nonzero(as_tuple=True)[0].numpy()

    # Build top-10 table
    rows: List[Dict[str, Any]] = []
    ranked = sorted(
        subset_stats.items(),
        key=lambda kv: kv[1]["mean_risk"],
        reverse=True,
    )[:10]

    for cid, s in ranked:
        rows.append({
            "Community": cid,
            "Size": int(s["size"]),
            "Mean Risk": s["mean_risk"],
            "Max Risk": s["max_risk"],
            "High Risk (>0.7)": int(s["high_risk_count"]),
            "Flagged": "✓" if s["is_flagged"] else "",
        })

    top_df = pd.DataFrame(rows)
    print(f"  Top 10 Communities by Mean RCI:")
    print(top_df.to_string(index=False, float_format="%.4f"))

    # --- Metric 1: AUC-PR comparison on labeled test nodes ------------
    print(f"\n  ── Metric 1: Detection AUC-PR Comparison ──\n")

    test_labeled_mask = data.test_mask & data.labeled_mask
    test_idx = test_labeled_mask.nonzero(as_tuple=True)[0].numpy()
    test_y = data.y[test_labeled_mask].numpy()

    known = test_y != -1
    test_idx_known = test_idx[known]
    test_y_known = test_y[known]

    gat_test = gnn_probs[test_idx_known]
    rci_test = rci_scores[test_idx_known]

    gat_m = compute_all_metrics(test_y_known, gat_test)
    rci_m = compute_all_metrics(test_y_known, rci_test)

    print(f"  {'Metric':<20} {'GAT Raw':<12} {'RCI':<12} {'Δ':<10}")
    print(f"  {'-'*50}")
    for metric_key, metric_name in [
        ("auc_pr", "AUC-PR"),
        ("f1_illicit", "F1 (Illicit)"),
        ("recall_illicit", "Recall"),
        ("precision_illicit", "Precision"),
    ]:
        g = gat_m.get(metric_key, 0.0)
        r = rci_m.get(metric_key, 0.0)
        print(f"  {metric_name:<20} {g:<12.4f} {r:<12.4f} {r - g:+.4f}")

    # --- Metric 2: Flagged community precision ------------------------
    print(f"\n  ── Metric 2: Flagged Community Precision ──\n")

    # Among flagged communities, what % of labeled nodes are illicit?
    flagged_ids = [cid for cid, s in subset_stats.items() if s["is_flagged"]]

    if flagged_ids:
        total_labeled_in_flagged = 0
        total_illicit_in_flagged = 0

        for cid in flagged_ids:
            # Nodes in this community (local indices)
            comm_local_nodes = np.where(subset_labels == cid)[0]
            # Map back to global indices
            comm_global_nodes = subset_nodes[comm_local_nodes]

            for gn in comm_global_nodes:
                if data.labeled_mask[gn].item():
                    total_labeled_in_flagged += 1
                    if data.y[gn].item() == 1:
                        total_illicit_in_flagged += 1

        if total_labeled_in_flagged > 0:
            precision = total_illicit_in_flagged / total_labeled_in_flagged
            print(f"  Flagged communities:        {len(flagged_ids)}")
            print(f"  Labeled nodes in flagged:   {total_labeled_in_flagged:,}")
            print(f"  Illicit among labeled:      {total_illicit_in_flagged:,}")
            print(f"  Precision of flagging:      {precision:.4f}")
        else:
            print(f"  No labeled nodes in flagged communities (t26-30).")
    else:
        print(f"  No communities flagged (threshold may be too high).")

    return top_df


# ====================================================================
# §5  VISUALIZATION
# ====================================================================

def create_visualizations(
    data: Any,
    rci_scores: np.ndarray,
    gnn_probs: np.ndarray,
    ts1_labels: np.ndarray,
    ts1_stats: Dict[int, Dict[str, float]],
    subset_stats: Dict[int, Dict[str, float]],
    top_df: pd.DataFrame,
    fig_dir: Path,
) -> None:
    """Generate all visualizations for the risk analysis."""
    _print_header("§5  VISUALIZATION")

    # --- (1) RCI score distribution histogram -------------------------
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(rci_scores, bins=100, color=CLR_RCI, alpha=0.85,
            edgecolor="#1a1a2e", linewidth=0.5)
    ax.axvline(x=0.4, color="#e67e22", linestyle="--", linewidth=1.5,
               label="Medium threshold (0.4)")
    ax.axvline(x=0.7, color=CLR_ILLICIT, linestyle="--", linewidth=1.5,
               label="High threshold (0.7)")
    ax.set_xlabel("RCI Score")
    ax.set_ylabel("Node Count")
    ax.set_title("Risk Contagion Index — Score Distribution", pad=12)
    ax.legend(loc="upper right")
    ax.grid(axis="y", linestyle="--")
    ax.set_axisbelow(True)

    out = fig_dir / "04_rci_distribution.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  ✔ RCI distribution → {out}")

    # --- (2) RCI heatmap on timestep 1 subgraph ----------------------
    import networkx as nx

    ts1_mask = data.time_step == 1
    ts1_nodes = ts1_mask.nonzero(as_tuple=True)[0]
    ts1_edge_index = get_edge_index_for_timestep(
        data.edge_index, data.time_step, timestep=1,
    )

    # Build local graph for layout
    node_map = {int(n): i for i, n in enumerate(ts1_nodes.tolist())}
    G_ts1 = nx.Graph()
    n_ts1 = len(ts1_nodes)
    G_ts1.add_nodes_from(range(n_ts1))
    for s, d in zip(ts1_edge_index[0].tolist(), ts1_edge_index[1].tolist()):
        if s in node_map and d in node_map:
            G_ts1.add_edge(node_map[s], node_map[d])

    print(f"  Computing spring layout for timestep 1 ({n_ts1} nodes) ...")
    pos = nx.spring_layout(G_ts1, seed=42, k=0.5, iterations=50)

    # RCI scores for timestep 1 nodes
    ts1_rci = rci_scores[ts1_nodes.numpy()]

    out_heatmap = str(fig_dir / "04_rci_heatmap.png")
    plot_rci_heatmap(
        node_scores=ts1_rci,
        positions=pos,
        title="RCI Heatmap — Timestep 1",
        save_path=out_heatmap,
    )
    print(f"  ✔ RCI heatmap → {out_heatmap}")

    # --- (3) Community graph on timestep 1 ----------------------------
    if ts1_nodes.numel() > 0:
        ts1_edges_local = []
        for s, d in zip(ts1_edge_index[0].tolist(), ts1_edge_index[1].tolist()):
            if s in node_map and d in node_map:
                ts1_edges_local.append((node_map[s], node_map[d]))

        if ts1_edges_local:
            ts1_local_ei = torch.tensor(ts1_edges_local, dtype=torch.long).t()
        else:
            ts1_local_ei = torch.zeros((2, 0), dtype=torch.long)

        out_community = str(fig_dir / "04_community_graph.png")
        plot_community_graph(
            edge_index=ts1_local_ei,
            community_labels=ts1_labels,
            risk_scores=ts1_rci,
            title="Community Detection — Timestep 1",
            save_path=out_community,
        )
        print(f"  ✔ Community graph → {out_community}")

    # --- (4) GAT raw vs RCI-enhanced bar chart ------------------------
    test_labeled_mask = data.test_mask & data.labeled_mask
    test_idx = test_labeled_mask.nonzero(as_tuple=True)[0].numpy()
    test_y = data.y[test_labeled_mask].numpy()
    known = test_y != -1
    test_idx_known = test_idx[known]
    test_y_known = test_y[known]

    gat_test = gnn_probs[test_idx_known]
    rci_test = rci_scores[test_idx_known]

    gat_m = compute_all_metrics(test_y_known, gat_test)
    rci_m = compute_all_metrics(test_y_known, rci_test)

    metrics_to_plot = ["auc_pr", "f1_illicit"]
    metric_labels = ["AUC-PR", "F1 (Illicit)"]
    gat_vals = [gat_m.get(k, 0.0) for k in metrics_to_plot]
    rci_vals = [rci_m.get(k, 0.0) for k in metrics_to_plot]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(metric_labels))
    bar_width = 0.35

    bars1 = ax.bar(x - bar_width / 2, gat_vals, bar_width, color=CLR_GAT,
                   alpha=0.85, edgecolor="#1a1a2e", linewidth=1.2, label="GAT Raw")
    bars2 = ax.bar(x + bar_width / 2, rci_vals, bar_width, color=CLR_RCI,
                   alpha=0.85, edgecolor="#1a1a2e", linewidth=1.2, label="RCI-Enhanced")

    # Annotate bars
    for bar, val in zip(bars1, gat_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.4f}", ha="center", va="bottom", fontsize=9,
                color="#eeeeee")
    for bar, val in zip(bars2, rci_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.4f}", ha="center", va="bottom", fontsize=9,
                color="#eeeeee")

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylabel("Score")
    ax.set_title("GAT Raw vs RCI-Enhanced — Test Set", pad=12)
    ax.legend(loc="upper right")
    ax.grid(axis="y", linestyle="--")
    ax.set_axisbelow(True)

    out = fig_dir / "04_gat_vs_rci.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  ✔ GAT vs RCI comparison → {out}")

    # --- (5) Community risk distribution histogram --------------------
    mean_risks = [s["mean_risk"] for s in subset_stats.values()]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(mean_risks, bins=50, color=CLR_RCI, alpha=0.85,
            edgecolor="#1a1a2e", linewidth=0.5)
    ax.axvline(x=0.4, color=CLR_ILLICIT, linestyle="--", linewidth=1.5,
               label=f"Flagging threshold (0.4)")
    ax.set_xlabel("Mean Community Risk Score")
    ax.set_ylabel("Community Count")
    ax.set_title("Community Risk Distribution — Test Timesteps 26–30", pad=12)
    ax.legend(loc="upper right")
    ax.grid(axis="y", linestyle="--")
    ax.set_axisbelow(True)

    out = fig_dir / "04_community_risk_dist.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  ✔ Community risk distribution → {out}")

    # --- (6) Top 10 communities table as figure -----------------------
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.axis("off")

    # Build table data
    if len(top_df) > 0:
        col_labels = top_df.columns.tolist()
        cell_text = []
        for _, row in top_df.iterrows():
            cells = []
            for col in col_labels:
                val = row[col]
                if isinstance(val, float):
                    cells.append(f"{val:.4f}")
                else:
                    cells.append(str(val))
            cell_text.append(cells)

        table = ax.table(
            cellText=cell_text,
            colLabels=col_labels,
            cellLoc="center",
            loc="center",
        )

        # Style the table
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.0, 1.4)

        # Header styling
        for j in range(len(col_labels)):
            table[0, j].set_facecolor("#2c3e50")
            table[0, j].set_text_props(color="white", fontweight="bold")

        # Alternate row colours
        for i in range(1, len(cell_text) + 1):
            for j in range(len(col_labels)):
                if i % 2 == 0:
                    table[i, j].set_facecolor("#1a1a2e")
                else:
                    table[i, j].set_facecolor("#16213e")
                table[i, j].set_text_props(color="#eeeeee")

    ax.set_title("Top 10 Communities by Mean Risk (Test t26–30)",
                 fontsize=14, pad=20, color="#eeeeee")

    out = fig_dir / "04_top_communities.png"
    fig.savefig(out, facecolor="#0f0f23")
    plt.close(fig)
    print(f"  ✔ Top communities table → {out}")


# ====================================================================
# §6  SUMMARY
# ====================================================================

def print_summary(
    data: Any,
    rci_scores: np.ndarray,
    gnn_probs: np.ndarray,
    subset_stats: Dict[int, Dict[str, float]],
    subset_labels: np.ndarray,
    fig_dir: Path,
    exp_logger: ExperimentLogger,
) -> None:
    """Print key findings and save RCI scores."""
    _print_header("§6  SUMMARY")

    # --- Compute final metrics ----------------------------------------
    test_labeled_mask = data.test_mask & data.labeled_mask
    test_idx = test_labeled_mask.nonzero(as_tuple=True)[0].numpy()
    test_y = data.y[test_labeled_mask].numpy()
    known = test_y != -1
    test_idx_known = test_idx[known]
    test_y_known = test_y[known]

    gat_test = gnn_probs[test_idx_known]
    rci_test = rci_scores[test_idx_known]

    gat_m = compute_all_metrics(test_y_known, gat_test)
    rci_m = compute_all_metrics(test_y_known, rci_test)

    gat_aucpr = gat_m.get("auc_pr", 0.0)
    rci_aucpr = rci_m.get("auc_pr", 0.0)
    gat_f1 = gat_m.get("f1_illicit", 0.0)
    rci_f1 = rci_m.get("f1_illicit", 0.0)

    # Community stats
    n_communities = len(subset_stats)
    n_flagged = sum(1 for s in subset_stats.values() if s["is_flagged"])

    # Flagged community precision
    subset_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    for ts in range(26, 31):
        subset_mask |= (data.time_step == ts)
    subset_nodes = subset_mask.nonzero(as_tuple=True)[0].numpy()

    flagged_ids = [cid for cid, s in subset_stats.items() if s["is_flagged"]]
    precision_flagged = 0.0
    if flagged_ids:
        total_labeled = 0
        total_illicit = 0
        for cid in flagged_ids:
            comm_local = np.where(subset_labels == cid)[0]
            comm_global = subset_nodes[comm_local]
            for gn in comm_global:
                if data.labeled_mask[gn].item():
                    total_labeled += 1
                    if data.y[gn].item() == 1:
                        total_illicit += 1
        if total_labeled > 0:
            precision_flagged = total_illicit / total_labeled

    rci_improves = rci_aucpr > gat_aucpr

    print("  ┌──────────────────────────────────────────────────────────┐")
    print("  │       NexusGuard — RCI & Community Detection Results     │")
    print("  ├──────────────────────────────────────────────────────────┤")
    print(f"  │  GAT Raw → AUC-PR: {gat_aucpr:.4f}   F1: {gat_f1:.4f}"
          f"                │")
    print(f"  │  RCI      → AUC-PR: {rci_aucpr:.4f}   F1: {rci_f1:.4f}"
          f"                │")
    print("  ├──────────────────────────────────────────────────────────┤")
    if rci_improves:
        delta = rci_aucpr - gat_aucpr
        print(f"  │  ✔ RCI improves AUC-PR by +{delta:.4f}                     │")
    else:
        delta = gat_aucpr - rci_aucpr
        print(f"  │  ⚠ RCI does not improve AUC-PR (−{delta:.4f})               │")
    print(f"  │  Communities detected (t26-30):  {n_communities:<5}              │")
    print(f"  │  Communities flagged:             {n_flagged:<5}              │")
    if flagged_ids:
        print(f"  │  Flagged community precision:    {precision_flagged:.4f}             │")
    print("  ├──────────────────────────────────────────────────────────┤")
    print("  │  Next: 05 — advanced temporal modelling and             │")
    print("  │  final model evaluation.                                │")
    print("  └──────────────────────────────────────────────────────────┘")
    print()

    # --- Log experiment -----------------------------------------------
    exp_logger.log(
        model_type="RCI",
        hyperparams={
            "alpha": 0.6,
            "iterations": 3,
            "risk_threshold": 0.4,
            "base_model": "GAT",
        },
        metrics=rci_m,
        notes="RCI propagation on GAT predictions + Louvain community detection",
    )

    # --- Save RCI scores ----------------------------------------------
    rci_path = fig_dir / "04_rci_scores.npz"
    np.savez(
        rci_path,
        rci_scores=rci_scores,
        gnn_probs=gnn_probs,
    )
    print(f"  Saved RCI scores → {rci_path}")


# ====================================================================
# MAIN
# ====================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="NexusGuard — RCI & Community Detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Loads the trained GAT model, computes the Risk Contagion Index
            via iterative propagation, and runs Louvain community detection
            to identify clusters of coordinated illicit activity.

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
    checkpoint_path = base_dir / "checkpoints" / "gat_best.pt"
    prev_pred_path = fig_dir / "03_predictions.npz"
    experiment_log_path = str(base_dir / "experiments" / "experiment_log.csv")

    _safe_mkdir(fig_dir)
    _safe_mkdir(Path(experiment_log_path).parent)

    # --- §1 Setup & Data Loading --------------------------------------
    data, dataset, model, gnn_probs, prev_gat_y_true, labeled_mask = (
        load_and_prepare_data(data_dir, checkpoint_path, prev_pred_path)
    )

    # --- Experiment logger --------------------------------------------
    exp_logger = ExperimentLogger(experiment_log_path)

    # --- §2 Risk Contagion Index --------------------------------------
    rci_scores, ablation_df = compute_rci(data, gnn_probs, fig_dir)

    # --- §3 Community Detection ---------------------------------------
    ts1_labels, ts1_stats, subset_labels, subset_stats = detect_communities(
        data, rci_scores,
    )

    # --- §4 RCI + Community Analysis ----------------------------------
    top_df = cross_reference_analysis(
        data, rci_scores, gnn_probs, subset_labels, subset_stats,
    )

    # --- §5 Visualization ---------------------------------------------
    create_visualizations(
        data, rci_scores, gnn_probs,
        ts1_labels, ts1_stats, subset_stats, top_df, fig_dir,
    )

    # --- §6 Summary ---------------------------------------------------
    print_summary(
        data, rci_scores, gnn_probs,
        subset_stats, subset_labels,
        fig_dir, exp_logger,
    )

    _print_header("DONE")
    print(f"  All figures saved to: {fig_dir.resolve()}")
    print(f"  Experiment log:       {Path(experiment_log_path).resolve()}")
    print()


if __name__ == "__main__":
    main()
