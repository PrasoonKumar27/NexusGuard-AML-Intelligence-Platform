"""NexusGuard — Streamlit Dashboard for Fraud Detection Visualization.

Interactive dashboard providing real‑time fraud detection insights,
Risk Contagion Index exploration, community analysis, and model
explainability visualisations.

Run::

    streamlit run src/nexusguard/dashboard/app.py
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

# ──────────────────────────────────────────────────────────────────────
# NexusGuard imports
# ──────────────────────────────────────────────────────────────────────
from nexusguard.data.loader import EllipticDataset
from nexusguard.data.preprocessing import create_temporal_masks, normalize_features
from nexusguard.models.gat import FraudGAT
from nexusguard.risk.rci import RiskContagionIndex
from nexusguard.risk.community import CommunityDetector
from nexusguard.utils.metrics import compute_all_metrics

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NexusGuard — Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ====================================================================
# DATA LOADING (cached)
# ====================================================================

@st.cache_resource
def load_data_and_model(data_dir: str, ckpt_path: str):
    """Load dataset, model, and precompute predictions."""
    dataset = EllipticDataset(data_dir)
    data = dataset.get_full_dataset()

    masks = create_temporal_masks(data.time_step, data.y)
    data.train_mask = masks["train_mask"]
    data.val_mask = masks["val_mask"]
    data.test_mask = masks["test_mask"]
    data.labeled_mask = masks["labeled_mask"]
    data.x = normalize_features(data.x, method="standard")

    # Load model (infer hidden_channels and num_heads from checkpoint)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = ckpt["model_state_dict"]
    inferred_heads = int(sd["conv1.att_src"].shape[1]) if "conv1.att_src" in sd else 8
    inferred_hidden = int(sd["conv1.bias"].shape[0]) if "conv1.bias" in sd else 64
    model = FraudGAT(
        in_channels=data.x.size(1),
        hidden_channels=inferred_hidden,
        num_heads=inferred_heads,
    )
    model.load_state_dict(sd)
    model.eval()

    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        probs = torch.sigmoid(logits)

    return data, model, probs


@st.cache_data
def compute_rci_cached(_edge_index, _probs, num_nodes, alpha, iterations):
    """Compute RCI with caching."""
    rci_engine = RiskContagionIndex(alpha=alpha, iterations=iterations)
    return rci_engine.compute_with_stats(_edge_index, _probs, num_nodes)


# ====================================================================
# SIDEBAR
# ====================================================================

def render_sidebar():
    """Render sidebar with configuration options."""
    st.sidebar.title("🛡️ NexusGuard")
    st.sidebar.markdown("**GNN-Based Fraud Detection**")
    st.sidebar.divider()

    page = st.sidebar.radio(
        "Navigate",
        ["🏠 Overview", "🔍 Node Inspector", "📊 Risk Analysis",
         "🏘️ Communities", "📈 Model Performance"],
        index=0,
    )

    st.sidebar.divider()
    st.sidebar.markdown("### RCI Parameters")
    alpha = st.sidebar.slider("Alpha (α)", 0.1, 0.9, 0.6, 0.05,
                               help="Weight for node's own GNN score vs neighbour influence")
    iterations = st.sidebar.slider("Iterations (K)", 1, 10, 3,
                                    help="Number of propagation iterations")

    st.sidebar.divider()
    st.sidebar.markdown(
        "**NexusGuard v1.0** | Phase 1\n\n"
        "Built with PyTorch Geometric, "
        "Graph Attention Networks, and "
        "Risk Contagion Index."
    )

    return page, alpha, iterations


# ====================================================================
# PAGE: OVERVIEW
# ====================================================================

def page_overview(data, probs, rci_stats):
    """Dashboard overview with key metrics."""
    st.title("🛡️ NexusGuard Dashboard")
    st.markdown("### Real-Time GNN-Based Bitcoin Fraud Detection")
    st.divider()

    # Key metrics row
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Nodes", f"{data.num_nodes:,}")
    with col2:
        st.metric("Total Edges", f"{data.edge_index.size(1):,}")
    with col3:
        st.metric("High Risk Nodes", f"{rci_stats['high_risk_count']:,}",
                   delta=f"{rci_stats['high_risk_count']/data.num_nodes*100:.1f}%")
    with col4:
        n_illicit = int((data.y == 1).sum().item())
        st.metric("Known Illicit", f"{n_illicit:,}")

    st.divider()

    # Risk distribution
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Risk Score Distribution")
        rci_scores = rci_stats["rci_scores"].numpy()

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(rci_scores, bins=50, color="#9b59b6", alpha=0.8, edgecolor="#333")
        ax.axvline(0.4, color="#e67e22", linestyle="--", label="Medium (0.4)")
        ax.axvline(0.7, color="#e74c3c", linestyle="--", label="High (0.7)")
        ax.set_xlabel("RCI Score")
        ax.set_ylabel("Node Count")
        ax.legend()
        ax.set_facecolor("#1a1a2e")
        fig.patch.set_facecolor("#0e0e1a")
        ax.tick_params(colors="#cccccc")
        ax.xaxis.label.set_color("#cccccc")
        ax.yaxis.label.set_color("#cccccc")
        st.pyplot(fig)
        plt.close(fig)

    with col_right:
        st.subheader("Label Distribution")
        labels = data.y.numpy()
        counts = {
            "Licit (0)": int((labels == 0).sum()),
            "Illicit (1)": int((labels == 1).sum()),
            "Unknown (-1)": int((labels == -1).sum()),
        }

        fig, ax = plt.subplots(figsize=(8, 4))
        colors = ["#2ecc71", "#e74c3c", "#95a5a6"]
        bars = ax.bar(counts.keys(), counts.values(), color=colors, alpha=0.85)
        for bar, val in zip(bars, counts.values()):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 500,
                    f"{val:,}", ha="center", va="bottom", color="#eeeeee", fontsize=10)
        ax.set_ylabel("Count")
        ax.set_facecolor("#1a1a2e")
        fig.patch.set_facecolor("#0e0e1a")
        ax.tick_params(colors="#cccccc")
        ax.yaxis.label.set_color("#cccccc")
        st.pyplot(fig)
        plt.close(fig)

    # Risk breakdown
    st.divider()
    st.subheader("Risk Breakdown")
    risk_df = pd.DataFrame({
        "Category": ["🔴 High Risk (>0.7)", "🟡 Medium Risk (0.4–0.7)", "🟢 Low Risk (≤0.4)"],
        "Count": [rci_stats["high_risk_count"], rci_stats["medium_risk_count"],
                  rci_stats["low_risk_count"]],
        "Percentage": [
            f"{rci_stats['high_risk_count']/data.num_nodes*100:.1f}%",
            f"{rci_stats['medium_risk_count']/data.num_nodes*100:.1f}%",
            f"{rci_stats['low_risk_count']/data.num_nodes*100:.1f}%",
        ],
    })
    st.dataframe(risk_df, use_container_width=True, hide_index=True)


# ====================================================================
# PAGE: NODE INSPECTOR
# ====================================================================

def page_node_inspector(data, probs, rci_scores):
    """Inspect individual nodes."""
    st.title("🔍 Node Inspector")
    st.markdown("Examine individual transaction nodes and their fraud risk scores.")
    st.divider()

    node_id = st.number_input(
        "Enter Node ID", min_value=0, max_value=data.num_nodes - 1,
        value=0, step=1,
    )

    col1, col2 = st.columns(2)

    prob = probs[node_id].item()
    rci = rci_scores[node_id].item()
    true_label = int(data.y[node_id].item())
    timestep = int(data.time_step[node_id].item())

    with col1:
        st.subheader("Node Details")
        st.metric("GNN Probability", f"{prob:.4f}")
        st.metric("RCI Score", f"{rci:.4f}")
        st.metric("Predicted Class", "🔴 Illicit" if prob > 0.5 else "🟢 Licit")

    with col2:
        st.subheader("Ground Truth")
        label_str = {0: "🟢 Licit", 1: "🔴 Illicit", -1: "❓ Unknown"}.get(true_label, "?")
        st.metric("True Label", label_str)
        st.metric("Time Step", timestep)

        # Neighbours
        mask = (data.edge_index[0] == node_id) | (data.edge_index[1] == node_id)
        n_neighbours = mask.sum().item()
        st.metric("Connections", n_neighbours)

    # Neighbour analysis
    if n_neighbours > 0:
        st.divider()
        st.subheader("Connected Nodes")

        neighbour_edges = data.edge_index[:, mask]
        neighbour_ids = set()
        for i in range(neighbour_edges.size(1)):
            s, d = neighbour_edges[0, i].item(), neighbour_edges[1, i].item()
            if s != node_id:
                neighbour_ids.add(s)
            if d != node_id:
                neighbour_ids.add(d)

        neighbour_data = []
        for nid in sorted(neighbour_ids)[:20]:
            neighbour_data.append({
                "Node ID": nid,
                "GNN Prob": f"{probs[nid].item():.4f}",
                "RCI Score": f"{rci_scores[nid].item():.4f}",
                "Pred Class": "Illicit" if probs[nid].item() > 0.5 else "Licit",
                "True Label": {0: "Licit", 1: "Illicit", -1: "Unknown"}.get(
                    int(data.y[nid].item()), "?"),
            })

        st.dataframe(pd.DataFrame(neighbour_data), use_container_width=True,
                      hide_index=True)


# ====================================================================
# PAGE: RISK ANALYSIS
# ====================================================================

def page_risk_analysis(data, probs, rci_scores, rci_stats, alpha, iterations):
    """RCI analysis and comparison."""
    st.title("📊 Risk Contagion Index Analysis")
    st.markdown(
        f"**Current config:** α={alpha}, K={iterations} | "
        f"Mean RCI={rci_stats['mean']:.4f}, Std={rci_stats['std']:.4f}"
    )
    st.divider()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("🔴 High Risk", f"{rci_stats['high_risk_count']:,}")
    with col2:
        st.metric("🟡 Medium Risk", f"{rci_stats['medium_risk_count']:,}")
    with col3:
        st.metric("🟢 Low Risk", f"{rci_stats['low_risk_count']:,}")

    st.divider()

    # GAT raw vs RCI comparison on test set
    st.subheader("GAT Raw vs RCI-Enhanced (Test Set)")

    test_labeled = data.test_mask & data.labeled_mask
    test_y = data.y[test_labeled].numpy()
    test_probs = probs[test_labeled].numpy()
    test_rci = rci_scores[test_labeled].numpy()

    from sklearn.metrics import average_precision_score, f1_score

    gat_ap = average_precision_score(test_y, test_probs)
    rci_ap = average_precision_score(test_y, test_rci)
    gat_f1 = f1_score(test_y, (test_probs > 0.5).astype(int))
    rci_f1 = f1_score(test_y, (test_rci > 0.5).astype(int))

    comp_df = pd.DataFrame({
        "Metric": ["AUC-PR", "F1 (Illicit)"],
        "GAT Raw": [f"{gat_ap:.4f}", f"{gat_f1:.4f}"],
        "RCI-Enhanced": [f"{rci_ap:.4f}", f"{rci_f1:.4f}"],
        "Δ": [f"{rci_ap - gat_ap:+.4f}", f"{rci_f1 - gat_f1:+.4f}"],
    })
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    # Top risk nodes
    st.divider()
    st.subheader("Top 20 Highest-Risk Nodes")

    top_indices = torch.argsort(rci_scores, descending=True)[:20]
    top_data = []
    for idx in top_indices:
        i = idx.item()
        top_data.append({
            "Node ID": i,
            "GNN Prob": f"{probs[i].item():.4f}",
            "RCI Score": f"{rci_scores[i].item():.4f}",
            "True Label": {0: "Licit", 1: "Illicit", -1: "Unknown"}.get(
                int(data.y[i].item()), "?"),
            "Time Step": int(data.time_step[i].item()),
        })
    st.dataframe(pd.DataFrame(top_data), use_container_width=True, hide_index=True)


# ====================================================================
# PAGE: COMMUNITIES
# ====================================================================

@st.cache_data
def detect_communities_cached(_edge_index, num_nodes, _rci_scores, threshold):
    """Run Louvain with caching."""
    detector = CommunityDetector(risk_threshold=threshold)
    labels = detector.detect_communities(_edge_index, num_nodes)
    stats = detector.compute_community_risk(labels, _rci_scores)
    flagged = detector.get_flagged_communities(stats)
    return labels, stats, flagged


def page_communities(data, rci_scores):
    """Community detection and analysis."""
    st.title("🏘️ Community Detection")
    st.markdown("Louvain community detection with risk‑based flagging.")
    st.divider()

    threshold = st.slider("Risk Threshold", 0.1, 0.9, 0.4, 0.05)

    with st.spinner("Running Louvain community detection..."):
        labels, stats, flagged = detect_communities_cached(
            data.edge_index, data.num_nodes, rci_scores, threshold,
        )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Communities", len(stats))
    with col2:
        st.metric("Flagged (High Risk)", len(flagged))
    with col3:
        avg_size = np.mean([s["size"] for s in stats.values()])
        st.metric("Avg Community Size", f"{avg_size:.0f}")

    st.divider()
    st.subheader("Top 15 Riskiest Communities")

    sorted_stats = sorted(stats.items(), key=lambda x: x[1]["mean_risk"],
                           reverse=True)[:15]
    comm_data = []
    for cid, s in sorted_stats:
        comm_data.append({
            "Community": cid,
            "Size": s["size"],
            "Mean Risk": f"{s['mean_risk']:.4f}",
            "Max Risk": f"{s['max_risk']:.4f}",
            "High Risk Nodes": s["high_risk_count"],
            "Flagged": "🔴 Yes" if s["is_flagged"] else "🟢 No",
        })
    st.dataframe(pd.DataFrame(comm_data), use_container_width=True, hide_index=True)


# ====================================================================
# PAGE: MODEL PERFORMANCE
# ====================================================================

def _resolve_project_root() -> Path:
    """Locate the NexusGuard project root directory."""
    for base in [Path("."), Path(".."), Path("../.."),
                 Path("/Users/prasoonkumar/.gemini/antigravity/scratch/nexusguard")]:
        if (base / "data").exists() and (base / "checkpoints" / "gat_best.pt").exists():
            return base
    return Path(".")


def page_model_performance(data, probs):
    """Model performance metrics and comparison."""
    st.title("📈 Model Performance")
    st.markdown("Comprehensive evaluation across all models (MLP, GCN, GAT).")
    st.divider()

    root = _resolve_project_root()
    fig_dir = root / "results" / "figures"

    # Load comparison CSV if available
    comp_path = fig_dir / "03_model_comparison.csv"
    if comp_path.exists():
        df = pd.read_csv(comp_path, index_col=0)
        st.subheader("Model Comparison — MLP vs GCN vs GAT (t=0.5)")
        st.dataframe(df, use_container_width=True)
    else:
        st.subheader("Model Comparison — MLP vs GCN vs GAT (t=0.5)")
        df = pd.DataFrame({
            "AUC-ROC": [0.8026, 0.8219, 0.8048],
            "AUC-PR": [0.5172, 0.5058, 0.4501],
            "F1 (Illicit)": [0.2831, 0.4004, 0.2940],
            "Precision": [0.1713, 0.2692, 0.1802],
            "Recall": [0.8158, 0.7814, 0.7974],
        }, index=["MLP", "GCN", "GAT"])
        st.dataframe(df, use_container_width=True)

    st.divider()

    # Key insights
    st.subheader("Key Insights")
    st.markdown("""
    - **MLP (4-layer + BatchNorm)** is a strong tabular baseline: **AUC-ROC 0.803**,
      **AUC-PR 0.517**, and **F1 0.579** at its optimal validation threshold.
    - **GCN (3-layer + skip & residual connections)** achieves the best **AUC-ROC (0.822)**
      and best default-threshold **F1 (0.400)**, beating the MLP by combining rich local
      features with graph neighborhood structure.
    - **GAT (2-layer + skip connection, hidden=64, dropout=0.6)** reaches **AUC-ROC 0.805**
      and **79.7% recall**; simpler aggregations (GCN) generalize slightly better on the
      sparse Elliptic temporal shift.
    - **Class weighting & calibration**: Switching from raw `pos_weight` (9.67) to
      `sqrt(pos_weight)` (3.11) and sweeping the PR curve for the optimal threshold
      significantly reduced false positives across all models.
    """)

    # Display saved figures if available
    st.divider()
    st.subheader("Training Curves & Visualisations")

    figures = [
        ("03_pr_curves.png", "Precision-Recall Curves — All Models"),
        ("03_roc_curves.png", "ROC Curves — All Models"),
        ("03_gat_confusion_matrix.png", "GAT Confusion Matrix"),
        ("04_rci_distribution.png", "RCI Score Distribution"),
        ("04_community_graph.png", "Community Detection — Timestep 1"),
        ("06_temporal_drift.png", "Temporal Performance & Concept Drift (Timesteps 26–43)"),
    ]

    for fname, caption in figures:
        fpath = fig_dir / fname
        if fpath.exists():
            st.image(str(fpath), caption=caption, use_container_width=True)


# ====================================================================
# MAIN
# ====================================================================

def main() -> None:
    """Main application entry point."""
    page, alpha, iterations = render_sidebar()

    # Resolve paths
    data_dir = "data"
    ckpt_path = "checkpoints/gat_best.pt"

    # Try relative paths from different locations
    for base in [Path("."), Path(".."), Path("../.."),
                 Path("/Users/prasoonkumar/.gemini/antigravity/scratch/nexusguard")]:
        if (base / data_dir).exists() and (base / ckpt_path).exists():
            data_dir = str(base / data_dir)
            ckpt_path = str(base / ckpt_path)
            break

    try:
        data, model, probs = load_data_and_model(data_dir, ckpt_path)
    except Exception as exc:
        st.error(f"Failed to load model/data: {exc}")
        st.info(f"Looking for data in: {data_dir}")
        st.info(f"Looking for checkpoint in: {ckpt_path}")
        return

    # Compute RCI
    rci_result = compute_rci_cached(
        data.edge_index, probs, data.num_nodes, alpha, iterations,
    )
    rci_scores = rci_result["rci_scores"]

    # Route to page
    if page == "🏠 Overview":
        page_overview(data, probs, rci_result)
    elif page == "🔍 Node Inspector":
        page_node_inspector(data, probs, rci_scores)
    elif page == "📊 Risk Analysis":
        page_risk_analysis(data, probs, rci_scores, rci_result, alpha, iterations)
    elif page == "🏘️ Communities":
        page_communities(data, rci_scores)
    elif page == "📈 Model Performance":
        page_model_performance(data, probs)


if __name__ == "__main__":
    main()
