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
from nexusguard.explain.sar import (
    extract_top_anomalous_features,
    generate_sar_report,
    render_sar_markdown,
)
from nexusguard.models.gat import FraudGAT
from nexusguard.risk.drift import compute_feature_drift_report
from nexusguard.risk.rci import RiskContagionIndex
from nexusguard.risk.community import CommunityDetector
from nexusguard.utils.feedback import FeedbackStore
from nexusguard.utils.metrics import (
    compute_alert_triage_metrics,
    compute_all_metrics,
    compute_cost_analysis,
)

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
         "🏘️ Communities", "📈 Model Performance", "🛡️ Triage & Drift"],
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

    # Automated SAR Draft + Analyst Feedback Loop
    st.divider()
    st.subheader("📝 Automated SAR Draft & Analyst Review")
    nb_ids_list = []
    if n_neighbours > 0:
        nb_edges = data.edge_index[:, mask]
        nb_ids_list = sorted({
            int(nb_edges[0, i].item()) for i in range(nb_edges.size(1)) if int(nb_edges[0, i].item()) != node_id
        } | {
            int(nb_edges[1, i].item()) for i in range(nb_edges.size(1)) if int(nb_edges[1, i].item()) != node_id
        })
    high_risk_nbs = sum(1 for nid in nb_ids_list if probs[nid].item() > 0.7)
    top_feats = extract_top_anomalous_features(data.x[node_id].cpu().numpy(), top_k=5)
    sar = generate_sar_report(
        node_id=node_id,
        probability=prob,
        rci_score=rci,
        timestep=timestep,
        num_neighbors=len(nb_ids_list),
        high_risk_neighbors=high_risk_nbs,
        top_features=top_feats,
    )
    sar_md = render_sar_markdown(sar)

    with st.expander("Preview SAR Narrative Draft", expanded=False):
        st.markdown(sar_md)
    st.download_button(
        label="⬇️ Download SAR Draft (.md)",
        data=sar_md,
        file_name=f"{sar['report_id']}.md",
        mime="text/markdown",
    )

    st.markdown("**Record Analyst Disposition (Human-in-the-Loop)**")
    note = st.text_input("Analyst note (optional)", key=f"note_{node_id}")
    store = FeedbackStore()
    fb_col1, fb_col2, fb_col3 = st.columns(3)
    with fb_col1:
        if st.button("🔴 Confirmed Illicit", use_container_width=True):
            store.record(node_id, "confirmed_illicit", note, round(prob, 6))
            st.success(f"Recorded `confirmed_illicit` for node {node_id}.")
    with fb_col2:
        if st.button("🟢 False Positive", use_container_width=True):
            store.record(node_id, "false_positive", note, round(prob, 6))
            st.info(f"Recorded `false_positive` for node {node_id}.")
    with fb_col3:
        if st.button("🟡 Escalate", use_container_width=True):
            store.record(node_id, "escalated", note, round(prob, 6))
            st.warning(f"Recorded `escalated` for node {node_id}.")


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


def page_triage_and_drift(data, probs):
    """Alert triage budgets, cost matrix, PSI drift monitor, and analyst feedback."""
    st.title("🛡️ Alert Triage, Cost Matrix & Drift Monitor")
    st.markdown("Production AML operational views: fixed review budgets, cost trade-offs, and label-free PSI drift.")
    st.divider()

    # Alert triage (Precision@K / Recall@K)
    st.subheader("1. Fixed-Budget Alert Triage (Test Set)")
    test_labeled = data.test_mask & data.labeled_mask
    y_test = data.y[test_labeled].cpu().numpy()
    p_test = probs[test_labeled].cpu().numpy()

    triage = compute_alert_triage_metrics(y_test, p_test, k_list=(50, 100, 250, 500, 1000))
    triage_rows = [
        {
            "Alert Budget (Top K)": int(v["k"]),
            "Illicit Caught (TP)": int(v["true_positives"]),
            "Precision@K": f"{v['precision_at_k']:.2%}",
            "Recall@K": f"{v['recall_at_k']:.2%}",
        }
        for v in triage.values()
    ]
    st.dataframe(pd.DataFrame(triage_rows), use_container_width=True, hide_index=True)

    # Interactive cost matrix
    st.divider()
    st.subheader("2. Operational Cost Matrix")
    c1, c2, c3 = st.columns(3)
    with c1:
        thresh = st.slider("Alert Threshold", 0.1, 0.99, 0.80, 0.01)
    with c2:
        fn_cost = st.number_input("Missed Fraud Cost (FN)", min_value=1.0, value=10.0, step=1.0)
    with c3:
        fp_cost = st.number_input("False Alarm Review Cost (FP)", min_value=0.1, value=1.0, step=0.5)

    cost = compute_cost_analysis(y_test, p_test, threshold=thresh, fn_cost=fn_cost, fp_cost=fp_cost)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("True Positives", f"{int(cost['tp']):,}")
    m2.metric("False Positives", f"{int(cost['fp']):,}")
    m3.metric("False Negatives", f"{int(cost['fn']):,}")
    m4.metric("Net Cost Savings", f"{cost['cost_savings']:,.0f}")

    # Label-free PSI drift report
    st.divider()
    st.subheader("3. Label-Free Feature Drift (PSI vs Train Timesteps 1–20)")
    t_range = st.slider("Target Timestep Window", 21, 43, (35, 43))
    t_all = data.time_step.cpu().numpy()
    x_all = data.x.cpu().numpy()
    ref_mask = (t_all >= 1) & (t_all <= 20)
    cur_mask = (t_all >= t_range[0]) & (t_all <= t_range[1])
    report = compute_feature_drift_report(x_all[ref_mask], x_all[cur_mask], top_k=8)

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Overall Status", report["overall_status"])
    d2.metric("Mean PSI", f"{report['mean_psi']:.4f}")
    d3.metric("Max PSI", f"{report['max_psi']:.4f}")
    d4.metric("Significant Drift Features", f"{report['significant_drift_count']}/{report['n_features']}")
    st.dataframe(pd.DataFrame(report["top_drifted_features"]), use_container_width=True, hide_index=True)

    # Analyst feedback summary
    st.divider()
    st.subheader("4. Analyst Feedback Queue (SQLite)")
    store = FeedbackStore()
    summary = store.summary()
    st.write(
        f"**Total Logged:** {summary['total']} | "
        f"Confirmed Illicit: {summary['confirmed_illicit']} | "
        f"False Positive: {summary['false_positive']} | "
        f"Escalated: {summary['escalated']}"
    )
    recent = store.list_recent(limit=10)
    if recent:
        st.dataframe(pd.DataFrame(recent), use_container_width=True, hide_index=True)
    else:
        st.info("No analyst feedback logged yet. Record dispositions in the Node Inspector.")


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
    elif page == "🛡️ Triage & Drift":
        page_triage_and_drift(data, probs)


if __name__ == "__main__":
    main()
