"""Visualization utilities for the NexusGuard project.

Provides functions for plotting transaction subgraphs, class distributions,
feature histograms, time‑step volumes, interactive PyVis graphs, risk
heatmaps, community structures, and attention‑weight neighbourhoods.

Typical usage::

    from nexusguard.utils.viz import plot_subgraph, plot_class_distribution

    plot_subgraph(data.edge_index, data.y, num_nodes=300, save_path='subgraph.png')
    plot_class_distribution(data.y.numpy(), save_path='class_dist.png')
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Colour palettes
# ---------------------------------------------------------------------------

_LABEL_COLOURS = {
    1: "#e74c3c",   # illicit → red
    0: "#2ecc71",   # licit   → green
    -1: "#95a5a6",  # unknown → grey
}


# ---------------------------------------------------------------------------
# Subgraph plotting
# ---------------------------------------------------------------------------


def plot_subgraph(
    edge_index: torch.Tensor,
    labels: torch.Tensor,
    num_nodes: int = 200,
    title: str = "Transaction Subgraph",
    save_path: Optional[str] = None,
    node_scores: Optional[torch.Tensor] = None,
) -> None:
    """Plot a subgraph using NetworkX and Matplotlib.

    Nodes are coloured by label (red = illicit, green = licit,
    grey = unknown) or by a continuous *node_scores* tensor via
    a red colour map.

    Args:
        edge_index: Edge index tensor of shape ``(2, E)``.
        labels: Node label tensor of shape ``(N,)``.
        num_nodes: Maximum number of nodes to include.
        title: Plot title.
        save_path: If provided, save figure to this path.
        node_scores: Optional continuous scores for colour mapping.
    """
    # Select a random subset of nodes
    total_nodes = int(labels.size(0))
    n = min(num_nodes, total_nodes)
    perm = torch.randperm(total_nodes)[:n]
    node_set = set(perm.tolist())

    # Filter edges
    src, dst = edge_index[0], edge_index[1]
    mask = torch.tensor(
        [(s.item() in node_set) and (d.item() in node_set) for s, d in zip(src, dst)],
        dtype=torch.bool,
    )

    G = nx.DiGraph()
    G.add_nodes_from(range(n))

    # Remap selected nodes to [0, n)
    remap = {old_id: new_id for new_id, old_id in enumerate(perm.tolist())}
    for s, d in zip(src[mask].tolist(), dst[mask].tolist()):
        G.add_edge(remap[s], remap[d])

    # Determine colours
    sub_labels = labels[perm].numpy()
    if node_scores is not None:
        sub_scores = node_scores[perm].numpy().astype(float)
        cmap = plt.cm.Reds
        norm = plt.Normalize(vmin=float(sub_scores.min()), vmax=float(sub_scores.max()))
        colours = [cmap(norm(s)) for s in sub_scores]
    else:
        colours = [_LABEL_COLOURS.get(int(l), "#95a5a6") for l in sub_labels]

    fig, ax = plt.subplots(figsize=(12, 10))
    pos = nx.spring_layout(G, seed=42, k=0.5)
    nx.draw_networkx_nodes(
        G, pos, node_color=colours, node_size=50, alpha=0.85, ax=ax
    )
    nx.draw_networkx_edges(G, pos, alpha=0.2, arrows=True, arrowsize=6, ax=ax)

    # Legend
    if node_scores is None:
        from matplotlib.lines import Line2D

        legend_elements = [
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#e74c3c",
                   markersize=10, label="Illicit"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#2ecc71",
                   markersize=10, label="Licit"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#95a5a6",
                   markersize=10, label="Unknown"),
        ]
        ax.legend(handles=legend_elements, loc="upper left", fontsize=10)
    else:
        sm = plt.cm.ScalarMappable(cmap=plt.cm.Reds, norm=norm)
        sm.set_array([])
        fig.colorbar(sm, ax=ax, label="Risk Score")

    ax.set_title(title, fontsize=14)
    ax.axis("off")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Subgraph plot saved to %s", save_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Class distribution
# ---------------------------------------------------------------------------


def plot_class_distribution(
    labels: np.ndarray,
    save_path: Optional[str] = None,
) -> None:
    """Plot a bar chart of class distribution.

    Args:
        labels: Integer array with values in ``{-1, 0, 1}``.
        save_path: If provided, save figure to this path.
    """
    labels = np.asarray(labels, dtype=np.int64)
    total = len(labels)

    counts = {
        "Illicit": int((labels == 1).sum()),
        "Licit": int((labels == 0).sum()),
        "Unknown": int((labels == -1).sum()),
    }
    bar_colours = ["#e74c3c", "#2ecc71", "#95a5a6"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(counts.keys(), counts.values(), color=bar_colours, edgecolor="k",
                  linewidth=0.5)

    for bar, (name, count) in zip(bars, counts.items()):
        pct = 100.0 * count / total if total > 0 else 0.0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.005,
            f"{count:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=11,
        )

    ax.set_ylabel("Number of Transactions", fontsize=12)
    ax.set_title("Class Distribution", fontsize=14)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Class distribution plot saved to %s", save_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Feature histograms
# ---------------------------------------------------------------------------


def plot_feature_histograms(
    features: np.ndarray,
    feature_names: Optional[List[str]] = None,
    n_features: int = 12,
    save_path: Optional[str] = None,
) -> None:
    """Plot histograms for a selection of features.

    The first ``n_features / 2`` are drawn from local features (cols
    1–93) and the rest from aggregated neighbour features (cols 94–165).

    Args:
        features: Feature matrix of shape ``(N, F)``.
        feature_names: Optional list of feature names (length ``F``).
        n_features: Number of features to plot (even number recommended).
        save_path: If provided, save figure to this path.
    """
    n_cols = features.shape[1]
    n_features = min(n_features, n_cols)

    # Choose evenly spaced indices from local and aggregated ranges
    half = n_features // 2
    local_end = min(93, n_cols)
    agg_start = min(93, n_cols)
    agg_end = n_cols

    local_indices = np.linspace(1, local_end - 1, half, dtype=int).tolist()
    agg_indices = np.linspace(agg_start, agg_end - 1, n_features - half,
                              dtype=int).tolist()
    selected = local_indices + agg_indices

    ncols = 4
    nrows = int(np.ceil(len(selected) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows))
    axes = np.asarray(axes).flatten()

    for idx, (feat_idx, ax) in enumerate(zip(selected, axes)):
        col_data = features[:, feat_idx]
        label = (
            feature_names[feat_idx]
            if feature_names and feat_idx < len(feature_names)
            else f"Feature {feat_idx}"
        )
        category = "Local" if feat_idx < 93 else "Aggregated"
        ax.hist(col_data, bins=50, alpha=0.7, color="#3498db", edgecolor="k",
                linewidth=0.3)
        ax.set_title(f"{label} ({category})", fontsize=9)
        ax.tick_params(labelsize=7)

    # Hide unused axes
    for ax in axes[len(selected):]:
        ax.set_visible(False)

    fig.suptitle("Feature Distributions", fontsize=14, y=1.02)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Feature histograms saved to %s", save_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Time‑step volume chart
# ---------------------------------------------------------------------------


def plot_timestep_volume(
    time_steps: np.ndarray,
    labels: np.ndarray,
    save_path: Optional[str] = None,
) -> None:
    """Stacked bar chart of transaction volume per time step by class.

    Args:
        time_steps: Integer array of time steps (shape ``(N,)``).
        labels: Integer array of labels (shape ``(N,)``).
        save_path: If provided, save figure to this path.
    """
    time_steps = np.asarray(time_steps, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    unique_ts = np.sort(np.unique(time_steps))

    illicit_counts = np.array(
        [int(((time_steps == t) & (labels == 1)).sum()) for t in unique_ts]
    )
    licit_counts = np.array(
        [int(((time_steps == t) & (labels == 0)).sum()) for t in unique_ts]
    )
    unknown_counts = np.array(
        [int(((time_steps == t) & (labels == -1)).sum()) for t in unique_ts]
    )

    fig, ax = plt.subplots(figsize=(16, 5))
    x = np.arange(len(unique_ts))
    width = 0.7

    ax.bar(x, licit_counts, width, label="Licit", color="#2ecc71")
    ax.bar(x, illicit_counts, width, bottom=licit_counts, label="Illicit",
           color="#e74c3c")
    ax.bar(x, unknown_counts, width, bottom=licit_counts + illicit_counts,
           label="Unknown", color="#95a5a6")

    # Train / test boundary
    split_idx = np.searchsorted(unique_ts, 26) - 0.5
    ax.axvline(x=split_idx, color="k", linestyle="--", linewidth=1.5,
               label="Train / Test split")

    ax.set_xlabel("Time Step", fontsize=12)
    ax.set_ylabel("Transaction Count", fontsize=12)
    ax.set_title("Transaction Volume per Time Step", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(unique_ts, rotation=45, fontsize=8)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Timestep volume chart saved to %s", save_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Interactive PyVis graph
# ---------------------------------------------------------------------------


def create_interactive_graph(
    edge_index: torch.Tensor,
    node_labels: Optional[torch.Tensor] = None,
    node_scores: Optional[torch.Tensor] = None,
    title: str = "NexusGuard Graph",
    save_path: str = "graph.html",
) -> None:
    """Create an interactive graph visualisation with PyVis.

    Nodes are coloured by label (red / green / grey) or by a continuous
    risk score using a red gradient.

    Args:
        edge_index: Edge index tensor of shape ``(2, E)``.
        node_labels: Optional integer label tensor.
        node_scores: Optional continuous score tensor for colouring.
        title: HTML page title.
        save_path: Output HTML file path.
    """
    try:
        from pyvis.network import Network  # type: ignore[import-untyped]
    except ImportError:
        logger.error(
            "pyvis is not installed.  Run `pip install pyvis` to enable "
            "interactive graph visualisation."
        )
        return

    net = Network(height="750px", width="100%", directed=True,
                  heading=title, notebook=False)
    net.barnes_hut(gravity=-3000, central_gravity=0.3, spring_length=200)

    # Collect unique node IDs
    all_nodes = set(edge_index[0].tolist()) | set(edge_index[1].tolist())

    # Add nodes
    cmap = plt.cm.Reds
    for node_id in sorted(all_nodes):
        if node_scores is not None and node_id < node_scores.size(0):
            score = float(node_scores[node_id].item())
            norm_score = min(max(score, 0.0), 1.0)
            rgba = cmap(norm_score)
            colour = mcolors.rgb2hex(rgba[:3])
            label_str = f"Node {node_id} (score: {score:.3f})"
        elif node_labels is not None and node_id < node_labels.size(0):
            lbl = int(node_labels[node_id].item())
            colour = _LABEL_COLOURS.get(lbl, "#95a5a6")
            label_str = f"Node {node_id} (label: {lbl})"
        else:
            colour = "#95a5a6"
            label_str = f"Node {node_id}"

        net.add_node(node_id, label=label_str, color=colour, size=12)

    # Add edges
    for s, d in zip(edge_index[0].tolist(), edge_index[1].tolist()):
        net.add_edge(s, d)

    net.save_graph(save_path)
    logger.info("Interactive graph saved to %s", save_path)


# ---------------------------------------------------------------------------
# Risk Contagion Index heatmap
# ---------------------------------------------------------------------------


def plot_rci_heatmap(
    node_scores: np.ndarray,
    positions: Dict[int, Tuple[float, float]],
    title: str = "Risk Contagion Index Heatmap",
    save_path: Optional[str] = None,
) -> None:
    """Scatter plot of nodes coloured by RCI score.

    Args:
        node_scores: Array of risk scores (shape ``(N,)``).
        positions: Dictionary mapping node IDs to ``(x, y)`` layout
            coordinates.
        title: Plot title.
        save_path: If provided, save figure to this path.
    """
    ids = sorted(positions.keys())
    xs = [positions[i][0] for i in ids]
    ys = [positions[i][1] for i in ids]
    scores = [float(node_scores[i]) for i in ids if i < len(node_scores)]

    # Truncate to common length
    n = min(len(xs), len(scores))
    xs, ys, scores = xs[:n], ys[:n], scores[:n]

    fig, ax = plt.subplots(figsize=(10, 8))
    sc = ax.scatter(xs, ys, c=scores, cmap="Reds", s=30, alpha=0.8, edgecolors="k",
                    linewidths=0.3)
    fig.colorbar(sc, ax=ax, label="RCI Score")
    ax.set_title(title, fontsize=14)
    ax.axis("off")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("RCI heatmap saved to %s", save_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Community graph
# ---------------------------------------------------------------------------


def plot_community_graph(
    edge_index: torch.Tensor,
    community_labels: np.ndarray,
    risk_scores: Optional[np.ndarray] = None,
    title: str = "Community Detection",
    save_path: Optional[str] = None,
) -> None:
    """Plot a graph with nodes coloured by community membership.

    Args:
        edge_index: Edge index tensor of shape ``(2, E)``.
        community_labels: Integer community label per node.
        risk_scores: Optional array of risk scores used to scale node
            size.
        title: Plot title.
        save_path: If provided, save figure to this path.
    """
    G = nx.DiGraph()
    n_nodes = len(community_labels)
    G.add_nodes_from(range(n_nodes))
    node_set = set(range(n_nodes))

    for s, d in zip(edge_index[0].tolist(), edge_index[1].tolist()):
        if s in node_set and d in node_set:
            G.add_edge(s, d)

    # Community colours
    n_communities = int(np.max(community_labels)) + 1
    cmap = plt.cm.get_cmap("tab20", max(n_communities, 1))
    colours = [cmap(int(community_labels[i]) % 20) for i in range(n_nodes)]

    # Node sizes
    if risk_scores is not None:
        min_size, max_size = 20, 200
        rs = np.asarray(risk_scores[:n_nodes], dtype=float)
        if rs.max() > rs.min():
            sizes = min_size + (max_size - min_size) * (rs - rs.min()) / (rs.max() - rs.min())
        else:
            sizes = np.full(n_nodes, (min_size + max_size) / 2)
    else:
        sizes = np.full(n_nodes, 50)

    fig, ax = plt.subplots(figsize=(12, 10))
    pos = nx.spring_layout(G, seed=42, k=0.8)
    nx.draw_networkx_nodes(G, pos, node_color=colours, node_size=sizes,
                           alpha=0.8, ax=ax)
    nx.draw_networkx_edges(G, pos, alpha=0.15, arrows=True, arrowsize=5, ax=ax)
    ax.set_title(title, fontsize=14)
    ax.axis("off")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Community graph saved to %s", save_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Attention weight visualisation
# ---------------------------------------------------------------------------


def plot_attention_weights(
    edge_index: torch.Tensor,
    attention_weights: torch.Tensor,
    node_id: int,
    labels: Optional[torch.Tensor] = None,
    save_path: Optional[str] = None,
) -> None:
    """Visualise attention weights for a node's neighbourhood.

    Edges are drawn with thickness proportional to the attention weight.

    Args:
        edge_index: Edge index tensor of shape ``(2, E)``.
        attention_weights: Tensor of shape ``(E,)`` with attention
            weights for each edge.
        node_id: The focal node whose neighbourhood is visualised.
        labels: Optional node labels for colouring.
        save_path: If provided, save figure to this path.
    """
    # Find edges involving the target node (incoming + outgoing)
    src, dst = edge_index[0], edge_index[1]
    mask_in = dst == node_id
    mask_out = src == node_id
    mask = mask_in | mask_out

    if mask.sum() == 0:
        logger.warning("Node %d has no edges in the provided edge_index.", node_id)
        return

    sub_edges = edge_index[:, mask]
    sub_weights = attention_weights[mask].detach().cpu().numpy().astype(float)

    # Collect neighbourhood nodes
    neighbours = set(sub_edges[0].tolist()) | set(sub_edges[1].tolist())
    node_list = sorted(neighbours)
    remap = {old: new for new, old in enumerate(node_list)}

    G = nx.DiGraph()
    G.add_nodes_from(range(len(node_list)))
    edge_list = []
    widths = []
    for i in range(sub_edges.size(1)):
        s, d = remap[sub_edges[0, i].item()], remap[sub_edges[1, i].item()]
        G.add_edge(s, d)
        edge_list.append((s, d))
        widths.append(sub_weights[i])

    # Normalise widths for display
    max_w = max(widths) if widths else 1.0
    display_widths = [1.0 + 5.0 * (w / max_w) for w in widths]

    # Node colours
    focal_new_id = remap[node_id]
    if labels is not None:
        colours = []
        for old_id in node_list:
            if old_id == node_id:
                colours.append("#f39c12")  # focal node → orange
            elif old_id < labels.size(0):
                colours.append(_LABEL_COLOURS.get(int(labels[old_id].item()), "#95a5a6"))
            else:
                colours.append("#95a5a6")
    else:
        colours = ["#f39c12" if i == focal_new_id else "#3498db"
                   for i in range(len(node_list))]

    fig, ax = plt.subplots(figsize=(10, 8))
    pos = nx.spring_layout(G, seed=42)
    nx.draw_networkx_nodes(G, pos, node_color=colours, node_size=200, alpha=0.9,
                           ax=ax)
    nx.draw_networkx_edges(G, pos, edgelist=edge_list, width=display_widths,
                           alpha=0.6, arrows=True, arrowsize=12,
                           edge_color="#555555", ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=8, ax=ax)

    ax.set_title(f"Attention Weights — Node {node_id}", fontsize=14)
    ax.axis("off")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Attention weights plot saved to %s", save_path)
    plt.close(fig)
