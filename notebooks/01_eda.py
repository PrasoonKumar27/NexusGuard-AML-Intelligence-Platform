#!/usr/bin/env python3
"""
===========================================================================
NexusGuard — Exploratory Data Analysis: Elliptic Bitcoin Dataset
===========================================================================

Performs a comprehensive EDA on the Elliptic Bitcoin transaction‑graph
dataset for fraud detection.  Produces six publication‑quality figures
and prints detailed statistical summaries covering:

  1. Basic statistics (nodes, edges, features, classes)
  2. Class distribution bar chart
  3. Feature histograms (local vs aggregated, by class)
  4. Time‑step transaction volume (stacked bar)
  5. Disjoint‑subgraph verification
  6. Edge directionality / degree distribution
  7. Time‑step 1 subgraph visualisation
  8. Summary table

Usage
-----
    cd notebooks/
    python 01_eda.py                      # default: looks for CSVs in ../data/
    python 01_eda.py --data-dir /path/to/data

If the raw CSVs are not found the script will attempt to load the data
via ``torch_geometric.datasets.EllipticBitcoinDataset``.

Data source
-----------
Kaggle: https://www.kaggle.com/datasets/ellipticco/elliptic-data-set
"""

from __future__ import annotations

import argparse
import os
import sys
import textwrap
import warnings
from pathlib import Path
from collections import Counter

import matplotlib
matplotlib.use("Agg")                       # headless — no display needed
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
import networkx as nx

warnings.filterwarnings("ignore", category=FutureWarning)

# ──────────────────────────────────────────────────────────────────────
# Global style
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

# Colour palette — consistent across all plots
CLR_ILLICIT = "#e74c3c"   # red
CLR_LICIT   = "#2ecc71"   # green
CLR_UNKNOWN = "#7f8c8d"   # grey
CLASS_COLOURS = {"illicit": CLR_ILLICIT, "licit": CLR_LICIT, "unknown": CLR_UNKNOWN}

KAGGLE_URL = "https://www.kaggle.com/datasets/ellipticco/elliptic-data-set"


# ====================================================================
# §1  SETUP & LOADING
# ====================================================================
def _print_header(title: str) -> None:
    width = 70
    print()
    print("=" * width)
    print(f"  {title}")
    print("=" * width)


def _load_from_csv(data_dir: Path):
    """Load raw CSVs.  Returns (features_df, classes_df, edges_df) or raises."""
    feats_path  = data_dir / "elliptic_txs_features.csv"
    class_path  = data_dir / "elliptic_txs_classes.csv"
    edges_path  = data_dir / "elliptic_txs_edgelist.csv"

    missing = [p for p in (feats_path, class_path, edges_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing file(s):\n" + "\n".join(f"  • {p}" for p in missing)
        )

    print(f"  Loading features  … {feats_path}")
    # No header in the features file
    features_df = pd.read_csv(feats_path, header=None)
    # Assign column names: col0 = txId, col1 = time_step, cols 2‑166 = features
    col_names = ["txId", "time_step"] + [f"feat_{i}" for i in range(features_df.shape[1] - 2)]
    features_df.columns = col_names

    print(f"  Loading classes    … {class_path}")
    classes_df = pd.read_csv(class_path)
    # Normalise column names
    classes_df.columns = [c.strip() for c in classes_df.columns]

    print(f"  Loading edge list  … {edges_path}")
    edges_df = pd.read_csv(edges_path)
    edges_df.columns = [c.strip() for c in edges_df.columns]

    return features_df, classes_df, edges_df


def _load_from_pyg(data_dir: Path):
    """Fallback: load via PyTorch Geometric's built‑in loader."""
    try:
        from torch_geometric.datasets import EllipticBitcoinDataset
    except ImportError:
        raise ImportError(
            "Could not import torch_geometric. Install it or place the raw CSV "
            f"files in {data_dir}.\n"
            f"Download from: {KAGGLE_URL}"
        )

    print("  Raw CSVs not found — falling back to PyG EllipticBitcoinDataset …")
    dataset = EllipticBitcoinDataset(root=str(data_dir / "pyg_elliptic"))
    data = dataset[0]

    # Build a features DataFrame
    x_np = data.x.numpy()
    n_feats = x_np.shape[1]
    txIds = np.arange(x_np.shape[0])
    # PyG stores time_step as the first feature if following the paper convention;
    # however the built‑in loader may normalise — take column 0 as time step.
    time_steps = x_np[:, 0].astype(int)
    feat_cols = [f"feat_{i}" for i in range(n_feats - 1)]
    features_df = pd.DataFrame(x_np[:, 1:], columns=feat_cols)
    features_df.insert(0, "time_step", time_steps)
    features_df.insert(0, "txId", txIds)

    # Build classes DataFrame
    y_np = data.y.numpy()                       # 0=illicit,1=licit in some loaders
    train_mask = data.train_mask.numpy() if hasattr(data, "train_mask") else np.ones(len(y_np), dtype=bool)
    class_map = {0: "1", 1: "2"}                # map back to raw convention
    class_labels = []
    for i, lab in enumerate(y_np):
        if not train_mask[i]:
            class_labels.append("unknown")
        else:
            class_labels.append(class_map.get(int(lab), "unknown"))
    classes_df = pd.DataFrame({"txId": txIds, "class": class_labels})

    # Build edges DataFrame
    ei = data.edge_index.numpy()
    edges_df = pd.DataFrame({"txId1": ei[0], "txId2": ei[1]})

    return features_df, classes_df, edges_df


def load_data(data_dir: Path):
    """Try CSV first, fall back to PyG."""
    _print_header("§1  DATA LOADING")
    try:
        return _load_from_csv(data_dir)
    except FileNotFoundError as exc:
        print(f"  [INFO] {exc}")
        try:
            return _load_from_pyg(data_dir)
        except ImportError as pyg_exc:
            print()
            print(textwrap.fill(str(pyg_exc), width=72))
            print()
            print("  ✖ Unable to load data.  Please download the dataset from:")
            print(f"    {KAGGLE_URL}")
            print(f"  and place the CSV files in: {data_dir.resolve()}")
            sys.exit(1)


# ====================================================================
# §2  BASIC STATISTICS
# ====================================================================
def basic_statistics(features_df: pd.DataFrame,
                     classes_df: pd.DataFrame,
                     edges_df: pd.DataFrame) -> dict:
    _print_header("§2  BASIC STATISTICS")

    n_nodes = len(features_df)
    n_edges = len(edges_df)
    n_feature_cols = features_df.shape[1] - 2   # exclude txId, time_step
    n_timesteps = features_df["time_step"].nunique()

    # Class counts (raw labels: '1'=illicit, '2'=licit, rest=unknown)
    cls = classes_df["class"].astype(str)
    illicit = (cls == "1").sum()
    licit   = (cls == "2").sum()
    unknown = n_nodes - illicit - licit

    pct = lambda c: 100.0 * c / n_nodes

    # Feature breakdown: local 1‑93 (indices feat_0..feat_92), agg 94‑165
    n_local = min(93, n_feature_cols)
    n_agg   = max(0, n_feature_cols - 93)

    print(f"  Total nodes (transactions) : {n_nodes:>10,}")
    print(f"  Total directed edges        : {n_edges:>10,}")
    print(f"  Feature columns (excl. id)  : {n_feature_cols:>10}")
    print(f"  Time steps                  : {n_timesteps:>10}")
    print()
    print("  Class distribution:")
    print(f"    Illicit (class=1)  : {illicit:>8,}  ({pct(illicit):5.2f}%)")
    print(f"    Licit   (class=2) : {licit:>8,}  ({pct(licit):5.2f}%)")
    print(f"    Unknown           : {unknown:>8,}  ({pct(unknown):5.2f}%)")
    print()
    print("  Feature breakdown:")
    print(f"    Time step feature (col 0)        :   1")
    print(f"    Local transaction features (1‑93): {n_local:>3}")
    print(f"    Aggregated neighbour features     : {n_agg:>3}")
    print(f"    Total feature columns             : {n_feature_cols:>3}")

    return dict(
        n_nodes=n_nodes, n_edges=n_edges, n_features=n_feature_cols,
        n_timesteps=n_timesteps,
        illicit=illicit, licit=licit, unknown=unknown,
        n_local=n_local, n_agg=n_agg,
    )


# ====================================================================
# §3  CLASS DISTRIBUTION PLOT
# ====================================================================
def plot_class_distribution(stats: dict, fig_dir: Path) -> None:
    _print_header("§3  CLASS DISTRIBUTION PLOT")

    labels = ["Illicit", "Licit", "Unknown"]
    counts = [stats["illicit"], stats["licit"], stats["unknown"]]
    colours = [CLR_ILLICIT, CLR_LICIT, CLR_UNKNOWN]
    total = sum(counts)

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, counts, color=colours, edgecolor="#222222",
                  linewidth=0.8, width=0.55, zorder=3)

    for bar, cnt in zip(bars, counts):
        pct = 100 * cnt / total
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + total * 0.01,
                f"{cnt:,}\n({pct:.1f}%)", ha="center", va="bottom",
                fontsize=11, fontweight="bold", color="#eeeeee")

    ax.set_title("Elliptic Bitcoin Dataset — Class Distribution", pad=14)
    ax.set_ylabel("Number of Transactions")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.set_ylim(0, max(counts) * 1.18)
    ax.grid(axis="y", linestyle="--")
    ax.set_axisbelow(True)

    out = fig_dir / "01_class_distribution.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  ✔ Saved → {out}")


# ====================================================================
# §4  FEATURE HISTOGRAMS
# ====================================================================
def plot_feature_histograms(features_df: pd.DataFrame,
                            classes_df: pd.DataFrame,
                            fig_dir: Path) -> None:
    _print_header("§4  FEATURE HISTOGRAMS (local vs aggregated, by class)")

    # Merge class labels
    merged = features_df.merge(classes_df, on="txId", how="left")
    merged["class"] = merged["class"].astype(str)

    illicit_mask = merged["class"] == "1"
    licit_mask   = merged["class"] == "2"

    # Pick 3 local features and 3 aggregated features
    feat_cols = [c for c in features_df.columns if c.startswith("feat_")]
    n_feat = len(feat_cols)
    local_picks = [feat_cols[i] for i in [0, 30, 60] if i < n_feat]
    agg_start = 93
    agg_picks  = [feat_cols[i] for i in [agg_start, agg_start + 20, agg_start + 50]
                  if i < n_feat]

    # Pad if we don't have enough
    while len(local_picks) < 3 and len(feat_cols) > len(local_picks):
        local_picks.append(feat_cols[len(local_picks)])
    while len(agg_picks) < 3 and len(feat_cols) > 93 + len(agg_picks):
        agg_picks.append(feat_cols[93 + len(agg_picks)])

    picks = local_picks + agg_picks
    row_labels = ["Local"] * len(local_picks) + ["Aggregated"] * len(agg_picks)
    n_plots = len(picks)
    if n_plots == 0:
        print("  ⚠ No feature columns found — skipping.")
        return

    ncols = 3
    nrows = (n_plots + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 4.5 * nrows))
    axes = np.atleast_2d(axes)

    for idx, (col, kind) in enumerate(zip(picks, row_labels)):
        r, c = divmod(idx, ncols)
        ax = axes[r, c]

        vals_ill  = merged.loc[illicit_mask, col].dropna()
        vals_lic  = merged.loc[licit_mask,   col].dropna()

        # Determine common bin range from labelled data only
        all_vals = pd.concat([vals_ill, vals_lic])
        if len(all_vals) == 0:
            ax.set_visible(False)
            continue
        lo, hi = np.percentile(all_vals, [1, 99])
        bins = np.linspace(lo, hi, 50)

        ax.hist(vals_lic, bins=bins, alpha=0.55, color=CLR_LICIT,
                label="Licit", density=True, edgecolor="none")
        ax.hist(vals_ill, bins=bins, alpha=0.70, color=CLR_ILLICIT,
                label="Illicit", density=True, edgecolor="none")

        col_idx = feat_cols.index(col)
        ax.set_title(f"{kind} • feat_{col_idx}", fontsize=11)
        ax.set_ylabel("Density")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(axis="y", linestyle="--")

    # Hide unused axes
    for idx in range(n_plots, nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r, c].set_visible(False)

    fig.suptitle("Feature Distributions — Illicit vs Licit", fontsize=14,
                 y=1.01, fontweight="bold")
    fig.tight_layout()
    out = fig_dir / "01_feature_histograms.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  ✔ Saved → {out}")


# ====================================================================
# §5  TIME‑STEP TRANSACTION VOLUME
# ====================================================================
def plot_timestep_volume(features_df: pd.DataFrame,
                         classes_df: pd.DataFrame,
                         fig_dir: Path) -> None:
    _print_header("§5  TIME‑STEP TRANSACTION VOLUME")

    merged = features_df[["txId", "time_step"]].merge(classes_df, on="txId", how="left")
    merged["class"] = merged["class"].astype(str)

    # Pivot: rows = time step, columns = class
    merged["label"] = merged["class"].map({"1": "illicit", "2": "licit"}).fillna("unknown")
    pivot = merged.groupby(["time_step", "label"]).size().unstack(fill_value=0)
    # Ensure column order
    for col in ["illicit", "licit", "unknown"]:
        if col not in pivot.columns:
            pivot[col] = 0
    pivot = pivot[["illicit", "licit", "unknown"]]

    fig, ax = plt.subplots(figsize=(16, 5.5))
    ts = pivot.index.values

    bottom = np.zeros(len(ts))
    for label, colour in [("illicit", CLR_ILLICIT), ("licit", CLR_LICIT),
                           ("unknown", CLR_UNKNOWN)]:
        vals = pivot[label].values
        ax.bar(ts, vals, bottom=bottom, color=colour, label=label.capitalize(),
               width=0.8, edgecolor="#222222", linewidth=0.3, zorder=3)
        bottom += vals

    # Train / test split at time step 25
    ax.axvline(x=25, color="#f1c40f", linestyle="--", linewidth=1.5, label="Train/Test split (t=25)")

    ax.set_xlabel("Time Step")
    ax.set_ylabel("Number of Transactions")
    ax.set_title("Transaction Volume per Time Step (stacked by class)", pad=12)
    ax.legend(loc="upper right")
    ax.set_xlim(0.2, ts.max() + 0.8)
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.grid(axis="y", linestyle="--")
    ax.set_axisbelow(True)

    out = fig_dir / "01_timestep_volume.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  ✔ Saved → {out}")


# ====================================================================
# §6  DISJOINT SUBGRAPH VERIFICATION
# ====================================================================
def verify_disjoint_subgraphs(features_df: pd.DataFrame,
                               edges_df: pd.DataFrame,
                               stats: dict) -> None:
    _print_header("§6  DISJOINT SUBGRAPH VERIFICATION")

    # Map txId → time step
    tx_to_ts = dict(zip(features_df["txId"], features_df["time_step"]))

    # Check for cross‑time‑step edges
    cross_count = 0
    edge_col1 = edges_df.columns[0]
    edge_col2 = edges_df.columns[1]

    for _, row in edges_df.iterrows():
        ts1 = tx_to_ts.get(row[edge_col1])
        ts2 = tx_to_ts.get(row[edge_col2])
        if ts1 is not None and ts2 is not None and ts1 != ts2:
            cross_count += 1

    if cross_count == 0:
        print(f"  ✔ VERIFIED: All {stats['n_timesteps']} time steps form disjoint subgraphs.")
    else:
        print(f"  ⚠ WARNING: {cross_count:,} cross‑timestep edge(s) found!")

    # Nodes / edges per time step table
    print()
    print(f"  {'Time Step':>10}  {'Nodes':>8}  {'Edges':>8}")
    print(f"  {'─' * 10}  {'─' * 8}  {'─' * 8}")

    ts_nodes = features_df.groupby("time_step")["txId"].apply(set)
    for ts in sorted(ts_nodes.index):
        node_set = ts_nodes[ts]
        n = len(node_set)
        e = edges_df[
            edges_df[edge_col1].isin(node_set) | edges_df[edge_col2].isin(node_set)
        ].shape[0]
        print(f"  {ts:>10}  {n:>8,}  {e:>8,}")


# ====================================================================
# §7  EDGE DIRECTIONALITY ANALYSIS
# ====================================================================
def edge_directionality(edges_df: pd.DataFrame, fig_dir: Path) -> None:
    _print_header("§7  EDGE DIRECTIONALITY ANALYSIS")

    edge_col1 = edges_df.columns[0]
    edge_col2 = edges_df.columns[1]
    n_edges = len(edges_df)

    out_deg = Counter(edges_df[edge_col1])
    in_deg  = Counter(edges_df[edge_col2])

    all_nodes = set(out_deg.keys()) | set(in_deg.keys())
    n = len(all_nodes)

    avg_out = n_edges / n if n else 0
    avg_in  = n_edges / n if n else 0

    total_degrees = [out_deg.get(nd, 0) + in_deg.get(nd, 0) for nd in all_nodes]
    max_deg = max(total_degrees) if total_degrees else 0

    print(f"  Total directed edges : {n_edges:>10,}")
    print(f"  Unique nodes in edges: {n:>10,}")
    print(f"  Avg out‑degree       : {avg_out:>10.2f}")
    print(f"  Avg in‑degree        : {avg_in:>10.2f}")
    print(f"  Max total degree     : {max_deg:>10}")

    # Degree distribution histogram
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    for ax, (deg_dict, title, colour) in zip(axes, [
        (out_deg, "Out‑Degree Distribution", "#3498db"),
        (in_deg,  "In‑Degree Distribution",  "#e67e22"),
        (None,    "Total Degree Distribution", "#9b59b6"),
    ]):
        if deg_dict is not None:
            vals = list(deg_dict.values())
        else:
            vals = total_degrees

        ax.hist(vals, bins=min(50, max(10, max_deg)), color=colour,
                edgecolor="#222222", linewidth=0.4, alpha=0.85, zorder=3)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Degree")
        ax.set_ylabel("Count")
        ax.set_yscale("log")
        ax.grid(axis="y", linestyle="--")
        ax.set_axisbelow(True)

    fig.suptitle("Degree Distributions (log scale)", fontsize=13, y=1.02,
                 fontweight="bold")
    fig.tight_layout()
    out = fig_dir / "01_degree_distribution.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  ✔ Saved → {out}")


# ====================================================================
# §8  SUBGRAPH VISUALISATION (Time Step 1)
# ====================================================================
def plot_subgraph(features_df: pd.DataFrame,
                  classes_df: pd.DataFrame,
                  edges_df: pd.DataFrame,
                  fig_dir: Path,
                  target_ts: int = 1,
                  max_nodes: int = 300,
                  sample_size: int = 200) -> None:
    _print_header(f"§8  SUBGRAPH VISUALISATION — Time Step {target_ts}")

    edge_col1 = edges_df.columns[0]
    edge_col2 = edges_df.columns[1]

    ts_nodes = set(features_df.loc[features_df["time_step"] == target_ts, "txId"])
    ts_edges = edges_df[
        edges_df[edge_col1].isin(ts_nodes) & edges_df[edge_col2].isin(ts_nodes)
    ]

    print(f"  Time step {target_ts}: {len(ts_nodes):,} nodes, {len(ts_edges):,} edges")

    G = nx.DiGraph()
    G.add_nodes_from(ts_nodes)
    G.add_edges_from(zip(ts_edges[edge_col1], ts_edges[edge_col2]))

    # Sampling if graph is too large
    if len(G) > max_nodes:
        print(f"  Graph too large ({len(G)} nodes) — sampling ~{sample_size} connected nodes …")
        # BFS from a random node to get a connected subgraph
        seed_node = list(G.nodes())[0]
        visited = set()
        queue = [seed_node]
        while queue and len(visited) < sample_size:
            node = queue.pop(0)
            if node in visited:
                continue
            visited.add(node)
            queue.extend(set(G.successors(node)) | set(G.predecessors(node)) - visited)
        G = G.subgraph(visited).copy()
        print(f"  Sampled subgraph: {len(G.nodes()):,} nodes, {len(G.edges()):,} edges")

    # Node colours by class
    cls_map = dict(zip(classes_df["txId"].astype(int), classes_df["class"].astype(str)))
    node_colours = []
    for nd in G.nodes():
        cls = cls_map.get(int(nd), "unknown")
        if cls == "1":
            node_colours.append(CLR_ILLICIT)
        elif cls == "2":
            node_colours.append(CLR_LICIT)
        else:
            node_colours.append(CLR_UNKNOWN)

    fig, ax = plt.subplots(figsize=(12, 10))
    pos = nx.spring_layout(G, seed=42, k=0.35, iterations=50)

    # Draw edges
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.15, edge_color="#888888",
                           arrows=True, arrowsize=6, width=0.4,
                           connectionstyle="arc3,rad=0.05")

    # Draw nodes
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colours,
                           node_size=30, alpha=0.85, linewidths=0.3,
                           edgecolors="#333333")

    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=CLR_ILLICIT,
               markersize=8, label="Illicit"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=CLR_LICIT,
               markersize=8, label="Licit"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=CLR_UNKNOWN,
               markersize=8, label="Unknown"),
    ]
    ax.legend(handles=legend_elements, loc="upper left", fontsize=10,
              framealpha=0.7, facecolor="#1a1a2e")

    ax.set_title(f"Subgraph — Time Step {target_ts}  "
                 f"({len(G.nodes()):,} nodes, {len(G.edges()):,} edges)",
                 pad=14, fontsize=14)
    ax.axis("off")

    out = fig_dir / "01_subgraph_timestep1.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  ✔ Saved → {out}")


# ====================================================================
# §9  SUMMARY TABLE
# ====================================================================
def print_summary_table(stats: dict) -> None:
    _print_header("§9  SUMMARY TABLE")

    total = stats["n_nodes"]
    rows = [
        ("Total transactions (nodes)",   f"{stats['n_nodes']:,}"),
        ("Total directed edges",         f"{stats['n_edges']:,}"),
        ("Time steps",                   f"{stats['n_timesteps']}"),
        ("─" * 38,                       "─" * 15),
        ("Illicit transactions",         f"{stats['illicit']:,}  ({100*stats['illicit']/total:.2f}%)"),
        ("Licit transactions",           f"{stats['licit']:,}  ({100*stats['licit']/total:.2f}%)"),
        ("Unknown transactions",         f"{stats['unknown']:,}  ({100*stats['unknown']/total:.2f}%)"),
        ("─" * 38,                       "─" * 15),
        ("Feature columns (total)",      f"{stats['n_features']}"),
        ("  └─ Time step (col 0)",       "1"),
        ("  └─ Local features (1–93)",   f"{stats['n_local']}"),
        ("  └─ Aggregated features",     f"{stats['n_agg']}"),
        ("─" * 38,                       "─" * 15),
        ("Labelled ratio",              f"{100*(stats['illicit']+stats['licit'])/total:.1f}%"),
        ("Illicit / labelled ratio",    f"{100*stats['illicit']/(stats['illicit']+stats['licit']):.1f}%"
            if (stats['illicit'] + stats['licit']) > 0 else "N/A"),
        ("Train split (t ≤ 25)",         "time steps 1–25"),
        ("Test split  (t > 25)",         "time steps 26–43"),
    ]

    col1_w = 40
    col2_w = 22
    print(f"  {'Metric':<{col1_w}} {'Value':>{col2_w}}")
    print(f"  {'═' * col1_w} {'═' * col2_w}")
    for metric, value in rows:
        print(f"  {metric:<{col1_w}} {value:>{col2_w}}")
    print()


# ====================================================================
# MAIN
# ====================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="NexusGuard EDA — Elliptic Bitcoin Dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent(f"""\
            Data source: {KAGGLE_URL}
            Place CSVs in --data-dir (default: ../data/).
        """),
    )
    parser.add_argument(
        "--data-dir", type=str, default="../data",
        help="Path to directory containing the Elliptic CSV files (default: ../data)",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    fig_dir  = Path(args.data_dir).parent / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # ── Load ────────────────────────────────────────────────────────
    features_df, classes_df, edges_df = load_data(data_dir)

    # ── Basic stats ─────────────────────────────────────────────────
    stats = basic_statistics(features_df, classes_df, edges_df)

    # ── Plots ───────────────────────────────────────────────────────
    plot_class_distribution(stats, fig_dir)
    plot_feature_histograms(features_df, classes_df, fig_dir)
    plot_timestep_volume(features_df, classes_df, fig_dir)

    # ── Graph analysis ──────────────────────────────────────────────
    verify_disjoint_subgraphs(features_df, edges_df, stats)
    edge_directionality(edges_df, fig_dir)
    plot_subgraph(features_df, classes_df, edges_df, fig_dir)

    # ── Summary ─────────────────────────────────────────────────────
    print_summary_table(stats)

    _print_header("DONE")
    print(f"  All figures saved to: {fig_dir.resolve()}")
    print()


if __name__ == "__main__":
    main()
