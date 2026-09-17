"""Community detection and community‑level risk scoring.

Uses the Louvain algorithm to partition the transaction graph into
communities, then aggregates node‑level risk scores (from the GNN or
the :class:`~nexusguard.risk.rci.RiskContagionIndex`) to produce
community‑level risk statistics.  A community with many high‑risk
nodes is itself flagged, suggesting coordinated illicit activity.

Typical usage::

    from nexusguard.risk.community import CommunityDetector

    detector = CommunityDetector(risk_threshold=0.4, resolution=1.0)
    labels = detector.detect_communities(data.edge_index, data.num_nodes)
    stats  = detector.compute_community_risk(labels, rci_scores)
"""

from __future__ import annotations

import logging
from typing import Dict, List

import networkx as nx
import numpy as np
import torch

try:
    import community as community_louvain  # python-louvain package
except ImportError:
    community_louvain = None

logger = logging.getLogger(__name__)

__all__ = ["CommunityDetector"]


# ---------------------------------------------------------------------------
# Community detector
# ---------------------------------------------------------------------------


class CommunityDetector:
    """Community detection and risk scoring using the Louvain algorithm.

    Detects communities in the transaction graph and computes
    community‑level risk scores by aggregating node‑level risk scores
    (from GNN predictions or RCI) within each community.

    Args:
        risk_threshold: Mean risk score above which a community is
            flagged as high‑risk.
        resolution: Louvain resolution parameter.  Higher values
            produce more (smaller) communities.
    """

    def __init__(
        self,
        risk_threshold: float = 0.4,
        resolution: float = 1.0,
    ) -> None:
        self.risk_threshold = risk_threshold
        self.resolution = resolution

    # -----------------------------------------------------------------
    # Community detection
    # -----------------------------------------------------------------

    def detect_communities(
        self,
        edge_index: torch.Tensor,
        num_nodes: int,
    ) -> np.ndarray:
        """Run Louvain community detection.

        Args:
            edge_index: Edge index tensor of shape ``(2, E)``.
            num_nodes: Number of nodes in the graph.

        Returns:
            Integer array of shape ``(N,)`` with community labels.

        Raises:
            ImportError: If the ``python-louvain`` package is not
                installed.
        """
        if community_louvain is None:
            raise ImportError(
                "python-louvain is required.  pip install python-louvain"
            )

        # Build an undirected NetworkX graph
        G = nx.Graph()
        G.add_nodes_from(range(num_nodes))
        edges = list(zip(edge_index[0].tolist(), edge_index[1].tolist()))
        G.add_edges_from(edges)

        # Run Louvain
        partition = community_louvain.best_partition(
            G, resolution=self.resolution, random_state=42,
        )

        # Convert partition dict → dense array
        labels = np.zeros(num_nodes, dtype=np.int64)
        for node_id, comm_id in partition.items():
            labels[node_id] = comm_id

        n_communities = len(set(partition.values()))
        logger.info(
            "Detected %d communities (resolution=%.2f)",
            n_communities,
            self.resolution,
        )

        return labels

    # -----------------------------------------------------------------
    # Community‑level risk scoring
    # -----------------------------------------------------------------

    def compute_community_risk(
        self,
        community_labels: np.ndarray,
        risk_scores: torch.Tensor | np.ndarray,
    ) -> Dict[int, Dict[str, float]]:
        """Compute risk statistics per community.

        Args:
            community_labels: Integer array of shape ``(N,)`` with
                community labels.
            risk_scores: Risk scores of shape ``(N,)`` — GNN
                probabilities or RCI scores.

        Returns:
            Dictionary mapping ``community_id`` to a dict with keys
            ``'mean_risk'``, ``'max_risk'``, ``'std_risk'``,
            ``'size'``, ``'high_risk_count'``, and ``'is_flagged'``.
        """
        scores_np = (
            risk_scores.detach().cpu().numpy()
            if torch.is_tensor(risk_scores)
            else np.asarray(risk_scores, dtype=np.float64)
        )

        community_stats: Dict[int, Dict[str, float]] = {}
        unique_communities = np.unique(community_labels)

        for comm_id in unique_communities:
            mask = community_labels == comm_id
            comm_scores = scores_np[mask]

            community_stats[int(comm_id)] = {
                "mean_risk": float(comm_scores.mean()),
                "max_risk": float(comm_scores.max()),
                "std_risk": float(comm_scores.std()),
                "size": int(mask.sum()),
                "high_risk_count": int((comm_scores > 0.7).sum()),
                "is_flagged": bool(comm_scores.mean() > self.risk_threshold),
            }

        flagged = sum(1 for s in community_stats.values() if s["is_flagged"])
        logger.info(
            "%d / %d communities flagged as high-risk (threshold=%.2f)",
            flagged,
            len(community_stats),
            self.risk_threshold,
        )

        return community_stats

    # -----------------------------------------------------------------
    # Query helpers
    # -----------------------------------------------------------------

    def get_flagged_communities(
        self,
        community_stats: Dict[int, Dict[str, float]],
    ) -> List[int]:
        """Return IDs of communities flagged as high‑risk.

        Results are sorted by ``mean_risk`` in descending order.

        Args:
            community_stats: Output of :meth:`compute_community_risk`.

        Returns:
            List of flagged community IDs.
        """
        flagged = [
            (cid, stats["mean_risk"])
            for cid, stats in community_stats.items()
            if stats["is_flagged"]
        ]
        flagged.sort(key=lambda x: x[1], reverse=True)
        return [cid for cid, _ in flagged]

    def get_community_summary(
        self,
        community_stats: Dict[int, Dict[str, float]],
    ) -> str:
        """Return a formatted summary string of community detection results.

        Includes overall statistics and a table of the top 10 riskiest
        communities sorted by mean risk descending.

        Args:
            community_stats: Output of :meth:`compute_community_risk`.

        Returns:
            Multi‑line summary string suitable for logging or display.
        """
        n_total = len(community_stats)
        n_flagged = sum(1 for s in community_stats.values() if s["is_flagged"])
        total_nodes = sum(int(s["size"]) for s in community_stats.values())

        lines: list[str] = [
            "Community Detection Summary",
            "=" * 40,
            f"  Total communities : {n_total}",
            f"  Flagged (high‑risk): {n_flagged}",
            f"  Total nodes       : {total_nodes:,}",
            f"  Risk threshold    : {self.risk_threshold:.2f}",
            "",
            "Top 10 Riskiest Communities:",
            f"  {'ID':>4}  {'Size':>6}  {'Mean':>6}  {'Max':>6}  "
            f"{'Std':>6}  {'#High':>5}  {'Flag':>4}",
            "  " + "-" * 50,
        ]

        # Sort by mean_risk descending, take top 10
        ranked = sorted(
            community_stats.items(),
            key=lambda kv: kv[1]["mean_risk"],
            reverse=True,
        )[:10]

        for cid, s in ranked:
            flag_str = " ✓" if s["is_flagged"] else ""
            lines.append(
                f"  {cid:>4}  {int(s['size']):>6}  "
                f"{s['mean_risk']:>6.3f}  {s['max_risk']:>6.3f}  "
                f"{s['std_risk']:>6.3f}  {int(s['high_risk_count']):>5}"
                f"{flag_str:>5}"
            )

        return "\n".join(lines)

    # -----------------------------------------------------------------
    # Dunder helpers
    # -----------------------------------------------------------------

    def __repr__(self) -> str:  # noqa: D105
        return (
            f"{self.__class__.__name__}("
            f"risk_threshold={self.risk_threshold}, "
            f"resolution={self.resolution})"
        )
