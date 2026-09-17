"""Risk Contagion Index — iterative risk‑score propagation.

Implements a personalised PageRank‑style algorithm that seeds
propagation with GNN‑predicted fraud probabilities and iteratively
diffuses risk through the transaction graph so that neighbours of
illicit nodes also receive elevated risk scores.

Typical usage::

    from nexusguard.risk.rci import RiskContagionIndex

    rci_engine = RiskContagionIndex(alpha=0.6, iterations=3)
    rci_scores = rci_engine.compute(data.edge_index, gnn_probs, data.num_nodes)
"""

from __future__ import annotations

import logging
from typing import Dict

import torch

logger = logging.getLogger(__name__)

__all__ = ["RiskContagionIndex"]


# ---------------------------------------------------------------------------
# Risk Contagion Index
# ---------------------------------------------------------------------------


class RiskContagionIndex:
    """Risk Contagion Index (RCI) — propagates risk through the graph.

    Algorithm::

        1. Start with initial risk scores (GNN predicted probabilities).
        2. For each iteration:
           rci[v] = alpha * gnn_score[v]
                    + (1 - alpha) * mean(rci[neighbours(v)])
        3. After *K* iterations, normalise to [0, 1].

    This is conceptually similar to label propagation / personalised
    PageRank but seeded with GNN fraud probabilities.

    Args:
        alpha: Weight for the node's own GNN score versus neighbour
            influence.  Higher *alpha* means more trust in the GNN.
        iterations: Number of propagation iterations.
        normalize: Whether to min–max normalise final scores to [0, 1].
    """

    def __init__(
        self,
        alpha: float = 0.6,
        iterations: int = 3,
        normalize: bool = True,
    ) -> None:
        self.alpha = alpha
        self.iterations = iterations
        self.normalize = normalize

    # -----------------------------------------------------------------
    # Core computation
    # -----------------------------------------------------------------

    def compute(
        self,
        edge_index: torch.Tensor,
        gnn_scores: torch.Tensor,
        num_nodes: int,
    ) -> torch.Tensor:
        """Compute RCI scores via iterative propagation.

        Args:
            edge_index: Edge index tensor of shape ``(2, E)``.
            gnn_scores: GNN predicted probabilities of shape ``(N,)``
                with values in [0, 1].
            num_nodes: Total number of nodes in the graph.

        Returns:
            Risk scores tensor of shape ``(N,)`` in [0, 1].
        """
        # Work in float32 regardless of input dtype
        rci = gnn_scores.clone().float()

        # Decompose edge index — treat the graph as undirected by
        # propagating in *both* directions.
        src, dst = edge_index[0], edge_index[1]

        for iteration in range(self.iterations):
            neighbour_sum = torch.zeros(num_nodes, dtype=torch.float32)
            neighbour_count = torch.zeros(num_nodes, dtype=torch.float32)

            # Forward direction: src → dst
            neighbour_sum.scatter_add_(0, dst, rci[src])
            neighbour_count.scatter_add_(
                0, dst, torch.ones_like(src, dtype=torch.float32),
            )

            # Reverse direction: dst → src (undirected message passing)
            neighbour_sum.scatter_add_(0, src, rci[dst])
            neighbour_count.scatter_add_(
                0, src, torch.ones_like(dst, dtype=torch.float32),
            )

            # Avoid division by zero for isolated nodes
            neighbour_count = neighbour_count.clamp(min=1.0)
            neighbour_mean = neighbour_sum / neighbour_count

            # Blend own score with neighbour mean
            rci = self.alpha * gnn_scores + (1 - self.alpha) * neighbour_mean

            logger.debug(
                "RCI iteration %d/%d — mean=%.4f, max=%.4f",
                iteration + 1,
                self.iterations,
                rci.mean().item(),
                rci.max().item(),
            )

        if self.normalize:
            rci_min, rci_max = rci.min(), rci.max()
            if rci_max > rci_min:
                rci = (rci - rci_min) / (rci_max - rci_min)

        logger.info(
            "RCI computed — alpha=%.2f, iters=%d, mean=%.4f, std=%.4f",
            self.alpha,
            self.iterations,
            rci.mean().item(),
            rci.std().item(),
        )

        return rci

    # -----------------------------------------------------------------
    # Extended statistics
    # -----------------------------------------------------------------

    def compute_with_stats(
        self,
        edge_index: torch.Tensor,
        gnn_scores: torch.Tensor,
        num_nodes: int,
    ) -> Dict[str, object]:
        """Compute RCI and return detailed statistics.

        Returns:
            Dictionary with keys ``'rci_scores'`` (``Tensor``),
            ``'mean'``, ``'std'``, ``'max'``, ``'min'``,
            ``'high_risk_count'`` (score > 0.7),
            ``'medium_risk_count'`` (0.4–0.7), and
            ``'low_risk_count'`` (≤ 0.4).
        """
        rci = self.compute(edge_index, gnn_scores, num_nodes)

        return {
            "rci_scores": rci,
            "mean": rci.mean().item(),
            "std": rci.std().item(),
            "max": rci.max().item(),
            "min": rci.min().item(),
            "high_risk_count": int((rci > 0.7).sum().item()),
            "medium_risk_count": int(((rci > 0.4) & (rci <= 0.7)).sum().item()),
            "low_risk_count": int((rci <= 0.4).sum().item()),
        }

    # -----------------------------------------------------------------
    # Dunder helpers
    # -----------------------------------------------------------------

    def __repr__(self) -> str:  # noqa: D105
        return (
            f"{self.__class__.__name__}("
            f"alpha={self.alpha}, "
            f"iterations={self.iterations}, "
            f"normalize={self.normalize})"
        )
