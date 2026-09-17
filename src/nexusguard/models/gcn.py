"""Graph Convolutional Network with skip connections for fraud classification.

A 3‑layer GCN that combines neighbourhood aggregation with a **skip
connection** from the raw input features.  This ensures that the strong
local features in the Elliptic dataset are preserved alongside
graph‑derived representations — preventing the information loss that
causes simple GCNs to underperform MLPs.

Architecture::

    Path A (Graph):
        GCNConv(in, H)  → BatchNorm → ReLU → Dropout
        GCNConv(H, H)   → BatchNorm → ReLU → Dropout  (+ residual)

    Path B (Skip):
        Linear(in, H)   → BatchNorm → ReLU

    Merge:
        Concat([A, B])  → Linear(2H, 1)

Typical usage::

    from nexusguard.models.gcn import FraudGCN

    model = FraudGCN(in_channels=166, hidden_channels=128, dropout=0.5)
    logits = model(data.x, data.edge_index)

Reference:
    Kipf & Welling, *Semi‑Supervised Classification with Graph
    Convolutional Networks*, ICLR 2017.
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

logger = logging.getLogger(__name__)

__all__ = ["FraudGCN"]


class FraudGCN(nn.Module):
    """3‑layer GCN with residual and skip connections.

    The skip connection from the input ensures the model retains
    access to the full 166 raw features.  The residual connection
    between GCN layers prevents over‑smoothing.

    Args:
        in_channels: Number of input features per node (166 for Elliptic).
        hidden_channels: Width of the hidden GCN layers.
        dropout: Dropout probability applied after each hidden layer.
    """

    def __init__(
        self,
        in_channels: int = 166,
        hidden_channels: int = 128,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.dropout = dropout

        # ── Graph path ────────────────────────────────────────────
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.bn1 = nn.BatchNorm1d(hidden_channels)

        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.bn2 = nn.BatchNorm1d(hidden_channels)

        # ── Skip connection from raw features ─────────────────────
        self.skip = nn.Linear(in_channels, hidden_channels)
        self.bn_skip = nn.BatchNorm1d(hidden_channels)

        # ── Merge head ────────────────────────────────────────────
        self.head = nn.Linear(hidden_channels * 2, 1)

        logger.debug(
            "FraudGCN initialised: in=%d, hidden=%d, dropout=%.2f "
            "(skip + residual)",
            in_channels,
            hidden_channels,
            dropout,
        )

    # -----------------------------------------------------------------
    # Forward
    # -----------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Run a forward pass through the GCN layers.

        Args:
            x: Node feature matrix of shape ``(N, in_channels)``.
            edge_index: COO edge index of shape ``(2, E)``.

        Returns:
            Raw logits of shape ``(N,)``.
        """
        # Path A: graph convolutions with residual
        h = self.conv1(x, edge_index)
        h = self.bn1(h)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)

        h2 = self.conv2(h, edge_index)
        h2 = self.bn2(h2)
        h2 = F.relu(h2 + h)  # residual connection
        h2 = F.dropout(h2, p=self.dropout, training=self.training)

        # Path B: skip connection from raw input
        s = self.skip(x)
        s = self.bn_skip(s)
        s = F.relu(s)

        # Merge
        out = torch.cat([h2, s], dim=1)  # (N, 2H)
        out = self.head(out)             # (N, 1)
        return out.squeeze(-1)           # (N,)

    # -----------------------------------------------------------------
    # Utilities
    # -----------------------------------------------------------------

    def reset_parameters(self) -> None:
        """Re‑initialise all learnable parameters."""
        self.conv1.reset_parameters()
        self.conv2.reset_parameters()
        self.bn1.reset_parameters()
        self.bn2.reset_parameters()
        self.skip.reset_parameters()
        self.bn_skip.reset_parameters()
        self.head.reset_parameters()

    def __repr__(self) -> str:  # noqa: D105
        return (
            f"{self.__class__.__name__}("
            f"in={self.in_channels}, "
            f"hidden={self.hidden_channels}, "
            f"dropout={self.dropout}, "
            f"skip=True, residual=True)"
        )
