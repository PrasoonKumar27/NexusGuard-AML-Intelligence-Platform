"""MLP baseline model for node‑level fraud classification.

A 4‑layer feed‑forward network with BatchNorm that uses **only**
per‑node features (no graph structure) to establish a performance floor
that GNN models should beat.

Architecture::

    Linear(in, H)   → BatchNorm → ReLU → Dropout
    Linear(H, H)    → BatchNorm → ReLU → Dropout
    Linear(H, H//2) → BatchNorm → ReLU → Dropout
    Linear(H//2, 1)

Typical usage::

    from nexusguard.models.mlp import FraudMLP

    model = FraudMLP(in_channels=166, hidden_channels=128, dropout=0.5)
    logits = model(data.x, data.edge_index)   # edge_index is ignored
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

__all__ = ["FraudMLP"]


class FraudMLP(nn.Module):
    """4‑layer MLP baseline with BatchNorm for node classification.

    The forward method accepts an ``edge_index`` argument for API
    compatibility with GNN models, but it is **not used**.  Output is a
    1‑D tensor of raw logits (no sigmoid), suitable for
    :class:`~torch.nn.BCEWithLogitsLoss`.

    Args:
        in_channels: Number of input features per node (166 for Elliptic).
        hidden_channels: Width of the first two hidden layers.  The
            third hidden layer uses ``hidden_channels // 2``.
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

        self.lin1 = nn.Linear(in_channels, hidden_channels)
        self.bn1 = nn.BatchNorm1d(hidden_channels)

        self.lin2 = nn.Linear(hidden_channels, hidden_channels)
        self.bn2 = nn.BatchNorm1d(hidden_channels)

        self.lin3 = nn.Linear(hidden_channels, hidden_channels // 2)
        self.bn3 = nn.BatchNorm1d(hidden_channels // 2)

        self.lin4 = nn.Linear(hidden_channels // 2, 1)

        logger.debug(
            "FraudMLP initialised: in=%d, hidden=%d, dropout=%.2f (4‑layer + BN)",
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
        edge_index: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run a forward pass over node features.

        Args:
            x: Node feature matrix of shape ``(N, in_channels)``.
            edge_index: **Ignored.**  Accepted so that the same
                training loop can drive both MLP and GNN models.

        Returns:
            Raw logits of shape ``(N,)``.
        """
        x = self.lin1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.lin2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.lin3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.lin4(x)  # (N, 1) — raw logits
        return x.squeeze(-1)  # (N,)

    # -----------------------------------------------------------------
    # Utilities
    # -----------------------------------------------------------------

    def reset_parameters(self) -> None:
        """Re‑initialise all learnable parameters."""
        self.lin1.reset_parameters()
        self.bn1.reset_parameters()
        self.lin2.reset_parameters()
        self.bn2.reset_parameters()
        self.lin3.reset_parameters()
        self.bn3.reset_parameters()
        self.lin4.reset_parameters()

    def __repr__(self) -> str:  # noqa: D105
        return (
            f"{self.__class__.__name__}("
            f"in={self.in_channels}, "
            f"hidden={self.hidden_channels}, "
            f"dropout={self.dropout}, "
            f"layers=4, batchnorm=True)"
        )
