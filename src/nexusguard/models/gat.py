"""Graph Attention Network with skip connection for fraud classification.

A 2‑layer GAT that leverages multi‑head attention via
:class:`~torch_geometric.nn.GATConv` with a **skip connection** from
the raw input features to prevent information loss.

Architecture::

    Path A (Attention):
        GATConv(in, H//K, heads=K, concat=True) → ELU → Dropout
        GATConv(H, H, heads=1, concat=False)

    Path B (Skip):
        Linear(in, H) → BatchNorm → ELU

    Merge:
        Concat([A, B]) → Linear(2H, 1)

Typical usage::

    from nexusguard.models.gat import FraudGAT

    model = FraudGAT(in_channels=166, hidden_channels=128, num_heads=8)
    logits = model(data.x, data.edge_index)

Reference:
    Veličković et al., *Graph Attention Networks*, ICLR 2018.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

logger = logging.getLogger(__name__)

__all__ = ["FraudGAT"]


class FraudGAT(nn.Module):
    """2‑layer GAT with skip connection for node classification.

    The skip connection concatenates a linear projection of the raw
    input features with the GAT output before the final classifier,
    ensuring that rich local features are retained alongside
    attention‑weighted neighbour aggregations.

    Args:
        in_channels: Number of input features per node (166 for Elliptic).
        hidden_channels: Total width of the hidden GAT layer.  Split
            across *num_heads* attention heads.
        num_heads: Number of attention heads in the first layer.
        dropout: Dropout on node features after the hidden layer.
        attention_dropout: Dropout on attention coefficients.
    """

    def __init__(
        self,
        in_channels: int = 166,
        hidden_channels: int = 128,
        num_heads: int = 8,
        dropout: float = 0.5,
        attention_dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_heads = num_heads
        self.dropout = dropout
        self.attention_dropout = attention_dropout

        head_dim = hidden_channels // num_heads

        # ── Attention path ────────────────────────────────────────
        self.conv1 = GATConv(
            in_channels,
            head_dim,
            heads=num_heads,
            concat=True,
            dropout=attention_dropout,
        )
        self.conv2 = GATConv(
            hidden_channels,
            hidden_channels,
            heads=1,
            concat=False,
            dropout=attention_dropout,
        )

        # ── Skip connection from raw features ─────────────────────
        self.skip = nn.Linear(in_channels, hidden_channels)
        self.bn_skip = nn.BatchNorm1d(hidden_channels)

        # ── Merge head ────────────────────────────────────────────
        self.head = nn.Linear(hidden_channels * 2, 1)

        # Cached attention weights from layer 1 (populated during forward).
        self._attn_edge_index: Optional[torch.Tensor] = None
        self._attn_weights: Optional[torch.Tensor] = None

        logger.debug(
            "FraudGAT initialised: in=%d, hidden=%d, heads=%d, "
            "dropout=%.2f, attn_dropout=%.2f (skip=True)",
            in_channels,
            hidden_channels,
            num_heads,
            dropout,
            attention_dropout,
        )

    # -----------------------------------------------------------------
    # Forward
    # -----------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Run a forward pass through the GAT layers.

        Args:
            x: Node feature matrix of shape ``(N, in_channels)``.
            edge_index: COO edge index of shape ``(2, E)``.

        Returns:
            Raw logits of shape ``(N,)``.
        """
        # Path A: attention-based aggregation
        h, (attn_edge_index, attn_weights) = self.conv1(
            x, edge_index, return_attention_weights=True,
        )
        self._attn_edge_index = attn_edge_index
        self._attn_weights = attn_weights

        h = F.elu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)

        h = self.conv2(h, edge_index)  # (N, H)

        # Path B: skip connection from raw input
        s = self.skip(x)
        s = self.bn_skip(s)
        s = F.elu(s)

        # Merge
        out = torch.cat([h, s], dim=1)  # (N, 2H)
        out = self.head(out)            # (N, 1)
        return out.squeeze(-1)          # (N,)

    # -----------------------------------------------------------------
    # Attention access
    # -----------------------------------------------------------------

    def get_attention_weights(
        self,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return cached attention weights from the first GAT layer.

        Must be called *after* a forward pass; otherwise both elements
        will be ``None``.

        Returns:
            A tuple ``(edge_index, attention_weights)`` where
            *edge_index* has shape ``(2, E')`` and *attention_weights*
            has shape ``(E', num_heads)``.
        """
        return self._attn_edge_index, self._attn_weights

    # -----------------------------------------------------------------
    # Utilities
    # -----------------------------------------------------------------

    def reset_parameters(self) -> None:
        """Re‑initialise all learnable parameters."""
        self.conv1.reset_parameters()
        self.conv2.reset_parameters()
        self.skip.reset_parameters()
        self.bn_skip.reset_parameters()
        self.head.reset_parameters()
        self._attn_edge_index = None
        self._attn_weights = None

    def __repr__(self) -> str:  # noqa: D105
        return (
            f"{self.__class__.__name__}("
            f"in={self.in_channels}, "
            f"hidden={self.hidden_channels}, "
            f"heads={self.num_heads}, "
            f"dropout={self.dropout}, "
            f"attn_dropout={self.attention_dropout}, "
            f"skip=True)"
        )
