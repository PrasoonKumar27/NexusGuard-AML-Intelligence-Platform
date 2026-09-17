"""GNNExplainer wrapper for fraud‑detection model interpretability.

Wraps PyTorch Geometric's :class:`~torch_geometric.explain.GNNExplainer`
to produce node‑level explanations that reveal **which edges and
features** matter most for a node's illicit/licit classification.

Typical usage::

    from nexusguard.explain.explainer import FraudExplainer

    explainer = FraudExplainer(model, data, epochs=200)
    result = explainer.explain_node(42)
    print(result['top_features'])
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data

logger = logging.getLogger(__name__)

__all__ = ["FraudExplainer"]


# ---------------------------------------------------------------------------
# Wrapper model for GNNExplainer compatibility
# ---------------------------------------------------------------------------


class _BinaryWrapper(nn.Module):
    """Wraps a fraud model so its output shape is ``(N, 1)``.

    PyG's :class:`~torch_geometric.explain.Explainer` expects a 2‑D
    tensor from node‑level models.  Our models return ``(N,)`` logits,
    so this thin wrapper unsqueezes the last dimension.
    """

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        out = self.model(x, edge_index)
        return out.unsqueeze(-1) if out.dim() == 1 else out


# ---------------------------------------------------------------------------
# FraudExplainer
# ---------------------------------------------------------------------------


class FraudExplainer:
    """GNNExplainer wrapper for fraud detection models.

    Produces per‑node explanations that identify:

    * **Important edges** — which connections drove the prediction.
    * **Important features** — which input features mattered most.
    * **Explanation subgraph** — the local neighbourhood that was
      most relevant.

    The wrapper handles the impedance mismatch between our models
    (raw logits of shape ``(N,)``) and PyG's Explainer API (which
    expects ``(N, C)``).

    Args:
        model: Trained GNN model (``FraudGCN``, ``FraudGAT``, etc.).
        data: PyG :class:`~torch_geometric.data.Data` object with
            ``x``, ``edge_index``, ``y``.
        epochs: Optimisation epochs for GNNExplainer.
        lr: Learning rate for explanation mask optimisation.
    """

    def __init__(
        self,
        model: nn.Module,
        data: Data,
        epochs: int = 200,
        lr: float = 0.01,
    ) -> None:
        self.model = model
        self.data = data
        self.epochs = epochs
        self.lr = lr

        self._explainer: Optional[Any] = None
        self._init_explainer()

    # -----------------------------------------------------------------
    # Initialisation
    # -----------------------------------------------------------------

    def _init_explainer(self) -> None:
        """Initialise the PyG Explainer, falling back gracefully."""
        try:
            from torch_geometric.explain import Explainer, GNNExplainer as _GNNExpl

            wrapped = _BinaryWrapper(self.model)
            self._explainer = Explainer(
                model=wrapped,
                algorithm=_GNNExpl(epochs=self.epochs, lr=self.lr),
                explanation_type="model",
                model_config=dict(
                    mode="binary_classification",
                    task_level="node",
                    return_type="raw",
                ),
                node_mask_type="attributes",
                edge_mask_type="object",
            )
            logger.info(
                "FraudExplainer initialised (epochs=%d, lr=%.4f)",
                self.epochs,
                self.lr,
            )
        except Exception as exc:
            logger.warning(
                "PyG Explainer unavailable (%s). "
                "Falling back to attention‑weight explanations.",
                exc,
            )
            self._explainer = None

    # -----------------------------------------------------------------
    # Single‑node explanation
    # -----------------------------------------------------------------

    def explain_node(self, node_idx: int) -> Dict[str, Any]:
        """Generate an explanation for a single node.

        Args:
            node_idx: Global index of the node to explain.

        Returns:
            Dictionary containing:

            * ``node_idx`` — the node index.
            * ``edge_mask`` — per‑edge importance scores (NumPy).
            * ``node_feat_mask`` — per‑feature importance (NumPy).
            * ``top_features`` — indices of the 10 most important
              features, descending.
            * ``prediction`` — sigmoid probability.
            * ``true_label`` — ground‑truth label.
            * ``predicted_class`` — 0 or 1 at threshold 0.5.
        """
        # Model prediction
        with torch.no_grad():
            logit = self.model(self.data.x, self.data.edge_index)[node_idx]
            prob = torch.sigmoid(logit).item()
        true_label = int(self.data.y[node_idx].item())

        edge_mask: Optional[np.ndarray] = None
        node_mask: Optional[np.ndarray] = None
        top_features: List[int] = []

        if self._explainer is not None:
            try:
                explanation = self._explainer(
                    self.data.x, self.data.edge_index, index=node_idx,
                )
                if explanation.edge_mask is not None:
                    edge_mask = explanation.edge_mask.detach().cpu().numpy()
                if explanation.node_mask is not None:
                    node_mask = explanation.node_mask.detach().cpu().numpy()
            except Exception as exc:
                logger.warning("GNNExplainer failed for node %d: %s", node_idx, exc)

        # Fallback: use attention weights if available
        if edge_mask is None and hasattr(self.model, "get_attention_weights"):
            attn_ei, attn_w = self.model.get_attention_weights()
            if attn_w is not None:
                edge_mask = attn_w.mean(dim=-1).detach().cpu().numpy()
                logger.debug("Using attention weights as edge explanation.")

        # Top features
        if node_mask is not None:
            feat_imp = (
                node_mask.mean(axis=0) if node_mask.ndim > 1 else node_mask
            )
            top_k = min(10, len(feat_imp))
            top_features = np.argsort(feat_imp)[-top_k:][::-1].tolist()

        result: Dict[str, Any] = {
            "node_idx": node_idx,
            "edge_mask": edge_mask,
            "node_feat_mask": node_mask,
            "top_features": top_features,
            "prediction": prob,
            "true_label": true_label,
            "predicted_class": 1 if prob > 0.5 else 0,
        }

        logger.info(
            "Explained node %d — pred=%.4f, true=%d, top_feats=%s",
            node_idx,
            prob,
            true_label,
            top_features[:5],
        )
        return result

    # -----------------------------------------------------------------
    # Batch explanation
    # -----------------------------------------------------------------

    def explain_nodes(self, node_indices: List[int]) -> List[Dict[str, Any]]:
        """Generate explanations for multiple nodes.

        Nodes that fail to explain are silently skipped with a warning.
        """
        results: List[Dict[str, Any]] = []
        for idx in node_indices:
            try:
                results.append(self.explain_node(idx))
            except Exception as exc:
                logger.warning("Skipping node %d: %s", idx, exc)
        return results

    # -----------------------------------------------------------------
    # Aggregated feature importance
    # -----------------------------------------------------------------

    def get_feature_importance(
        self,
        explanations: List[Dict[str, Any]],
    ) -> np.ndarray:
        """Aggregate feature importance across multiple explanations.

        Args:
            explanations: List of dicts returned by :meth:`explain_node`.

        Returns:
            1‑D array of shape ``(num_features,)`` with averaged
            importance scores.
        """
        masks: List[np.ndarray] = []
        for exp in explanations:
            mask = exp.get("node_feat_mask")
            if mask is not None:
                feat_imp = mask.mean(axis=0) if mask.ndim > 1 else mask
                masks.append(feat_imp)

        if not masks:
            logger.warning("No valid feature masks found.")
            return np.zeros(self.data.x.size(1))

        return np.mean(masks, axis=0)

    # -----------------------------------------------------------------
    # Repr
    # -----------------------------------------------------------------

    def __repr__(self) -> str:  # noqa: D105
        backend = "GNNExplainer" if self._explainer is not None else "attention"
        return (
            f"{self.__class__.__name__}("
            f"backend={backend}, "
            f"epochs={self.epochs}, "
            f"lr={self.lr})"
        )
