"""Generic training and evaluation pipeline for fraud detection models.

Provides a :class:`Trainer` that drives the train → validate → test
loop for any :class:`~torch.nn.Module` whose ``forward`` signature is
``forward(x, edge_index) → logits``.

Key capabilities:

* **Weighted BCE loss** — compensates for the ~10 : 1 class imbalance
  between licit and illicit transactions.
* **Unknown‑label masking** — nodes labelled ``-1`` (unknown) are
  excluded from both loss computation and metric evaluation.
* **Early stopping** — monitors a configurable validation metric
  (default ``auc_pr``) and restores the best checkpoint.
* **Checkpoint I/O** — persists the best model state dict along with
  the epoch number and validation metrics.
* **Experiment logging** — optionally writes results to an
  :class:`~nexusguard.utils.experiment_log.ExperimentLogger`.

Typical usage::

    from nexusguard.models.trainer import Trainer

    trainer = Trainer(model, data, pos_weight=10.0, lr=1e-3, device='cpu')
    results = trainer.train(epochs=200, early_stopping_patience=20)
    labels, probs = trainer.predict(data.test_mask)
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data

from nexusguard.utils.metrics import compute_all_metrics

logger = logging.getLogger(__name__)

__all__ = ["Trainer"]


class Trainer:
    """Generic training and evaluation pipeline for fraud detection models.

    The trainer wraps a model and a PyG :class:`~torch_geometric.data.Data`
    object, providing a high‑level :meth:`train` method that handles the
    full training loop, validation, early stopping, and final test
    evaluation.

    Args:
        model: Any :class:`~torch.nn.Module` whose ``forward`` method
            accepts ``(x, edge_index)`` and returns a 1‑D tensor of
            raw logits.
        data: A :class:`~torch_geometric.data.Data` instance carrying
            ``x``, ``edge_index``, ``y``, and boolean masks
            ``train_mask``, ``val_mask``, ``test_mask``.
        pos_weight: Positive‑class weight passed to
            :class:`~torch.nn.BCEWithLogitsLoss`.  Compute as
            ``n_licit / n_illicit`` to counteract class imbalance.
        lr: Adam learning rate.
        weight_decay: L2 regularisation coefficient.
        device: ``'cpu'`` or ``'cuda'``.

    Attributes:
        train_losses: Per‑epoch training loss values recorded during
            :meth:`train`.
        val_metrics_history: Per‑epoch validation metric dicts.
    """

    def __init__(
        self,
        model: nn.Module,
        data: Data,
        pos_weight: float = 1.0,
        lr: float = 1e-3,
        weight_decay: float = 5e-4,
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.data: Data = data.to(self.device) if hasattr(data, "to") else data

        self.criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pos_weight], device=self.device),
        )
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay,
        )

        self.train_losses: List[float] = []
        self.val_metrics_history: List[Dict[str, float]] = []

        logger.info(
            "Trainer created — model=%s  pos_weight=%.2f  lr=%.1e  wd=%.1e  device=%s",
            model.__class__.__name__,
            pos_weight,
            lr,
            weight_decay,
            self.device,
        )

    # -----------------------------------------------------------------
    # Single epoch
    # -----------------------------------------------------------------

    def train_epoch(self) -> float:
        """Run one training epoch.

        Only labelled training nodes (``y != -1``) contribute to the
        loss.

        Returns:
            Scalar training loss for this epoch.
        """
        self.model.train()
        self.optimizer.zero_grad()

        out = self.model(self.data.x, self.data.edge_index)

        # Mask: training split AND known label
        mask = self.data.train_mask & (self.data.y != -1)
        loss = self.criterion(out[mask], self.data.y[mask].float())

        loss.backward()
        self.optimizer.step()

        return loss.item()

    # -----------------------------------------------------------------
    # Evaluation
    # -----------------------------------------------------------------

    @torch.no_grad()
    def evaluate(self, mask: torch.Tensor) -> Dict[str, float]:
        """Evaluate the model on nodes selected by *mask*.

        Nodes with ``y == -1`` within the mask are silently excluded.

        Args:
            mask: Boolean tensor of shape ``(N,)`` selecting the nodes
                to evaluate.

        Returns:
            Dictionary of metrics produced by
            :func:`~nexusguard.utils.metrics.compute_all_metrics`, or
            an empty dict if no labelled nodes remain after masking.
        """
        self.model.eval()
        out = self.model(self.data.x, self.data.edge_index)

        eval_mask = mask & (self.data.y != -1)

        if eval_mask.sum().item() == 0:
            logger.warning("No labelled nodes in evaluation mask.")
            return {}

        probs = torch.sigmoid(out[eval_mask]).cpu().numpy()
        labels = self.data.y[eval_mask].cpu().numpy()

        return compute_all_metrics(labels, probs)

    # -----------------------------------------------------------------
    # Full training loop
    # -----------------------------------------------------------------

    def train(
        self,
        epochs: int = 200,
        early_stopping_patience: int = 20,
        early_stopping_metric: str = "auc_pr",
        checkpoint_dir: Optional[str] = None,
        model_name: str = "model",
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """Full training loop with early stopping and checkpointing.

        After training, the model parameters are restored to the best
        checkpoint found during validation.

        Args:
            epochs: Maximum number of training epochs.
            early_stopping_patience: Number of consecutive epochs
                without improvement before training is stopped.
            early_stopping_metric: Validation metric to monitor for
                early stopping.  Must be a key returned by
                :func:`~nexusguard.utils.metrics.compute_all_metrics`.
            checkpoint_dir: If given, the best model checkpoint is
                saved to ``{checkpoint_dir}/{model_name}_best.pt``.
            model_name: Prefix used for the checkpoint filename.
            verbose: If ``True``, print progress every 10 epochs
                (and on the first epoch).

        Returns:
            Dictionary containing:

            * ``best_val_metrics`` — validation metrics at best epoch
            * ``test_metrics`` — test‑set metrics using the best model
            * ``epochs_trained`` — best epoch number
            * ``train_losses`` — list of per‑epoch training losses
            * ``val_metrics_history`` — list of per‑epoch val metrics
            * ``training_time`` — wall‑clock seconds
        """
        # Validate that required masks exist
        self._check_mask("train_mask")

        has_val = self._has_mask("val_mask")
        has_test = self._has_mask("test_mask")

        if not has_val:
            logger.warning(
                "No val_mask found on data — early stopping is disabled."
            )

        best_val_score: float = 0.0
        best_epoch: int = 0
        patience_counter: int = 0
        best_state: Optional[Dict[str, torch.Tensor]] = None
        best_val_metrics: Dict[str, float] = {}

        start_time = time.time()

        for epoch in range(1, epochs + 1):
            loss = self.train_epoch()
            self.train_losses.append(loss)

            # --- Validation ------------------------------------------
            if has_val:
                val_metrics = self.evaluate(self.data.val_mask)
            else:
                val_metrics = {}
            self.val_metrics_history.append(val_metrics)

            val_score = val_metrics.get(early_stopping_metric, 0.0)

            if val_score > best_val_score:
                best_val_score = val_score
                best_epoch = epoch
                patience_counter = 0
                best_state = {
                    k: v.cpu().clone()
                    for k, v in self.model.state_dict().items()
                }
                best_val_metrics = val_metrics.copy()
            else:
                patience_counter += 1

            if verbose and (epoch % 10 == 0 or epoch == 1):
                msg = (
                    f"  Epoch {epoch:3d} | Loss: {loss:.4f} | "
                    f"Val {early_stopping_metric}: {val_score:.4f} | "
                    f"Best: {best_val_score:.4f} (ep {best_epoch})"
                )
                logger.info(msg.strip())
                print(msg)

            if has_val and patience_counter >= early_stopping_patience:
                stop_msg = (
                    f"  Early stopping at epoch {epoch}. "
                    f"Best epoch: {best_epoch}"
                )
                logger.info(stop_msg.strip())
                print(stop_msg)
                break

        elapsed = time.time() - start_time

        # --- Restore best model --------------------------------------
        if best_state is not None:
            self.model.load_state_dict(best_state)
            logger.info("Restored best model from epoch %d.", best_epoch)

        # --- Save checkpoint -----------------------------------------
        if checkpoint_dir and best_state is not None:
            ckpt_path = Path(checkpoint_dir) / f"{model_name}_best.pt"
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": best_state,
                    "epoch": best_epoch,
                    "val_metrics": best_val_metrics,
                },
                ckpt_path,
            )
            logger.info("Saved best checkpoint to %s", ckpt_path)
            print(f"  Saved checkpoint → {ckpt_path}")

        # --- Test evaluation -----------------------------------------
        test_metrics: Dict[str, float] = {}
        if has_test:
            test_metrics = self.evaluate(self.data.test_mask)
            print(
                f"\n  Training complete in {elapsed:.1f}s "
                f"({best_epoch} best epoch)"
            )
            print(f"  Test AUC‑ROC: {test_metrics.get('auc_roc', 0):.4f}")
            print(f"  Test AUC‑PR:  {test_metrics.get('auc_pr', 0):.4f}")
            print(f"  Test F1:      {test_metrics.get('f1_illicit', 0):.4f}")
            print(
                f"  Test Prec:    "
                f"{test_metrics.get('precision_illicit', 0):.4f}"
            )
            print(
                f"  Test Recall:  "
                f"{test_metrics.get('recall_illicit', 0):.4f}"
            )
        else:
            logger.warning("No test_mask found — skipping test evaluation.")
            print(
                f"\n  Training complete in {elapsed:.1f}s "
                f"({best_epoch} best epoch) — no test_mask available."
            )

        return {
            "best_val_metrics": best_val_metrics,
            "test_metrics": test_metrics,
            "epochs_trained": best_epoch,
            "train_losses": self.train_losses,
            "val_metrics_history": self.val_metrics_history,
            "training_time": elapsed,
        }

    # -----------------------------------------------------------------
    # Prediction
    # -----------------------------------------------------------------

    @torch.no_grad()
    def predict(
        self,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Get predictions for a subset (or all) nodes.

        Args:
            mask: Optional boolean tensor of shape ``(N,)``.  If
                ``None``, predictions are returned for every node.

        Returns:
            A ``(labels, probabilities)`` tuple of NumPy arrays.
        """
        self.model.eval()
        out = self.model(self.data.x, self.data.edge_index)
        probs = torch.sigmoid(out)

        if mask is not None:
            return (
                self.data.y[mask].cpu().numpy(),
                probs[mask].cpu().numpy(),
            )
        return self.data.y.cpu().numpy(), probs.cpu().numpy()

    # -----------------------------------------------------------------
    # Checkpoint loading
    # -----------------------------------------------------------------

    def load_checkpoint(self, path: str) -> Dict[str, Any]:
        """Load a previously saved checkpoint.

        Args:
            path: Path to the ``.pt`` checkpoint file.

        Returns:
            The full checkpoint dict (contains ``model_state_dict``,
            ``epoch``, and ``val_metrics``).
        """
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["model_state_dict"])
        logger.info(
            "Loaded checkpoint from %s (epoch %d).", path, ckpt.get("epoch", -1)
        )
        return ckpt

    # -----------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------

    def _has_mask(self, name: str) -> bool:
        """Return ``True`` if ``self.data`` has the named boolean mask."""
        return hasattr(self.data, name) and getattr(self.data, name) is not None

    def _check_mask(self, name: str) -> None:
        """Raise if a required mask is missing."""
        if not self._has_mask(name):
            raise AttributeError(
                f"Data object is missing required mask '{name}'."
            )
