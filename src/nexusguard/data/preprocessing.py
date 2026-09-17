"""Feature preprocessing and temporal masking utilities.

Provides functions for normalising node feature tensors and creating
the train / validation / test masks used by the temporal‑split
evaluation protocol for the Elliptic dataset.

Typical usage::

    from nexusguard.data.preprocessing import normalize_features, create_temporal_masks

    x_norm = normalize_features(data.x, method='standard')
    masks  = create_temporal_masks(data.time_step, data.y)
"""

from __future__ import annotations

import logging
from typing import Dict, Tuple

import torch

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Feature normalisation
# ---------------------------------------------------------------------------


def normalize_features(
    x: torch.Tensor,
    method: str = "standard",
) -> torch.Tensor:
    """Normalize node features column‑wise.

    Args:
        x: Node feature matrix of shape ``(N, F)`` (float).
        method: Normalisation strategy.

            * ``'standard'`` — z‑score normalisation (zero mean, unit
              variance).  Columns with zero variance are left as‑is.
            * ``'minmax'`` — scale each column to ``[0, 1]``.  Columns
              with identical min and max are left as‑is.
            * ``'none'`` — return the input unchanged.

    Returns:
        Normalised feature tensor of the same shape and dtype.

    Raises:
        ValueError: If *method* is not one of the supported strategies.
    """
    method = method.lower()

    if method == "none":
        logger.debug("Feature normalisation skipped (method='none').")
        return x

    if method == "standard":
        mean = x.mean(dim=0)
        std = x.std(dim=0)
        std[std == 0] = 1.0  # avoid division by zero
        x_norm = (x - mean) / std
        logger.info(
            "Applied standard (z‑score) normalisation to %d features.", x.size(1)
        )
        return x_norm

    if method == "minmax":
        x_min = x.min(dim=0).values
        x_max = x.max(dim=0).values
        denom = x_max - x_min
        denom[denom == 0] = 1.0  # avoid division by zero
        x_norm = (x - x_min) / denom
        logger.info("Applied min‑max normalisation to %d features.", x.size(1))
        return x_norm

    raise ValueError(
        f"Unknown normalisation method '{method}'. "
        "Choose from 'standard', 'minmax', 'none'."
    )


# ---------------------------------------------------------------------------
# Temporal mask creation
# ---------------------------------------------------------------------------


def create_temporal_masks(
    time_steps: torch.Tensor,
    labels: torch.Tensor,
    train_range: Tuple[int, int] = (1, 25),
    test_range: Tuple[int, int] = (26, 43),
    val_split_step: int = 20,
) -> Dict[str, torch.Tensor]:
    """Create train / validation / test masks from temporal ranges.

    Nodes with unknown labels (``-1``) are excluded from *all* masks.
    Within the training range, labelled nodes in time steps
    ``train_range[0]`` to *val_split_step* (inclusive) form the training
    set, and labelled nodes in time steps ``val_split_step + 1`` to
    ``train_range[1]`` (inclusive) form the validation set.

    Args:
        time_steps: Integer tensor of shape ``(N,)`` with the time step
            for each node.
        labels: Integer label tensor of shape ``(N,)`` where ``-1``
            marks unknown labels.
        train_range: ``(start, end)`` inclusive time‑step range for
            training (default ``(1, 25)``).
        test_range: ``(start, end)`` inclusive time‑step range for
            testing (default ``(26, 43)``).
        val_split_step: Last time step included in the training subset
            within the training range. Steps ``val_split_step + 1``
            through ``train_range[1]`` become the validation set.
            Default is ``20``.

    Returns:
        Dictionary with keys:

        * ``train_mask`` — boolean mask for training nodes.
        * ``val_mask``   — boolean mask for validation nodes.
        * ``test_mask``  — boolean mask for test nodes.
        * ``labeled_mask`` — boolean mask for *all* labelled nodes
          (regardless of split).

    Raises:
        ValueError: If *val_split_step* is outside the *train_range*.
    """
    if not (train_range[0] <= val_split_step <= train_range[1]):
        raise ValueError(
            f"val_split_step ({val_split_step}) must lie within "
            f"train_range ({train_range})."
        )

    labeled_mask = labels != -1

    in_train_range = (time_steps >= train_range[0]) & (time_steps <= train_range[1])
    in_test_range = (time_steps >= test_range[0]) & (time_steps <= test_range[1])

    # Sub‑split training range into train / val
    in_train_sub = in_train_range & (time_steps <= val_split_step)
    in_val_sub = in_train_range & (time_steps > val_split_step)

    train_mask = labeled_mask & in_train_sub
    val_mask = labeled_mask & in_val_sub
    test_mask = labeled_mask & in_test_range

    logger.info(
        "Temporal masks — train: %d, val: %d, test: %d, labeled: %d",
        int(train_mask.sum().item()),
        int(val_mask.sum().item()),
        int(test_mask.sum().item()),
        int(labeled_mask.sum().item()),
    )

    return {
        "train_mask": train_mask,
        "val_mask": val_mask,
        "test_mask": test_mask,
        "labeled_mask": labeled_mask,
    }


# ---------------------------------------------------------------------------
# Edge filtering
# ---------------------------------------------------------------------------


def get_edge_index_for_timestep(
    edge_index: torch.Tensor,
    node_timesteps: torch.Tensor,
    timestep: int,
) -> torch.Tensor:
    """Extract edges belonging to a specific time step.

    Since the Elliptic graph is composed of disjoint time‑step
    subgraphs, this function selects edges where *both* endpoints
    belong to the given *timestep*.

    Args:
        edge_index: Full edge index of shape ``(2, E)``.
        node_timesteps: Integer tensor of shape ``(N,)`` giving the
            time step of each node.
        timestep: The target time step.

    Returns:
        Edge index tensor ``(2, E_ts)`` containing only the edges
        whose source **and** destination nodes belong to *timestep*.
        Node IDs are **not** re‑indexed; they keep their original
        global indices.
    """
    src_ok = node_timesteps[edge_index[0]] == timestep
    dst_ok = node_timesteps[edge_index[1]] == timestep
    mask = src_ok & dst_ok

    filtered = edge_index[:, mask]
    logger.debug(
        "Timestep %d: kept %d / %d edges.",
        timestep,
        filtered.size(1),
        edge_index.size(1),
    )
    return filtered
