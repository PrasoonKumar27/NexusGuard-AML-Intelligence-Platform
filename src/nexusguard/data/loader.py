"""Elliptic Bitcoin dataset loader for PyTorch Geometric.

This module loads the three CSV files that compose the Elliptic dataset
(features, classes, edgelist), remaps node IDs to contiguous integers,
and produces :class:`torch_geometric.data.Data` objects suitable for
GNN training.

The Elliptic dataset consists of ~203K Bitcoin transactions spread across
49 disjoint time steps with no cross-timestep edges. Each transaction has
166 features (time step + 93 local + 72 aggregated neighbour features).

Typical usage::

    dataset = EllipticDataset(data_dir='./data/elliptic_bitcoin_dataset')
    full_graph = dataset.get_full_dataset()
    train_ts, test_ts = dataset.get_temporal_split()
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_FEATURES_FILE = "elliptic_txs_features.csv"
_CLASSES_FILE = "elliptic_txs_classes.csv"
_EDGES_FILE = "elliptic_txs_edgelist.csv"

_LABEL_MAP = {"1": 1, "2": 0}  # '1' → illicit (1), '2' → licit (0)
_UNKNOWN_LABEL = -1

_TRAIN_TIMESTEPS = list(range(1, 26))   # 1‑25 inclusive
_TEST_TIMESTEPS = list(range(26, 44))   # 26‑43 inclusive

_NUM_RAW_FEATURE_COLS = 166  # txId column excluded; feature cols 1‑166


class EllipticDataset:
    """Loads and processes the Elliptic Bitcoin dataset.

    The loader reads the three canonical CSV files, builds a node‑ID mapping,
    and caches the resulting tensors so that repeated calls to
    :meth:`get_full_dataset` or :meth:`get_timestep_data` are cheap.

    Args:
        data_dir: Path to the directory containing the three CSV files.

    Raises:
        FileNotFoundError: If any of the three CSV files is missing.
    """

    def __init__(self, data_dir: str = "./data") -> None:
        self._data_dir = Path(data_dir)
        self._validate_data_dir()

        # Lazy‑loaded raw DataFrames
        self._features_df: Optional[pd.DataFrame] = None
        self._classes_df: Optional[pd.DataFrame] = None
        self._edges_df: Optional[pd.DataFrame] = None

        # Processed tensors (cached after first build)
        self._node_id_map: Optional[Dict[int, int]] = None
        self._full_data: Optional[Data] = None

        logger.info("EllipticDataset initialised with data_dir=%s", self._data_dir)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_raw(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Load the three raw CSV files.

        Returns:
            A tuple of ``(features_df, classes_df, edges_df)`` DataFrames.

        Raises:
            FileNotFoundError: If a required CSV file is missing.
        """
        if self._features_df is None:
            logger.info("Loading raw CSV files from %s …", self._data_dir)
            self._features_df = self._read_csv(_FEATURES_FILE, header=None)
            self._classes_df = self._read_csv(_CLASSES_FILE)
            self._edges_df = self._read_csv(_EDGES_FILE)

            logger.info(
                "Loaded features=%s, classes=%s, edges=%s",
                self._features_df.shape,
                self._classes_df.shape,
                self._edges_df.shape,
            )

        return self._features_df, self._classes_df, self._edges_df

    def get_dataset_stats(self) -> Dict[str, object]:
        """Return summary statistics about the dataset.

        Returns:
            Dictionary with keys ``num_nodes``, ``num_edges``,
            ``num_features``, ``num_timesteps``, ``class_distribution``,
            ``train_timesteps``, ``test_timesteps``.
        """
        features_df, classes_df, edges_df = self.load_raw()

        class_counts = classes_df["class"].value_counts().to_dict()
        distribution = {
            "illicit": class_counts.get("1", 0),
            "licit": class_counts.get("2", 0),
            "unknown": class_counts.get("unknown", 0),
        }

        return {
            "num_nodes": len(features_df),
            "num_edges": len(edges_df),
            "num_features": _NUM_RAW_FEATURE_COLS,
            "num_timesteps": int(features_df.iloc[:, 1].nunique()),
            "class_distribution": distribution,
            "train_timesteps": _TRAIN_TIMESTEPS,
            "test_timesteps": _TEST_TIMESTEPS,
        }

    def get_timestep_data(self, timestep: int) -> Data:
        """Get a PyG :class:`Data` object for a single time step.

        Args:
            timestep: The time‑step index (1‑49).

        Returns:
            ``Data(x, edge_index, y, train_mask, test_mask, labeled_mask)``
            where ``labeled_mask`` flags nodes with known labels
            (``y != -1``).

        Raises:
            ValueError: If *timestep* is out of range.
        """
        if timestep < 1 or timestep > 49:
            raise ValueError(f"timestep must be in [1, 49], got {timestep}")

        full_data = self.get_full_dataset()

        # --- Node mask for this timestep ---
        ts_mask = full_data.time_step == timestep  # type: ignore[attr-defined]
        node_indices = ts_mask.nonzero(as_tuple=True)[0]

        # Re‑index nodes to [0, N_ts)
        remap = torch.full((full_data.num_nodes,), -1, dtype=torch.long)
        remap[node_indices] = torch.arange(node_indices.size(0))

        # --- Extract features and labels ---
        x = full_data.x[node_indices]  # type: ignore[index]
        y = full_data.y[node_indices]  # type: ignore[index]

        # --- Extract edges within this timestep ---
        edge_index = self._subgraph_edges(full_data.edge_index, remap, node_indices)

        # --- Masks ---
        is_train_ts = timestep in _TRAIN_TIMESTEPS
        is_test_ts = timestep in _TEST_TIMESTEPS
        labeled_mask = y != _UNKNOWN_LABEL

        train_mask = torch.zeros(x.size(0), dtype=torch.bool)
        test_mask = torch.zeros(x.size(0), dtype=torch.bool)
        if is_train_ts:
            train_mask = labeled_mask.clone()
        if is_test_ts:
            test_mask = labeled_mask.clone()

        return Data(
            x=x,
            edge_index=edge_index,
            y=y,
            train_mask=train_mask,
            test_mask=test_mask,
            labeled_mask=labeled_mask,
        )

    def get_full_dataset(self) -> Data:
        """Get a single PyG :class:`Data` object for the entire graph.

        All 49 disjoint time‑step subgraphs are represented in one
        combined graph.  The ``time_step`` attribute stores the integer
        time step for every node.

        Returns:
            ``Data(x, edge_index, y, time_step, train_mask, test_mask,
            labeled_mask)``
        """
        if self._full_data is not None:
            return self._full_data

        features_df, classes_df, edges_df = self.load_raw()

        # --- Build node‑ID mapping (txId → 0‑indexed) ---
        tx_ids = features_df.iloc[:, 0].values.astype(np.int64)
        self._node_id_map = {int(tid): idx for idx, tid in enumerate(tx_ids)}
        num_nodes = len(tx_ids)
        logger.info("Built node‑ID map: %d nodes.", num_nodes)

        # --- Features (all 166 cols including time step as col‑1) ---
        x_np = features_df.iloc[:, 1:].values.astype(np.float32)
        x = torch.from_numpy(x_np)  # (N, 166)

        # --- Time steps (feature column index 0 after removing txId) ---
        time_steps = torch.from_numpy(
            features_df.iloc[:, 1].values.astype(np.int64)
        )

        # --- Labels ---
        label_series = (
            classes_df.set_index("txId")
            .reindex(tx_ids)["class"]
        )
        y_np = np.array(
            [_LABEL_MAP.get(str(v), _UNKNOWN_LABEL) for v in label_series.values],
            dtype=np.int64,
        )
        y = torch.from_numpy(y_np)

        # --- Edge index ---
        src_ids = edges_df.iloc[:, 0].values.astype(np.int64)
        dst_ids = edges_df.iloc[:, 1].values.astype(np.int64)

        valid_mask = np.array(
            [
                (int(s) in self._node_id_map) and (int(d) in self._node_id_map)
                for s, d in zip(src_ids, dst_ids)
            ]
        )
        if not valid_mask.all():
            n_dropped = int((~valid_mask).sum())
            logger.warning(
                "Dropped %d edges referencing unknown node IDs.", n_dropped
            )

        src_mapped = np.array(
            [self._node_id_map[int(s)] for s in src_ids[valid_mask]]
        )
        dst_mapped = np.array(
            [self._node_id_map[int(d)] for d in dst_ids[valid_mask]]
        )
        edge_index = torch.from_numpy(
            np.stack([src_mapped, dst_mapped], axis=0).astype(np.int64)
        )

        # --- Masks ---
        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(num_nodes, dtype=torch.bool)
        labeled_mask = y != _UNKNOWN_LABEL

        for ts in _TRAIN_TIMESTEPS:
            ts_labeled = (time_steps == ts) & labeled_mask
            train_mask |= ts_labeled

        for ts in _TEST_TIMESTEPS:
            ts_labeled = (time_steps == ts) & labeled_mask
            test_mask |= ts_labeled

        self._full_data = Data(
            x=x,
            edge_index=edge_index,
            y=y,
            time_step=time_steps,
            train_mask=train_mask,
            test_mask=test_mask,
            labeled_mask=labeled_mask,
        )

        logger.info(
            "Built full dataset: %d nodes, %d edges, %d features.",
            num_nodes,
            edge_index.size(1),
            x.size(1),
        )
        return self._full_data

    def get_temporal_split(self) -> Tuple[List[int], List[int]]:
        """Return the canonical temporal train/test split.

        Returns:
            ``(train_timesteps, test_timesteps)`` where
            ``train_timesteps = [1, …, 25]`` and
            ``test_timesteps = [26, …, 43]``.
        """
        return list(_TRAIN_TIMESTEPS), list(_TEST_TIMESTEPS)

    def compute_class_weights(
        self, train_mask: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """Compute ``pos_weight`` for ``BCEWithLogitsLoss``.

        The weight balances the illicit (positive) class against the
        licit (negative) class within the labelled training set.

        Args:
            train_mask: Boolean mask selecting training nodes.
            labels: Integer labels (0 = licit, 1 = illicit, -1 = unknown).

        Returns:
            Scalar tensor ``pos_weight = num_licit / num_illicit``.

        Raises:
            ValueError: If no illicit samples exist in the training set.
        """
        train_labels = labels[train_mask]
        labeled = train_labels[train_labels != _UNKNOWN_LABEL]
        num_illicit = int((labeled == 1).sum().item())
        num_licit = int((labeled == 0).sum().item())

        if num_illicit == 0:
            raise ValueError(
                "No illicit samples found in the training mask — "
                "cannot compute class weight."
            )

        pos_weight = torch.tensor(num_licit / num_illicit, dtype=torch.float32)
        logger.info(
            "Class weights: licit=%d, illicit=%d → pos_weight=%.4f",
            num_licit,
            num_illicit,
            pos_weight.item(),
        )
        return pos_weight

    def verify_disjoint_structure(self) -> bool:
        """Verify that no edges cross time‑step boundaries.

        Returns:
            ``True`` if all edges connect nodes within the same time step.
        """
        data = self.get_full_dataset()
        src_ts = data.time_step[data.edge_index[0]]  # type: ignore[index]
        dst_ts = data.time_step[data.edge_index[1]]  # type: ignore[index]
        cross_count = int((src_ts != dst_ts).sum().item())

        if cross_count > 0:
            logger.warning(
                "Found %d cross‑timestep edges! Structure is NOT disjoint.",
                cross_count,
            )
            return False

        logger.info("Verified: all edges are within the same time step.")
        return True

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _validate_data_dir(self) -> None:
        """Check that all required CSV files exist."""
        for fname in (_FEATURES_FILE, _CLASSES_FILE, _EDGES_FILE):
            fpath = self._data_dir / fname
            if not fpath.is_file():
                raise FileNotFoundError(
                    f"Required file '{fname}' not found in {self._data_dir}. "
                    f"Expected path: {fpath}"
                )

    def _read_csv(self, filename: str, **kwargs) -> pd.DataFrame:
        """Read a CSV file from the data directory.

        Args:
            filename: Name of the CSV file.
            **kwargs: Extra keyword arguments forwarded to
                :func:`pandas.read_csv`.

        Returns:
            The loaded DataFrame.
        """
        path = self._data_dir / filename
        logger.debug("Reading %s …", path)
        return pd.read_csv(path, **kwargs)

    @staticmethod
    def _subgraph_edges(
        edge_index: torch.Tensor,
        remap: torch.Tensor,
        node_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Extract and re‑index edges for a node subset.

        Args:
            edge_index: Full edge index ``(2, E)``.
            remap: Tensor of length ``N_full`` mapping old IDs → new IDs
                   (``-1`` for nodes outside the subset).
            node_indices: The selected node indices in the full graph.

        Returns:
            Re‑indexed edge index ``(2, E_sub)``.
        """
        node_set = set(node_indices.tolist())
        src = edge_index[0]
        dst = edge_index[1]

        mask = torch.tensor(
            [
                (s.item() in node_set) and (d.item() in node_set)
                for s, d in zip(src, dst)
            ],
            dtype=torch.bool,
        )

        if mask.sum() == 0:
            return torch.zeros((2, 0), dtype=torch.long)

        sub_src = remap[edge_index[0, mask]]
        sub_dst = remap[edge_index[1, mask]]
        return torch.stack([sub_src, sub_dst], dim=0)
