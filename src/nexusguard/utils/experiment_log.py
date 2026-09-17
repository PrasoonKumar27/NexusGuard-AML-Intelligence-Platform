"""Experiment logger for the NexusGuard project.

Provides a simple CSV‑backed experiment log that records hyper‑parameters,
training metadata, and evaluation metrics for each model run.

Typical usage::

    from nexusguard.utils.experiment_log import ExperimentLogger

    logger = ExperimentLogger('./experiments/experiment_log.csv')
    exp_id = logger.log(
        model_type='GAT',
        hyperparams={'hidden_dim': 128, 'num_heads': 4, 'dropout': 0.3,
                     'lr': 1e-3, 'epochs_trained': 200},
        metrics={'auc_roc': 0.92, 'f1_illicit': 0.78},
        notes='Baseline GAT run',
    )
    best = logger.get_best('f1_illicit')
"""

from __future__ import annotations

import csv
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Column schema
# ---------------------------------------------------------------------------

_COLUMNS = [
    "experiment_id",
    "timestamp",
    "model_type",
    "hidden_dim",
    "num_heads",
    "dropout",
    "lr",
    "epochs_trained",
    "train_timesteps",
    "test_timesteps",
    "auc_roc",
    "auc_pr",
    "f1_illicit",
    "precision_illicit",
    "recall_illicit",
    "notes",
]


class ExperimentLogger:
    """Append‑only CSV logger for experiment results.

    The logger creates the CSV file (with header row) on first use and
    appends one row per :meth:`log` call.  Reading helpers
    (:meth:`get_all`, :meth:`get_best`, :meth:`summary`) load the file
    into a :class:`pandas.DataFrame` for analysis.

    Args:
        log_path: Path to the CSV log file.  Parent directories are
            created automatically if they do not exist.
    """

    COLUMNS = _COLUMNS

    def __init__(self, log_path: str = "./experiments/experiment_log.csv") -> None:
        self._log_path = Path(log_path)
        self._ensure_file()
        logger.info("ExperimentLogger ready at %s", self._log_path)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def log(
        self,
        model_type: str,
        hyperparams: Dict[str, object],
        metrics: Dict[str, float],
        notes: str = "",
    ) -> str:
        """Log a single experiment run.

        Args:
            model_type: Short model identifier (e.g. ``'GAT'``,
                ``'GraphSAGE'``).
            hyperparams: Dictionary that may contain keys ``hidden_dim``,
                ``num_heads``, ``dropout``, ``lr``, ``epochs_trained``,
                ``train_timesteps``, ``test_timesteps``.  Missing keys
                are filled with empty strings.
            metrics: Dictionary that may contain keys ``auc_roc``,
                ``auc_pr``, ``f1_illicit``, ``precision_illicit``,
                ``recall_illicit``.
            notes: Free‑form notes about the experiment.

        Returns:
            The auto‑generated ``experiment_id`` (UUID‑based short ID).
        """
        experiment_id = self._generate_id()
        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")

        row: Dict[str, object] = {
            "experiment_id": experiment_id,
            "timestamp": timestamp,
            "model_type": model_type,
            "hidden_dim": hyperparams.get("hidden_dim", ""),
            "num_heads": hyperparams.get("num_heads", ""),
            "dropout": hyperparams.get("dropout", ""),
            "lr": hyperparams.get("lr", ""),
            "epochs_trained": hyperparams.get("epochs_trained", ""),
            "train_timesteps": hyperparams.get("train_timesteps", "1-25"),
            "test_timesteps": hyperparams.get("test_timesteps", "26-43"),
            "auc_roc": metrics.get("auc_roc", ""),
            "auc_pr": metrics.get("auc_pr", ""),
            "f1_illicit": metrics.get("f1_illicit", ""),
            "precision_illicit": metrics.get("precision_illicit", ""),
            "recall_illicit": metrics.get("recall_illicit", ""),
            "notes": notes,
        }

        with open(self._log_path, "a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=_COLUMNS)
            writer.writerow(row)

        logger.info(
            "Logged experiment %s — model=%s  f1=%.4f",
            experiment_id,
            model_type,
            float(metrics.get("f1_illicit", 0)),
        )
        return experiment_id

    def get_all(self) -> pd.DataFrame:
        """Load all logged experiments as a DataFrame.

        Returns:
            DataFrame with one row per experiment.  Numeric columns are
            coerced where possible.
        """
        if not self._log_path.is_file():
            logger.warning("Log file does not exist yet: %s", self._log_path)
            return pd.DataFrame(columns=_COLUMNS)

        df = pd.read_csv(self._log_path, dtype=str)

        # Coerce numeric columns
        numeric_cols = [
            "hidden_dim", "num_heads", "dropout", "lr", "epochs_trained",
            "auc_roc", "auc_pr", "f1_illicit", "precision_illicit",
            "recall_illicit",
        ]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        return df

    def get_best(self, metric: str = "f1_illicit") -> pd.Series:
        """Return the experiment with the highest value of *metric*.

        Args:
            metric: Column name to rank by.

        Returns:
            A :class:`pandas.Series` for the best‑performing row.

        Raises:
            ValueError: If no experiments have been logged yet or the
                metric column is missing / all NaN.
        """
        df = self.get_all()

        if df.empty:
            raise ValueError("No experiments logged yet.")

        if metric not in df.columns:
            raise ValueError(
                f"Metric '{metric}' not found. Available: {list(df.columns)}"
            )

        if df[metric].dropna().empty:
            raise ValueError(f"All values for '{metric}' are NaN.")

        best_idx = df[metric].idxmax()
        return df.loc[best_idx]

    def summary(self) -> str:
        """Return a human‑readable summary of all logged experiments.

        Returns:
            Multi‑line string suitable for printing.
        """
        df = self.get_all()

        if df.empty:
            return "No experiments logged yet."

        lines = [
            f"{'='*60}",
            f"  Experiment Log Summary — {len(df)} experiment(s)",
            f"{'='*60}",
        ]

        metric_cols = ["auc_roc", "auc_pr", "f1_illicit",
                       "precision_illicit", "recall_illicit"]

        for col in metric_cols:
            if col in df.columns and df[col].notna().any():
                best_val = df[col].max()
                best_row = df.loc[df[col].idxmax()]
                lines.append(
                    f"  Best {col:<22s}: {best_val:.4f}  "
                    f"(model={best_row.get('model_type', '?')}, "
                    f"id={best_row.get('experiment_id', '?')})"
                )

        lines.append(f"{'='*60}")
        summary_str = "\n".join(lines)
        logger.info("\n%s", summary_str)
        return summary_str

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_file(self) -> None:
        """Create the log file with headers if it does not exist."""
        self._log_path.parent.mkdir(parents=True, exist_ok=True)

        if not self._log_path.is_file():
            with open(self._log_path, "w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=_COLUMNS)
                writer.writeheader()
            logger.info("Created new experiment log at %s", self._log_path)

    @staticmethod
    def _generate_id() -> str:
        """Generate a short, human‑readable experiment ID.

        Format: ``exp-<8‑char hex>`` derived from a UUID4.
        """
        return f"exp-{uuid.uuid4().hex[:8]}"
