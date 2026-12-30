"""Population Stability Index (PSI) feature-drift detector.

Monitors distribution shifts between a reference window (training timesteps)
and a target window (recent/incoming timesteps) without requiring ground-truth
labels — matching how real-world AML systems detect regime shifts early.

Standard industry thresholds:
    - PSI < 0.10:        STABLE (no significant shift)
    - 0.10 <= PSI < 0.25: MODERATE_DRIFT (monitor closely)
    - PSI >= 0.25:       SIGNIFICANT_DRIFT (investigate / retrain)
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

__all__ = ["compute_psi", "compute_feature_drift_report"]


def compute_psi(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) for a single 1-D feature."""
    ref = np.asarray(reference, dtype=np.float64).ravel()
    cur = np.asarray(current, dtype=np.float64).ravel()

    if ref.size == 0 or cur.size == 0:
        return 0.0

    # Quantile-based bin edges from reference window
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(ref, quantiles)
    edges = np.unique(edges)
    if edges.size < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_pct = (ref_counts / ref.size).clip(min=eps)
    cur_pct = (cur_counts / cur.size).clip(min=eps)

    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return max(psi, 0.0)


def _psi_status(psi: float) -> str:
    if psi >= 0.25:
        return "SIGNIFICANT_DRIFT"
    if psi >= 0.10:
        return "MODERATE_DRIFT"
    return "STABLE"


def compute_feature_drift_report(
    ref_features: np.ndarray,
    cur_features: np.ndarray,
    n_bins: int = 10,
    top_k: int = 10,
) -> Dict[str, Any]:
    """Compute PSI across all feature columns and summarize drift severity."""
    ref = np.asarray(ref_features, dtype=np.float64)
    cur = np.asarray(cur_features, dtype=np.float64)

    if ref.ndim != 2 or cur.ndim != 2 or ref.shape[1] != cur.shape[1]:
        raise ValueError("ref_features and cur_features must be 2-D with the same column count.")

    n_features = ref.shape[1]
    psis = np.array(
        [compute_psi(ref[:, i], cur[:, i], n_bins=n_bins) for i in range(n_features)],
        dtype=np.float64,
    )

    mean_psi = float(psis.mean())
    max_psi = float(psis.max())
    n_moderate = int(((psis >= 0.10) & (psis < 0.25)).sum())
    n_significant = int((psis >= 0.25).sum())

    top_idx = np.argsort(psis)[::-1][:top_k]
    top_drifted: List[Dict[str, Any]] = [
        {
            "feature": f"feature_{int(i) + 1}",
            "psi": round(float(psis[i]), 4),
            "status": _psi_status(float(psis[i])),
        }
        for i in top_idx
    ]

    return {
        "n_features": n_features,
        "mean_psi": round(mean_psi, 4),
        "max_psi": round(max_psi, 4),
        "overall_status": _psi_status(mean_psi),
        "moderate_drift_count": n_moderate,
        "significant_drift_count": n_significant,
        "top_drifted_features": top_drifted,
    }
