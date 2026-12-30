"""Automated Suspicious Activity Report (SAR) draft generator.

Converts a flagged transaction's model risk score, Risk Contagion Index
(RCI), community context, neighbor topology, and top anomalous features
into a structured, compliance-ready SAR draft (dict/JSON and Markdown).

Typical usage::

    from nexusguard.explain.sar import generate_sar_report, render_sar_markdown

    sar = generate_sar_report(node_id=123, prob=0.91, rci_score=0.84, ...)
    md_text = render_sar_markdown(sar)
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np

__all__ = ["generate_sar_report", "render_sar_markdown", "extract_top_anomalous_features"]


def extract_top_anomalous_features(
    node_features: np.ndarray,
    top_k: int = 5,
    feature_names: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Identify the top-K most anomalous (highest |z-score|) features for a node.

    Assumes ``node_features`` are already standardized (z-score normalized).
    """
    x = np.asarray(node_features, dtype=np.float64).ravel()
    abs_vals = np.abs(x)
    top_idx = np.argsort(abs_vals)[::-1][:top_k]

    results: List[Dict[str, Any]] = []
    for idx in top_idx:
        idx_int = int(idx)
        name = (
            feature_names[idx_int]
            if feature_names and idx_int < len(feature_names)
            else f"feature_{idx_int + 1}"
        )
        # Elliptic features 1..94 are local tx features; 95..166 are 1-hop aggregates
        group = "local_transaction" if idx_int < 94 else "neighborhood_aggregate"
        results.append({
            "feature": name,
            "group": group,
            "z_score": round(float(x[idx_int]), 3),
            "direction": "above_mean" if x[idx_int] >= 0 else "below_mean",
        })
    return results


def _risk_tier(score: float) -> str:
    if score >= 0.7:
        return "HIGH"
    if score >= 0.4:
        return "MEDIUM"
    return "LOW"


def generate_sar_report(
    node_id: int,
    probability: float,
    rci_score: Optional[float] = None,
    timestep: Optional[int] = None,
    num_neighbors: int = 0,
    high_risk_neighbors: int = 0,
    community_id: Optional[int] = None,
    community_mean_risk: Optional[float] = None,
    community_size: Optional[int] = None,
    top_features: Optional[List[Dict[str, Any]]] = None,
    model_name: str = "FraudGAT",
) -> Dict[str, Any]:
    """Generate a structured SAR draft dictionary for an investigator."""
    now_iso = datetime.now(timezone.utc).isoformat()
    effective_score = rci_score if rci_score is not None else probability
    tier = _risk_tier(effective_score)

    indicators: List[str] = []
    if probability >= 0.7:
        indicators.append(
            f"Model ({model_name}) assigned elevated illicit probability ({probability:.2%})."
        )
    elif probability >= 0.4:
        indicators.append(
            f"Model ({model_name}) flagged moderate illicit probability ({probability:.2%})."
        )

    if rci_score is not None and rci_score > probability + 0.05:
        indicators.append(
            f"Risk Contagion Index ({rci_score:.3f}) exceeds standalone node score "
            f"({probability:.3f}), indicating exposure to suspicious counterparties."
        )

    if high_risk_neighbors > 0:
        indicators.append(
            f"Direct linkage to {high_risk_neighbors} high-risk neighbor transaction(s) "
            f"out of {num_neighbors} total connection(s)."
        )

    if community_id is not None and community_mean_risk is not None and community_mean_risk >= 0.4:
        indicators.append(
            f"Belongs to flagged Louvain community #{community_id} "
            f"(size={community_size or 'N/A'}, mean risk={community_mean_risk:.3f})."
        )

    if not indicators:
        indicators.append(
            "Routine monitoring flag; no severe graph contagion indicators exceeded thresholds."
        )

    recommendation = (
        "Escalate immediately for senior AML compliance review and potential regulatory filing."
        if tier == "HIGH"
        else (
            "Assign to Tier-1 analyst queue for enhanced counterparty due diligence."
            if tier == "MEDIUM"
            else "No escalation required; continue automated monitoring."
        )
    )

    return {
        "report_id": f"SAR-NG-{node_id}-{datetime.now(timezone.utc).strftime('%Y%m%d')}",
        "generated_at": now_iso,
        "status": "DRAFT_PENDING_ANALYST_REVIEW",
        "subject": {
            "node_id": int(node_id),
            "timestep": int(timestep) if timestep is not None else None,
            "risk_tier": tier,
        },
        "risk_scores": {
            "model": model_name,
            "illicit_probability": round(float(probability), 4),
            "rci_score": round(float(rci_score), 4) if rci_score is not None else None,
        },
        "network_context": {
            "num_neighbors": int(num_neighbors),
            "high_risk_neighbors": int(high_risk_neighbors),
            "community_id": int(community_id) if community_id is not None else None,
            "community_size": int(community_size) if community_size is not None else None,
            "community_mean_risk": (
                round(float(community_mean_risk), 4)
                if community_mean_risk is not None
                else None
            ),
        },
        "top_anomalous_features": top_features or [],
        "suspicious_indicators": indicators,
        "recommended_action": recommendation,
        "disclaimer": (
            "Auto-generated draft for human AML analyst review only. "
            "Must be verified before any regulatory submission."
        ),
    }


def render_sar_markdown(sar: Dict[str, Any]) -> str:
    """Render a SAR draft dictionary as a readable Markdown report."""
    subj = sar["subject"]
    scores = sar["risk_scores"]
    net = sar["network_context"]

    lines = [
        f"# Suspicious Activity Report Draft — `{sar['report_id']}`",
        "",
        f"**Status:** {sar['status']}  ",
        f"**Generated (UTC):** {sar['generated_at']}  ",
        f"**Risk Tier:** **{subj['risk_tier']}**",
        "",
        "## 1. Subject Transaction",
        f"- **Node ID:** `{subj['node_id']}`",
        f"- **Timestep:** `{subj['timestep']}`",
        f"- **Model ({scores['model']}) Illicit Probability:** `{scores['illicit_probability']:.2%}`",
        f"- **Risk Contagion Index (RCI):** `{scores['rci_score'] if scores['rci_score'] is not None else 'N/A'}`",
        "",
        "## 2. Network & Community Context",
        f"- **Connected Transactions (Neighbors):** `{net['num_neighbors']}`",
        f"- **High-Risk Neighbors (>0.7):** `{net['high_risk_neighbors']}`",
        f"- **Louvain Community ID:** `{net['community_id'] if net['community_id'] is not None else 'N/A'}`",
        f"- **Community Mean Risk:** `{net['community_mean_risk'] if net['community_mean_risk'] is not None else 'N/A'}`",
        "",
        "## 3. Key Suspicious Indicators",
    ]

    for ind in sar["suspicious_indicators"]:
        lines.append(f"- {ind}")

    feats = sar.get("top_anomalous_features") or []
    if feats:
        lines.extend([
            "",
            "## 4. Top Anomalous Features (Standardized z-scores)",
            "| Feature | Group | z-score | Direction |",
            "|---------|-------|---------|-----------|",
        ])
        for f in feats:
            lines.append(
                f"| `{f['feature']}` | {f['group']} | `{f['z_score']:+.3f}` | {f['direction']} |"
            )

    lines.extend([
        "",
        "## 5. Recommended Action",
        sar["recommended_action"],
        "",
        f"> _{sar['disclaimer']}_",
    ])
    return "\n".join(lines)
