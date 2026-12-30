"""Unit tests for real-world AML modules: SAR, PSI drift, alert triage, cost matrix, and feedback."""

from __future__ import annotations

import numpy as np
import pytest

from nexusguard.explain.sar import (
    extract_top_anomalous_features,
    generate_sar_report,
    render_sar_markdown,
)
from nexusguard.risk.drift import compute_feature_drift_report, compute_psi
from nexusguard.utils.feedback import FeedbackStore
from nexusguard.utils.metrics import compute_alert_triage_metrics, compute_cost_analysis


def test_sar_report_and_markdown():
    x = np.zeros(166, dtype=np.float32)
    x[5] = 4.2
    x[120] = -3.8
    feats = extract_top_anomalous_features(x, top_k=2)
    assert feats[0]["feature"] == "feature_6"
    assert feats[0]["group"] == "local_transaction"
    assert feats[1]["group"] == "neighborhood_aggregate"

    sar = generate_sar_report(
        node_id=42,
        probability=0.88,
        rci_score=0.92,
        timestep=30,
        num_neighbors=3,
        high_risk_neighbors=2,
        community_id=7,
        community_mean_risk=0.65,
        community_size=12,
        top_features=feats,
    )
    assert sar["subject"]["risk_tier"] == "HIGH"
    assert len(sar["suspicious_indicators"]) >= 2

    md = render_sar_markdown(sar)
    assert "Suspicious Activity Report Draft" in md
    assert "feature_6" in md
    assert "HIGH" in md


def test_psi_drift_stable_vs_shifted():
    rng = np.random.default_rng(42)
    ref = rng.normal(0.0, 1.0, size=2000)
    same = rng.normal(0.0, 1.0, size=2000)
    shifted = rng.normal(2.5, 1.0, size=2000)

    assert compute_psi(ref, same) < 0.10
    assert compute_psi(ref, shifted) > 0.25

    ref_mat = rng.normal(0.0, 1.0, size=(500, 6))
    cur_mat = ref_mat.copy()
    cur_mat[:, 0] += 3.0  # force drift on feature 1
    report = compute_feature_drift_report(ref_mat, cur_mat, top_k=3)
    assert report["significant_drift_count"] >= 1
    assert report["top_drifted_features"][0]["feature"] == "feature_1"


def test_alert_triage_and_cost_analysis():
    y_true = np.array([1, 1, 0, 1, 0, 0, 0, 0])
    y_prob = np.array([0.95, 0.90, 0.85, 0.80, 0.30, 0.20, 0.10, 0.05])

    triage = compute_alert_triage_metrics(y_true, y_prob, k_list=(2, 4))
    assert triage["top_2"]["precision_at_k"] == pytest.approx(1.0)
    assert triage["top_2"]["recall_at_k"] == pytest.approx(2 / 3)
    assert triage["top_4"]["precision_at_k"] == pytest.approx(0.75)
    assert triage["top_4"]["recall_at_k"] == pytest.approx(1.0)

    cost = compute_cost_analysis(y_true, y_prob, threshold=0.5, fn_cost=10.0, fp_cost=1.0)
    assert cost["tp"] == 3.0
    assert cost["fp"] == 1.0
    assert cost["fn"] == 0.0
    assert cost["total_cost"] == pytest.approx(1.0)
    assert cost["cost_savings"] == pytest.approx(29.0)


def test_feedback_store_roundtrip(tmp_path):
    store = FeedbackStore(tmp_path / "feedback_test.db")
    store.record(101, "confirmed_illicit", "Linked to mixer", 0.91)
    store.record(202, "false_positive", "Exchange hot wallet", 0.54)

    with pytest.raises(ValueError, match="Invalid disposition"):
        store.record(303, "unknown_status")

    summary = store.summary()
    assert summary["total"] == 2
    assert summary["confirmed_illicit"] == 1
    assert summary["false_positive"] == 1
    assert summary["escalated"] == 0

    recent = store.list_recent(limit=5)
    assert recent[0]["node_id"] == 202
    assert recent[1]["node_id"] == 101
