"""Unit tests for core NexusGuard components."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from nexusguard.models.gat import FraudGAT
from nexusguard.models.gcn import FraudGCN
from nexusguard.models.mlp import FraudMLP
from nexusguard.risk.community import CommunityDetector
from nexusguard.risk.rci import RiskContagionIndex
from nexusguard.utils.metrics import compute_all_metrics, find_optimal_threshold


# ---------------------------------------------------------------------------
# Model tests
# ---------------------------------------------------------------------------


def _toy_graph(num_nodes: int = 24, in_channels: int = 166):
    x = torch.randn(num_nodes, in_channels)
    src = torch.arange(num_nodes - 1)
    dst = torch.arange(1, num_nodes)
    edge_index = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])], dim=0)
    return x, edge_index


def test_mlp_forward_shape():
    x, edge_index = _toy_graph()
    model = FraudMLP(in_channels=166, hidden_channels=64, dropout=0.3)
    model.eval()
    logits = model(x, edge_index)
    assert logits.shape == (x.size(0),)
    assert torch.isfinite(logits).all()


def test_gcn_forward_shape():
    x, edge_index = _toy_graph()
    model = FraudGCN(in_channels=166, hidden_channels=64, dropout=0.3)
    model.eval()
    logits = model(x, edge_index)
    assert logits.shape == (x.size(0),)
    assert torch.isfinite(logits).all()


def test_gat_forward_shape_and_attention():
    x, edge_index = _toy_graph()
    model = FraudGAT(in_channels=166, hidden_channels=64, num_heads=8, dropout=0.3)
    model.eval()
    logits = model(x, edge_index)
    assert logits.shape == (x.size(0),)
    assert torch.isfinite(logits).all()

    attn_edge_index, attn_weights = model.get_attention_weights()
    assert attn_edge_index is not None
    assert attn_weights is not None
    assert attn_weights.shape[1] == 8


# ---------------------------------------------------------------------------
# Metrics tests
# ---------------------------------------------------------------------------


def test_compute_all_metrics_basic():
    y_true = np.array([0, 0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.6, 0.8, 0.9])
    m = compute_all_metrics(y_true, y_prob, threshold=0.5)
    assert m["auc_roc"] == pytest.approx(1.0)
    assert m["auc_pr"] == pytest.approx(1.0)
    assert m["recall_illicit"] == pytest.approx(1.0)
    assert m["precision_illicit"] == pytest.approx(2 / 3)
    assert m["f1_illicit"] == pytest.approx(0.8)


def test_compute_all_metrics_validation_errors():
    with pytest.raises(ValueError, match="Length mismatch"):
        compute_all_metrics(np.array([0, 1]), np.array([0.5]))

    with pytest.raises(ValueError, match="only 0 and 1"):
        compute_all_metrics(np.array([0, 2]), np.array([0.2, 0.8]))


def test_compute_all_metrics_single_class():
    m = compute_all_metrics(np.array([0, 0, 0]), np.array([0.1, 0.2, 0.3]))
    assert m["auc_roc"] == 0.0
    assert m["auc_pr"] == 0.0


def test_find_optimal_threshold_improves_skewed_predictions():
    y_true = np.array([0, 0, 0, 0, 0, 0, 1, 1])
    # Skewed high probabilities where 0.5 produces many false positives
    y_prob = np.array([0.55, 0.60, 0.62, 0.65, 0.68, 0.70, 0.88, 0.92])
    best_t, best_f1 = find_optimal_threshold(y_true, y_prob)
    default_f1 = compute_all_metrics(y_true, y_prob, threshold=0.5)["f1_illicit"]
    assert best_f1 > default_f1
    assert 0.70 < best_t <= 0.88


# ---------------------------------------------------------------------------
# RCI tests
# ---------------------------------------------------------------------------


def test_rci_propagation_and_isolated_nodes():
    # Node 0 is high risk, connected to node 1; node 2 is isolated and low risk
    edge_index = torch.tensor([[0], [1]], dtype=torch.long)
    scores = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)

    rci = RiskContagionIndex(alpha=0.5, iterations=2, normalize=False)
    out = rci.compute(edge_index, scores, num_nodes=3)

    assert out.shape == (3,)
    assert torch.isfinite(out).all()
    assert out[1] > out[2]  # neighbor of high-risk node receives higher score
    assert out[2] == pytest.approx(0.0)


def test_rci_compute_with_stats():
    edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
    scores = torch.tensor([0.9, 0.5, 0.1], dtype=torch.float32)

    rci = RiskContagionIndex(alpha=0.6, iterations=3, normalize=True)
    stats = rci.compute_with_stats(edge_index, scores, num_nodes=3)

    expected_keys = {
        "rci_scores",
        "mean",
        "std",
        "max",
        "min",
        "high_risk_count",
        "medium_risk_count",
        "low_risk_count",
    }
    assert expected_keys.issubset(stats.keys())
    total = (
        stats["high_risk_count"]
        + stats["medium_risk_count"]
        + stats["low_risk_count"]
    )
    assert total == 3


# ---------------------------------------------------------------------------
# Community detector tests
# ---------------------------------------------------------------------------


def test_community_detector_two_clusters():
    # Two disconnected triangles
    edges = [
        [0, 1, 2, 3, 4, 5],
        [1, 2, 0, 4, 5, 3],
    ]
    edge_index = torch.tensor(edges, dtype=torch.long)
    detector = CommunityDetector(risk_threshold=0.5)

    labels = detector.detect_communities(edge_index, num_nodes=6)
    assert labels.shape == (6,)

    risk = np.array([0.9, 0.85, 0.8, 0.1, 0.05, 0.1])
    stats = detector.compute_community_risk(labels, risk)
    flagged = detector.get_flagged_communities(stats)
    summary = detector.get_community_summary(stats)

    assert len(flagged) >= 1
    assert "Community Detection Summary" in summary


# ---------------------------------------------------------------------------
# API smoke test
# ---------------------------------------------------------------------------


def test_api_routes_registered():
    pytest.importorskip("fastapi")
    from nexusguard.api.app import create_app

    app = create_app()
    paths = {route.path for route in app.routes}
    assert "/health" in paths
    assert "/model/info" in paths
    assert "/predict/{node_id}" in paths
    assert "/predict/batch/top-risk" in paths
    assert "/rci/stats" in paths
    assert "/rci/compute" in paths
    assert "/communities/top-risk" in paths
