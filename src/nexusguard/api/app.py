"""FastAPI backend for NexusGuard fraud detection system.

Serves GNN model predictions, Risk Contagion Index scores, community
detection results, and GNNExplainer outputs via a RESTful API.

Typical usage::

    uvicorn nexusguard.api.app:app --reload --port 8000
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from nexusguard.data.loader import EllipticDataset
from nexusguard.data.preprocessing import create_temporal_masks, normalize_features
from nexusguard.explain.sar import (
    extract_top_anomalous_features,
    generate_sar_report,
    render_sar_markdown,
)
from nexusguard.models.gat import FraudGAT
from nexusguard.risk.drift import compute_feature_drift_report
from nexusguard.risk.rci import RiskContagionIndex
from nexusguard.risk.community import CommunityDetector
from nexusguard.utils.feedback import FeedbackStore, VALID_DISPOSITIONS

logger = logging.getLogger(__name__)

__all__ = ["app", "create_app"]


# ---------------------------------------------------------------------------
# Pydantic response models
# ---------------------------------------------------------------------------


class NodePrediction(BaseModel):
    """Single node prediction response."""

    node_id: int
    probability: float = Field(ge=0.0, le=1.0)
    predicted_class: int = Field(ge=0, le=1)
    rci_score: Optional[float] = None
    community_id: Optional[int] = None
    true_label: Optional[int] = None


class BatchPrediction(BaseModel):
    """Batch prediction response."""

    count: int
    predictions: List[NodePrediction]


class RCIResponse(BaseModel):
    """RCI computation response."""

    alpha: float
    iterations: int
    mean_score: float
    std_score: float
    high_risk_count: int
    medium_risk_count: int
    low_risk_count: int


class CommunityResponse(BaseModel):
    """Community detection response."""

    community_id: int
    size: int
    mean_risk: float
    max_risk: float
    high_risk_count: int
    is_flagged: bool


class ModelInfo(BaseModel):
    """Model metadata."""

    model_type: str
    parameters: int
    hidden_channels: int
    num_heads: int
    dropout: float
    num_nodes: int
    num_edges: int
    num_features: int


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    model_loaded: bool
    data_loaded: bool


class FeedbackRequest(BaseModel):
    """Analyst feedback submission payload."""

    node_id: int
    disposition: str = Field(
        description="One of: confirmed_illicit, false_positive, escalated"
    )
    analyst_note: str = ""


# ---------------------------------------------------------------------------
# Application state
# ---------------------------------------------------------------------------


class AppState:
    """Holds loaded model, data, and precomputed results."""

    def __init__(self) -> None:
        self.model: Optional[FraudGAT] = None
        self.data: Optional[Any] = None
        self.probs: Optional[torch.Tensor] = None
        self.rci_scores: Optional[torch.Tensor] = None
        self.community_labels: Optional[np.ndarray] = None
        self.community_stats: Optional[Dict] = None
        self.feedback_store = FeedbackStore()
        self.loaded = False


state = AppState()


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def create_app(
    data_dir: str = "./data",
    checkpoint_path: str = "./checkpoints/gat_best.pt",
) -> FastAPI:
    """Create and configure the FastAPI application."""

    app = FastAPI(
        title="NexusGuard API",
        description=(
            "GNN-based fraud detection API for Bitcoin transaction analysis. "
            "Provides model predictions, Risk Contagion Index scores, "
            "community detection, and model explanations."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Startup event ──────────────────────────────────────────────

    @app.on_event("startup")
    async def load_model_and_data() -> None:
        """Load model and data on startup."""
        logger.info("Loading data from %s ...", data_dir)

        try:
            dataset = EllipticDataset(data_dir)
            data = dataset.get_full_dataset()

            masks = create_temporal_masks(data.time_step, data.y)
            data.train_mask = masks["train_mask"]
            data.val_mask = masks["val_mask"]
            data.test_mask = masks["test_mask"]
            data.labeled_mask = masks["labeled_mask"]
            data.x = normalize_features(data.x, method="standard")

            state.data = data

            # Load model (infer hidden_channels and num_heads from checkpoint)
            ckpt_file = Path(checkpoint_path)
            if ckpt_file.exists():
                ckpt = torch.load(str(ckpt_file), map_location="cpu", weights_only=True)
                sd = ckpt["model_state_dict"]
                inferred_heads = int(sd["conv1.att_src"].shape[1]) if "conv1.att_src" in sd else 8
                inferred_hidden = int(sd["conv1.bias"].shape[0]) if "conv1.bias" in sd else 64
                model = FraudGAT(
                    in_channels=data.x.size(1),
                    hidden_channels=inferred_hidden,
                    num_heads=inferred_heads,
                )
                model.load_state_dict(sd)
                model.eval()
                state.model = model

                # Precompute predictions
                with torch.no_grad():
                    logits = model(data.x, data.edge_index)
                    state.probs = torch.sigmoid(logits)

                # Precompute RCI
                rci_engine = RiskContagionIndex(alpha=0.6, iterations=3)
                state.rci_scores = rci_engine.compute(
                    data.edge_index, state.probs, data.num_nodes,
                )

                logger.info("Model and predictions loaded successfully.")
            else:
                logger.warning("Checkpoint not found at %s", ckpt_file)

            state.loaded = True
            logger.info("NexusGuard API ready.")

        except Exception as exc:
            logger.error("Failed to load: %s", exc, exc_info=True)

    # ── Health ─────────────────────────────────────────────────────

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    async def health_check() -> HealthResponse:
        """Check API health and readiness."""
        return HealthResponse(
            status="healthy" if state.loaded else "loading",
            model_loaded=state.model is not None,
            data_loaded=state.data is not None,
        )

    # ── Model info ─────────────────────────────────────────────────

    @app.get("/model/info", response_model=ModelInfo, tags=["Model"])
    async def model_info() -> ModelInfo:
        """Get model metadata and dataset statistics."""
        if state.model is None or state.data is None:
            raise HTTPException(status_code=503, detail="Model not loaded")

        n_params = sum(p.numel() for p in state.model.parameters())
        return ModelInfo(
            model_type="FraudGAT",
            parameters=n_params,
            hidden_channels=state.model.hidden_channels,
            num_heads=state.model.num_heads,
            dropout=state.model.dropout,
            num_nodes=state.data.num_nodes,
            num_edges=state.data.edge_index.size(1),
            num_features=state.data.x.size(1),
        )

    # ── Node prediction ────────────────────────────────────────────

    @app.get("/predict/{node_id}", response_model=NodePrediction, tags=["Prediction"])
    async def predict_node(node_id: int) -> NodePrediction:
        """Get fraud prediction for a single node."""
        if state.probs is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        if node_id < 0 or node_id >= state.data.num_nodes:
            raise HTTPException(status_code=404, detail=f"Node {node_id} not found")

        prob = state.probs[node_id].item()
        rci = state.rci_scores[node_id].item() if state.rci_scores is not None else None
        true_label = int(state.data.y[node_id].item())
        true_label = true_label if true_label >= 0 else None

        comm_id = None
        if state.community_labels is not None:
            comm_id = int(state.community_labels[node_id])

        return NodePrediction(
            node_id=node_id,
            probability=round(prob, 6),
            predicted_class=1 if prob > 0.5 else 0,
            rci_score=round(rci, 6) if rci is not None else None,
            community_id=comm_id,
            true_label=true_label,
        )

    # ── Batch prediction ───────────────────────────────────────────

    @app.get("/predict/batch/top-risk", response_model=BatchPrediction, tags=["Prediction"])
    async def top_risk_nodes(
        limit: int = Query(default=20, ge=1, le=500),
        use_rci: bool = Query(default=True),
    ) -> BatchPrediction:
        """Get the top-K highest-risk nodes."""
        if state.probs is None:
            raise HTTPException(status_code=503, detail="Model not loaded")

        scores = state.rci_scores if use_rci and state.rci_scores is not None else state.probs
        top_indices = torch.argsort(scores, descending=True)[:limit]

        predictions = []
        for idx in top_indices:
            idx_int = idx.item()
            prob = state.probs[idx_int].item()
            rci = state.rci_scores[idx_int].item() if state.rci_scores is not None else None
            true_label = int(state.data.y[idx_int].item())

            predictions.append(NodePrediction(
                node_id=idx_int,
                probability=round(prob, 6),
                predicted_class=1 if prob > 0.5 else 0,
                rci_score=round(rci, 6) if rci is not None else None,
                true_label=true_label if true_label >= 0 else None,
            ))

        return BatchPrediction(count=len(predictions), predictions=predictions)

    # ── RCI ────────────────────────────────────────────────────────

    @app.get("/rci/stats", response_model=RCIResponse, tags=["Risk Analysis"])
    async def rci_stats() -> RCIResponse:
        """Get Risk Contagion Index statistics."""
        if state.rci_scores is None:
            raise HTTPException(status_code=503, detail="RCI not computed")

        scores = state.rci_scores
        return RCIResponse(
            alpha=0.6,
            iterations=3,
            mean_score=round(scores.mean().item(), 4),
            std_score=round(scores.std().item(), 4),
            high_risk_count=int((scores > 0.7).sum().item()),
            medium_risk_count=int(((scores > 0.4) & (scores <= 0.7)).sum().item()),
            low_risk_count=int((scores <= 0.4).sum().item()),
        )

    # ── Recompute RCI ──────────────────────────────────────────────

    @app.post("/rci/compute", response_model=RCIResponse, tags=["Risk Analysis"])
    async def compute_rci(
        alpha: float = Query(default=0.6, ge=0.0, le=1.0),
        iterations: int = Query(default=3, ge=1, le=20),
    ) -> RCIResponse:
        """Recompute RCI with custom parameters."""
        if state.probs is None or state.data is None:
            raise HTTPException(status_code=503, detail="Model not loaded")

        rci_engine = RiskContagionIndex(alpha=alpha, iterations=iterations)
        scores = rci_engine.compute(
            state.data.edge_index, state.probs, state.data.num_nodes,
        )
        state.rci_scores = scores

        return RCIResponse(
            alpha=alpha,
            iterations=iterations,
            mean_score=round(scores.mean().item(), 4),
            std_score=round(scores.std().item(), 4),
            high_risk_count=int((scores > 0.7).sum().item()),
            medium_risk_count=int(((scores > 0.4) & (scores <= 0.7)).sum().item()),
            low_risk_count=int((scores <= 0.4).sum().item()),
        )

    # ── Community detection ────────────────────────────────────────

    @app.get(
        "/communities/top-risk",
        response_model=List[CommunityResponse],
        tags=["Community"],
    )
    async def top_communities(
        limit: int = Query(default=10, ge=1, le=100),
    ) -> List[CommunityResponse]:
        """Get top-K riskiest communities."""
        if state.community_stats is None:
            # Compute on demand for first call
            if state.rci_scores is None or state.data is None:
                raise HTTPException(status_code=503, detail="Data not loaded")

            detector = CommunityDetector(risk_threshold=0.4)
            state.community_labels = detector.detect_communities(
                state.data.edge_index, state.data.num_nodes,
            )
            state.community_stats = detector.compute_community_risk(
                state.community_labels, state.rci_scores,
            )

        # Sort by mean risk descending
        sorted_comms = sorted(
            state.community_stats.items(),
            key=lambda x: x[1]["mean_risk"],
            reverse=True,
        )[:limit]

        return [
            CommunityResponse(
                community_id=cid,
                size=stats["size"],
                mean_risk=round(stats["mean_risk"], 4),
                max_risk=round(stats["max_risk"], 4),
                high_risk_count=stats["high_risk_count"],
                is_flagged=stats["is_flagged"],
            )
            for cid, stats in sorted_comms
        ]

    # ── Automated SAR Generator ────────────────────────────────────

    @app.get("/sar/{node_id}", tags=["Compliance"])
    async def get_sar_draft(node_id: int) -> Dict[str, Any]:
        """Generate an automated Suspicious Activity Report (SAR) draft."""
        if state.probs is None or state.data is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        if node_id < 0 or node_id >= state.data.num_nodes:
            raise HTTPException(status_code=404, detail=f"Node {node_id} not found")

        prob = float(state.probs[node_id].item())
        rci = float(state.rci_scores[node_id].item()) if state.rci_scores is not None else None
        timestep = int(state.data.time_step[node_id].item())

        mask = (state.data.edge_index[0] == node_id) | (state.data.edge_index[1] == node_id)
        nb_edges = state.data.edge_index[:, mask]
        nb_ids = {
            int(nb_edges[0, i].item())
            for i in range(nb_edges.size(1))
            if int(nb_edges[0, i].item()) != node_id
        } | {
            int(nb_edges[1, i].item())
            for i in range(nb_edges.size(1))
            if int(nb_edges[1, i].item()) != node_id
        }
        high_risk_nbs = sum(1 for nid in nb_ids if float(state.probs[nid].item()) > 0.7)

        comm_id = None
        comm_mean = None
        comm_size = None
        if state.community_labels is not None and state.community_stats is not None:
            comm_id = int(state.community_labels[node_id])
            cstats = state.community_stats.get(comm_id)
            if cstats:
                comm_mean = float(cstats["mean_risk"])
                comm_size = int(cstats["size"])

        top_features = extract_top_anomalous_features(state.data.x[node_id].cpu().numpy(), top_k=5)
        sar = generate_sar_report(
            node_id=node_id,
            probability=prob,
            rci_score=rci,
            timestep=timestep,
            num_neighbors=len(nb_ids),
            high_risk_neighbors=high_risk_nbs,
            community_id=comm_id,
            community_mean_risk=comm_mean,
            community_size=comm_size,
            top_features=top_features,
        )
        return {"sar": sar, "markdown": render_sar_markdown(sar)}

    # ── PSI Feature Drift Monitoring ───────────────────────────────

    @app.get("/drift/report", tags=["Monitoring"])
    async def drift_report(
        start_timestep: int = Query(default=35, ge=1, le=49),
        end_timestep: int = Query(default=43, ge=1, le=49),
    ) -> Dict[str, Any]:
        """Compute label-free PSI feature drift vs training window (1–20)."""
        if state.data is None:
            raise HTTPException(status_code=503, detail="Data not loaded")
        t_all = state.data.time_step.cpu().numpy()
        x_all = state.data.x.cpu().numpy()
        ref_mask = (t_all >= 1) & (t_all <= 20)
        cur_mask = (t_all >= start_timestep) & (t_all <= end_timestep)
        if not cur_mask.any():
            raise HTTPException(status_code=404, detail="No nodes in requested timestep range")
        return compute_feature_drift_report(x_all[ref_mask], x_all[cur_mask], top_k=10)

    # ── Analyst Feedback Loop (HITL) ───────────────────────────────

    @app.post("/feedback", tags=["Feedback"])
    async def submit_feedback(payload: FeedbackRequest) -> Dict[str, Any]:
        """Record an AML analyst disposition for a node."""
        if payload.disposition not in VALID_DISPOSITIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid disposition. Choose from: {sorted(VALID_DISPOSITIONS)}",
            )
        prob = None
        if state.probs is not None and 0 <= payload.node_id < state.data.num_nodes:
            prob = round(float(state.probs[payload.node_id].item()), 6)
        return state.feedback_store.record(
            node_id=payload.node_id,
            disposition=payload.disposition,
            analyst_note=payload.analyst_note,
            model_prob=prob,
        )

    @app.get("/feedback", tags=["Feedback"])
    async def list_feedback(limit: int = Query(default=25, ge=1, le=200)) -> Dict[str, Any]:
        """Return recent analyst dispositions and summary counts."""
        return {
            "summary": state.feedback_store.summary(),
            "recent": state.feedback_store.list_recent(limit=limit),
        }

    return app


# Default app instance (used by `uvicorn nexusguard.api.app:app`)
app = create_app()
