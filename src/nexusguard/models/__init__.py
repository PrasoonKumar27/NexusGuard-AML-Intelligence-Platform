"""GNN model architectures (MLP, GCN, GAT) for node classification."""

from nexusguard.models.gcn import FraudGCN
from nexusguard.models.gat import FraudGAT
from nexusguard.models.mlp import FraudMLP
from nexusguard.models.trainer import Trainer

__all__ = ["FraudMLP", "FraudGCN", "FraudGAT", "Trainer"]
