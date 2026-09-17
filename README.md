# 🛡️ NexusGuard — GNN-Based Financial Fraud Detection

**NexusGuard** leverages Graph Attention Networks (GATs) and a novel Risk Contagion Index (RCI) to detect illicit transactions in the Bitcoin blockchain. Built on the Elliptic Bitcoin Dataset, the system combines node-level GNN classification with community-aware risk propagation to identify fraud networks, not just individual bad actors.

---

## 🏗️ Architecture

> _Architecture diagram will be added here._

The pipeline consists of:
1. **Data Ingestion** — Load and preprocess the Elliptic temporal graph
2. **GNN Classification** — Train MLP / GCN / GAT models for node-level illicit/licit prediction
3. **Risk Contagion Index** — Propagate predicted risk through graph neighborhoods
4. **Community Detection** — Identify high-risk transaction clusters via Louvain
5. **Explainability** — GNNExplainer + attention-weight analysis
6. **Serving** — FastAPI endpoint for real-time scoring; Streamlit dashboard for monitoring

---

## 🚀 Quick Start

### Option A: Conda (recommended)
```bash
conda env create -f environment.yml
conda activate nexusguard
pip install -e .
```

### Option B: pip
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### Run training
```bash
python -m nexusguard.train --config configs/default.yaml
```

### Launch API
```bash
uvicorn nexusguard.api.app:app --host 0.0.0.0 --port 8000
```

### Launch Dashboard
```bash
streamlit run src/nexusguard/dashboard/app.py
```

---

## 📊 Dataset

This project uses the **Elliptic Bitcoin Transaction Dataset** (Weber et al., 2019):

- **203,769** Bitcoin transactions (nodes)
- **234,355** directed payment flows (edges)
- **166** features per transaction (94 local + 72 aggregate)
- **49 timesteps** of labeled data
- Labels: **illicit** (class 1), **licit** (class 0), **unknown**

> M. Weber et al., "Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics," *KDD 2019 Workshop*.

Place dataset files (`elliptic_txs_features.csv`, `elliptic_txs_edgelist.csv`, `elliptic_txs_classes.csv`) in the `data/` directory.

---

## 📁 Project Structure

```
nexusguard/
├── configs/
│   └── default.yaml            # Training & model hyperparameters
├── data/                        # Raw dataset files (gitignored)
├── checkpoints/                 # Saved model weights (gitignored)
├── experiments/
│   └── experiment_log.csv       # Experiment tracking
├── results/
│   ├── figures/                 # Generated plots (gitignored)
│   └── RESULTS.md               # Final metrics & analysis
├── src/
│   └── nexusguard/
│       ├── __init__.py
│       ├── data/                # Data loading & preprocessing
│       ├── models/              # MLP, GCN, GAT architectures
│       ├── risk/                # Risk Contagion Index
│       ├── explain/             # GNNExplainer & attention analysis
│       ├── api/                 # FastAPI serving layer
│       ├── dashboard/           # Streamlit monitoring dashboard
│       └── utils/               # Config, logging, helpers
├── tests/                       # Unit & integration tests
├── environment.yml
├── requirements.txt
├── setup.py
├── .gitignore
└── README.md
```

---

## 📈 Results

> _Results will be populated after training runs. See [`results/RESULTS.md`](results/RESULTS.md) for detailed metrics._

| Model | AUC-ROC | AUC-PR | F1 (Illicit) | Precision | Recall |
|-------|---------|--------|--------------|-----------|--------|
| MLP   | —       | —      | —            | —         | —      |
| GCN   | —       | —      | —            | —         | —      |
| GAT   | —       | —      | —            | —         | —      |

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Credits

- **Elliptic Dataset**: Weber, M. et al. (2019) — [Elliptic Data Set](https://www.elliptic.co/)
- **PyTorch Geometric**: Fey, M. & Lenssen, J.E. (2019) — [PyG](https://pyg.org/)
- **GNNExplainer**: Ying, R. et al. (2019) — "GNNExplainer: Generating Explanations for Graph Neural Networks"
