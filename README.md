# 🛡️ NexusGuard — GNN-Based Financial Fraud Detection

**NexusGuard** leverages Graph Neural Networks (MLP, GCN, GAT) and a Risk Contagion Index (RCI) to detect illicit transactions in the Bitcoin blockchain. Built on the Elliptic Bitcoin Dataset, the system combines node-level classification with community-aware risk propagation, GNNExplainer interpretability, temporal concept-drift evaluation, a FastAPI backend, and an interactive Streamlit dashboard.

---

## 🏗️ Architecture

The end-to-end pipeline consists of:
1. **Data Ingestion & Temporal Split** (`notebooks/01_eda.py`) — Load and preprocess the Elliptic temporal graph with strict temporal splits (train: 1–20, val: 21–25, test: 26–43)
2. **Node Classification** (`notebooks/02_baseline.py`, `notebooks/03_gat.py`) — Train 4-layer MLP, 3-layer residual/skip GCN, and 2-layer skip-connection GAT using `sqrt(pos_weight)` BCE loss and PR-curve threshold calibration
3. **Risk Contagion Index & Communities** (`notebooks/04_risk.py`) — Propagate predicted fraud risk through graph neighborhoods and detect high-risk clusters via Louvain
4. **Explainability** (`notebooks/05_explainer.py`) — GNNExplainer node/edge importance and GAT attention-weight analysis
5. **Temporal Drift Analysis** (`notebooks/06_temporal.py`) — Per-timestep evaluation across held-out timesteps 26–43
6. **Serving & Monitoring** (`src/nexusguard/api/`, `src/nexusguard/dashboard/`) — FastAPI REST API and Streamlit dashboard

---

## 🚀 Quick Start

### Install dependencies
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### Run the pipeline
```bash
PYTHONPATH=src python notebooks/01_eda.py        # EDA & visualizations
PYTHONPATH=src python notebooks/02_baseline.py   # Train MLP & GCN baselines
PYTHONPATH=src python notebooks/03_gat.py        # Train GAT & ablations
PYTHONPATH=src python notebooks/04_risk.py       # RCI & Louvain communities
PYTHONPATH=src python notebooks/05_explainer.py  # GNNExplainer analysis
PYTHONPATH=src python notebooks/06_temporal.py   # Temporal drift evaluation
```

### Run tests
```bash
PYTHONPATH=src pytest -v
```

### Launch API
```bash
PYTHONPATH=src uvicorn nexusguard.api.app:app --host 0.0.0.0 --port 8000
```
Interactive OpenAPI docs: `http://localhost:8000/docs`

### Launch Dashboard
```bash
PYTHONPATH=src streamlit run src/nexusguard/dashboard/app.py --server.port 8501
```

### Run with Docker
```bash
docker compose up --build
```
Starts both the FastAPI backend (`http://localhost:8000`) and Streamlit dashboard (`http://localhost:8501`) with local `data/`, `checkpoints/`, and `results/` mounted read-only. GitHub Actions CI (`.github/workflows/ci.yml`) runs syntax checks and `pytest` on every push and pull request to `main`.

---

## 📊 Dataset

This project uses the **Elliptic Bitcoin Transaction Dataset** (Weber et al., 2019):

- **203,769** Bitcoin transactions (nodes)
- **234,355** directed payment flows (edges)
- **166** features per transaction (94 local + 72 aggregate)
- **49 timesteps** of labeled data (avg degree ≈ 1.15)
- Labels: **illicit** (class 1), **licit** (class 0), **unknown**

Place dataset files (`elliptic_txs_features.csv`, `elliptic_txs_edgelist.csv`, `elliptic_txs_classes.csv`) in the `data/` directory.

---

## 📈 Results

Evaluated on the held-out temporal test set (timesteps **26–43**). Full breakdown, optimal-threshold results, and temporal concept-drift analysis are in [`results/RESULTS.md`](results/RESULTS.md).

| Model | AUC-ROC | AUC-PR | F1 (`t=0.50`) | F1 (`t*` opt) | Precision (`t*`) | Recall (`t*`) |
|-------|---------|--------|---------------|---------------|------------------|---------------|
| MLP   | 0.8026  | **0.5172** | 0.2831    | **0.5791**    | **0.5051**       | 0.6786        |
| GCN   | **0.8219** | 0.5058  | **0.4004**    | 0.4839        | 0.3566           | **0.7523**    |
| GAT   | 0.8048  | 0.4501  | 0.2940        | 0.3900        | 0.2644           | 0.7431        |

**Key takeaway**: Skip connections from raw input features allow the 3-layer **GCN** to beat the MLP on overall test **AUC-ROC (0.8219 vs 0.8026)** and maintain stronger ranking stability under late-window temporal drift (timesteps 35–43 mean AUC-ROC **0.875 vs 0.838**).

---

## 📁 Project Structure

```
nexusguard/
├── configs/
│   └── default.yaml            # Training & model hyperparameters
├── data/                        # Raw dataset files (gitignored)
├── checkpoints/                 # Saved model weights (gitignored)
├── experiments/
│   └── experiment_log.csv       # Experiment tracking log
├── notebooks/
│   ├── 01_eda.py                # Exploratory data analysis
│   ├── 02_baseline.py           # MLP & GCN training
│   ├── 03_gat.py                # GAT training & analysis
│   ├── 04_risk.py               # RCI & Louvain communities
│   ├── 05_explainer.py          # GNNExplainer interpretability
│   └── 06_temporal.py           # Temporal drift evaluation
├── results/
│   ├── figures/                 # Generated plots & CSVs (gitignored)
│   └── RESULTS.md               # Final metrics & analysis
├── src/
│   └── nexusguard/
│       ├── data/                # Data loading & preprocessing
│       ├── models/              # MLP, GCN, GAT architectures & trainer
│       ├── risk/                # Risk Contagion Index & Louvain
│       ├── explain/             # GNNExplainer & attention analysis
│       ├── api/                 # FastAPI serving layer
│       ├── dashboard/           # Streamlit monitoring dashboard
│       └── utils/               # Metrics, visualization, experiment log
├── tests/
│   └── test_nexusguard.py       # Unit & smoke tests
├── environment.yml
├── requirements.txt
├── setup.py
├── LICENSE
└── README.md
```

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Credits

- **Elliptic Dataset**: Weber, M. et al. (2019) — [Elliptic Data Set](https://www.elliptic.co/)
- **PyTorch Geometric**: Fey, M. & Lenssen, J.E. (2019) — [PyG](https://pyg.org/)
- **GNNExplainer**: Ying, R. et al. (2019) — "GNNExplainer: Generating Explanations for Graph Neural Networks"
