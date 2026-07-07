# MedGraph: AI-Powered Drug Repurposing Platform (PrimeKG)

MedGraph is a solo Kaggle capstone project implementing a heterogeneous graph neural network (GNN) on PrimeKG to predict novel drug-disease indications. The model evaluates predictions using strict train/val/test splits (zero data leakage) and provides explainable target pathway subgraphs for predicted drug candidates via a high-fidelity React dashboard.

## Project Structure

- `data/`: Local cache directory for raw PrimeKG files and processed graph artifacts (`processed_graph.pt`, `metadata.pkl`).
- `src/`:
  - `data_processing.py`: Downloads PrimeKG, extracts the Drug-Disease-Gene subgraph, splits indication target edges (80/10/10), maps IDs to contiguous indices, and constructs a PyTorch Geometric `HeteroData` graph.
  - `models.py`: Architectures for the Baseline SAGE/GCN and upgraded HGT (Heterogeneous Graph Transformer) encoders, paired with a Bilinear Link Predictor decoder head.
  - `train.py`: Implements hard negative sampling, trains both models, computes evaluation metrics (AUROC, AUPR, Hit@10, Hit@50), and saves ablation results.
  - `export_predictions.py`: Computes prediction scores for all 39.6M drug-disease pairs, filters out known indications, finds shared protein/gene pathways, and exports the top candidates to `predictions.json`.
- `dashboard/`:
  - A Vite + React + Tailwind CSS client-side web application.
  - Features type-ahead disease search, candidate ranking tables (sortable by score and shared proteins count), a custom force-directed SVG/D3 path visualization, and an ablation metrics panel.
- `requirements.txt`: Python package requirements.

---

## Model Ablation & Performance Metrics

Both models were trained on identical splits (7,510 training indications, 939 validation, and 939 test indications) using a Bilinear Decoder head for 25 epochs.

| Model Architecture | Test AUROC | Test AUPR | Hit@10 | Hit@50 |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline GCN (SAGEConv)** | **0.9392** | **0.9232** | **80.5%** | **98.4%** |
| **Heterogeneous Graph Transformer (HGT)** | 0.9271 | 0.9044 | 65.7% | **98.6%** |

*Evaluation Protocol*: Target indication edges are split *prior* to graph construction. Validation and test targets are completely omitted from GNN message passing to guarantee zero evaluation leakage.

---

## How to Reproduce

### 1. Python Environment Setup
Ensure Python 3.11 is installed. Create a virtual environment and install the required dependencies:
```bash
# Create virtual environment
python -m venv .venv

# Install dependencies (utilizing PyTorch CUDA index-url)
.venv\Scripts\pip install -r requirements.txt

# Install PyTDC with --no-deps to bypass heavy optional dependencies (e.g. tiledbsoma)
.venv\Scripts\pip install PyTDC --no-deps

# Install fuzzywuzzy and huggingface_hub required for PyTDC download operations
.venv\Scripts\pip install fuzzywuzzy huggingface_hub
```

### 2. Run the Machine Learning Pipeline
Execute the pipeline stages in sequence:
```bash
# 1. Download, preprocess, and cache the PrimeKG subgraph
.venv\Scripts\python.exe src/data_processing.py

# 2. Train baseline GCN and HGT models to generate model checkpoints and ablation comparisons
.venv\Scripts\python.exe src/train.py

# 3. Predict candidate scores, precompute shared pathways, and export static database
.venv\Scripts\python.exe src/export_predictions.py
```

### 3. Start the Web Dashboard
Ensure Node.js is installed. Navigate to the `dashboard` directory and launch the local dev server:
```bash
cd dashboard

# Install npm packages
npm install

# Run the local Vite dev server
npm run dev
```
Open `http://localhost:5173` in your browser to interact with the discovery platform.
