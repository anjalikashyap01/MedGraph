"""
=========================================================================================
GLOBAL PIPELINE CONFIGURATION (config.py)
=========================================================================================
Author: Anjali Kashyap
Purpose: Centralizes all file paths, model dimensions, splits, and thresholds.

Why this improves maintainability:
1. **Single Source of Truth**: Modifying variables in config.py propagates updates across
   data loader, trainer, evaluator, prediction client, and AI agent.
2. **Environment Portability**: Enables swapping paths between local CPU run environments
   and high-performance GPU cloud environments without touching training code.
3. **Hyperparameter Tuning**: Grouping convolving dimension tokens, training learning rates,
   and early stopping limits simplifies experimentation and tuning.
4. **Clean Code**: Eliminates hardcoded strings and magic numbers.
=========================================================================================
"""

import os

# -----------------------------------------------------------------------------------------
# 1. Directory & File Paths Configuration
# -----------------------------------------------------------------------------------------
# Retrieve root workspace directory (parent of src/) to resolve absolute paths dynamically
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data path specifications
RAW_DATA_PATH = r"c:\Users\Anjali Kashyap\OneDrive\Desktop\capstone\data\primekg.tab"
CACHE_DIR = os.path.join(BASE_DIR, "data", "cache")
GRAPH_CACHE_PATH = os.path.join(CACHE_DIR, "hetero_graph_64.pt")
MAPPINGS_CACHE_PATH = os.path.join(CACHE_DIR, "mappings.pkl")

# Model checkpoints and visual dashboard charts output directories
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_CHECKPOINT_PATH = os.path.join(MODELS_DIR, "primekg_gnn.pt")
TRAINING_PLOT_PATH = os.path.join(MODELS_DIR, "training_curves.png")
EVAL_DASHBOARD_PATH = os.path.join(MODELS_DIR, "evaluation_dashboard.png")
HITS_SENSITIVITY_PATH = os.path.join(MODELS_DIR, "hits_sensitivity.png")
GRAPH_STATS_PATH = os.path.join(MODELS_DIR, "graph_stats.png")

# Persistent execution log paths
LOGS_DIR = os.path.join(BASE_DIR, "logs")
AGENT_LOG_PATH = os.path.join(LOGS_DIR, "agent.log")

# Discovery report output directory (compiled Markdown files)
REPORTS_DIR = BASE_DIR

# -----------------------------------------------------------------------------------------
# 2. GNN Model Hyperparameters
# -----------------------------------------------------------------------------------------
EMBEDDING_DIM = 64      # Dimensionality of initial node features
HIDDEN_DIM = 64         # Hidden channel dimension inside GraphSAGE convolving steps
OUT_DIM = 64            # Output latent dimensions per node convolved
DROPOUT_RATE = 0.2      # Regularization dropout probability in dense MLP projection layer

# -----------------------------------------------------------------------------------------
# 3. Model Training & Evaluation Split Settings
# -----------------------------------------------------------------------------------------
EPOCHS = 15             # Epoch limit for training GNN link predict
LEARNING_RATE = 0.005   # Learning rate of the Adam optimizer
WEIGHT_DECAY = 1e-4     # L2 regularization weight decay

VAL_SPLIT = 0.15        # Split ratio for validation edges
TEST_SPLIT = 0.15       # Split ratio for isolated test edge evaluation
LINK_NEG_SAMPLING_RATIO = 1.0 # 1:1 Positive to negative edge sampling ratio

# -----------------------------------------------------------------------------------------
# 4. Explainability & Recommendation Settings
# -----------------------------------------------------------------------------------------
CONFIDENCE_HIGH_THRESHOLD = 0.95  # Threshold probability for High confidence tier
CONFIDENCE_MEDIUM_THRESHOLD = 0.70 # Threshold probability for Medium confidence tier
TOP_N_RECOMMENDATIONS = 10         # Default drug recommendations limit
MAX_NEIGHBORS_RETRIEVED = 10       # Max neighbor count query limit
