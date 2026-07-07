"""
=========================================================================================
BIOMEDICAL GRAPH VISUALIZATION ENGINE (visualization.py)
=========================================================================================
Author: Anjali Kashyap
Purpose: Generates publication-quality plots (300 DPI, styled legends, and titles)
         for training diagnostics, GNN ROC/PR curves, and sub-network metrics.

Why this improves maintainability:
- Decouples scientific visualization code from GNN convolving loops and testing.
- Uses centralized path defaults from config.py to save plots automatically.
=========================================================================================
"""

import os
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List, Any

# Import default saving paths from centralized configuration
from config import (
    TRAINING_PLOT_PATH, EVAL_DASHBOARD_PATH, HITS_SENSITIVITY_PATH, GRAPH_STATS_PATH
)

# Set a professional plotting style layout
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.edgecolor'] = '#b0bec5'
plt.rcParams['axes.linewidth'] = 0.8

def plot_training_curves(train_losses: List[float], val_losses: List[float], 
                         val_aucs: List[float], val_aps: List[float], 
                         save_path: str = TRAINING_PLOT_PATH) -> None:
    """
    Plots training BCE loss convergence and validation metrics (ROC-AUC / PR-AUC).
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(train_losses) + 1)
    
    # 1. Loss Subplot
    axes[0].plot(epochs, train_losses, color='#3f51b5', lw=2.0, label='Train Loss')
    axes[0].plot(epochs, val_losses, color='#ff9800', lw=2.0, linestyle='--', label='Val Loss')
    axes[0].set_xlabel('Epochs', fontsize=11, fontweight='semibold')
    axes[0].set_ylabel('Loss', fontsize=11, fontweight='semibold')
    axes[0].set_title('BCE Loss Convergence', fontsize=12, fontweight='bold', pad=10)
    axes[0].legend(frameon=True, facecolor='white', edgecolor='#cfd8dc')
    axes[0].grid(True, linestyle=':', alpha=0.6)
    
    # 2. Metric Subplot
    axes[1].plot(epochs, val_aucs, color='#4caf50', lw=2.0, label='Val ROC-AUC')
    axes[1].plot(epochs, val_aps, color='#9c27b0', lw=2.0, label='Val PR-AUC (AP)')
    axes[1].set_xlabel('Epochs', fontsize=11, fontweight='semibold')
    axes[1].set_ylabel('Score', fontsize=11, fontweight='semibold')
    axes[1].set_title('Validation Performance Tracking', fontsize=12, fontweight='bold', pad=10)
    axes[1].legend(frameon=True, facecolor='white', edgecolor='#cfd8dc')
    axes[1].grid(True, linestyle=':', alpha=0.6)
    
    plt.suptitle('PrimeKG GraphSAGE Training Progress', fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[*] Training curves plot saved to: {save_path}")

def plot_evaluation_dashboard(fpr: np.ndarray, tpr: np.ndarray, roc_auc: float,
                               recall: np.ndarray, precision: np.ndarray, pr_auc: float,
                               cm: np.ndarray, hits_at_10: float, 
                               save_path: str = EVAL_DASHBOARD_PATH) -> None:
    """
    Plots a 4-panel diagnostic dashboard containing ROC, PR, Confusion Matrix, and metrics table.
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. ROC Curve
    axes[0, 0].plot(fpr, tpr, color='#ff6f00', lw=2.5, label=f'ROC Curve (AUC = {roc_auc:.4f})')
    axes[0, 0].plot([0, 1], [0, 1], color='#78909c', lw=1.5, linestyle='--')
    axes[0, 0].set_xlim([0.0, 1.0])
    axes[0, 0].set_ylim([0.0, 1.05])
    axes[0, 0].set_xlabel('False Positive Rate', fontsize=11)
    axes[0, 0].set_ylabel('True Positive Rate', fontsize=11)
    axes[0, 0].set_title('Receiver Operating Characteristic (ROC) Curve', fontsize=12, fontweight='bold')
    axes[0, 0].legend(loc="lower right", frameon=True)
    axes[0, 0].grid(True, linestyle=':', alpha=0.6)
    
    # 2. Precision-Recall Curve
    axes[0, 1].plot(recall, precision, color='#2e7d32', lw=2.5, label=f'PR Curve (AUC = {pr_auc:.4f})')
    axes[0, 1].set_xlim([0.0, 1.0])
    axes[0, 1].set_ylim([0.0, 1.05])
    axes[0, 1].set_xlabel('Recall', fontsize=11)
    axes[0, 1].set_ylabel('Precision', fontsize=11)
    axes[0, 1].set_title('Precision-Recall (PR) Curve', fontsize=12, fontweight='bold')
    axes[0, 1].legend(loc="lower left", frameon=True)
    axes[0, 1].grid(True, linestyle=':', alpha=0.6)
    
    # 3. Confusion Matrix Heatmap
    im = axes[1, 0].imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    axes[1, 0].figure.colorbar(im, ax=axes[1, 0])
    axes[1, 0].set(xticks=np.arange(cm.shape[1]), yticks=np.arange(cm.shape[0]),
                 xticklabels=['Negative', 'Positive'], yticklabels=['Negative', 'Positive'],
                 title='Confusion Matrix (Threshold = 0.5)',
                 ylabel='True Label', xlabel='Predicted Label')
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            axes[1, 0].text(j, i, format(cm[i, j], 'd'),
                          ha="center", va="center",
                          color="white" if cm[i, j] > thresh else "black",
                          fontweight='bold', fontsize=12)
    axes[1, 0].grid(False)
    
    # 4. Metrics Table Panel
    axes[1, 1].axis('off')
    axes[1, 1].set_title('Model Performance Summary', fontsize=12, fontweight='bold', pad=15)
    table_data = [
        ["Diagnostic Metric", "Model Score / Value"],
        ["ROC-AUC", f"{roc_auc:.4f}"],
        ["PR-AUC (AP)", f"{pr_auc:.4f}"],
        ["Hits@10", f"{hits_at_10:.4f}"],
        ["True Negatives (TN)", f"{cm[0, 0]}"],
        ["False Positives (FP)", f"{cm[0, 1]}"],
        ["False Negatives (FN)", f"{cm[1, 0]}"],
        ["True Positives (TP)", f"{cm[1, 1]}"]
    ]
    tbl = axes[1, 1].table(cellText=table_data, loc='center', cellLoc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    tbl.scale(1.0, 2.0)
    for cell in tbl.get_celld().values():
        cell.set_linewidth(1.0)
        
    plt.suptitle('GNN Link Prediction Evaluation Dashboard', fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[*] Evaluation dashboard plot saved to: {save_path}")

def plot_hits_sensitivity(hits_dict: Dict[int, float], 
                         save_path: str = HITS_SENSITIVITY_PATH) -> None:
    """
    Plots the Hits@K metric performance compared against a random selection baseline.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    
    k_vals = sorted(hits_dict.keys())
    model_scores = [hits_dict[k] for k in k_vals]
    
    # Random selection baseline is k / total diseases (approx 6,289 diseases)
    random_scores = [k / 6289.0 for k in k_vals]
    
    x = np.arange(len(k_vals))
    width = 0.35
    
    rects1 = ax.bar(x - width/2, model_scores, width, label='GraphSAGE Model', color='#2196f3')
    rects2 = ax.bar(x + width/2, random_scores, width, label='Random Baseline', color='#cfd8dc')
    
    ax.set_ylabel('Hits@K Score (Probability)', fontsize=11, fontweight='semibold')
    ax.set_xlabel('K-Threshold (Top Ranked Recommendations)', fontsize=11, fontweight='semibold')
    ax.set_title('Hits@K GNN Recommendations Sensitivity Analysis', fontsize=13, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Hits@{k}" for k in k_vals])
    ax.legend(frameon=True, edgecolor='#b0bec5')
    ax.grid(True, axis='y', linestyle=':', alpha=0.6)
    
    # Annotate bars with their values
    for rect in rects1:
        height = rect.get_height()
        ax.annotate(f"{height:.3f}",
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9, fontweight='bold')
                    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[*] Hits@K sensitivity plot saved to: {save_path}")

def plot_graph_statistics(node_counts: Dict[str, int], edge_counts: Dict[str, int], 
                          save_path: str = GRAPH_STATS_PATH) -> None:
    """
    Plots horizontal bar charts detailing node and relation type scales in PrimeKG.
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # 1. Node counts distribution
    nodes = list(node_counts.keys())
    n_values = list(node_counts.values())
    colors_nodes = ['#00acc1', '#d81b60', '#ffb300']
    
    axes[0].barh(nodes, n_values, color=colors_nodes, edgecolor='#78909c', height=0.5)
    axes[0].set_xlabel('Entity Count (Log Scale)', fontsize=11, fontweight='semibold')
    axes[0].set_title('Biomedical Node Distribution', fontsize=12, fontweight='bold', pad=10)
    axes[0].set_xscale('log')
    axes[0].grid(True, axis='x', linestyle=':', alpha=0.6)
    
    # Add values on the bar charts
    for i, v in enumerate(n_values):
        axes[0].text(v, i, f" {v:,}", va='center', fontweight='bold', fontsize=10)
        
    # 2. Edge counts distribution
    edges = [f"{e[0]}->{e[1]}->{e[2]}" if isinstance(e, tuple) else e for e in edge_counts.keys()]
    # Shorten names for plotting
    edges = [e.replace('gene/protein', 'protein') for e in edges]
    e_values = list(edge_counts.values())
    
    axes[1].barh(edges, e_values, color='#8e24aa', edgecolor='#78909c', height=0.6)
    axes[1].set_xlabel('Edge Count', fontsize=11, fontweight='semibold')
    axes[1].set_title('Biomedical Relation Scale', fontsize=12, fontweight='bold', pad=10)
    axes[1].grid(True, axis='x', linestyle=':', alpha=0.6)
    
    # Add values on the bar charts
    for i, v in enumerate(e_values):
        axes[1].text(v, i, f" {v:,}", va='center', fontweight='bold', fontsize=9)
        
    plt.suptitle('PrimeKG Sub-Network Scale Diagnostics', fontsize=15, fontweight='bold', y=0.98)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[*] Graph statistics distribution plot saved to: {save_path}")
