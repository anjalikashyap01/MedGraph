import os
import argparse
import torch
import numpy as np
from torch_geometric.transforms import RandomLinkSplit

# Import our customized modules
from data_loader import get_mappings_and_graph
from model import PrimeKGGNN

# Import plotting engines from centralized visualization.py
from visualization import plot_evaluation_dashboard, plot_hits_sensitivity

# Import config constants
from config import (
    RAW_DATA_PATH, MODEL_CHECKPOINT_PATH, EVAL_DASHBOARD_PATH,
    EMBEDDING_DIM, HIDDEN_DIM, OUT_DIM, VAL_SPLIT, TEST_SPLIT
)

from sklearn.metrics import (
    roc_auc_score, 
    average_precision_score, 
    roc_curve, 
    precision_recall_curve, 
    confusion_matrix
)

def calculate_hits_at_k_multi(model, data, test_data, k_list=[1, 5, 10, 20], max_eval_edges=100):
    """
    Computes Hits@K for link prediction across multiple K values.
    For each positive test edge (drug, disease):
      1. Score the true positive edge.
      2. Score the drug against all candidate diseases (excluding existing indications).
      3. Rank the true disease among candidates.
      4. Hits@K = fraction of test edges where true disease is ranked in the top K.
    """
    model.eval()
    device = next(model.parameters()).device
    
    # 1. Identify existing training/validation indications to exclude from negatives
    existing_positives = set()
    ind_edges = data['drug', 'indication', 'disease'].edge_index
    for i in range(ind_edges.size(1)):
        existing_positives.add((ind_edges[0, i].item(), ind_edges[1, i].item()))
        
    # Get positive test edges
    test_edges = test_data['drug', 'indication', 'disease'].edge_label_index
    test_labels = test_data['drug', 'indication', 'disease'].edge_label
    pos_test_mask = (test_labels == 1)
    pos_test_edges = test_edges[:, pos_test_mask]
    
    num_pos_edges = min(pos_test_edges.size(1), max_eval_edges)
    if num_pos_edges == 0:
        return {k: 0.0 for k in k_list}
        
    print(f"Calculating Hits@K for {k_list} on {num_pos_edges} test positive edges...")
    
    hits_counts = {k: 0 for k in k_list}
    num_diseases = data['disease'].num_nodes
    
    # Pre-encode all node representations to save GNN runs
    with torch.no_grad():
        h_dict = model.encode(test_data.x_dict, test_data.edge_index_dict)
        h_drug = h_dict['drug']
        h_disease = h_dict['disease']
        
    for i in range(num_pos_edges):
        drug_idx = pos_test_edges[0, i].item()
        true_dis_idx = pos_test_edges[1, i].item()
        
        # Candidate diseases: all diseases except known positive associations
        candidates = [d for d in range(num_diseases) if (drug_idx, d) not in existing_positives or d == true_dis_idx]
        
        # Form scoring batch
        query_src = torch.tensor([drug_idx] * len(candidates), dtype=torch.long, device=device)
        query_dst = torch.tensor(candidates, dtype=torch.long, device=device)
        query_edges = torch.stack([query_src, query_dst], dim=0)
        
        with torch.no_grad():
            scores = model.decode(h_drug, h_disease, query_edges)
            scores = scores.cpu().numpy()
            
        # Find rank of true disease
        true_candidate_idx = candidates.index(true_dis_idx)
        true_score = scores[true_candidate_idx]
        
        # Count how many candidates have score >= true_score
        rank = np.sum(scores >= true_score)
        
        for k in k_list:
            if rank <= k:
                hits_counts[k] += 1
                
    # Normalize to get probability
    return {k: float(hits_counts[k] / num_pos_edges) for k in k_list}

def main(args):
    print("--- Starting PrimeKG GNN Evaluation Dashboard Script ---")
    
    # 1. Load data
    data, mappings = get_mappings_and_graph(args.data_path, embed_dim=args.embed_dim)
    
    # 2. Split edges for testing
    print("Splitting edges for testing...")
    link_splitter = RandomLinkSplit(
        num_val=args.val_split,
        num_test=args.test_split,
        is_undirected=False,
        edge_types=[('drug', 'indication', 'disease')],
        rev_edge_types=[('disease', 'rev_indication', 'drug')],
        neg_sampling_ratio=1.0,
        add_negative_train_samples=True
    )
    
    _, _, test_data = link_splitter(data)
    
    # 3. Initialize GNN and load weights
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = PrimeKGGNN(
        metadata=data.metadata(),
        in_channels=args.embed_dim,
        hidden_channels=args.hidden_dim,
        out_channels=args.out_dim
    ).to(device)
    
    if not os.path.exists(args.model_path):
        print(f"Error: Model checkpoint not found at '{args.model_path}'. Please run train.py first.")
        return
        
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()
    
    test_data = test_data.to(device)
    
    # 4. Generate predictions
    print("Generating predictions on test split...")
    edge_label_index = test_data['drug', 'indication', 'disease'].edge_label_index
    edge_label = test_data['drug', 'indication', 'disease'].edge_label.cpu().numpy()
    
    with torch.no_grad():
        scores = model(
            test_data.x_dict,
            test_data.edge_index_dict,
            edge_label_index,
            src_type='drug',
            dst_type='disease'
        )
        probs = torch.sigmoid(scores).cpu().numpy()
        
    # 5. Compute Classification Metrics
    roc_auc = roc_auc_score(edge_label, probs)
    pr_auc = average_precision_score(edge_label, probs)
    
    fpr, tpr, _ = roc_curve(edge_label, probs)
    precision, recall, _ = precision_recall_curve(edge_label, probs)
    
    # Threshold at 0.5 for confusion matrix
    preds_binary = (probs >= 0.5).astype(int)
    cm = confusion_matrix(edge_label, preds_binary)
    
    # 6. Compute Hits@K across multiple limits
    k_list = [1, 5, 10, 20]
    hits_results = calculate_hits_at_k_multi(model, data, test_data, k_list=k_list)
    hits_at_10 = hits_results[10]
    
    print("\n=== Test Results ===")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"PR-AUC (AP): {pr_auc:.4f}")
    for k in k_list:
        print(f"Hits@{k:02d}: {hits_results[k]:.4f}")
    print("Confusion Matrix:")
    print(cm)
    print("====================")
    
    # 7. Plot Dashboard and Hits Sensitivity Chart
    plot_evaluation_dashboard(
        fpr, tpr, roc_auc, 
        recall, precision, pr_auc, 
        cm, hits_at_10, 
        args.save_path
    )
    
    hits_save_path = os.path.join(os.path.dirname(args.save_path), "hits_sensitivity.png")
    plot_hits_sensitivity(hits_results, hits_save_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained PrimeKG GNN model")
    parser.add_argument('--data_path', type=str, default=RAW_DATA_PATH, help="Path to raw primekg.tab")
    parser.add_argument('--model_path', type=str, default=MODEL_CHECKPOINT_PATH, help="Path to trained model weights")
    parser.add_argument('--save_path', type=str, default=EVAL_DASHBOARD_PATH, help="Path to save visual dashboard")
    parser.add_argument('--embed_dim', type=int, default=EMBEDDING_DIM, help="Embedding dimension")
    parser.add_argument('--hidden_dim', type=int, default=HIDDEN_DIM, help="Hidden dimension")
    parser.add_argument('--out_dim', type=int, default=OUT_DIM, help="Output dimension")
    parser.add_argument('--val_split', type=float, default=VAL_SPLIT, help="Validation split size")
    parser.add_argument('--test_split', type=float, default=TEST_SPLIT, help="Test split size")
    
    args = parser.parse_args()
    main(args)
