import os
import sys
import json
import pickle
import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from models import MedGraphModel

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

def load_data():
    # Load PyG HeteroData graph
    graph_path = "./data/processed_graph.pt"
    if not os.path.exists(graph_path):
        raise FileNotFoundError("Processed graph not found. Please run data_processing.py first.")
    data = torch.load(graph_path, weights_only=False)
    
    # Load metadata mappings
    metadata_path = "./data/metadata.pkl"
    with open(metadata_path, 'rb') as f:
        metadata = pickle.load(f)
        
    return data, metadata

def sample_negatives(pos_edge_index, num_diseases, all_indications, idx_to_drug_id, idx_to_disease_id):
    """
    Generate negative samples by corrupting positive edges.
    For each (drug, disease) positive pair, replace the disease with a random disease
    that has NO known indication edge with the drug in the entire PrimeKG.
    """
    neg_src = []
    neg_dst = []
    
    pos_src = pos_edge_index[0].tolist()
    
    for u in pos_src:
        u_id = idx_to_drug_id[u]
        while True:
            v_neg = np.random.randint(0, num_diseases)
            v_neg_id = idx_to_disease_id[v_neg]
            if (u_id, v_neg_id) not in all_indications:
                neg_src.append(u)
                neg_dst.append(v_neg)
                break
                
    return torch.tensor([neg_src, neg_dst], dtype=torch.long)

def compute_hit_at_k(model, data, test_pos_edges, k_values=[10, 50], num_neg_distractors=99):
    """
    Computes Hit@K metric:
    For each true positive (drug, disease) edge in the test set:
    1. Score the positive pair.
    2. Score the drug paired with 99 random negative/distractor diseases.
    3. Rank the 100 scores.
    4. Hit@K is 1 if the true disease is ranked in the top K, else 0.
    """
    model.eval()
    
    # Get metadata for checking indices
    metadata_path = "./data/metadata.pkl"
    with open(metadata_path, 'rb') as f:
        metadata = pickle.load(f)
        
    all_indications = metadata['all_indications']
    idx_to_drug_id = metadata['drug_idx_to_id']
    idx_to_disease_id = metadata['disease_idx_to_id']
    num_diseases = data['disease'].num_nodes
    
    hits = {k: 0 for k in k_values}
    num_test_edges = test_pos_edges.size(1)
    
    with torch.no_grad():
        # Get embeddings
        edge_index_dict = {k: v.to(device) for k, v in data.edge_index_dict.items()}
        z_dict = model.get_embeddings(edge_index_dict)
        
        for i in range(num_test_edges):
            u = test_pos_edges[0, i].item()
            v_true = test_pos_edges[1, i].item()
            u_id = idx_to_drug_id[u]
            
            # Generate negative distractors for this drug
            neg_distractors = []
            while len(neg_distractors) < num_neg_distractors:
                v_neg = np.random.randint(0, num_diseases)
                v_neg_id = idx_to_disease_id[v_neg]
                # Distractors must not be true indications or the true test target
                if v_neg != v_true and (u_id, v_neg_id) not in all_indications:
                    neg_distractors.append(v_neg)
                    
            # Combine positive and negative candidates
            candidates = [v_true] + neg_distractors
            
            # Replicate source drug node index for prediction
            src_indices = torch.tensor([u] * len(candidates), dtype=torch.long, device=device)
            dst_indices = torch.tensor(candidates, dtype=torch.long, device=device)
            
            # Decode scores
            z_drug = z_dict['drug'][src_indices]
            z_disease = z_dict['disease'][dst_indices]
            scores = model.decoder(z_drug, z_disease)
            
            # Rank candidates (descending order)
            ranked_indices = torch.argsort(scores, descending=True).tolist()
            
            # The true target is at index 0 in the candidates list
            rank = ranked_indices.index(0) + 1  # 1-indexed rank
            
            for k in k_values:
                if rank <= k:
                    hits[k] += 1
                    
    # Average hits
    return {f"Hit@{k}": hits[k] / num_test_edges for k in k_values}

def train_model(model_type='hgt', epochs=20, lr=0.002):
    print(f"\n=== Training Model: {model_type.upper()} ===")
    data, metadata = load_data()
    
    # Pack metadata sizes
    meta_sizes = {
        'num_nodes_drug': data['drug'].num_nodes,
        'num_nodes_disease': data['disease'].num_nodes,
        'num_nodes_gene': data['gene'].num_nodes
    }
    
    # Initialize wrapper model
    model = MedGraphModel(
        hidden_channels=128,
        num_layers=2,
        metadata=(data.node_types, data.edge_types, meta_sizes),
        model_type=model_type
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    
    train_pos_edges = data['drug', 'indication', 'disease'].edge_index
    val_pos_edges = data['drug', 'indication', 'disease'].val_edge_index
    test_pos_edges = data['drug', 'indication', 'disease'].test_edge_index
    
    num_diseases = data['disease'].num_nodes
    all_indications = metadata['all_indications']
    idx_to_drug_id = metadata['drug_idx_to_id']
    idx_to_disease_id = metadata['disease_idx_to_id']
    
    # Generate static negatives for validation and testing
    val_neg_edges = sample_negatives(val_pos_edges, num_diseases, all_indications, idx_to_drug_id, idx_to_disease_id)
    test_neg_edges = sample_negatives(test_pos_edges, num_diseases, all_indications, idx_to_drug_id, idx_to_disease_id)
    
    # Move edge indexes to device
    edge_index_dict = {k: v.to(device) for k, v in data.edge_index_dict.items()}
    val_pos_edges = val_pos_edges.to(device)
    val_neg_edges = val_neg_edges.to(device)
    test_pos_edges = test_pos_edges.to(device)
    test_neg_edges = test_neg_edges.to(device)
    
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        
        # 1. Sample new training negative edges (dynamic negative sampling)
        train_neg_edges = sample_negatives(train_pos_edges, num_diseases, all_indications, idx_to_drug_id, idx_to_disease_id).to(device)
        train_pos_edges_dev = train_pos_edges.to(device)
        
        # 2. Forward pass for positive and negative training edges
        query_edges = torch.cat([train_pos_edges_dev, train_neg_edges], dim=-1)
        labels = torch.cat([torch.ones(train_pos_edges_dev.size(1)), torch.zeros(train_neg_edges.size(1))]).to(device)
        
        scores = model(edge_index_dict, query_edges)
        loss = criterion(scores, labels)
        
        loss.backward()
        optimizer.step()
        
        # 3. Validation evaluation
        if epoch % 5 == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                val_query = torch.cat([val_pos_edges, val_neg_edges], dim=-1)
                val_labels = torch.cat([torch.ones(val_pos_edges.size(1)), torch.zeros(val_neg_edges.size(1))]).cpu().numpy()
                
                val_scores = torch.sigmoid(model(edge_index_dict, val_query)).cpu().numpy()
                val_auroc = roc_auc_score(val_labels, val_scores)
                val_aupr = average_precision_score(val_labels, val_scores)
                
            print(f"Epoch {epoch:02d} | Train Loss: {loss.item():.4f} | Val AUROC: {val_auroc:.4f} | Val AUPR: {val_aupr:.4f}")
            
    # Final evaluation on the Test set
    model.eval()
    with torch.no_grad():
        test_query = torch.cat([test_pos_edges, test_neg_edges], dim=-1)
        test_labels = torch.cat([torch.ones(test_pos_edges.size(1)), torch.zeros(test_neg_edges.size(1))]).cpu().numpy()
        
        test_scores = torch.sigmoid(model(edge_index_dict, test_query)).cpu().numpy()
        test_auroc = roc_auc_score(test_labels, test_scores)
        test_aupr = average_precision_score(test_labels, test_scores)
        
    # Compute Hit@K
    hit_metrics = compute_hit_at_k(model, data, test_pos_edges.cpu())
    
    print(f"\nFinal Test Performance for {model_type.upper()}:")
    print(f"  AUROC: {test_auroc:.4f}")
    print(f"  AUPR:  {test_aupr:.4f}")
    print(f"  Hit@10: {hit_metrics['Hit@10']*100:.2f}%")
    print(f"  Hit@50: {hit_metrics['Hit@50']*100:.2f}%")
    
    # Save the model state
    model_dir = "./data/models"
    os.makedirs(model_dir, exist_ok=True)
    torch.save(model.state_dict(), f"{model_dir}/model_{model_type}.pth")
    print(f"Saved model checkpoint to {model_dir}/model_{model_type}.pth")
    
    return {
        'AUROC': float(test_auroc),
        'AUPR': float(test_aupr),
        'Hit@10': float(hit_metrics['Hit@10']),
        'Hit@50': float(hit_metrics['Hit@50'])
    }

def run_ablation():
    # Run training for both Baseline GCN (using GraphSAGE layers) and HGT
    # Using 25 epochs which is plenty for convergence on this subgraph scale
    epochs = 25
    
    results = {}
    
    results['gcn'] = train_model('gcn', epochs=epochs)
    results['hgt'] = train_model('hgt', epochs=epochs)
    
    # Save results to json file
    ablation_path = "./data/ablation_results.json"
    with open(ablation_path, 'w') as f:
        json.dump(results, f, indent=4)
        
    print(f"\n=== Ablation Study Completed. Results saved to {ablation_path} ===")
    
    # Print formatted table
    print("\n" + "="*50)
    print(f"{'Model':<15} | {'Test AUROC':<10} | {'Test AUPR':<10} | {'Hit@10':<8} | {'Hit@50':<8}")
    print("-"*50)
    for model_name, metrics in results.items():
        name = "Baseline GCN" if model_name == 'gcn' else "HGT (Upgrade)"
        print(f"{name:<15} | {metrics['AUROC']:.4f}     | {metrics['AUPR']:.4f}    | {metrics['Hit@10']*100:>5.1f}%  | {metrics['Hit@50']*100:>5.1f}%")
    print("="*50)

if __name__ == "__main__":
    run_ablation()
