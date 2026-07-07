import os
import sys
import types
import pickle
import torch
import json
import numpy as np

# 1. Dynamically mock C-based libraries that fail to compile on Windows
for module_name in ['cellxgene_census', 'tiledbsoma', 'datasets', 'transformers', 'accelerate', 'evaluate', 'rdkit', 'pydantic', 'gget']:
    if module_name not in sys.modules:
        mock_module = types.ModuleType(module_name)
        mock_module.__version__ = "0.0.1"
        sys.modules[module_name] = mock_module

sys.modules['cellxgene_census.open_soma'] = types.ModuleType('cellxgene_census.open_soma')

from models import MedGraphModel

def export():
    print("=== Step 1: Loading Processed Data and Mappings ===")
    graph_path = "./data/processed_graph.pt"
    metadata_path = "./data/metadata.pkl"
    
    if not os.path.exists(graph_path) or not os.path.exists(metadata_path):
        raise FileNotFoundError("Processed graph or metadata not found. Please run data_processing.py and train.py first.")
        
    data = torch.load(graph_path, weights_only=False)
    with open(metadata_path, 'rb') as f:
        metadata = pickle.load(f)
        
    drug_id_to_idx = metadata['drug_id_to_idx']
    disease_id_to_idx = metadata['disease_id_to_idx']
    gene_id_to_idx = metadata['gene_id_to_idx']
    
    drug_idx_to_id = metadata['drug_idx_to_id']
    disease_idx_to_id = metadata['disease_idx_to_id']
    gene_idx_to_id = metadata['gene_idx_to_id']
    
    drug_names = metadata['drug_names']
    disease_names = metadata['disease_names']
    gene_names = metadata['gene_names']
    
    all_indications = metadata['all_indications'] # set of (drug_id, disease_id)

    # === Step 2: Load Trained Model ===
    print("\n=== Step 2: Loading Trained GCN Model ===")
    meta_sizes = {
        'num_nodes_drug': data['drug'].num_nodes,
        'num_nodes_disease': data['disease'].num_nodes,
        'num_nodes_gene': data['gene'].num_nodes
    }
    
    model = MedGraphModel(
        hidden_channels=128,
        num_layers=2,
        metadata=(data.node_types, data.edge_types, meta_sizes),
        model_type='gcn'
    )
    
    model_checkpoint = "./data/models/model_gcn.pth"
    model.load_state_dict(torch.load(model_checkpoint, map_location='cpu'))
    model.eval()
    print("Model loaded successfully.")

    # === Step 3: Compute Embeddings and Scores ===
    print("\n=== Step 3: Computing Node Embeddings and Pairwise Scores ===")
    with torch.no_grad():
        z_dict = model.get_embeddings(data.edge_index_dict)
        z_drug = z_dict['drug']       # [6593, 128]
        z_disease = z_dict['disease'] # [6018, 128]
        
        # Bilinear decoder weight W
        W = model.decoder.W           # [128, 128]
        
        # Fast full matrix prediction: Sigmoid( z_drug * W * z_disease^T )
        # Shape: [num_drugs, num_diseases]
        scores_matrix = torch.sigmoid(torch.matmul(torch.matmul(z_drug, W), z_disease.t())).numpy()
        
    print(f"Calculated prediction scores for {scores_matrix.shape[0] * scores_matrix.shape[1]:,} drug-disease pairs.")

    # === Step 4: Map Adjacency Lists to find Shared Targets ===
    print("\n=== Step 4: Extracting Adjacency Lists for Explanation Paths ===")
    
    # Build maps of drug -> genes and disease -> genes from the training graph
    # drug_protein edges
    dp_edges = data['drug', 'drug_protein', 'gene'].edge_index.numpy()
    drug_to_genes = {}
    for i in range(dp_edges.shape[1]):
        d_idx = dp_edges[0, i]
        g_idx = dp_edges[1, i]
        if d_idx not in drug_to_genes:
            drug_to_genes[d_idx] = set()
        drug_to_genes[d_idx].add(g_idx)
        
    # disease_gene edges
    disp_edges = data['disease', 'disease_gene', 'gene'].edge_index.numpy()
    disease_to_genes = {}
    for i in range(disp_edges.shape[1]):
        dis_idx = disp_edges[0, i]
        g_idx = disp_edges[1, i]
        if dis_idx not in disease_to_genes:
            disease_to_genes[dis_idx] = set()
        disease_to_genes[dis_idx].add(g_idx)

    # === Step 5: Export Top-K predictions per Disease ===
    print("\n=== Step 5: Finding and Structuring Top Candidates ===")
    
    output_data = {}
    
    # Let's collect a subset of diseases to keep our client-side JSON lightweight
    # We will export predictions for the 250 diseases that have the most known indications
    # (these are well-connected and make for the most interesting biological explainability demos)
    disease_counts = {}
    for drug_id, dis_id in all_indications:
        if dis_id in disease_id_to_idx:
            disease_counts[dis_id] = disease_counts.get(dis_id, 0) + 1
            
    # Sort diseases by indication count
    sorted_diseases = sorted(disease_counts.items(), key=lambda x: x[1], reverse=True)
    target_diseases_ids = [d[0] for d in sorted_diseases[:300]]
    
    print(f"Exporting top predictions for {len(target_diseases_ids)} high-value diseases.")
    
    for dis_id in target_diseases_ids:
        dis_idx = disease_id_to_idx[dis_id]
        dis_name = disease_names.get(dis_id, dis_id)
        
        # Get scores for this disease across all drugs
        dis_scores = scores_matrix[:, dis_idx]
        
        # Sort drugs by score descending
        sorted_drug_indices = np.argsort(dis_scores)[::-1]
        
        candidates = []
        for drug_idx in sorted_drug_indices:
            # We stop when we have found the top 15 novel candidates
            if len(candidates) >= 15:
                break
                
            drug_id = drug_idx_to_id[drug_idx]
            drug_name = drug_names.get(drug_id, drug_id)
            score = float(dis_scores[drug_idx])
            
            # Filter out known indications (only keep novel repurposing predictions!)
            if (drug_id, dis_id) in all_indications:
                continue
                
            # Find shared target genes/proteins
            d_genes = drug_to_genes.get(drug_idx, set())
            dis_genes = disease_to_genes.get(dis_idx, set())
            shared_gene_indices = d_genes.intersection(dis_genes)
            
            shared_targets = []
            for g_idx in shared_gene_indices:
                g_id = gene_idx_to_id[g_idx]
                g_name = gene_names.get(g_id, g_id)
                shared_targets.append({
                    'id': g_id,
                    'name': g_name
                })
                
            candidates.append({
                'drug_id': drug_id,
                'drug_name': drug_name,
                'score': round(score, 4),
                'shared_targets': shared_targets,
                'shared_count': len(shared_targets)
            })
            
        output_data[dis_id] = {
            'disease_id': dis_id,
            'disease_name': dis_name,
            'candidates': candidates
        }

    # === Step 6: Save to JSON File ===
    print("\n=== Step 6: Writing Output to JSON ===")
    os.makedirs("./dashboard/src/data", exist_ok=True)
    json_path = "./dashboard/src/data/predictions.json"
    
    with open(json_path, 'w') as f:
        json.dump(output_data, f, indent=2)
        
    print(f"Predictions and explanation subgraphs exported successfully to {json_path}")
    print(f"File size: {os.path.getsize(json_path) / 1024 / 1024:.2f} MB")

if __name__ == "__main__":
    export()
