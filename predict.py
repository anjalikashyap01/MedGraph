import os
import json
import datetime
import argparse
import pickle
import torch
import numpy as np
import networkx as nx

# Import our customized modules
from data_loader import get_mappings_and_graph
from model import PrimeKGGNN

# Import explanation functions from explain.py
from explain import build_explanation_network, find_repurposing_path, generate_explanation_text

# Import confidence scoring functions
from confidence import get_confidence_level, get_confidence_justification

# Import centralized configuration constants
from config import (
    RAW_DATA_PATH, MODEL_CHECKPOINT_PATH, EMBEDDING_DIM, HIDDEN_DIM, OUT_DIM, TOP_N_RECOMMENDATIONS
)

def get_repurposing_predictions(disease_query, data_path=RAW_DATA_PATH, model_path=MODEL_CHECKPOINT_PATH, 
                                 embed_dim=EMBEDDING_DIM, hidden_dim=HIDDEN_DIM, out_dim=OUT_DIM, top_n=TOP_N_RECOMMENDATIONS,
                                 data=None, mappings=None, model=None, G=None):
    """
    Loads models, validates queries, scores drug candidates, traces pathways,
    generates human-readable explanations and confidence tiers, and returns a structured dictionary.
    Includes prediction timestamps and model versioning tags.
    """
    # 1. Load data if not pre-provided
    if data is None or mappings is None:
        data, mappings = get_mappings_and_graph(data_path, embed_dim=embed_dim)
        
    node2idx = mappings['node2idx']
    idx2node = mappings['idx2node']
    id2name = mappings['id2name']
    
    disease_node2idx = node2idx['disease']
    disease_idx2node = idx2node['disease']
    drug_node2idx = node2idx['drug']
    drug_idx2node = idx2node['drug']
    
    # 2. Search for the query disease
    query = disease_query.lower()
    matching_diseases = []
    
    for d_id, idx in disease_node2idx.items():
        name = id2name.get(d_id, "Unknown")
        if query in name.lower():
            matching_diseases.append((d_id, name, idx))
            
    if not matching_diseases:
        return {
            "status": "error",
            "model_version": "2.0.0",
            "prediction_timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC"),
            "message": f"No diseases found matching query: '{disease_query}'",
            "predictions": []
        }
        
    # Select the first match
    target_id, target_name, target_idx = matching_diseases[0]

    # 3. Load GNN model if not pre-provided
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if model is None:
        model = PrimeKGGNN(
            metadata=data.metadata(),
            in_channels=embed_dim,
            hidden_channels=hidden_dim,
            out_channels=out_dim
        ).to(device)
        
        if not os.path.exists(model_path):
            return {
                "status": "error",
                "model_version": "2.0.0",
                "prediction_timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC"),
                "message": f"Model checkpoint not found at '{model_path}'. Please run train.py first.",
                "predictions": []
            }
        model.load_state_dict(torch.load(model_path, map_location=device))
        
    model.eval()

    # 4. Filter existing indications (repurposing constraint)
    existing_indications = set()
    ind_edges = data['drug', 'indication', 'disease'].edge_index
    for i in range(ind_edges.size(1)):
        d_idx = ind_edges[0, i].item()
        dis_idx = ind_edges[1, i].item()
        if dis_idx == target_idx:
            existing_indications.add(d_idx)
            
    if ('drug', 'off-label use', 'disease') in data.edge_types:
        off_edges = data['drug', 'off-label use', 'disease'].edge_index
        for i in range(off_edges.size(1)):
            d_idx = off_edges[0, i].item()
            dis_idx = off_edges[1, i].item()
            if dis_idx == target_idx:
                existing_indications.add(d_idx)

    # 5. Form batch of candidates
    candidate_drug_indices = [idx for idx in range(len(drug_node2idx)) if idx not in existing_indications]

    query_src = torch.tensor(candidate_drug_indices, dtype=torch.long, device=device)
    query_dst = torch.tensor([target_idx] * len(candidate_drug_indices), dtype=torch.long, device=device)
    query_edge_index = torch.stack([query_src, query_dst], dim=0)

    # 6. GNN Inference
    data = data.to(device)
    with torch.no_grad():
        h_dict = model.encode(data.x_dict, data.edge_index_dict)
        scores = model.decode(h_dict['drug'], h_dict['disease'], query_edge_index)
        probs = torch.sigmoid(scores).cpu().numpy()

    # 7. Build/Retrieve explanation graph
    if G is None:
        G = build_explanation_network(data.to('cpu'), mappings)

    # 8. Sort and extract top candidates
    sorted_indices = np.argsort(probs)[::-1]
    limit = min(top_n, len(sorted_indices))
    
    predictions = []
    for rank in range(limit):
        idx_in_sorted = sorted_indices[rank]
        drug_idx = candidate_drug_indices[idx_in_sorted]
        prob = probs[idx_in_sorted]
        
        drug_id = drug_idx2node[drug_idx]
        drug_name = id2name.get(drug_id, "Unknown Drug")
        
        # Trace path
        path_str, hops = find_repurposing_path(G, drug_id, target_id)
        explanation_txt = generate_explanation_text(path_str)
        
        # Determine confidence level and justification
        conf_level = get_confidence_level(float(prob))
        conf_justification = get_confidence_justification(float(prob))
        
        predictions.append({
            "rank": rank + 1,
            "drug_id": drug_id,
            "drug_name": drug_name,
            "confidence": float(prob),
            "confidence_level": conf_level,
            "confidence_justification": conf_justification,
            "pathway": path_str,
            "explanation": explanation_txt,
            "metadata": {
                "source": "PrimeKG GNN Model",
                "path_length_hops": hops
            }
        })
        
    return {
        "status": "success",
        "model_version": "2.0.0",
        "prediction_timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC"),
        "disease_query": disease_query,
        "selected_disease_name": target_name,
        "selected_disease_id": target_id,
        "selected_disease_index": int(target_idx),
        "total_scored_candidates": len(candidate_drug_indices),
        "predictions": predictions
    }

def main(args):
    # Call the core reusable function
    results = get_repurposing_predictions(
        disease_query=args.disease_query,
        data_path=args.data_path,
        model_path=args.model_path,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        out_dim=args.out_dim,
        top_n=args.top_n
    )
    
    # Print results as formatted JSON to stdout
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict top drug candidates and return structured JSON")
    parser.add_argument('disease_query', type=str, help="Name of the disease to query (e.g. 'Alzheimer', 'Diabetes')")
    parser.add_argument('--data_path', type=str, default=RAW_DATA_PATH, help="Path to raw primekg.tab")
    parser.add_argument('--model_path', type=str, default=MODEL_CHECKPOINT_PATH, help="Path to model weights checkpoint")
    parser.add_argument('--embed_dim', type=int, default=EMBEDDING_DIM, help="Embedding dimension")
    parser.add_argument('--hidden_dim', type=int, default=HIDDEN_DIM, help="Hidden channel dimension")
    parser.add_argument('--out_dim', type=int, default=OUT_DIM, help="Output channel dimension")
    parser.add_argument('--top_n', type=int, default=TOP_N_RECOMMENDATIONS, help="Number of top candidates to return")
    
    args = parser.parse_args()
    main(args)
