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
    
    # 3. Load model if not pre-provided
    if model is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = PrimeKGGNN(data.metadata(), embed_dim, hidden_dim, out_dim).to(device)
        if os.path.exists(model_path):
            model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
    else:
        device = next(model.parameters()).device
        
    # 4. Form link prediction candidate pairs
    num_drugs = len(drug_node2idx)
    src_tensor = torch.arange(num_drugs, dtype=torch.long, device=device)
    dst_tensor = torch.tensor([target_idx] * num_drugs, dtype=torch.long, device=device)
    edge_label_index = torch.stack([src_tensor, dst_tensor], dim=0)

    # 5. Model Inference forward pass
    with torch.no_grad():
        h_dict = model.encode(data.x_dict.to(device), {k: v.to(device) for k, v in data.edge_index_dict.items()})
        logits = model.decode(h_dict['drug'], h_dict['disease'], edge_label_index)
        probs = torch.sigmoid(logits).cpu().numpy()

    # 6. Exclude existing indications (treatments already in database)
    existing_indications = set()
    ind_edges = data['drug', 'indication', 'disease'].edge_index
    for i in range(ind_edges.size(1)):
        d_idx = ind_edges[0, i].item()
        dis_idx = ind_edges[1, i].item()
        if dis_idx == target_idx:
            existing_indications.add(d_idx)
            
    # Also exclude contraindications
    if ('drug', 'contraindication', 'disease') in data.edge_types:
        contra_edges = data['drug', 'contraindication', 'disease'].edge_index
        for i in range(contra_edges.size(1)):
            d_idx = contra_edges[0, i].item()
            dis_idx = contra_edges[1, i].item()
            if dis_idx == target_idx:
                existing_indications.add(d_idx)

    # 7. Sort and retrieve top candidate recommendations
    sorted_indices = np.argsort(probs)[::-1]
    predictions = []
    
    # 8. Load NetworkX graph for pathfinding explanation if not pre-provided
    if G is None:
        G = build_explanation_network(data, mappings)
        
    rank = 1
    for idx in sorted_indices:
        if idx in existing_indications:
            continue
            
        drug_id = drug_idx2node[idx]
        drug_name = id2name.get(drug_id, "Unknown Drug")
        prob = float(probs[idx])
        
        # Determine confidence level and justification text from confidence.py
        conf_level = get_confidence_level(prob)
        conf_just = get_confidence_justification(prob, conf_level)
        
        # Trace shortest pathway connection in NetworkX
        path = find_repurposing_path(G, drug_id, target_id)
        pathway_str = " | ".join([id2name.get(n, n) for n in path]) if path else "No path found"
        explanation = generate_explanation_text(path, id2name)
        
        predictions.append({
            "rank": rank,
            "drug_id": drug_id,
            "drug_name": drug_name,
            "confidence": prob,
            "confidence_level": conf_level,
            "confidence_justification": conf_just,
            "pathway": pathway_str,
            "explanation": explanation,
            "hops_count": len(path) - 1 if path else 0
        })
        
        rank += 1
        if len(predictions) >= top_n:
            break

    # Compile structured output dict
    return {
        "status": "success",
        "model_version": "2.0.0",
        "prediction_timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC"),
        "disease_name": target_name,
        "disease_id": target_id,
        "predictions": predictions
    }

def main(args):
    print(f"--- GNN Indication Predictor Run for target: '{args.disease_query}' ---")
    output = get_repurposing_predictions(
        args.disease_query,
        data_path=args.data_path,
        model_path=args.model_path,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        out_dim=args.out_dim,
        top_n=args.top_n
    )
    
    print(json.dumps(output, indent=2))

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
