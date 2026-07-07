import os
import sys
import types
import pickle
import torch
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Dynamically mock C-based libraries that fail to compile on Windows
for module_name in ['cellxgene_census', 'tiledbsoma', 'datasets', 'transformers', 'accelerate', 'evaluate', 'rdkit', 'pydantic', 'gget']:
    if module_name not in sys.modules:
        mock_module = types.ModuleType(module_name)
        mock_module.__version__ = "0.0.1"
        sys.modules[module_name] = mock_module

sys.modules['cellxgene_census.open_soma'] = types.ModuleType('cellxgene_census.open_soma')

# Now import PyTDC safely
from tdc.resource import PrimeKG

def build_pipeline():
    print("=== Step 1: Loading PrimeKG data ===")
    os.makedirs("./data", exist_ok=True)
    kg = PrimeKG(path='./data')
    df = kg.get_data()
    print(f"Loaded PrimeKG with {df.shape[0]} raw edges.")

    # === Step 2: Subgraph Filtering & Symmetric Edge Normalization ===
    print("\n=== Step 2: Filtering Drug-Disease-Gene/Protein Subgraph ===")
    
    # Filter for relations of interest
    df_drug_prot = df[df['relation'] == 'drug_protein'].copy()
    df_disease_prot = df[df['relation'] == 'disease_protein'].copy()
    df_indication = df[df['relation'] == 'indication'].copy()

    # Normalize directions (we define: drug -> gene, disease -> gene, drug -> disease)
    # drug_protein: force x to be 'drug' and y to be 'gene/protein'
    dp_mask = (df_drug_prot['x_type'] == 'drug') & (df_drug_prot['y_type'] == 'gene/protein')
    dp_direct = df_drug_prot[dp_mask].copy()
    dp_reverse = df_drug_prot[~dp_mask].copy()
    # swap reverse columns
    dp_reverse = dp_reverse.rename(columns={
        'x_id': 'y_id', 'x_type': 'y_type', 'x_name': 'y_name', 'x_source': 'y_source',
        'y_id': 'x_id', 'y_type': 'x_type', 'y_name': 'x_name', 'y_source': 'x_source'
    })
    drug_prot_edges = pd.concat([dp_direct, dp_reverse]).drop_duplicates(subset=['x_id', 'y_id'])
    
    # disease_protein: force x to be 'disease' and y to be 'gene/protein'
    disp_mask = (df_disease_prot['x_type'] == 'disease') & (df_disease_prot['y_type'] == 'gene/protein')
    disp_direct = df_disease_prot[disp_mask].copy()
    disp_reverse = df_disease_prot[~disp_mask].copy()
    disp_reverse = disp_reverse.rename(columns={
        'x_id': 'y_id', 'x_type': 'y_type', 'x_name': 'y_name', 'x_source': 'y_source',
        'y_id': 'x_id', 'y_type': 'x_type', 'y_name': 'x_name', 'y_source': 'x_source'
    })
    disease_prot_edges = pd.concat([disp_direct, disp_reverse]).drop_duplicates(subset=['x_id', 'y_id'])
    
    # indication: force x to be 'drug' and y to be 'disease'
    ind_mask = (df_indication['x_type'] == 'drug') & (df_indication['y_type'] == 'disease')
    ind_direct = df_indication[ind_mask].copy()
    ind_reverse = df_indication[~ind_mask].copy()
    ind_reverse = ind_reverse.rename(columns={
        'x_id': 'y_id', 'x_type': 'y_type', 'x_name': 'y_name', 'x_source': 'y_source',
        'y_id': 'x_id', 'y_type': 'x_type', 'y_name': 'x_name', 'y_source': 'x_source'
    })
    indication_edges = pd.concat([ind_direct, ind_reverse]).drop_duplicates(subset=['x_id', 'y_id'])

    print(f"Unique normalized edges:")
    print(f"  drug_protein: {drug_prot_edges.shape[0]}")
    print(f"  disease_protein: {disease_prot_edges.shape[0]}")
    print(f"  indication: {indication_edges.shape[0]}")

    # === Step 3: Split Indication Edges BEFORE Graph Construction ===
    print("\n=== Step 3: Splitting Indication Edges (80/10/10) ===")
    
    # We split target indications into train, val, and test splits
    # Setting random_state to ensure reproducibility
    train_ind, val_test_ind = train_test_split(indication_edges, test_size=0.20, random_state=42)
    val_ind, test_ind = train_test_split(val_test_ind, test_size=0.50, random_state=42)

    print(f"Splits: Train={train_ind.shape[0]}, Val={val_ind.shape[0]}, Test={test_ind.shape[0]}")

    # === Step 4: Map Nodes to Contiguous Indices ===
    print("\n=== Step 4: Mapping Node IDs to Indices ===")
    
    # Collect all unique nodes present in our filtered subgraph
    unique_drugs = pd.concat([
        drug_prot_edges['x_id'],
        train_ind['x_id'], val_ind['x_id'], test_ind['x_id']
    ]).unique()
    
    unique_diseases = pd.concat([
        disease_prot_edges['x_id'],
        train_ind['y_id'], val_ind['y_id'], test_ind['y_id']
    ]).unique()
    
    unique_genes = pd.concat([
        drug_prot_edges['y_id'],
        disease_prot_edges['y_id']
    ]).unique()
    
    print(f"Unique counts: Drugs={len(unique_drugs)}, Diseases={len(unique_diseases)}, Genes={len(unique_genes)}")

    # Create mapping dictionaries
    drug_id_to_idx = {nid: idx for idx, nid in enumerate(unique_drugs)}
    disease_id_to_idx = {nid: idx for idx, nid in enumerate(unique_diseases)}
    gene_id_to_idx = {nid: idx for idx, nid in enumerate(unique_genes)}

    # Build node name mappings for UI dashboard
    # Helper function to compile name dictionary
    def get_name_map(df_list, id_col, name_col):
        name_dict = {}
        for d in df_list:
            # check both x and y columns
            for prefix in ['x_', 'y_']:
                id_key = prefix + 'id'
                name_key = prefix + 'name'
                if id_key in d.columns and name_key in d.columns:
                    for _, row in d[[id_key, name_key]].dropna().iterrows():
                        name_dict[row[id_key]] = row[name_key]
        return name_dict

    all_dfs = [drug_prot_edges, disease_prot_edges, indication_edges]
    drug_names = get_name_map(all_dfs, 'x_id', 'x_name')
    disease_names = get_name_map(all_dfs, 'x_id', 'x_name')
    gene_names = get_name_map(all_dfs, 'y_id', 'y_name')

    # === Step 5: Check and Report Test-Set Leakage Risk ===
    print("\n=== Step 5: Test-Set Leakage and Connectivity Analysis ===")
    
    # 1. Check if test drugs/diseases are completely unseen in the train graph
    train_drugs = set(drug_prot_edges['x_id']).union(set(train_ind['x_id']))
    train_diseases = set(disease_prot_edges['x_id']).union(set(train_ind['y_id']))
    
    test_drugs = set(test_ind['x_id'])
    test_diseases = set(test_ind['y_id'])
    
    unseen_test_drugs = test_drugs - train_drugs
    unseen_test_diseases = test_diseases - train_diseases
    
    print(f"Unseen test drugs (no training edge): {len(unseen_test_drugs)} / {len(test_drugs)} ({len(unseen_test_drugs)/len(test_drugs)*100:.2f}%)")
    print(f"Unseen test diseases (no training edge): {len(unseen_test_diseases)} / {len(test_diseases)} ({len(unseen_test_diseases)/len(test_diseases)*100:.2f}%)")

    # 2. Check for symmetric overlap leakage
    train_pairs = set(zip(train_ind['x_id'], train_ind['y_id']))
    test_pairs = set(zip(test_ind['x_id'], test_ind['y_id']))
    val_pairs = set(zip(val_ind['x_id'], val_ind['y_id']))
    
    overlap = train_pairs.intersection(test_pairs)
    print(f"Indication pair overlap between Train and Test: {len(overlap)} (Target: 0)")
    overlap_val = train_pairs.intersection(val_pairs)
    print(f"Indication pair overlap between Train and Val: {len(overlap_val)} (Target: 0)")

    # === Step 6: Construct PyG HeteroData Object ===
    print("\n=== Step 6: Constructing PyTorch Geometric HeteroData ===")
    
    from torch_geometric.data import HeteroData

    data = HeteroData()

    # Node indices shapes
    data['drug'].num_nodes = len(unique_drugs)
    data['disease'].num_nodes = len(unique_diseases)
    data['gene'].num_nodes = len(unique_genes)

    # Initialize node features as random embeddings (will be learnable parameters)
    data['drug'].x = torch.randn(len(unique_drugs), 128)
    data['disease'].x = torch.randn(len(unique_diseases), 128)
    data['gene'].x = torch.randn(len(unique_genes), 128)

    # Map edge indices to mapped integer ids
    def map_edges(edge_df, source_map, target_map):
        src_indices = [source_map[sid] for sid in edge_df['x_id']]
        dst_indices = [target_map[tid] for tid in edge_df['y_id']]
        return torch.tensor([src_indices, dst_indices], dtype=torch.long)

    # Add message passing edge indices (Message passing only uses train splits!)
    data['drug', 'drug_protein', 'gene'].edge_index = map_edges(drug_prot_edges, drug_id_to_idx, gene_id_to_idx)
    data['disease', 'disease_gene', 'gene'].edge_index = map_edges(disease_prot_edges, disease_id_to_idx, gene_id_to_idx)
    data['drug', 'indication', 'disease'].edge_index = map_edges(train_ind, drug_id_to_idx, disease_id_to_idx)

    # Add reverse edges for bidirectional information flow
    data['gene', 'rev_drug_protein', 'drug'].edge_index = data['drug', 'drug_protein', 'gene'].edge_index.flip(0)
    data['gene', 'rev_disease_gene', 'disease'].edge_index = data['disease', 'disease_gene', 'gene'].edge_index.flip(0)
    data['disease', 'rev_indication', 'drug'].edge_index = data['drug', 'indication', 'disease'].edge_index.flip(0)

    # Store validation and test edge labels for link prediction evaluation
    # Target label index represents the query edges during validation/testing
    data['drug', 'indication', 'disease'].val_edge_index = map_edges(val_ind, drug_id_to_idx, disease_id_to_idx)
    data['drug', 'indication', 'disease'].test_edge_index = map_edges(test_ind, drug_id_to_idx, disease_id_to_idx)

    print("PyG HeteroData Graph summary:")
    print(data)

    # Save to disk
    print("\n=== Step 7: Saving Artifacts to Disk ===")
    processed_path = "./data/processed_graph.pt"
    torch.save(data, processed_path)
    print(f"Saved processed graph to {processed_path}")

    metadata = {
        'drug_id_to_idx': drug_id_to_idx,
        'disease_id_to_idx': disease_id_to_idx,
        'gene_id_to_idx': gene_id_to_idx,
        'drug_idx_to_id': {v: k for k, v in drug_id_to_idx.items()},
        'disease_idx_to_id': {v: k for k, v in disease_id_to_idx.items()},
        'gene_idx_to_id': {v: k for k, v in gene_id_to_idx.items()},
        'drug_names': drug_names,
        'disease_names': disease_names,
        'gene_names': gene_names,
        'train_indications': set(zip(train_ind['x_id'], train_ind['y_id'])),
        'all_indications': set(zip(indication_edges['x_id'], indication_edges['y_id']))
    }

    metadata_path = "./data/metadata.pkl"
    with open(metadata_path, 'wb') as f:
        pickle.dump(metadata, f)
    print(f"Saved metadata mappings to {metadata_path}")

if __name__ == "__main__":
    build_pipeline()
