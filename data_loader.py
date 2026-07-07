import os
import pickle
import pandas as pd
import torch
from torch_geometric.data import HeteroData

# Import centralized configuration constants
from config import RAW_DATA_PATH, CACHE_DIR, GRAPH_CACHE_PATH, MAPPINGS_CACHE_PATH, EMBEDDING_DIM

def get_mappings_and_graph(file_path=None, cache_dir=None, embed_dim=None):
    """
    Loads PrimeKG, filters to drug, disease, and gene/protein node types,
    and returns a PyG HeteroData object along with vocabulary mappings.
    Caches the results to avoid reading the massive 700MB CSV on every run.
    """
    if file_path is None:
        file_path = RAW_DATA_PATH
    if cache_dir is None:
        cache_dir = CACHE_DIR
    if embed_dim is None:
        embed_dim = EMBEDDING_DIM
        
    os.makedirs(cache_dir, exist_ok=True)
    graph_cache_path = os.path.join(cache_dir, f"hetero_graph_{embed_dim}.pt")
    mappings_cache_path = os.path.join(cache_dir, "mappings.pkl")

    if os.path.exists(graph_cache_path) and os.path.exists(mappings_cache_path):
        print("Loading preprocessed graph and mappings from cache...")
        data = torch.load(graph_cache_path, weights_only=False)
        with open(mappings_cache_path, 'rb') as f:
            mappings = pickle.load(f)
        return data, mappings

    print("Preprocessed files not found in cache. Loading raw primekg.tab (this may take 20-30 seconds)...")
    # x_id and y_id can contain strings/ints, force string to avoid mixed type issues
    df = pd.read_csv(file_path, sep=',', dtype={'x_id': str, 'y_id': str}, low_memory=False)
    
    # 1. Define the relations we want to keep
    target_relations = {
        'indication',          # drug -> disease
        'contraindication',    # drug -> disease
        'off-label use',       # drug -> disease
        'drug_protein',        # drug -> gene/protein (targets)
        'disease_protein',     # disease -> gene/protein (associated with)
        'protein_protein'      # gene/protein -> gene/protein (interacts with)
    }
    
    print(f"Filtering dataset for target relations: {target_relations}...")
    df_filtered = df[df['relation'].isin(target_relations)].copy()
    print(f"Filtered to {len(df_filtered)} edges.")

    # 2. Harmonize node types
    # Make sure we use consistent node types: 'drug', 'disease', 'gene/protein'
    # Ensure they map properly
    node_type_mapping = {
        'drug': 'drug',
        'disease': 'disease',
        'gene/protein': 'gene/protein'
    }
    
    df_filtered['x_type'] = df_filtered['x_type'].map(node_type_mapping)
    df_filtered['y_type'] = df_filtered['y_type'].map(node_type_mapping)
    
    # Drop rows where type mapping failed (i.e. not in our target types)
    df_filtered = df_filtered.dropna(subset=['x_type', 'y_type'])
    print(f"Edges remaining after node type cleaning: {len(df_filtered)}")

    # 3. Gather unique IDs and build mappings for each node type
    node_types = ['drug', 'disease', 'gene/protein']
    node2idx = {nt: {} for nt in node_types}
    idx2node = {nt: [] for nt in node_types}
    id2name = {}

    # Helper function to register nodes
    def register_node(node_id, node_type, node_name):
        if pd.isna(node_id):
            return
        node_id_str = f"{node_type}:{str(node_id)}"
        if node_id_str not in node2idx[node_type]:
            idx = len(node2idx[node_type])
            node2idx[node_type][node_id_str] = idx
            idx2node[node_type].append(node_id_str)
        if node_id_str not in id2name:
            id2name[node_id_str] = node_name

    print("Building node vocabularies and mappings...")
    for _, row in df_filtered.iterrows():
        register_node(row['x_id'], row['x_type'], row['x_name'])
        register_node(row['y_id'], row['y_type'], row['y_name'])

    # Log sizes
    for nt in node_types:
        print(f"  Node type '{nt}': {len(node2idx[nt])} unique nodes")

    # 4. Construct HeteroData graph
    data = HeteroData()

    # Initialize random feature embeddings for nodes
    # (Since there are no node attributes, random or learned embedding features are standard)
    for nt in node_types:
        num_nodes = len(node2idx[nt])
        # We can seed torch for reproducibility
        torch.manual_seed(42)
        data[nt].x = torch.randn(num_nodes, embed_dim)
        data[nt].num_nodes = num_nodes

    # Helper to add edge indices
    def add_edges(relation_name, src_type, dst_type):
        subset = df_filtered[df_filtered['relation'] == relation_name]
        src_indices = []
        dst_indices = []
        for _, row in subset.iterrows():
            src_id = f"{src_type}:{str(row['x_id'])}"
            dst_id = f"{dst_type}:{str(row['y_id'])}"
            if src_id in node2idx[src_type] and dst_id in node2idx[dst_type]:
                src_indices.append(node2idx[src_type][src_id])
                dst_indices.append(node2idx[dst_type][dst_id])
        
        edge_index = torch.tensor([src_indices, dst_indices], dtype=torch.long)
        data[src_type, relation_name, dst_type].edge_index = edge_index
        print(f"  Relation '{src_type}'-'{relation_name}'-'{dst_type}': {edge_index.size(1)} edges")

    print("Populating edge indices...")
    # Add our specific relations
    # Note: primekg.tab has specific directions, we define the forward edges here
    add_edges('indication', 'drug', 'disease')
    add_edges('contraindication', 'drug', 'disease')
    add_edges('off-label use', 'drug', 'disease')
    add_edges('drug_protein', 'drug', 'gene/protein')
    add_edges('disease_protein', 'disease', 'gene/protein')
    add_edges('protein_protein', 'gene/protein', 'gene/protein')

    # 5. Add reverse relations to support message passing in both directions
    # PyG HeteroGNN models require bidirectional paths for information flow
    data['disease', 'rev_indication', 'drug'].edge_index = data['drug', 'indication', 'disease'].edge_index[[1, 0]]
    data['disease', 'rev_contraindication', 'drug'].edge_index = data['drug', 'contraindication', 'disease'].edge_index[[1, 0]]
    data['disease', 'rev_off-label use', 'drug'].edge_index = data['drug', 'off-label use', 'disease'].edge_index[[1, 0]]
    data['gene/protein', 'rev_drug_protein', 'drug'].edge_index = data['drug', 'drug_protein', 'gene/protein'].edge_index[[1, 0]]
    data['gene/protein', 'rev_disease_protein', 'disease'].edge_index = data['disease', 'disease_protein', 'gene/protein'].edge_index[[1, 0]]
    # protein_protein is symmetric, let's make sure it's undirected
    pp_edge_index = data['gene/protein', 'protein_protein', 'gene/protein'].edge_index
    undirected_pp = torch.cat([pp_edge_index, pp_edge_index[[1, 0]]], dim=1)
    data['gene/protein', 'protein_protein', 'gene/protein'].edge_index = undirected_pp

    # Save to cache
    print("Saving preprocessed graph and mappings to cache...")
    torch.save(data, graph_cache_path)
    mappings = {
        'node2idx': node2idx,
        'idx2node': idx2node,
        'id2name': id2name
    }
    with open(mappings_cache_path, 'wb') as f:
        pickle.dump(mappings, f)
        
    return data, mappings

if __name__ == "__main__":
    # Test loading and show stats
    raw_path = r"c:\Users\Anjali Kashyap\OneDrive\Desktop\capstone\data\primekg.tab"
    data, mappings = get_mappings_and_graph(raw_path, embed_dim=64)
    print("\nHeteroData object description:")
    print(data)
