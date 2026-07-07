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
    idx2node = {nt: {} for nt in node_types}
    id2name = {}

    # Extract all unique nodes with their prefixes to resolve ID collisions
    for idx, row in df_filtered.iterrows():
        x_type = row['x_type']
        y_type = row['y_type']
        
        # Format collision-free IDs (e.g. drug:DB00254, gene/protein:5664)
        x_pref_id = f"{x_type}:{row['x_id']}"
        y_pref_id = f"{y_type}:{row['y_id']}"
        
        if x_pref_id not in node2idx[x_type]:
            curr_idx = len(node2idx[x_type])
            node2idx[x_type][x_pref_id] = curr_idx
            idx2node[x_type][curr_idx] = x_pref_id
            id2name[x_pref_id] = row['x_name']
            
        if y_pref_id not in node2idx[y_type]:
            curr_idx = len(node2idx[y_type])
            node2idx[y_type][y_pref_id] = curr_idx
            idx2node[y_type][curr_idx] = y_pref_id
            id2name[y_pref_id] = row['y_name']

    # 4. Construct HeteroData graph object
    data = HeteroData()

    # Create node features (64-dimensional random vectors to serve as initial embedding representations)
    torch.manual_seed(42)
    for nt in node_types:
        num_nodes = len(node2idx[nt])
        data[nt].x = torch.randn(num_nodes, embed_dim)
        print(f"Node Type '{nt}': Loaded {num_nodes} nodes.")

    # Initialize empty lists for edges
    edge_lists = {
        ('drug', 'indication', 'disease'): ([], []),
        ('drug', 'contraindication', 'disease'): ([], []),
        ('drug', 'off-label use', 'disease'): ([], []),
        ('drug', 'drug_protein', 'gene/protein'): ([], []),
        ('disease', 'disease_protein', 'gene/protein'): ([], []),
        ('gene/protein', 'protein_protein', 'gene/protein'): ([], [])
    }

    # Populate edge indexes
    for idx, row in df_filtered.iterrows():
        x_type = row['x_type']
        y_type = row['y_type']
        rel = row['relation']
        
        x_pref_id = f"{x_type}:{row['x_id']}"
        y_pref_id = f"{y_type}:{row['y_id']}"
        
        x_idx = node2idx[x_type][x_pref_id]
        y_idx = node2idx[y_type][y_pref_id]
        
        edge_key = (x_type, rel, y_type)
        if edge_key in edge_lists:
            edge_lists[edge_key][0].append(x_idx)
            edge_lists[edge_key][1].append(y_idx)

    # Load edge lists into PyG tensors
    for edge_key, (src_list, dst_list) in edge_lists.items():
        src_tensor = torch.tensor(src_list, dtype=torch.long)
        dst_tensor = torch.tensor(dst_list, dtype=torch.long)
        edge_index = torch.stack([src_tensor, dst_tensor], dim=0)
        
        data[edge_key].edge_index = edge_index
        print(f"Edge Relation '{edge_key[0]} -> {edge_key[1]} -> {edge_key[2]}': Loaded {edge_index.size(1)} connections.")
        
        # Add reverse relations (undirected message passing for GNN convolving)
        rev_key = (edge_key[2], f"rev_{edge_key[1]}", edge_key[0])
        data[rev_key].edge_index = torch.stack([dst_tensor, src_tensor], dim=0)

    # Save to disk cache
    print("Caching preprocessed graph and index mappings to cache directory...")
    torch.save(data, graph_cache_path)
    
    mappings = {
        'node2idx': node2idx,
        'idx2node': idx2node,
        'id2name': id2name
    }
    with open(mappings_cache_path, 'wb') as f:
        pickle.dump(mappings, f)
        
    print("Cache compiled successfully.")
    return data, mappings

if __name__ == "__main__":
    # Create directories if needed
    os.makedirs("./data", exist_ok=True)
    get_mappings_and_graph()
