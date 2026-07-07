import networkx as nx

def build_explanation_network(data, mappings):
    """
    Constructs an undirected NetworkX graph from PyG HeteroData tensors.
    This graph is used for routing Dijkstra's shortest paths to find target connections.
    """
    G = nx.Graph()
    idx2node = mappings['idx2node']

    # Add edges from selected edge types in PrimeKG
    edge_types_to_include = [
        ('drug', 'drug_protein', 'gene/protein'),
        ('disease', 'disease_protein', 'gene/protein'),
        ('gene/protein', 'protein_protein', 'gene/protein')
    ]

    for edge_type in edge_types_to_include:
        if edge_type in data.edge_types:
            edge_index = data[edge_type].edge_index
            src_type, rel, dst_type = edge_type
            src_map = idx2node[src_type]
            dst_map = idx2node[dst_type]
            
            for i in range(edge_index.size(1)):
                u_idx = edge_index[0, i].item()
                v_idx = edge_index[1, i].item()
                u_id = src_map[u_idx]
                v_id = dst_map[v_idx]
                G.add_edge(u_id, v_id, relation=rel)
                
    return G

def find_repurposing_path(G, drug_id, disease_id):
    """
    Uses NetworkX's Dijkstra shortest path algorithm to trace the direct/indirect
    biological links between a candidate drug and the target disease.
    """
    try:
        path = nx.shortest_path(G, source=drug_id, target=disease_id)
        return path
    except nx.NetworkXNoPath:
        return []
    except Exception:
        return []

def generate_explanation_text(path, id2name):
    """
    Generates a beginner-friendly mechanistic explanation sentence by translating 
    the shortest path of node IDs into their biological names and relationship templates.
    """
    if not path:
        return "No direct or indirect target connection could be mapped in the PrimeKG sub-network."
        
    names = [id2name.get(node, node) for node in path]
    
    # 2-hop connection (e.g. Drug -> Protein -> Disease)
    if len(path) == 3:
        return f"{names[0]} targets the {names[1]} protein, which is genetically associated with {names[2]}."
        
    # 3-hop connection (e.g. Drug -> Protein -> Protein -> Disease)
    elif len(path) == 4:
        return f"{names[0]} targets the {names[1]} protein, which physically interacts with the {names[2]} protein, which is genetically associated with {names[3]}."
        
    # 4-hop connection
    elif len(path) == 5:
        return f"{names[0]} targets the {names[1]} protein, which interacts with the {names[2]} protein, which targets the {names[3]} protein, which is genetically associated with {names[4]}."
        
    # Direct edge
    elif len(path) == 2:
        return f"{names[0]} is directly linked to {names[1]} in the disease association sub-network."
        
    else:
        # Generic fallback
        chain = " -> ".join(names)
        return f"Therapeutic hypothesis traced via biological connection chain: {chain}."

def retrieve_node_neighborhood(data, mappings, node_id, node_type, max_neighbors=10):
    """
    Gathers 1-hop neighboring nodes and edge relationship labels for a selected node.
    Used for graph inspection and visualization dashboards.
    """
    node2idx = mappings['node2idx']
    idx2node = mappings['idx2node']
    id2name = mappings['id2name']
    
    if node_id not in node2idx[node_type]:
        return []
        
    node_idx = node2idx[node_type][node_id]
    neighbors = []
    
    # Scan all edge types
    for edge_type in data.edge_types:
        src, rel, dst = edge_type
        edge_index = data[edge_type].edge_index
        
        # Outbound edges
        if src == node_type:
            matches = (edge_index[0] == node_idx).nonzero(as_tuple=True)[0]
            for idx in matches[:max_neighbors]:
                neighbor_idx = edge_index[1, idx].item()
                neighbor_id = idx2node[dst][neighbor_idx]
                neighbors.append({
                    "neighbor_id": neighbor_id,
                    "neighbor_name": id2name.get(neighbor_id, neighbor_id),
                    "neighbor_type": dst,
                    "relation": rel,
                    "direction": "outbound"
                })
                
        # Inbound edges
        elif dst == node_type:
            matches = (edge_index[1] == node_idx).nonzero(as_tuple=True)[0]
            for idx in matches[:max_neighbors]:
                neighbor_idx = edge_index[0, idx].item()
                neighbor_id = idx2node[src][neighbor_idx]
                neighbors.append({
                    "neighbor_id": neighbor_id,
                    "neighbor_name": id2name.get(neighbor_id, neighbor_id),
                    "neighbor_type": src,
                    "relation": rel,
                    "direction": "inbound"
                })
                
    return neighbors[:max_neighbors]
