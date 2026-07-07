"""
=========================================================================================
BIOMEDICAL GRAPH EXPLAINABILITY ENGINE (explain.py)
=========================================================================================
Author: Anjali Kashyap
Purpose: Traces biological interaction chains connecting drugs to target diseases.

Beginner's Graph Guide:
*   Node: A biological entity (e.g. a 'drug', a 'disease', or a 'gene/protein').
*   Edge: A physical or clinical relation between entities (e.g., 'targets', 'interacts_with').
*   Dijkstra's Shortest Path: An algorithm that finds the most direct sequence of edges
    connecting a starting node to a destination node, representing the primary biological pathway.
*   1-Hop Neighborhood: The immediate set of nodes connected directly to a target entity.
=========================================================================================
"""

import os
import json
import argparse
import networkx as nx
from typing import Dict, List, Any, Tuple

# Local module imports
from data_loader import get_mappings_and_graph

def build_explanation_network(data, mappings) -> nx.Graph:
    """
    Step 1: Converts the PyTorch Geometric HeteroData graph into a NetworkX Graph.
    
    Why?
    PyG is designed for fast matrix math during model training, whereas NetworkX
    provides robust algorithms for graph pathfinding (such as shortest path queries).
    
    For Beginners:
    - We loop through node categories and add nodes labeled with their readable names.
    - We iterate through edge lists (e.g., drug-protein targets) and add them as edges.
    """
    node2idx = mappings['node2idx']
    idx2node = mappings['idx2node']
    id2name = mappings['id2name']
    
    # Instantiate an undirected NetworkX Graph container
    G = nx.Graph()
    
    # 1. Add all nodes from the three active subsets
    for nt in ['drug', 'disease', 'gene/protein']:
        for node_id in node2idx[nt].keys():
            name = id2name.get(node_id, node_id)
            G.add_node(node_id, type=nt, name=name)
            
    # 2. Map PyG edge tensors into NetworkX edges
    edge_types_to_add = [
        (('drug', 'indication', 'disease'), 'indication'),
        (('drug', 'contraindication', 'disease'), 'contraindication'),
        (('drug', 'off-label use', 'disease'), 'off-label use'),
        (('drug', 'drug_protein', 'gene/protein'), 'targets'),
        (('disease', 'disease_protein', 'gene/protein'), 'associated_with'),
        (('gene/protein', 'protein_protein', 'gene/protein'), 'interacts_with')
    ]
    
    for (src_type, rel_name, dst_type), edge_label in edge_types_to_add:
        edge_index = data[src_type, rel_name, dst_type].edge_index
        src_idx2node = idx2node[src_type]
        dst_idx2node = idx2node[dst_type]
        
        # Add each individual link to the network
        for i in range(edge_index.size(1)):
            src_idx = edge_index[0, i].item()
            dst_idx = edge_index[1, i].item()
            src_id = src_idx2node[src_idx]
            dst_id = dst_idx2node[dst_idx]
            
            # Avoid self-loops (nodes linking to themselves)
            if src_id != dst_id:
                G.add_edge(src_id, dst_id, relation=edge_label)
                
    return G

def find_repurposing_path(G: nx.Graph, drug_id: str, disease_id: str) -> Tuple[str, int]:
    """
    Step 2: Finds the shortest biological interaction path between a drug and a disease.
    
    For Beginners:
    - Because we want to predict *new/repurposed* treatments, we must ignore direct
      treatment edges (like existing indications or off-label uses) in the graph.
    - We temporarily remove these direct links and execute a shortest-path query.
    - If a path exists, it returns a string like "Drug --(targets)--> Protein --(associated_with)--> Disease".
    """
    # Create a copy of the graph to modify safely
    G_temp = G.copy()
    
    # Identify and remove direct clinical indication edges
    direct_edges = [(u, v) for u, v, d in G_temp.edges(data=True) 
                    if d.get('relation') in ['indication', 'off-label use', 'contraindication']
                    and ((G_temp.nodes[u]['type'] == 'drug' and G_temp.nodes[v]['type'] == 'disease') or 
                         (G_temp.nodes[v]['type'] == 'drug' and G_temp.nodes[u]['type'] == 'disease'))]
    G_temp.remove_edges_from(direct_edges)
    
    try:
        # Run Dijkstra's shortest path algorithm
        path = nx.shortest_path(G_temp, source=drug_id, target=disease_id)
        
        # Format the path array into readable steps
        path_str_list = []
        for i in range(len(path) - 1):
            u, v = path[i], path[i+1]
            u_name = G.nodes[u]['name']
            v_name = G.nodes[v]['name']
            rel = G.edges[u, v]['relation']
            path_str_list.append(f"{u_name} --({rel})--> {v_name}")
            
        # Return formatted path and hop count (length of path nodes minus 1)
        return " | ".join(path_str_list), len(path) - 1
    except nx.NetworkXNoPath:
        return "No indirect biological pathway found in graph.", 0

def generate_explanation_text(path_str: str) -> str:
    """
    Step 3: Translates the raw topological path string into a natural language sentence.
    
    For Beginners:
    - We split the path into individual steps (e.g. "u --(relation)--> v").
    - We parse the relation (e.g. "targets") and map it to a grammatical clause
      (e.g., "targets the target protein").
    - We join these clauses together to form a coherent biological hypothesis.
    """
    if not path_str or "No indirect biological pathway" in path_str:
        return "No clear multi-hop pathway could be mapped in the active subgraph."
        
    steps = path_str.split(" | ")
    explanations = []
    
    for idx, step in enumerate(steps):
        try:
            parts = step.split(" --(")
            u_name = parts[0].strip()
            rest = parts[1].split(")--> ")
            relation = rest[0].strip()
            v_name = rest[1].strip()
            
            # First link constructs the subject sentence
            if idx == 0:
                if relation == "targets":
                    explanations.append(f"{u_name} targets the {v_name} protein")
                elif relation == "indication":
                    explanations.append(f"{u_name} is clinically indicated for {v_name}")
                elif relation == "contraindication":
                    explanations.append(f"{u_name} is contraindicated for {v_name}")
                elif relation == "off-label use":
                    explanations.append(f"{u_name} has off-label usage for {v_name}")
                else:
                    explanations.append(f"{u_name} links to {v_name} via '{relation}'")
            # Sub-sequential links build clauses connected by "which"
            else:
                if relation == "targets":
                    explanations.append(f"which targets the {v_name} protein")
                elif relation == "interacts_with":
                    explanations.append(f"which interacts with the {v_name} protein")
                elif relation == "associated_with":
                    explanations.append(f"which is genetically associated with {v_name}")
                elif relation == "indication":
                    explanations.append(f"which is clinically indicated for {v_name}")
                elif relation == "contraindication":
                    explanations.append(f"which is contraindicated for {v_name}")
                elif relation == "off-label use":
                    explanations.append(f"which has off-label usage for {v_name}")
                else:
                    explanations.append(f"which links to {v_name} via '{relation}'")
        except Exception:
            return f"Path: {path_str}"
            
    # Assemble clauses cleanly: "Clause 1, Clause 2, and Clause 3."
    if len(explanations) == 1:
        return explanations[0] + "."
    elif len(explanations) == 2:
        return f"{explanations[0]}, {explanations[1]}."
    else:
        return f"{explanations[0]}, " + ", ".join(explanations[1:-1]) + f", and {explanations[-1]}."

def retrieve_node_neighborhood(data, mappings, node_id: str, node_type: str, 
                               max_neighbors: int = 10) -> List[Dict[str, Any]]:
    """
    Step 4: Retrieves 1-hop biological neighbors directly from the PyG HeteroData tensors.
    
    For Beginners:
    - A "1-hop neighborhood" represents the immediate connections of a node.
    - For example, querying a drug's neighborhood returns its primary protein targets.
    - We scan the graph edge index arrays, extract matching target indices, and map
      them back to biological IDs and common names.
    """
    node2idx = mappings['node2idx']
    idx2node = mappings['idx2node']
    id2name = mappings['id2name']
    
    if node_id not in node2idx[node_type]:
        return []
        
    node_idx = node2idx[node_type][node_id]
    neighbors = []
    
    # Iterate through all relations defined in the HeteroData graph
    for edge_type in data.edge_types:
        src_type, rel_name, dst_type = edge_type
        if not hasattr(data[edge_type], 'edge_index') or data[edge_type].edge_index is None:
            continue
        edge_index = data[edge_type].edge_index
        
        # If the queried node matches the source type, check outbound connections
        if src_type == node_type:
            matches = (edge_index[0] == node_idx).nonzero(as_tuple=True)[0]
            for idx in matches[:max_neighbors]:
                neighbor_idx = edge_index[1, idx].item()
                neighbor_id = idx2node[dst_type][neighbor_idx]
                neighbor_name = id2name.get(neighbor_id, neighbor_id)
                neighbors.append({
                    "neighbor_id": neighbor_id,
                    "neighbor_name": neighbor_name,
                    "neighbor_type": dst_type,
                    "relation": rel_name,
                    "direction": "outbound"
                })
                
        # If the queried node matches the destination type, check inbound connections
        if dst_type == node_type:
            matches = (edge_index[1] == node_idx).nonzero(as_tuple=True)[0]
            for idx in matches[:max_neighbors]:
                neighbor_idx = edge_index[0, idx].item()
                neighbor_id = idx2node[src_type][neighbor_idx]
                neighbor_name = id2name.get(neighbor_id, neighbor_id)
                neighbors.append({
                    "neighbor_id": neighbor_id,
                    "neighbor_name": neighbor_name,
                    "neighbor_type": src_type,
                    "relation": rel_name,
                    "direction": "inbound"
                })
                
    return neighbors[:max_neighbors]

# -----------------------------------------------------------------------------------------
# CLI Command Runner
# -----------------------------------------------------------------------------------------
def main(args):
    # Load mapped data cache
    data, mappings = get_mappings_and_graph(args.data_path)
    
    # Build NetworkX representation
    G = build_explanation_network(data, mappings)
    
    results = {}
    
    # If drug & disease are queried, find and explain the path
    if args.disease and args.drug:
        path_str, hops = find_repurposing_path(G, args.drug, args.disease)
        explanation = generate_explanation_text(path_str)
        results["shortest_path"] = path_str
        results["explanation"] = explanation
        results["hops"] = hops
        
    # If a single node is queried, find its direct neighbors
    if args.node:
        ntype = args.node_type if args.node_type else "drug"
        neighbors = retrieve_node_neighborhood(data, mappings, args.node, ntype, max_neighbors=args.limit)
        results["neighborhood"] = neighbors
        results["node_queried"] = args.node
        results["node_type"] = ntype
        
    # Print formatted output JSON to standard out
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Query GNN predictions explainability and neighbor elements")
    parser.add_argument('--drug', type=str, help="Source drug node ID (e.g. 'drug:DB00254')")
    parser.add_argument('--disease', type=str, help="Destination disease node ID (e.g. 'disease:11913_...')")
    parser.add_argument('--node', type=str, help="Node ID to query neighbors (e.g. 'drug:DB00262')")
    parser.add_argument('--node_type', type=str, choices=['drug', 'disease', 'gene/protein'], help="Node type of queried node")
    parser.add_argument('--limit', type=int, default=10, help="Max neighbor items to return")
    parser.add_argument('--data_path', type=str, default=r"c:\Users\Anjali Kashyap\OneDrive\Desktop\capstone\data\primekg.tab", help="Path to primekg.tab")
    
    args = parser.parse_args()
    main(args)
