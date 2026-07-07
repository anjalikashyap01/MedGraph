import os
import argparse
import pickle
import torch
import networkx as nx
import matplotlib.pyplot as plt

from data_loader import get_mappings_and_graph

def main(args):
    # 1. Load mappings and graph
    print("Loading graph data and mappings...")
    data, mappings = get_mappings_and_graph(args.data_path, embed_dim=args.embed_dim)
    
    node2idx = mappings['node2idx']
    idx2node = mappings['idx2node']
    id2name = mappings['id2name']
    
    # 2. Build a NetworkX graph from our HeteroData edges
    print("Building NetworkX representation of the biomedical network...")
    G = nx.Graph()
    
    # Track node types as attributes
    for nt in ['drug', 'disease', 'gene/protein']:
        for node_id in node2idx[nt].keys():
            name = id2name.get(node_id, node_id)
            G.add_node(node_id, type=nt, name=name)
            
    # Add edges from HeteroData
    # We only need forward edges for the homogeneous NetworkX graph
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
        
        for i in range(edge_index.size(1)):
            src_idx = edge_index[0, i].item()
            dst_idx = edge_index[1, i].item()
            src_id = src_idx2node[src_idx]
            dst_id = dst_idx2node[dst_idx]
            
            # Avoid duplicate edges or self loops in the paths
            if src_id != dst_id:
                G.add_edge(src_id, dst_id, relation=edge_label)

    # 3. Locate the drug and disease nodes
    drug_query = args.drug_query.lower()
    disease_query = args.disease_query.lower()
    
    matched_drugs = [n for n, d in G.nodes(data=True) if d['type'] == 'drug' and drug_query in d['name'].lower()]
    matched_diseases = [n for n, d in G.nodes(data=True) if d['type'] == 'disease' and disease_query in d['name'].lower()]
    
    if not matched_drugs:
        print(f"Error: No drug found matching '{args.drug_query}'")
        return
    if not matched_diseases:
        print(f"Error: No disease found matching '{args.disease_query}'")
        return
        
    drug_id = matched_drugs[0]
    disease_id = matched_diseases[0]
    
    drug_name = G.nodes[drug_id]['name']
    disease_name = G.nodes[disease_id]['name']
    
    print(f"\nExplaining connection between:")
    print(f"  - Drug: {drug_name} (ID: {drug_id})")
    print(f"  - Disease: {disease_name} (ID: {disease_id})")
    
    # 4. Find shortest path(s)
    # We exclude direct indication/off-label edges since we want to find indirect pathways (repurposing mechanisms)
    # Let's temporarily copy the graph and remove direct drug-disease edges
    G_temp = G.copy()
    direct_edges = [(u, v) for u, v, d in G_temp.edges(data=True) 
                    if d.get('relation') in ['indication', 'off-label use', 'contraindication']
                    and ((G_temp.nodes[u]['type'] == 'drug' and G_temp.nodes[v]['type'] == 'disease') or 
                         (G_temp.nodes[v]['type'] == 'drug' and G_temp.nodes[u]['type'] == 'disease'))]
    
    G_temp.remove_edges_from(direct_edges)
    
    try:
        paths = list(nx.all_shortest_paths(G_temp, source=drug_id, target=disease_id))
        print(f"\nFound {len(paths)} shortest biological pathways (excluding direct indication edges):")
    except nx.NetworkXNoPath:
        print(f"No indirect path found between {drug_name} and {disease_name} in the knowledge graph.")
        return
        
    for idx, path in enumerate(paths[:3]): # Show top 3 shortest paths
        path_str = []
        for i in range(len(path) - 1):
            u, v = path[i], path[i+1]
            u_name = G.nodes[u]['name']
            v_name = G.nodes[v]['name']
            rel = G.edges[u, v]['relation']
            path_str.append(f"{u_name} --({rel})--> {v_name}")
        print(f"  Path {idx+1}: " + " | ".join(path_str))
        
    # 5. Visualize the subgraph containing the shortest paths
    # We will gather all nodes in the shortest paths
    path_nodes = set()
    for path in paths[:3]:
        path_nodes.update(path)
        
    # Add immediate target neighbors of the drug and disease to add context
    drug_neighbors = [n for n in G_temp.neighbors(drug_id) if G_temp.nodes[n]['type'] == 'gene/protein']
    disease_neighbors = [n for n in G_temp.neighbors(disease_id) if G_temp.nodes[n]['type'] == 'gene/protein']
    
    # Limit extra neighbors to keep plot readable
    path_nodes.update(drug_neighbors[:3])
    path_nodes.update(disease_neighbors[:3])
    
    subgraph = G.subgraph(path_nodes)
    
    # Set up matplotlib plot
    plt.figure(figsize=(12, 8))
    pos = nx.spring_layout(subgraph, seed=42, k=0.8)
    
    # Group nodes by type for color coding
    drugs = [n for n in subgraph.nodes() if G.nodes[n]['type'] == 'drug']
    diseases = [n for n in subgraph.nodes() if G.nodes[n]['type'] == 'disease']
    proteins = [n for n in subgraph.nodes() if G.nodes[n]['type'] == 'gene/protein']
    
    # Draw nodes
    nx.draw_networkx_nodes(subgraph, pos, nodelist=drugs, node_color='skyblue', node_size=1000, label='Drug')
    nx.draw_networkx_nodes(subgraph, pos, nodelist=diseases, node_color='salmon', node_size=1000, label='Disease')
    nx.draw_networkx_nodes(subgraph, pos, nodelist=proteins, node_color='lightgreen', node_size=600, label='Gene/Protein')
    
    # Draw edges
    nx.draw_networkx_edges(subgraph, pos, width=1.5, alpha=0.6, edge_color='gray')
    
    # Labels
    labels = {n: G.nodes[n]['name'] for n in subgraph.nodes()}
    nx.draw_networkx_labels(subgraph, pos, labels, font_size=8, font_weight='bold')
    
    # Edge labels
    edge_labels = {(u, v): d['relation'] for u, v, d in subgraph.edges(data=True)}
    nx.draw_networkx_edge_labels(subgraph, pos, edge_labels, font_size=7)
    
    plt.title(f"Repurposing Mechanism Pathway: {drug_name} and {disease_name}", fontsize=14, fontweight='bold')
    plt.legend(scatterpoints=1, loc='upper left')
    plt.axis('off')
    plt.tight_layout()
    
    # Save image
    output_image = f"explanation_{args.drug_query.replace(' ', '_')}_{args.disease_query.replace(' ', '_')}.png"
    plt.savefig(output_image, dpi=300)
    print(f"\nPathway visualization successfully saved to: {os.path.abspath(output_image)}")
    plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Find and visualize paths explaining drug-disease connections in PrimeKG")
    parser.add_argument('drug_query', type=str, help="Name of the drug (e.g. 'Doxycycline', 'Prednisolone')")
    parser.add_argument('disease_query', type=str, help="Name of the disease (e.g. 'Alzheimer', 'Diabetes')")
    parser.add_argument('--data_path', type=str, default=r"c:\Users\Anjali Kashyap\OneDrive\Desktop\capstone\data\primekg.tab", help="Path to raw primekg.tab")
    parser.add_argument('--embed_dim', type=int, default=64, help="Embedding dimension")
    
    args = parser.parse_args()
    main(args)
