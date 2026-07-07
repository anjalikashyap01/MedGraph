import os
import pickle
import torch
import networkx as nx
import matplotlib.pyplot as plt

# Import data loader and configuration
from data_loader import get_mappings_and_graph
from config import RAW_DATA_PATH, EMBEDDING_DIM

def main():
    print("Loading graph data and mappings...")
    data_path = RAW_DATA_PATH
    data, mappings = get_mappings_and_graph(data_path, embed_dim=EMBEDDING_DIM)
    
    node2idx = mappings['node2idx']
    idx2node = mappings['idx2node']
    id2name = mappings['id2name']
    
    # 1. Select a disease to anchor the subgraph visualization
    # We will search for Alzheimer's disease in our disease vocabulary
    target_disease_name = "Alzheimer disease"
    target_disease_id = None
    
    for d_id, idx in node2idx['disease'].items():
        if id2name.get(d_id, "").lower() == target_disease_name.lower():
            target_disease_id = d_id
            target_disease_idx = idx
            break
            
    if target_disease_id is None:
        print(f"Error: Target disease '{target_disease_name}' not found. Selecting first disease instead.")
        target_disease_id = list(node2idx['disease'].keys())[0]
        target_disease_idx = 0
        target_disease_name = id2name.get(target_disease_id, "Unknown Disease")
        
    print(f"Selected anchor disease node: '{target_disease_name}' (ID: {target_disease_id})")

    # 2. Extract neighborhood nodes for the visual subgraph
    # We will gather:
    # - The disease node itself
    # - Up to 5 drugs that are indicated for this disease
    # - Up to 5 proteins/genes associated with this disease
    # - Up to 2 target genes for each of those drugs to show the overlap pathway
    
    subgraph_nodes = {'drug': set(), 'disease': {target_disease_id}, 'gene/protein': set()}
    
    # Direct indications (drug -> indication -> disease)
    ind_edges = data['drug', 'indication', 'disease'].edge_index
    drug_idx2node = idx2node['drug']
    indicated_count = 0
    for i in range(ind_edges.size(1)):
        d_idx = ind_edges[0, i].item()
        dis_idx = ind_edges[1, i].item()
        if dis_idx == target_disease_idx:
            drug_id = drug_idx2node[d_idx]
            subgraph_nodes['drug'].add(drug_id)
            indicated_count += 1
            if indicated_count >= 5: # Limit to 5 drugs to prevent clutter
                break
                
    # Direct disease associations (disease -> disease_protein -> gene/protein)
    assoc_edges = data['disease', 'disease_protein', 'gene/protein'].edge_index
    gp_idx2node = idx2node['gene/protein']
    assoc_count = 0
    for i in range(assoc_edges.size(1)):
        dis_idx = assoc_edges[0, i].item()
        gp_idx = assoc_edges[1, i].item()
        if dis_idx == target_disease_idx:
            gp_id = gp_idx2node[gp_idx]
            subgraph_nodes['gene/protein'].add(gp_id)
            assoc_count += 1
            if assoc_count >= 5: # Limit to 5 proteins
                break

    # Drug targets for our selected drugs (drug -> drug_protein -> gene/protein)
    target_edges = data['drug', 'drug_protein', 'gene/protein'].edge_index
    for drug_id in subgraph_nodes['drug']:
        drug_idx = node2idx['drug'][drug_id]
        tgt_count = 0
        for i in range(target_edges.size(1)):
            d_idx = target_edges[0, i].item()
            gp_idx = target_edges[1, i].item()
            if d_idx == drug_idx:
                gp_id = gp_idx2node[gp_idx]
                subgraph_nodes['gene/protein'].add(gp_id)
                tgt_count += 1
                if tgt_count >= 2: # Max 2 targets per drug
                    break

    # 3. Construct a NetworkX Graph representing this local subgraph
    print("Constructing NetworkX subgraph...")
    G = nx.Graph()
    
    # Add nodes to graph with attributes for styling
    for nt, ids in subgraph_nodes.items():
        for n_id in ids:
            name = id2name.get(n_id, n_id)
            G.add_node(n_id, type=nt, name=name)
            
    # Helper to add valid edges that exist between our selected nodes
    def add_subgraph_edges(src_type, rel_name, dst_type, label):
        edge_index = data[src_type, rel_name, dst_type].edge_index
        src_map = idx2node[src_type]
        dst_map = idx2node[dst_type]
        for i in range(edge_index.size(1)):
            u_idx = edge_index[0, i].item()
            v_idx = edge_index[1, i].item()
            u_id = src_map[u_idx]
            v_id = dst_map[v_idx]
            # Only add edges where both endpoints are in our subgraph nodes
            if u_id in G.nodes and v_id in G.nodes:
                G.add_edge(u_id, v_id, relation=label)

    add_subgraph_edges('drug', 'indication', 'disease', 'indication')
    add_subgraph_edges('drug', 'drug_protein', 'gene/protein', 'targets')
    add_subgraph_edges('disease', 'disease_protein', 'gene/protein', 'associated_with')
    add_subgraph_edges('gene/protein', 'protein_protein', 'gene/protein', 'interacts_with')

    # 4. Draw the Graph using Matplotlib
    print("Drawing graph figure...")
    plt.figure(figsize=(12, 10))
    
    # Set up node positions using Spring Layout (force-directed)
    pos = nx.spring_layout(G, seed=100, k=0.9)
    
    # Group nodes by type for distinct color coding
    drugs = [n for n in G.nodes if G.nodes[n]['type'] == 'drug']
    diseases = [n for n in G.nodes if G.nodes[n]['type'] == 'disease']
    proteins = [n for n in G.nodes if G.nodes[n]['type'] == 'gene/protein']
    
    # Color definition (Premium Palette)
    # Sky Blue for Drugs, Soft Coral for Diseases, Pale Green for Proteins
    nx.draw_networkx_nodes(G, pos, nodelist=drugs, node_color='skyblue', node_size=1200, label='Drug')
    nx.draw_networkx_nodes(G, pos, nodelist=diseases, node_color='salmon', node_size=1500, label='Disease')
    nx.draw_networkx_nodes(G, pos, nodelist=proteins, node_color='lightgreen', node_size=750, label='Gene/Protein')
    
    # Draw edges with transparency
    nx.draw_networkx_edges(G, pos, width=1.5, alpha=0.5, edge_color='gray')
    
    # Label nodes with their biological names
    labels = {n: G.nodes[n]['name'] for n in G.nodes}
    nx.draw_networkx_labels(G, pos, labels, font_size=8, font_weight='bold')
    
    # Label edges with their relation types
    edge_labels = {(u, v): d['relation'] for u, v, d in G.edges(data=True)}
    nx.draw_networkx_edge_labels(G, pos, edge_labels, font_size=7)
    
    plt.title(f"PrimeKG Subgraph Centered on {target_disease_name}", fontsize=14, fontweight='bold', pad=15)
    plt.legend(scatterpoints=1, loc='upper right', frameon=True)
    plt.axis('off')
    plt.tight_layout()
    
    # 5. Save figure as PNG
    output_filename = "primekg_subgraph.png"
    plt.savefig(output_filename, dpi=300)
    print(f"Graph visualization saved to: {os.path.abspath(output_filename)}")
    plt.close()

if __name__ == "__main__":
    main()
