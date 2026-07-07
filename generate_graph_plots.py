"""
=========================================================================================
GRAPH STATISTICS PLOT INITIATOR (generate_graph_plots.py)
=========================================================================================
This script queries the cached PyG HeteroData sub-network, extracts node and edge type
cardinalities, and calls visualize.py to generate models/graph_stats.png.
=========================================================================================
"""

import os
from data_loader import get_mappings_and_graph
from visualization import plot_graph_statistics
from config import RAW_DATA_PATH, GRAPH_STATS_PATH

def main():
    print("--- Extracting Graph Statistics for Visualizations ---")
    
    # 1. Load preprocessed graph using raw data path default from config
    data, mappings = get_mappings_and_graph(RAW_DATA_PATH)
    
    # 2. Extract node counts
    node_counts = {
        "drug": data['drug'].num_nodes,
        "disease": data['disease'].num_nodes,
        "gene/protein": data['gene/protein'].num_nodes
    }
    
    # 3. Extract edge counts
    edge_counts = {}
    for edge_type in data.edge_types:
        src, rel, dst = edge_type
        count = data[edge_type].edge_index.size(1)
        edge_counts[edge_type] = count
        
    print(f"Node Counts: {node_counts}")
    print(f"Edge Counts: {edge_counts}")
    
    # 4. Generate and save plot automatically to target config location
    plot_graph_statistics(node_counts, edge_counts, GRAPH_STATS_PATH)
    print(f"Graph statistics chart exported successfully to: {os.path.abspath(GRAPH_STATS_PATH)}")

if __name__ == "__main__":
    main()
