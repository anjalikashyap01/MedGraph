import torch
import torch.nn as nn
from torch_geometric.nn import SAGEConv, HeteroConv

class PrimeKGGNN(nn.Module):
    """
    Explicit Heterogeneous GNN model designed for link prediction over PrimeKG:
    1. Encoder: 2 convolving layers of HeteroConv wrapping standard SAGEConv operators.
    2. Decoder: A regularized bilinear MLP convolving predictions on target node pairs.
    """
    def __init__(self, metadata, in_channels, hidden_channels, out_channels):
        super().__init__()
        
        # Conv Layer 1: Aggregate messages across local neighborhoods
        self.conv1 = HeteroConv({
            edge_type: SAGEConv(in_channels, hidden_channels)
            for edge_type in metadata[1]
        }, aggregate='mean')
        
        # Conv Layer 2: Aggregate 2-hop contextual neighborhood patterns
        self.conv2 = HeteroConv({
            edge_type: SAGEConv(hidden_channels, out_channels)
            for edge_type in metadata[1]
        }, aggregate='mean')
        
        # Relational decoder MLP projecting concatenated node pairs into logits
        self.decoder = nn.Sequential(
            nn.Linear(out_channels * 2, hidden_channels),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_channels, 1)
        )

    def encode(self, x_dict, edge_index_dict):
        """
        Executes convolving GNN message passing blocks.
        Returns updated latent representation dictionaries per entity type.
        """
        # Layer 1 message aggregation
        x_dict = self.conv1(x_dict, edge_index_dict)
        x_dict = {key: x.relu() for key, x in x_dict.items()}
        
        # Layer 2 message aggregation
        x_dict = self.conv2(x_dict, edge_index_dict)
        return x_dict

    def decode(self, h_src, h_dst, edge_label_index):
        """
        Evaluates logits for target edges (u, v) using node representation vectors.
        """
        # Slice representations for starting nodes (drugs) and ending nodes (diseases)
        src_nodes = h_src[edge_label_index[0]]
        dst_nodes = h_dst[edge_label_index[1]]
        
        # Concatenate node vectors and project through decoding MLP
        joint_representation = torch.cat([src_nodes, dst_nodes], dim=-1)
        logits = self.decoder(joint_representation)
        
        # Remove trailing dimension, returning shape (num_edges,)
        return logits.squeeze(-1)

    def forward(self, x_dict, edge_index_dict, edge_label_index, src_type='drug', dst_type='disease'):
        """
        Coordinates full convolving forward pass operations: Encode -> Decode.
        """
        h_dict = self.encode(x_dict, edge_index_dict)
        return self.decode(h_dict[src_type], h_dict[dst_type], edge_label_index)
