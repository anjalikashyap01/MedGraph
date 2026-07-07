import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, SAGEConv, HGTConv, Linear

class BaselineHeteroGNN(nn.Module):
    """
    Baseline Heterogeneous GNN using PyTorch Geometric HeteroConv with SAGEConv.
    """
    def __init__(self, hidden_channels, num_layers, metadata):
        super().__init__()
        self.convs = nn.ModuleList()
        
        # Build multi-layer HeteroConv
        for _ in range(num_layers):
            conv_dict = {}
            for edge_type in metadata[1]:
                # Each relation uses a SAGEConv layer
                conv_dict[edge_type] = SAGEConv((-1, -1), hidden_channels, aggr='mean')
            
            # Combine individual edge convs into a HeteroConv
            self.convs.append(HeteroConv(conv_dict, aggr='sum'))

    def forward(self, x_dict, edge_index_dict):
        for conv in self.convs:
            x_dict = conv(x_dict, edge_index_dict)
            x_dict = {key: F.relu(x) for key, x in x_dict.items()}
            x_dict = {key: F.dropout(x, p=0.2, training=self.training) for key, x in x_dict.items()}
        return x_dict


class HGTHeteroGNN(nn.Module):
    """
    Upgraded Heterogeneous Graph Transformer (HGT) for heterogeneous graph representation.
    """
    def __init__(self, hidden_channels, num_layers, num_heads, metadata):
        super().__init__()
        
        # Initial projection to hidden_channels for each node type
        self.lin_dict = nn.ModuleDict()
        for node_type in metadata[0]:
            self.lin_dict[node_type] = Linear(-1, hidden_channels)
            
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(HGTConv(hidden_channels, hidden_channels, metadata, num_heads))

    def forward(self, x_dict, edge_index_dict):
        # Project features to hidden dimension first
        x_dict = {node_type: F.gelu(self.lin_dict[node_type](x)) for node_type, x in x_dict.items()}
        
        for conv in self.convs:
            x_dict = conv(x_dict, edge_index_dict)
            x_dict = {node_type: F.dropout(x, p=0.2, training=self.training) for node_type, x in x_dict.items()}
            
        return x_dict


class BilinearLinkPredictor(nn.Module):
    """
    Bilinear Decoder for predicting link existence between Drug and Disease node embeddings.
    Score = sigmoid( z_drug^T * W * z_disease )
    """
    def __init__(self, hidden_channels):
        super().__init__()
        self.W = nn.Parameter(torch.empty(hidden_channels, hidden_channels))
        nn.init.xavier_uniform_(self.W)

    def forward(self, z_src, z_dst):
        # Compute bilinear product: z_src^T * W * z_dst
        # Shape: [num_edges, hidden_channels] * [hidden_channels, hidden_channels] -> [num_edges, hidden_channels]
        mult = torch.matmul(z_src, self.W)
        # Element-wise product and sum over hidden dimension
        score = torch.sum(mult * z_dst, dim=-1)
        return score


class MedGraphModel(nn.Module):
    """
    Full pipeline combining GNN encoder (GCN/SAGE or HGT) with Bilinear Link Predictor.
    """
    def __init__(self, hidden_channels, num_layers, metadata, model_type='hgt', num_heads=4):
        super().__init__()
        self.model_type = model_type.lower()
        
        # Embeddings for nodes to serve as learnable initial features
        # PrimeKG nodes are initialized as learnable parameters since features are sparse
        self.drug_emb = nn.Embedding(metadata[2]['num_nodes_drug'], hidden_channels)
        self.disease_emb = nn.Embedding(metadata[2]['num_nodes_disease'], hidden_channels)
        self.gene_emb = nn.Embedding(metadata[2]['num_nodes_gene'], hidden_channels)
        
        if self.model_type == 'hgt':
            self.encoder = HGTHeteroGNN(hidden_channels, num_layers, num_heads, (metadata[0], metadata[1]))
        elif self.model_type == 'gcn' or self.model_type == 'sage':
            self.encoder = BaselineHeteroGNN(hidden_channels, num_layers, (metadata[0], metadata[1]))
        else:
            raise ValueError(f"Unknown model type: {model_type}")
            
        self.decoder = BilinearLinkPredictor(hidden_channels)

    def forward(self, edge_index_dict, query_edge_index):
        """
        Forward pass for training/evaluation on query edges.
        query_edge_index: [2, num_query_edges] representing (drug_idx, disease_idx) pairs to score.
        """
        # 1. Retrieve initial embeddings
        x_dict = {
            'drug': self.drug_emb.weight,
            'disease': self.disease_emb.weight,
            'gene': self.gene_emb.weight
        }
        
        # 2. Run GNN encoder to get contextualized node embeddings
        z_dict = self.encoder(x_dict, edge_index_dict)
        
        # 3. Decode scores for queried drug-disease pairs
        src_idx, dst_idx = query_edge_index[0], query_edge_index[1]
        z_drug = z_dict['drug'][src_idx]
        z_disease = z_dict['disease'][dst_idx]
        
        scores = self.decoder(z_drug, z_disease)
        return scores

    def get_embeddings(self, edge_index_dict):
        """
        Helper function to get updated node embeddings for all nodes.
        """
        x_dict = {
            'drug': self.drug_emb.weight,
            'disease': self.disease_emb.weight,
            'gene': self.gene_emb.weight
        }
        return self.encoder(x_dict, edge_index_dict)
