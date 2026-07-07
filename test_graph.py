import unittest
import os
import torch
from torch_geometric.data import HeteroData

# Local module imports
from data_loader import get_mappings_and_graph
from model import PrimeKGGNN
from query_parser import extract_disease_name
from validator import validate_disease_name
from agent import AIMedicalResearchAgent

# Import config constants
from config import RAW_DATA_PATH, EMBEDDING_DIM, HIDDEN_DIM, OUT_DIM

class TestPrimeKGGNNPipeline(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        cls.data_path = RAW_DATA_PATH
        cls.embed_dim = EMBEDDING_DIM
        cls.hidden_dim = HIDDEN_DIM
        cls.out_dim = OUT_DIM
        
        # Load preprocessed graph (should load from cache instantly)
        cls.data, cls.mappings = get_mappings_and_graph(cls.data_path, embed_dim=cls.embed_dim)

    def test_data_loader_structure(self):
        """
        Verify the loader constructs the correct PyG HeteroData structure.
        """
        self.assertIsInstance(self.data, HeteroData)
        
        # Check node types
        self.assertIn('drug', self.data.node_types)
        self.assertIn('disease', self.data.node_types)
        self.assertIn('gene/protein', self.data.node_types)
        
        # Check node features shape
        self.assertEqual(self.data['drug'].x.size(1), self.embed_dim)
        self.assertEqual(self.data['disease'].x.size(1), self.embed_dim)
        self.assertEqual(self.data['gene/protein'].x.size(1), self.embed_dim)

        # Check edge types
        edge_types = self.data.edge_types
        self.assertIn(('drug', 'indication', 'disease'), edge_types)
        self.assertIn(('drug', 'drug_protein', 'gene/protein'), edge_types)
        self.assertIn(('disease', 'disease_protein', 'gene/protein'), edge_types)

    def test_mappings(self):
        """
        Verify vocabulary mappings and node-to-index tracking.
        """
        self.assertIn('node2idx', self.mappings)
        self.assertIn('idx2node', self.mappings)
        self.assertIn('id2name', self.mappings)
        
        # Verify sizes match
        for nt in ['drug', 'disease', 'gene/protein']:
            self.assertEqual(len(self.mappings['node2idx'][nt]), len(self.mappings['idx2node'][nt]))

    def test_model_forward_pass(self):
        """
        Verify that model forward pass runs and produces correct outputs.
        """
        model = PrimeKGGNN(
            metadata=self.data.metadata(),
            in_channels=self.embed_dim,
            hidden_channels=self.hidden_dim,
            out_channels=self.out_dim
        )
        
        model.eval()
        
        # Create a mock batch of 5 edge labels to test forward pass
        num_drugs = self.data['drug'].num_nodes
        num_diseases = self.data['disease'].num_nodes
        
        mock_src = torch.randint(0, num_drugs, (5,))
        mock_dst = torch.randint(0, num_diseases, (5,))
        mock_edge_label_index = torch.stack([mock_src, mock_dst], dim=0)
        
        with torch.no_grad():
            scores = model(
                self.data.x_dict,
                self.data.edge_index_dict,
                mock_edge_label_index,
                src_type='drug',
                dst_type='disease'
            )
            
        self.assertEqual(scores.dim(), 1)
        self.assertEqual(scores.size(0), 5)
        self.assertTrue(torch.is_floating_point(scores))

    def test_query_parsing(self):
        """
        Verify the regex natural language parser extracts disease names correctly.
        """
        q1 = "suggest treatments for Parkinson's disease"
        self.assertEqual(extract_disease_name(q1), "Parkinson disease")
        
        q2 = "What are the candidates for Alzheimer's?"
        self.assertEqual(extract_disease_name(q2), "Alzheimer")

    def test_disease_validation(self):
        """
        Verify validation of valid/invalid diseases and Jaccard spelling suggestions.
        """
        disease_node2idx = self.mappings['node2idx']['disease']
        id2name = self.mappings['id2name']
        
        # 1. Valid disease check
        res_valid = validate_disease_name("Alzheimer disease", disease_node2idx, id2name)
        self.assertTrue(res_valid["is_valid"])
        self.assertEqual(res_valid["disease_name"], "Alzheimer disease")
        
        # 2. Invalid disease match suggestions check
        res_invalid = validate_disease_name("Alzheemer", disease_node2idx, id2name)
        self.assertFalse(res_invalid["is_valid"])
        self.assertIn("Alzheimer disease", res_invalid["suggestions"])

    def test_agent_initialization(self):
        """
        Verify AIMedicalResearchAgent properties loading and structure.
        """
        model_path = "./models/primekg_gnn.pt"
        agent = AIMedicalResearchAgent(self.data_path, model_path)
        
        # Check defaults
        self.assertEqual(agent.embed_dim, 64)
        self.assertIsNone(agent.data)
        self.assertIsNone(agent.mappings)

if __name__ == '__main__':
    unittest.main()
