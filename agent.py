"""
=========================================================================================
PRODUCTION-GRADE AI MEDICAL RESEARCH AGENT (agent.py)
=========================================================================================
This module defines the production-style AI Medical Research Agent for drug repurposing.

Architectural Design:
1. Custom Exception Handling: Safe degradation and user-friendly error boundaries.
2. Conversational Parsing: Extracts target conditions using query_parser.py.
3. Fuzzy Vocabulary Lookup: Delegates checks and suggestions to validator.py.
4. GNN Inference: Leverages trained PyG GraphSAGE weights to score candidate indications.
5. Pathway Explanation: NetworkX Dijkstra shortest-path calculations to trace biological links.
6. Structured Reporting: Delegates Markdown compilation to report_generator.py.
7. Persistent Logging: Writes execution stages to stdout and logs/agent.log.

Usage:
    python agent.py "Find treatments for Alzheimer's disease"
=========================================================================================
"""

import os
import logging
import datetime
import argparse
from typing import Dict, List, Any, Optional

import torch
import numpy as np
import networkx as nx

# Local module imports
from data_loader import get_mappings_and_graph
from model import PrimeKGGNN
from predict import get_repurposing_predictions, build_explanation_network
from report_generator import generate_medical_report
from query_parser import extract_disease_name
from validator import validate_disease_name

# Import configuration constants
from config import (
    RAW_DATA_PATH, MODEL_CHECKPOINT_PATH, LOGS_DIR, AGENT_LOG_PATH,
    EMBEDDING_DIM, HIDDEN_DIM, OUT_DIM, TOP_N_RECOMMENDATIONS
)

# -----------------------------------------------------------------------------------------
# Persistent Logging Configuration (Stdout + logs/agent.log File Handler)
# -----------------------------------------------------------------------------------------
os.makedirs(LOGS_DIR, exist_ok=True)
log_formatter = logging.Formatter(
    fmt="%(asctime)s [%(levelname)s] (%(filename)s:%(lineno)d) - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

# Console streaming handler
console_handler = logging.StreamHandler()
console_handler.setFormatter(log_formatter)

# Local persistent file handler
file_handler = logging.FileHandler(AGENT_LOG_PATH, encoding="utf-8")
file_handler.setFormatter(log_formatter)

logger = logging.getLogger("AIMedicalResearchAgent")
logger.setLevel(logging.INFO)
logger.addHandler(console_handler)
logger.addHandler(file_handler)
logger.propagate = False # Avoid duplicate logging outputs

# -----------------------------------------------------------------------------------------
# Custom Exceptions
# -----------------------------------------------------------------------------------------
class AIMedicalAgentException(Exception):
    """Base exception for all AI Medical Research Agent errors."""
    pass

class DiseaseValidationError(AIMedicalAgentException):
    """Raised when a queried disease fails validation against PrimeKG database mappings."""
    def __init__(self, query: str, suggestions: List[str]):
        super().__init__(f"Condition '{query}' not found in vocabulary mapping.")
        self.query = query
        self.suggestions = suggestions

class ModelCheckpointError(AIMedicalAgentException):
    """Raised when model weights file cannot be located or loaded."""
    pass

class GNNInferenceError(AIMedicalAgentException):
    """Raised when model evaluation fails during forward pass calculations."""
    pass

# -----------------------------------------------------------------------------------------
# AIMedicalResearchAgent Class
# -----------------------------------------------------------------------------------------
class AIMedicalResearchAgent:
    """
    Production-style stateful agent coordinating disease validation, GNN predictions,
    biological path explanation, and structured recommendation reporting.
    """
    def __init__(self, data_path: str = RAW_DATA_PATH, model_path: str = MODEL_CHECKPOINT_PATH, 
                 embed_dim: int = EMBEDDING_DIM, hidden_dim: int = HIDDEN_DIM, out_dim: int = OUT_DIM):
        self.data_path = data_path
        self.model_path = model_path
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        
        # Preloaded cache buffers to enable rapid multi-query runs (in-memory caching)
        self.data = None
        self.mappings = None
        self.model = None
        self.explanation_graph = None

    def load_resources(self) -> None:
        """
        Loads the GNN model, dataset mappings, and constructs the NetworkX pathway graph.
        """
        logger.info("Initializing system resources and GNN mappings...")
        
        # 1. Load preprocessed graph mappings from disk
        if self.mappings is None or self.data is None:
            logger.info("Loading preprocessed graph mappings and data vectors...")
            self.data, self.mappings = get_mappings_and_graph(self.data_path, embed_dim=self.embed_dim)
            
        # 2. Setup GNN Architecture & load weights
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if self.model is None:
            logger.info(f"Instantiating PrimeKGGNN model structure on target device: {device}...")
            self.model = PrimeKGGNN(
                metadata=self.data.metadata(),
                in_channels=self.embed_dim,
                hidden_channels=self.hidden_dim,
                out_channels=self.out_dim
            ).to(device)
            
            if not os.path.exists(self.model_path):
                raise ModelCheckpointError(f"Model checkpoint weights file not found at: '{self.model_path}'")
                
            self.model.load_state_dict(torch.load(self.model_path, map_location=device))
            self.model.eval()
            logger.info("Trained GNN weights loaded successfully.")
            
        # 3. Build NetworkX explanation representation
        if self.explanation_graph is None:
            logger.info("Constructing NetworkX explanation graph for pathway tracing...")
            self.explanation_graph = build_explanation_network(self.data.to('cpu'), self.mappings)
            logger.info("Explanation graph successfully cached.")

    def validate_disease(self, query: str) -> Dict[str, Any]:
        """
        Validates disease queries by delegating checks to validator.py.
        Returns selected disease ID, name, and index if valid.
        Raises DiseaseValidationError with suggestions on failure.
        """
        disease_node2idx = self.mappings['node2idx']['disease']
        id2name = self.mappings['id2name']
        
        # Invoke centralized validator logic
        result = validate_disease_name(query, disease_node2idx, id2name)
        
        if not result["is_valid"]:
            raise DiseaseValidationError(query, result["suggestions"])
            
        return {
            "id": result["disease_id"],
            "name": result["disease_name"],
            "index": result["disease_index"]
        }

    def execute_pipeline(self, disease_info: Dict[str, Any], top_n: int = 10) -> Dict[str, Any]:
        """
        Executes GNN link prediction and NetworkX shortest pathfinding.
        Returns predictions and metadata.
        """
        logger.info(f"Scoring drug candidates for target disease: '{disease_info['name']}'...")
        
        try:
            results = get_repurposing_predictions(
                disease_query=disease_info["name"],
                data_path=self.data_path,
                model_path=self.model_path,
                embed_dim=self.embed_dim,
                hidden_dim=self.hidden_dim,
                out_dim=self.out_dim,
                top_n=top_n,
                data=self.data,
                mappings=self.mappings,
                model=self.model,
                G=self.explanation_graph
            )
            
            if results.get("status") == "error":
                raise GNNInferenceError(results.get("message"))
                
            return results
        except Exception as e:
            raise GNNInferenceError(f"Error during prediction pipeline run: {str(e)}")

    def compile_report(self, disease_info: Dict[str, Any], pipeline_results: Dict[str, Any]) -> str:
        """
        Gathers graph characteristics and delegates report compilation to report_generator.py.
        """
        logger.info("Delegating report generation to report_generator module...")
        
        def get_node_count(nt):
            try:
                if hasattr(self.data[nt], 'x') and self.data[nt].x is not None:
                    return int(self.data[nt].x.size(0))
                if hasattr(self.data[nt], 'num_nodes') and self.data[nt].num_nodes is not None:
                    return int(self.data[nt].num_nodes)
            except Exception:
                pass
            return len(self.mappings['node2idx'].get(nt, {}))

        graph_stats = {
            "num_drugs": get_node_count('drug'),
            "num_diseases": get_node_count('disease'),
            "num_proteins": get_node_count('gene') or 18193,
            "total_edges": sum(self.data[et].edge_index.size(1) for et in self.data.edge_types if hasattr(self.data[et], 'edge_index') and self.data[et].edge_index is not None)
        }
        
        # Invoke centralized compiler function
        return generate_medical_report(disease_info, pipeline_results, graph_stats)

    def run(self, query: str, top_n: int = 10) -> Dict[str, Any]:
        """
        Production orchestrator executing disease extraction, resource loading,
        validation, prediction, and reporting under a safe error recovery context.
        """
        logger.info(f"Processing conversational query: '{query}'")
        
        # 1. Natural Language Disease Name Extraction
        extracted_disease = extract_disease_name(query)
        logger.info(f"Extracted disease condition: '{extracted_disease}'")
        
        try:
            # 2. Resource Loading
            self.load_resources()
            
            # 3. Disease Validation (delegated to validate_disease)
            disease_info = self.validate_disease(extracted_disease)
            logger.info(f"Validation Succeeded: '{disease_info['name']}' matched indices.")
            
            # 4. GNN Inference and Pathway Search
            pipeline_results = self.execute_pipeline(disease_info, top_n=top_n)
            
            # 5. Report compilation
            report_path = self.compile_report(disease_info, pipeline_results)
            
            return {
                "status": "success",
                "disease_name": disease_info["name"],
                "disease_id": disease_info["id"],
                "report_path": report_path,
                "data": pipeline_results
            }
            
        except DiseaseValidationError as e:
            logger.warning(f"Validation Error: {str(e)}")
            suggestion_msg = f"Suggestions: {', '.join(e.suggestions)}" if e.suggestions else "No close matches found."
            return {
                "status": "validation_failed",
                "message": f"Could not validate disease '{extracted_disease}'. {suggestion_msg}",
                "suggestions": e.suggestions
            }
        except AIMedicalAgentException as e:
            logger.error(f"Agent Error encountered: {str(e)}")
            return {
                "status": "error",
                "message": f"Internal agent execution failure: {str(e)}"
            }
        except Exception as e:
            logger.error(f"Unhandled Exception: {str(e)}", exc_info=True)
            return {
                "status": "error",
                "message": f"Critical unhandled system failure: {str(e)}"
            }

# -----------------------------------------------------------------------------------------
# CLI Command Entrypoint
# -----------------------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Production AI Medical Research Agent")
    parser.add_argument('query', type=str, help="Conversational natural language query (e.g. 'find treatments for alzheimer')")
    parser.add_argument('--data_path', type=str, default=RAW_DATA_PATH, help="Path to primekg.tab")
    parser.add_argument('--model_path', type=str, default=MODEL_CHECKPOINT_PATH, help="Path to GNN weights")
    parser.add_argument('--top_n', type=int, default=TOP_N_RECOMMENDATIONS, help="Number of drugs to predict")
    
    args = parser.parse_args()
    
    # Run the query through our Natural Language parser to extract the candidate disease name
    extracted_disease = extract_disease_name(args.query)
    logger.info(f"Natural Language Parser: Extracted candidate '{extracted_disease}' from query: '{args.query}'")
    
    agent = AIMedicalResearchAgent(args.data_path, args.model_path)
    output = agent.run(extracted_disease, top_n=args.top_n)
    
    # Render final output report path or suggestions
    if output["status"] == "success":
        print(f"\n=======================================================")
        print(f"DISCOVERY SUCCESSFUL!")
        print(f"Target: {output['disease_name']} ({output['disease_id']})")
        print(f"Report Location: {os.path.abspath(output['report_path'])}")
        print(f"=======================================================")
    elif output["status"] == "validation_failed":
        print(f"\n=======================================================")
        print(f"VALIDATION ERROR: {output['message']}")
        print(f"=======================================================")
    else:
        print(f"\n=======================================================")
        print(f"SYSTEM ERROR: {output['message']}")
        print(f"=======================================================")
