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
    def __init__(self, disease_name: str, suggestions: List[str]):
        self.disease_name = disease_name
        self.suggestions = suggestions
        self.message = f"Validation failed for '{disease_name}' against Mondo/UMLS dictionary mappings."
        super().__init__(self.message)

# -----------------------------------------------------------------------------------------
# Orchestrator Class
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
        
        # Stateful lazy variables
        self.data = None
        self.mappings = None
        self.model = None
        self.G = None
        
    def load_resources(self):
        """Pre-caches the model weights, index mappings, and NetworkX explanation networks."""
        if self.data is not None and self.model is not None:
            return # Already pre-loaded
            
        logger.info("Agent: Loading PrimeKG data and indexing mappings...")
        self.data, self.mappings = get_mappings_and_graph(self.data_path, embed_dim=self.embed_dim)
        
        logger.info("Agent: Initializing convolving PyG HeteroGNN encoder/decoder...")
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = PrimeKGGNN(
            metadata=self.data.metadata(),
            in_channels=self.embed_dim,
            hidden_channels=self.hidden_dim,
            out_channels=self.out_dim
        ).to(device)
        
        if os.path.exists(self.model_path):
            logger.info(f"Agent: Loading trained convolving weights from checkpoint: {self.model_path}...")
            self.model.load_state_dict(torch.load(self.model_path, map_location=device))
        else:
            logger.warning(f"Agent: No checkpoint found at {self.model_path}. Running with random weights!")
            
        self.model.eval()
        
        logger.info("Agent: Constructing NetworkX explanation network...")
        self.G = build_explanation_network(self.data, self.mappings)
        logger.info("Agent: System pre-caching complete.")

    def run(self, query: str, top_n: int = TOP_N_RECOMMENDATIONS) -> Dict[str, Any]:
        """
        Coordinates the entire workflow using a state machine layout.
        Safe degradation and clean logging stream at every stage.
        """
        logger.info(f"--- Agent: Processing natural language query: '{query}' ---")
        try:
            # 1. Natural Language Processing & Cleansing
            extracted_disease = extract_disease_name(query)
            logger.info(f"Stage 1 (NLP): Extracted target disease candidate: '{extracted_disease}'")
            
            # Preload resources if not done
            self.load_resources()
            
            # 2. Disease Validation Check
            logger.info(f"Stage 2 (Validation): Validating '{extracted_disease}' against PrimeKG mappings...")
            disease_node2idx = self.mappings['node2idx']['disease']
            id2name = self.mappings['id2name']
            
            val_result = validate_disease_name(extracted_disease, disease_node2idx, id2name)
            
            if not val_result["is_valid"]:
                logger.warning(f"Stage 2 (Validation Failed): '{extracted_disease}' query missed indexes.")
                return {
                    "status": "validation_failed",
                    "message": f"Target condition '{extracted_disease}' not found in PrimeKG.",
                    "suggestions": val_result["suggestions"]
                }
                
            disease_info = {
                "id": val_result["disease_id"],
                "name": val_result["disease_name"],
                "index": val_result["disease_index"]
            }
            logger.info(f"Stage 2 (Validation Passed): Index {disease_info['index']} matched for: '{disease_info['name']}'")

            # 3. Model Prediction Execution
            logger.info(f"Stage 3 (Prediction): Executing convolving link prediction sweeps for top {top_n} candidates...")
            pipeline_results = self.execute_pipeline(disease_info, top_n=top_n)
            
            # 4. Report Compilation
            logger.info("Stage 4 (Reporting): Compiling Markdown recommendation report...")
            report_path = self.compile_report(disease_info, pipeline_results)
            
            logger.info("--- Agent: Executed end-to-end drug discovery successfully ---")
            return {
                "status": "success",
                "disease_name": disease_info["name"],
                "disease_id": disease_info["id"],
                "report_path": report_path,
                "data": pipeline_results["predictions"]
            }
            
        except Exception as e:
            logger.error(f"Agent Pipeline Execution Failed: {str(e)}", exc_info=True)
            return {
                "status": "error",
                "message": f"Discovery execution failure: {str(e)}"
            }

    def execute_pipeline(self, disease_info: Dict[str, Any], top_n: int) -> Dict[str, Any]:
        """Runs convolving representations scoring and traces pathways in NetworkX."""
        return get_repurposing_predictions(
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
            G=self.G
        )

    def compile_report(self, disease_info: Dict[str, Any], results: Dict[str, Any]) -> str:
        """Invokes the central Markdown compiler to write discovery results to disk."""
        return generate_medical_report(
            disease_name=disease_info["name"],
            disease_id=disease_info["id"],
            predictions=results["predictions"],
            output_dir=REPORTS_DIR
        )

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
