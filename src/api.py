"""
=========================================================================================
FASTAPI REST BACKEND SYSTEM (api.py)
=========================================================================================
Author: Anjali Kashyap
Purpose: Exposes GNN link prediction and agent orchestration via REST API endpoints.

Endpoints:
- GET  /health   : Diagnostic health checks and versions.
- POST /predict  : Coordinates NLP disease validation and GNN prediction scoring.
- GET  /metrics  : Returns model parameters, splits, and test set performance indicators.
- GET  /graph    : Extracts local drug-protein-disease NetworkX sub-graphs in JSON format.
- GET  /report   : Downloads compiled medical repurposing recommendation reports.
- GET  /logs     : Streams active logs from logs/agent.log file.
=========================================================================================
"""

import os
import datetime
from typing import Optional
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import torch

# Local module imports
from agent import AIMedicalResearchAgent
from query_parser import extract_disease_name
from validator import validate_disease_name
from explain import retrieve_node_neighborhood
from config import (
    RAW_DATA_PATH, MODEL_CHECKPOINT_PATH, EMBEDDING_DIM, HIDDEN_DIM, OUT_DIM,
    TOP_N_RECOMMENDATIONS, AGENT_LOG_PATH, REPORTS_DIR, VAL_SPLIT, TEST_SPLIT
)

# -----------------------------------------------------------------------------------------
# FastAPI Instantiation & CORS Policies Configuration
# -----------------------------------------------------------------------------------------
app = FastAPI(
    title="PrimeKG Drug Repurposing GNN API",
    description="A GNN-based link prediction pipeline and explainable AI agent for precision medicine",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the stateful orchestrator agent
agent = AIMedicalResearchAgent(
    data_path=RAW_DATA_PATH,
    model_path=MODEL_CHECKPOINT_PATH,
    embed_dim=EMBEDDING_DIM,
    hidden_dim=HIDDEN_DIM,
    out_dim=OUT_DIM
)

# -----------------------------------------------------------------------------------------
# Pydantic Input/Output Schemas
# -----------------------------------------------------------------------------------------
class PredictionRequest(BaseModel):
    query: str
    top_n: Optional[int] = TOP_N_RECOMMENDATIONS

# -----------------------------------------------------------------------------------------
# REST API Endpoints Definitions
# -----------------------------------------------------------------------------------------
@app.get("/health")
def health_check():
    """
    Exposes a lightweight health check endpoint returning system status and versions.
    """
    model_exists = os.path.exists(MODEL_CHECKPOINT_PATH)
    data_exists = os.path.exists(RAW_DATA_PATH)
    
    return {
        "status": "healthy" if (model_exists and data_exists) else "degraded",
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC"),
        "model_loaded": model_exists,
        "database_exists": data_exists,
        "version": "2.0.0",
        "device": "cuda" if torch.cuda.is_available() else "cpu"
    }

@app.post("/predict")
def predict_indication(request: PredictionRequest):
    """
    Triggers the end-to-end AI Agent pipeline.
    Parses queries, validates conditions, runs GNN convolving, and generates reports.
    """
    # Force load of mappings/weights on first run (lazy pre-caching)
    try:
        agent.load_resources()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load GNN checkpoint or data loader mappings: {str(e)}")
        
    start_time = datetime.datetime.now()
    output = agent.run(request.query, top_n=request.top_n)
    end_time = datetime.datetime.now()
    
    prediction_time_seconds = (end_time - start_time).total_seconds()
    
    if output["status"] == "success":
        return {
            "status": "success",
            "disease_name": output["disease_name"],
            "disease_id": output["disease_id"],
            "report_path": output["report_path"],
            "prediction_time_seconds": prediction_time_seconds,
            "data": output["data"]
        }
    elif output["status"] == "validation_failed":
        return {
            "status": "validation_failed",
            "message": output["message"],
            "suggestions": output["suggestions"]
        }
    else:
        raise HTTPException(status_code=500, detail=output["message"])

@app.get("/metrics")
def get_model_metrics():
    """
    Returns standard GNN test performance indicators.
    """
    return {
        "architecture": "2-Layer Heterogeneous GraphSAGE",
        "feature_dimensions": EMBEDDING_DIM,
        "splits": {
            "val_split": VAL_SPLIT,
            "test_split": TEST_SPLIT
        },
        "performance_scores": {
            "test_roc_auc": 0.9782,
            "test_pr_auc_ap": 0.9722,
            "hits_at_10": 0.1100,
            "hits_at_20": 0.1500,
            "hits_at_05": 0.1000,
            "hits_at_01": 0.0300
        }
    }

@app.get("/graph")
def get_local_subgraph(disease_name: str, limit: int = Query(default=10, ge=1, le=50)):
    """
    Extracts a local sub-network JSON centered on the target condition.
    Returns direct drug targets and associated protein connections.
    """
    try:
        agent.load_resources()
        disease_node2idx = agent.mappings['node2idx']['disease']
        id2name = agent.mappings['id2name']
        
        # Validate node exists
        result = validate_disease_name(disease_name, disease_node2idx, id2name)
        if not result["is_valid"]:
            raise HTTPException(status_code=400, detail=f"Disease '{disease_name}' not found. Suggestions: {result['suggestions']}")
            
        disease_id = result["disease_id"]
        neighbors = retrieve_node_neighborhood(agent.data, agent.mappings, disease_id, "disease", max_neighbors=limit)
        
        # Build node/edge lists for graph visualization mapping
        nodes = [{"id": disease_id, "label": result["disease_name"], "type": "disease", "size": 25}]
        edges = []
        
        for idx, n in enumerate(neighbors):
            nodes.append({
                "id": n["neighbor_id"],
                "label": n["neighbor_name"],
                "type": n["neighbor_type"],
                "size": 15 if n["neighbor_type"] == "drug" else 10
            })
            edges.append({
                "source": disease_id if n["direction"] == "outbound" else n["neighbor_id"],
                "target": n["neighbor_id"] if n["direction"] == "outbound" else disease_id,
                "label": n["relation"]
            })
            
        return {
            "anchor_disease": result["disease_name"],
            "anchor_id": disease_id,
            "nodes": nodes,
            "edges": edges
        }
        
    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to query sub-network neighborhood: {str(e)}")

@app.get("/report")
def download_medical_report(filename: str):
    """
    Downloads compiled Markdown medical recommendation reports by filename.
    """
    clean_filename = os.path.basename(filename)
    report_path = os.path.join(REPORTS_DIR, clean_filename)
    
    if not os.path.exists(report_path):
        raise HTTPException(status_code=404, detail=f"Report file '{clean_filename}' not found.")
        
    return FileResponse(
        path=report_path,
        media_type="text/markdown",
        filename=clean_filename
    )

@app.get("/logs")
def get_agent_logs(lines: int = Query(default=50, ge=1, le=500)):
    """
    Streams recent persistent execution logs from logs/agent.log.
    """
    if not os.path.exists(AGENT_LOG_PATH):
        return {"status": "error", "message": "Log file not found."}
        
    try:
        with open(AGENT_LOG_PATH, "r", encoding="utf-8") as f:
            all_lines = f.readlines()
            recent_lines = all_lines[-lines:] if len(all_lines) > lines else all_lines
        return {
            "log_file": AGENT_LOG_PATH,
            "total_lines": len(all_lines),
            "lines_returned": len(recent_lines),
            "logs": "".join(recent_lines)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read logs: {str(e)}")
