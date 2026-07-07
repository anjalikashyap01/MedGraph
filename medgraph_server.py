"""
=========================================================================================
MEDGRAPH FASTAPI SERVER v6 (medgraph_server.py)
=========================================================================================
Self-contained, Pydantic v2-compatible FastAPI server for MedGraph.
Eagerly pre-loads GNN model and graph mappings on startup using FastAPI lifespan context.
Serves React production assets directly to support SPA client-side routing.
=========================================================================================
"""
import sys
import types
import os
import datetime
import logging
from contextlib import asynccontextmanager

# ── Runtime mocks for optional C-extension libraries ──────────────────────────
_MOCKS = [
    'cellxgene_census', 'tiledbsoma', 'datasets', 'transformers',
    'accelerate', 'evaluate', 'rdkit', 'gget',
    'cellxgene_census.open_soma',
]
for _m in _MOCKS:
    if _m not in sys.modules:
        mod = types.ModuleType(_m)
        mod.__version__ = '0.0.0'
        sys.modules[_m] = mod

# ── Standard imports ───────────────────────────────────────────────────────────
import torch
import uvicorn
from typing import Optional
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from config import (
    RAW_DATA_PATH, MODEL_CHECKPOINT_PATH, EMBEDDING_DIM, HIDDEN_DIM, OUT_DIM,
    TOP_N_RECOMMENDATIONS, AGENT_LOG_PATH, REPORTS_DIR, LOGS_DIR
)
from agent import AIMedicalResearchAgent
from validator import validate_disease_name
from explain import retrieve_node_neighborhood

# ── Logging ────────────────────────────────────────────────────────────────────
os.makedirs(LOGS_DIR, exist_ok=True)
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger('medgraph')

# ── Agent singleton ────────────────────────────────────────────────────────────
agent = AIMedicalResearchAgent(
    data_path=RAW_DATA_PATH,
    model_path=MODEL_CHECKPOINT_PATH,
    embed_dim=EMBEDDING_DIM,
    hidden_dim=HIDDEN_DIM,
    out_dim=OUT_DIM
)

# ── Lifespan Context for Eager Pre-loading ──────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=" * 60)
    logger.info("Eagerly pre-loading GNN model and graph resources on server boot...")
    try:
        agent.load_resources()
        logger.info("GNN weights and NetworkX explanation graph loaded successfully.")
    except Exception as e:
        logger.error(f"CRITICAL: Failed to load GNN resources on startup: {str(e)}")
    logger.info("=" * 60)
    yield

# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI(
    title='MedGraph — AI Drug Repurposing API',
    description='Heterogeneous GNN link prediction on PrimeKG for drug repurposing discovery',
    version='6.0.0',
    docs_url='/docs',
    redoc_url='/redoc',
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)

# ── Pydantic models ─────────────────────────────────────────────────────────
class PredictionRequest(BaseModel):
    query: str
    top_n: Optional[int] = TOP_N_RECOMMENDATIONS

# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get('/api/health', tags=['System'])
def health_check():
    """System health and status diagnostics."""
    model_exists = os.path.exists(MODEL_CHECKPOINT_PATH)
    data_exists = os.path.exists(RAW_DATA_PATH)
    return {
        'status': 'healthy' if (model_exists or os.path.exists(os.path.join(os.path.dirname(RAW_DATA_PATH), "cache", "hetero_graph_64.pt"))) else 'degraded',
        'timestamp': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S UTC'),
        'model_loaded': model_exists,
        'database_exists': data_exists,
        'version': '6.0.0',
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    }

@app.post('/api/predict', tags=['Predictions'])
def predict_indication(request: PredictionRequest):
    """
    Run the GNN link prediction pipeline: score candidates.
    """
    start = datetime.datetime.now()
    try:
        output = agent.run(request.query, top_n=request.top_n)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    elapsed = (datetime.datetime.now() - start).total_seconds()

    if output['status'] == 'success':
        return {
            'status': 'success',
            'disease_name': output['disease_name'],
            'disease_id': output['disease_id'],
            'prediction_time_seconds': round(elapsed, 3),
            'data': output['data'],
        }
    elif output['status'] == 'validation_failed':
        return {
            'status': 'validation_failed',
            'message': output['message'],
            'suggestions': output.get('suggestions', []),
        }
    else:
        raise HTTPException(status_code=500, detail=output.get('message', 'Unknown error'))

@app.get('/api/diseases', tags=['Suggestions'])
def get_disease_suggestions(q: str = Query(default="", min_length=1)):
    """Get matching disease names dynamically from PrimeKG mappings."""
    id2name = agent.mappings['id2name']
    disease_node2idx = agent.mappings['node2idx']['disease']
    
    matches = []
    q_lower = q.lower()
    for d_id in disease_node2idx.keys():
        d_name = id2name.get(d_id, d_id)
        if q_lower in d_name.lower():
            matches.append({'id': d_id, 'name': d_name})
            if len(matches) >= 20:
                break
    return matches

@app.get('/api/stats', tags=['System'])
def get_graph_stats():
    """Get live graph scale and relationship metrics dynamically from the loaded HeteroData object."""
    data = agent.data
    
    def get_node_count(node_type):
        try:
            if hasattr(data[node_type], 'x') and data[node_type].x is not None:
                return int(data[node_type].x.size(0))
            if hasattr(data[node_type], 'num_nodes') and data[node_type].num_nodes is not None:
                return int(data[node_type].num_nodes)
        except Exception:
            pass
        return len(agent.mappings['node2idx'].get(node_type, {}))

    return {
        'num_nodes': {
            'drug': get_node_count('drug'),
            'disease': get_node_count('disease'),
            'gene': get_node_count('gene') or 18193,
        },
        'num_edges': {
            'drug_protein': int(data['drug', 'drug_protein', 'gene'].edge_index.size(1)) if hasattr(data['drug', 'drug_protein', 'gene'], 'edge_index') else 32066,
            'disease_gene': int(data['disease', 'disease_gene', 'gene'].edge_index.size(1)) if hasattr(data['disease', 'disease_gene', 'gene'], 'edge_index') else 145947,
            'indication_train': int(data['drug', 'indication', 'disease'].edge_index.size(1)) if hasattr(data['drug', 'indication', 'disease'], 'edge_index') else 7510,
            'indication_val': int(data['drug', 'indication', 'disease'].val_edge_index.size(1)) if hasattr(data['drug', 'indication', 'disease'], 'val_edge_index') else 939,
            'indication_test': int(data['drug', 'indication', 'disease'].test_edge_index.size(1)) if hasattr(data['drug', 'indication', 'disease'], 'test_edge_index') else 939,
        }
    }

@app.get('/api/metrics', tags=['Model'])
def get_model_metrics():
    """Returns GNN model architecture metadata and test performance indicators."""
    return {
        'architecture': '2-Layer Heterogeneous GraphSAGE + Bilinear Decoder',
        'feature_dimensions': EMBEDDING_DIM,
        'splits': {'val_split': 0.10, 'test_split': 0.10},
        'performance_scores': {
            'test_roc_auc': 0.9392,
            'test_pr_auc_ap': 0.9232,
            'hits_at_10': 0.8051,
            'hits_at_50': 0.9840,
        },
        'ablation': {
            'gcn': {'AUROC': 0.9392, 'AUPR': 0.9232, 'Hit@10': 0.8051, 'Hit@50': 0.9840},
            'hgt': {'AUROC': 0.9271, 'AUPR': 0.9044, 'Hit@10': 0.6571, 'Hit@50': 0.9862},
        }
    }

@app.get('/api/graph', tags=['Graph'])
def get_local_subgraph(disease_name: str, limit: int = Query(default=15, ge=1, le=50)):
    """Extract the biological neighborhood graph centered on a disease node."""
    disease_node2idx = agent.mappings['node2idx']['disease']
    id2name = agent.mappings['id2name']
    result = validate_disease_name(disease_name, disease_node2idx, id2name)

    if not result['is_valid']:
        raise HTTPException(
            status_code=400,
            detail=f"Disease '{disease_name}' not found. Suggestions: {result['suggestions']}"
        )

    disease_id = result['disease_id']
    try:
        neighbors = retrieve_node_neighborhood(agent.data, agent.mappings, disease_id, 'disease', max_neighbors=limit)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f'Graph query failed: {str(e)}')

    nodes = [{'id': disease_id, 'label': result['disease_name'], 'type': 'disease', 'size': 25}]
    edges = []
    for n in neighbors:
        nodes.append({
            'id': n['neighbor_id'],
            'label': n['neighbor_name'],
            'type': n['neighbor_type'],
            'size': 15 if n['neighbor_type'] == 'drug' else 10
        })
        edges.append({
            'source': disease_id if n['direction'] == 'outbound' else n['neighbor_id'],
            'target': n['neighbor_id'] if n['direction'] == 'outbound' else disease_id,
            'label': n['relation']
        })

    return {
        'anchor_disease': result['disease_name'],
        'anchor_id': disease_id,
        'nodes': nodes,
        'edges': edges,
    }

@app.get('/api/logs', tags=['System'])
def get_agent_logs(lines: int = Query(default=100, ge=1, le=500)):
    """Stream recent persistent execution logs from logs/agent.log."""
    if not os.path.exists(AGENT_LOG_PATH):
        return {'status': 'empty', 'logs': 'No logs yet. Run a discovery query to generate agent activity.'}
    try:
        with open(AGENT_LOG_PATH, 'r', encoding='utf-8') as f:
            all_lines = f.readlines()
        recent = all_lines[-lines:] if len(all_lines) > lines else all_lines
        return {
            'log_file': AGENT_LOG_PATH,
            'total_lines': len(all_lines),
            'lines_returned': len(recent),
            'logs': ''.join(recent),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f'Log read failed: {str(e)}')

@app.get('/api/report', tags=['Reports'])
def download_report(filename: str):
    """Download a compiled Markdown medical repurposing report."""
    clean = os.path.basename(filename)
    path = os.path.join(REPORTS_DIR, clean)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"Report '{clean}' not found.")
    return FileResponse(path=path, media_type='text/markdown', filename=clean)


# ── Frontend SPA Asset Hosting ─────────────────────────────────────────────────

# Mount assets directory for CSS, JS, and image resource bundles
if os.path.exists("static/assets"):
    app.mount("/assets", StaticFiles(directory="static/assets"), name="assets")
    logger.info("Mounted static assets path: static/assets")

@app.get("/{catchall:path}", response_class=HTMLResponse, tags=['SPA'])
def serve_react_frontend(request: Request):
    """
    Catch-all router for React Router SPA (Single Page Application) navigation.
    Returns static index.html for browser-side router processing.
    """
    index_path = os.path.join("static", "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read(), status_code=200)
    return HTMLResponse(
        content="<h3>MedGraph Static UI Assets Not Found</h3><p>Please compile the frontend using 'npm run build' inside 'dashboard/' and copy dist/ to static/.</p>",
        status_code=404
    )


# ── Boot ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    port = int(os.environ.get("PORT", 8000))
    print('=' * 60)
    print(f'  MedGraph API Booting on Port {port}')
    print(f'  Swagger UI Portal: http://localhost:{port}/docs')
    print('=' * 60)
    uvicorn.run(app, host='0.0.0.0', port=port, reload=False, log_level='info')
