"""
=========================================================================================
MEDGRAPH FASTAPI SERVER (server.py)
=========================================================================================
Self-contained FastAPI server boot file.
Resolves import mocks for optional C-extension dependencies before loading the agent.
Run with: .venv\Scripts\python.exe server.py
=========================================================================================
"""
import sys
import types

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

# Pydantic v1 shim for code that imports from pydantic.v1
import pydantic
if not hasattr(pydantic, 'v1'):
    pydantic.v1 = pydantic  # type: ignore

# ── Now import the real FastAPI app ────────────────────────────────────────────
import uvicorn
from api import app          # Imports the FastAPI instance from api.py

if __name__ == '__main__':
    print("=" * 60)
    print("  MedGraph API Server starting on http://localhost:8000")
    print("  Swagger UI: http://localhost:8000/docs")
    print("=" * 60)
    uvicorn.run(app, host='0.0.0.0', port=8000, reload=False, log_level='info')
