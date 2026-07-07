FROM python:3.11-slim

WORKDIR /app

# Install system utilities
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file first to cache package installation
COPY requirements.txt .

# Install CPU-specific PyTorch wheels to minimize container size and build times
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir torch-geometric && \
    pip install --no-cache-dir pandas numpy<2.0 scikit-learn networkx matplotlib pyyaml fastapi uvicorn pydantic python-multipart starlette anyio

# Copy project source files and local caches
COPY medgraph_server.py .
COPY api.py .
COPY agent.py .
COPY config.py .
COPY data_loader.py .
COPY explain.py .
COPY model.py .
COPY predict.py .
COPY query_parser.py .
COPY report_generator.py .
COPY validator.py .

# Copy preprocessed graph mappings and trained checkpoints (no raw primekg.tab required)
COPY data/cache/hetero_graph_64.pt data/cache/hetero_graph_64.pt
COPY data/cache/mappings.pkl data/cache/mappings.pkl
COPY models/primekg_gnn.pt models/primekg_gnn.pt

# Copy static frontend assets
COPY static/ static/

# Set environment variables
ENV PORT=8080
EXPOSE 8080

# Execute server boot
CMD ["python", "medgraph_server.py"]
