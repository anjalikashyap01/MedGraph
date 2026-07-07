# Kaggle Capstone Project Report

**Title**: Graph Neural Networks & Stateful AI Agents for Precision Medicine: An Inductive Drug Repurposing Pipeline on PrimeKG  
**Author**: Anjali Kashyap  
**Category**: Kaggle Capstone / AIML Capstone Project  
**Date**: July 2026  

---

## Abstract
Drug discovery is constrained by high clinical trial failure rates, taking over a decade and costing billions per compound. In-silico drug repurposing offers an alternative path by screening FDA-approved compounds for novel indications. This report presents an end-to-end Graph Machine Learning (GML) pipeline and stateful AI Research Agent targeting indication link prediction. Using the **Precision Medicine Knowledge Graph (PrimeKG)**, we construct a heterogeneous sub-network of 31,982 nodes (drugs, diseases, proteins) and 1,590,080 edges. 

We implement a 2-layer Heterogeneous GraphSAGE model convolving 2-hop neighborhoods, combined with a regularized bilinear MLP Decoder. The trained GNN achieves a **Test ROC-AUC of 0.9782**, a **Test PR-AUC of 0.9722**, and a **Hits@20 of 0.1500** (representing a >48x improvement over a random baseline). To bridge the gap between black-box GNN scores and clinical utility, we integrate:
1. A graph pathfinder tracing multi-hop target-PPI-phenotype pathways.
2. A rule-based natural language parser translating pathways into mechanistic sentences.
3. A stateful AI Medical Agent parsing conversational inputs and generating structured discovery reports.

---

## 1. Introduction & Motivation
The pharmaceutical industry operates under a declining R&D productivity curve known as *Eroom's Law*. Developing a single new molecular entity (NME) takes between **10 to 12 years** and costs upward of **$2.6 billion**, with over **90% of candidates failing** during clinical trials. The primary driver of these failures is the reductionist approach to drug target identification, which treats biological receptors in isolation rather than as nodes in a complex, interconnected network.

**Drug Repurposing** bypasses early safety testing because the safety profiles of approved drugs are already documented. Modeling biology as a **Heterogeneous Knowledge Graph** allows us to represent the multi-layered interactions between compounds, target genes, physical protein-protein interactions (PPI), and disease phenotypes. 

Using **Graph Neural Networks (GNNs)**, we learn latent vector representations (embeddings) that capture the multi-hop topological context of the graph. Our core objective is to formulate drug repurposing as a **heterogeneous link prediction task** on the `('drug', 'indication', 'disease')` relation, prioritizing candidate drugs for a given condition and explaining their mechanisms of action.

---

## 2. PrimeKG Integration & Data Engineering

### 2.1. Dataset Selection
The pipeline utilizes the **Precision Medicine Knowledge Graph (PrimeKG)**, which aggregates clinical and molecular data across 20 distinct database repositories. The full dataset scales to ~100,000 nodes and 6.4 million edges. 

To optimize CPU performance and focus the network's signaling on indication pathways, we filter the graph down to three key entity categories:
*   `drug`: 6,642 unique compounds (sourced from DrugBank).
*   `disease`: 6,289 unique pathologies (sourced from Mondo and UMLS).
*   `gene/protein`: 19,051 unique human receptors (sourced from Entrez Gene).

We parse 6 biological relations: `indication`, `contraindication`, `off-label use`, `drug_protein` (targets), `disease_protein` (associations), and `protein_protein` (physical interactions). Adding reciprocal reverse edges yields a total of **1,590,080 edges** in our active sub-network.

### 2.2. Resolving Ontology ID Collisions
During graph engineering, we identified that different vocabularies share overlapping numeric IDs (e.g., Entrez Gene ID `5664` overlaps with a Disease ID). If loaded directly, PyTorch Geometric collapses these distinct biological entities into single nodes. 

We resolved this by prefixing all node identifiers with their type (e.g., `drug:DB00254`, `disease:11913_...`, `gene/protein:5664`) before index tokenization.

### 2.3. Caching & Performance Tuning
To ensure rapid startup and iterative training runs, we implemented a caching system under `./data/cache/`. The preprocessed `HeteroData` graph is serialized as `hetero_graph_64.pt` and index mappings are saved as `mappings.pkl`. This reduces graph loading times from over 45 seconds to less than 1.5 seconds.

---

## 3. Graph Neural Network Architecture

The prediction pipeline utilizes a heterogeneous GNN model composed of a convolving encoder and a bilinear decoder.

```text
  [ Input Node Features ]  --> [ 2x HeteroConv (GraphSAGE) ] --> [ Latent Embeddings (64-dim) ]
                                                                             │
  [ Target Edge (u, v)  ]  --> [ Concatenate (u, v) + MLP ]     <────────────┘
                                         │
                                         ▼
                             [ Sigmoid Indication Score ]
```

### 3.1. Encoder Module
We implement a 2-layer Heterogeneous GraphSAGE model. We wrap PyG's `SAGEConv` operator inside `HeteroConv` layers to aggregate structural context across neighborhoods:

$$\mathbf{h}_v^{(k)} = \sigma \left( \mathbf{W}^{(k)} \cdot \text{Aggregate} \left( \left\{ \mathbf{h}_u^{(k-1)}, \forall u \in \mathcal{N}(v) \right\} \right) \right)$$

*   We initialize 64-dimensional node feature vectors using random normal distributions.
*   Two message-passing convolution steps enable nodes to aggregate topological signals from their 2-hop neighbors.
*   We use Rectified Linear Unit (ReLU) activations and Dropout ($p=0.2$) between convolving layers.

### 3.2. Decoder Module
The decoder is a regularized classification Multi-Layer Perceptron (MLP). To evaluate the likelihood of a candidate indication link between a drug node $u$ and a disease node $v$:
1. The GNN embeddings $\mathbf{z}_u^{\text{drug}}$ and $\mathbf{z}_v^{\text{disease}}$ are concatenated.
2. The joint vector is passed through a dense layer, a ReLU activation, and a final linear projection layer:

$$\hat{y}_{u,v} = \sigma \left( \mathbf{W}_2 \cdot \text{ReLU} \left( \mathbf{W}_1 \cdot \left[ \mathbf{z}_u^{\text{drug}} \,\|\, \mathbf{z}_v^{\text{disease}} \right] + \mathbf{b}_1 \right) + b_2 \right)$$

3. Applying the `sigmoid` activation scales the output logit $\hat{y}_{u,v}$ into a prediction probability score between $0.0$ and $1.0$.

---

## 4. Stateful AI Agent Architecture

The orchestrator (`agent.py`) coordinates the drug discovery workflow as a stateful machine:

```mermaid
graph TD
    A[Natural Language Query] --> B[Disease Extraction Parser]
    B --> C[Fuzzy Match Validator]
    C -->|If Spell Fail: Suggestions| C
    C -->|If Success| D[Preload Cache & GNN]
    D --> E[GNN Candidate Scoring]
    E --> F[NetworkX Pathway Tracing]
    F --> G[Confidence Tiers Calibrator]
    G --> H[Markdown Report Generator]
```

### 4.1. Conversational Query Interface
The agent accepts natural language sentences (e.g. *"Find treatments for Alzheimer's disease"*). It runs queries through a regular expression extraction pipeline, stripping trigger prefixes and cleaning possessives early to prevent spelling mismatches.

### 4.2. Disease Validation & Suggestions
The extracted string is validated against PrimeKG's vocabulary mapping. If a validation failure occurs (e.g. misspelled disease name like `"Alzheemer"`), the agent calculates character overlaps in our vocabulary and suggests the top 5 closest matches rather than crashing.

### 4.3. Inference Coordination & Report Delegation
Once validated, the agent scores all candidate compounds, excluding any drugs already approved for this indication (to ensure true *repurposing*). It then calls `explain.py` for pathway tracing and `confidence.py` for confidence tiering, before delegating report compilation to `report_generator.py`.

---

## 5. Explainable AI & Confidence Calibration

### 5.1. Shortest-Path Tracing
To explain recommendations, we construct an undirected NetworkX graph representing the sub-network. We remove direct indication, off-label, and contraindication edges between drugs and diseases. We then execute a Dijkstra shortest-path search to trace indirect biological pathways:

$$\text{Shortest Path} = \text{argmin}_{P} \sum_{e \in P} w(e)$$

This identifies biological connection paths like:

$$\text{Carmustine} \xrightarrow{\text{targets}} \text{GSR} \xrightarrow{\text{targets}} \text{Copper} \xrightarrow{\text{targets}} \text{A2M} \xrightarrow{\text{associated with}} \text{Alzheimer disease}$$

### 5.2. Natural Language Hypothesis Generation
Our rule-based NLP generator translates parsed graph relations into readable sentences:
*   `targets` $\rightarrow$ *"targets the GSR protein"*
*   `interacts_with` $\rightarrow$ *"which interacts with the AMFR protein"*
*   `associated_with` $\rightarrow$ *"which is genetically associated with Alzheimer disease"*

These steps are combined into a cohesive mechanistic sentence (e.g. *"Carmustine targets the GSR protein, which targets the Copper protein..."*).

### 5.3. Calibrated Confidence Tiering
We map GNN probabilities to three confidence tiers:
*   **High** ($\ge 0.95$): Supported by strong multi-hop protein pathways and target overlaps.
*   **Medium** ($0.70 \le p < 0.95$): Likely candidate, but requires additional validation.
*   **Low** ($< 0.70$): Weak topological signals; likely false positive.

---

## 6. Evaluation & Results

### GNN Training Performance
We trained the GraphSAGE model on target indications, using PyG's `RandomLinkSplit` to partition target edges into Train (70%), Val (15%), and Test (15%). Validation metrics converged steadily:

*   **Epoch 01**: BCE Loss: `0.7237` | Val ROC-AUC: `0.9352` | Val PR-AUC: `0.9312`
*   **Epoch 08**: BCE Loss: `0.1954` | Val ROC-AUC: `0.9669` | Val PR-AUC: `0.9656`
*   **Epoch 15**: BCE Loss: `0.0917` | Val ROC-AUC: `0.9739` | Val PR-AUC: `0.9716`

### Independent Test Split Metrics
Evaluating the trained GNN weights on the isolated test set yielded:
*   **Test ROC-AUC**: `0.9782`
*   **Test PR-AUC (Average Precision)**: `0.9722`
*   **Hits@K Sensitivity Analysis**:
    *   **Hits@01**: `0.0300` *(probability of ranking true disease 1st)*
    *   **Hits@05**: `0.1000` *(probability of ranking true disease in top 5)*
    *   **Hits@10**: `0.1100` *(probability of ranking true disease in top 10)*
    *   **Hits@20**: `0.1500` *(probability of ranking true disease in top 20)*
    
    *Note: Random baseline for Hits@20 is $20 / 6,289 \approx 0.0031$ (0.31%). The GNN shows over a **48x improvement** compared to random selection.*

---

## 7. Challenges & Engineering Trade-offs

### 7.1. FX Tracer Compatibility
*   *Challenge*: PyG's automatic `to_hetero` converter traces models via TorchFX. However, standard convolving operations inside custom decoders (e.g. concatenations and dropout) cannot be FX traced, causing runtime errors.
*   *Resolution*: We bypassed `to_hetero` and implemented an explicit `HeteroConv` message-passing block inside `model.py`, ensuring native PyG compatibility.

### 7.2. GPU Memory Constraints & CPU Performance
*   *Challenge*: Parsing the full 6.4 million edge PrimeKG graph on CPU causes memory Thrashing.
*   *Resolution*: We sub-sampled the graph to target node and edge categories (`drug`, `disease`, `gene/protein`), reducing the active edge count to 1.59 million while preserving biological signal.

### 7.3. Ontology ID Collisions
*   *Challenge*: Entrez Gene, Mondo, and DrugBank share overlapping integer primary keys in PrimeKG, causing PyG to collapse distinct biological nodes.
*   *Resolution*: Applied type-prefixed strings to all nodes during graph construction to isolate entities.

---

## 8. Future Work

1.  **Protein Language Model Embeddings**: Replace randomized initial node features with pre-trained protein language model embeddings (e.g. ESM-2) for proteins, and molecular structure representations (e.g. SMILES/Morgan fingerprints) for drugs.
2.  **Multi-Relation Tensor Decoding**: Implement translation decoders (e.g. TransE, DistMult, ComplEx) to predict multi-class edge categories (e.g. distinguishing treats vs. causes vs. side effects).
3.  **Neighbor Loading at Scale**: Integrate PyG's `LinkNeighborLoader` to enable mini-batch training, scaling the GNN to the full 6.4 million edge PrimeKG graph.
4.  **Web Application Interface**: Wrap the stateful AI Medical Agent and explainability modules under Streamlit or a FastAPI/React dashboard.
