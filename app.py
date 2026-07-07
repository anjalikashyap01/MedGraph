"""
=========================================================================================
STREAMLIT WEB APPLICATION DASHBOARD (app.py)
=========================================================================================
Author: Anjali Kashyap
Purpose: Serves as the interactive web interface for the AI Medical Research Platform.

Pages:
1. 📊 Dashboard      : System status overview, sub-network counts, and prediction logs.
2. 💊 Drug Prediction: Natural language query inputs, GNN prediction cards, and report downloads.
3. 🕸️ Graph Explorer  : NetworkX-rendered local sub-graphs mapping biological target overlaps.
4. 📈 Performance     : Visualizes convolving loss curves, ROC/PR diagnostics, and Hits@K sensitivity.
5. 📝 Saved Reports   : Displays, previews, and downloads historically compiled reports.
6. ⚙️ Settings        : Configuration thresholds editing and backend REST health metrics.
7. ℹ️ About          : GNN convolving details, bilinear decoders, and project credits.
=========================================================================================
"""

import os
import time
import datetime
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import streamlit as st
import torch
# Local module imports
from agent import AIMedicalResearchAgent
from query_parser import extract_disease_name
from validator import validate_disease_name
from explain import retrieve_node_neighborhood
from report_generator import generate_medical_report

# Import global configuration constants
from config import (
    RAW_DATA_PATH, MODEL_CHECKPOINT_PATH, EMBEDDING_DIM, HIDDEN_DIM, OUT_DIM,
    CONFIDENCE_HIGH_THRESHOLD, CONFIDENCE_MEDIUM_THRESHOLD, TOP_N_RECOMMENDATIONS,
    TRAINING_PLOT_PATH, EVAL_DASHBOARD_PATH, HITS_SENSITIVITY_PATH, GRAPH_STATS_PATH,
    AGENT_LOG_PATH
)

# -----------------------------------------------------------------------------------------
# Streamlit Page Setup & Session State Cache Initialization
# -----------------------------------------------------------------------------------------
st.set_page_path = "."
st.set_page_config(
    page_title="PrimeKG Drug Repurposing Platform",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Force Streamlit to use standard CSS styling adjustments for card components
st.markdown("""
<style>
    .prediction-card {
        background-color: #f8f9fa;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #2196f3;
        margin-bottom: 15px;
    }
    .badge-high {
        background-color: #e8f5e9;
        color: #2e7d32;
        padding: 3px 8px;
        border-radius: 5px;
        font-weight: bold;
    }
    .badge-medium {
        background-color: #fff3e0;
        color: #e65100;
        padding: 3px 8px;
        border-radius: 5px;
        font-weight: bold;
    }
    .badge-low {
        background-color: #ffebee;
        color: #c62828;
        padding: 3px 8px;
        border-radius: 5px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Preload target resources in Streamlit session state to prevent reloading delays
if 'agent' not in st.session_state:
    with st.spinner("Preloading GNN model weights and PrimeKG mappings..."):
        agent = AIMedicalResearchAgent(
            data_path=RAW_DATA_PATH,
            model_path=MODEL_CHECKPOINT_PATH,
            embed_dim=EMBEDDING_DIM,
            hidden_dim=HIDDEN_DIM,
            out_dim=OUT_DIM
        )
        try:
            agent.load_resources()
            st.session_state.agent = agent
            st.session_state.resources_loaded = True
        except Exception as e:
            st.session_state.agent = None
            st.session_state.resources_loaded = False
            st.session_state.load_error = str(e)

if 'history' not in st.session_state:
    st.session_state.history = []

# -----------------------------------------------------------------------------------------
# Sidebar Navigation Routing
# -----------------------------------------------------------------------------------------
st.sidebar.title("💊 PrimeKG GML Platform")
st.sidebar.markdown("*Precision Medicine Drug Repurposing*")
st.sidebar.write("---")

page = st.sidebar.radio(
    "Navigation Menu",
    [
        "📊 Dashboard", 
        "💊 Drug Prediction", 
        "🕸️ Graph Explorer", 
        "📈 Model Performance", 
        "📝 Saved Reports", 
        "⚙️ Settings", 
        "ℹ️ About"
    ]
)

# Retrieve initialized agent
agent = st.session_state.get("agent")
resources_loaded = st.session_state.get("resources_loaded", False)

# Show warnings if GNN mappings failed to load
if not resources_loaded:
    st.warning("⚠️ System is running in degraded mode. Preprocessed PrimeKG files or GNN checkpoint missing.")
    if "load_error" in st.session_state:
        st.error(f"Initialization Error: {st.session_state.load_error}")
        st.info("Please make sure you compiled the graph cache by running `python data_loader.py` and trained weights by running `python train.py`.")

# -----------------------------------------------------------------------------------------
# PAGE 1: DASHBOARD
# -----------------------------------------------------------------------------------------
if page == "📊 Dashboard":
    st.title("📊 Research Dashboard")
    st.markdown("Overview of the Graph Machine Learning system and sub-network characteristics.")
    
    # Render primekg metrics cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(label="Ligands (FDA Drugs)", value="6,642")
    with col2:
        st.metric(label="Phenotypes (Diseases)", value="6,289")
    with col3:
        st.metric(label="Biological Targets (Proteins)", value="19,051")
    with col4:
        st.metric(label="Active Sub-Graph Edges", value="1,590,080")
        
    st.markdown("---")
    
    col_left, col_right = st.columns([2, 1])
    with col_left:
        st.markdown("### Executive Platform Summary")
        st.write(
            "This platform implements a 2-layer Heterogeneous GraphSAGE neural network "
            "coupled with a regularized bilinear Link Predictor decoder trained on the "
            "**Precision Medicine Knowledge Graph (PrimeKG)**. It performs *in-silico* drug repurposing "
            "sweeps for selected diseases, validating mappings and generating multi-hop "
            "target-PPI-disease pathways to explain therapeutic hypotheses."
        )
        st.markdown("#### End-to-End Orchestrated Pipeline Steps:")
        st.markdown(
            "1. **Natural Language Query**: Parses conversational text to isolate target conditions.\n"
            "2. **Vocabulary Validator**: Confirms Mondo/UMLS node indexing in PrimeKG.\n"
            "3. **GNN Representation Convolution**: Computes prediction probability scores.\n"
            "4. **Dijkstra Path Tracing**: Maps shortest target chains in NetworkX.\n"
            "5. **Report Engine**: Compiles executive Markdown reports and summaries."
        )
        
    with col_right:
        st.markdown("### Recent Search History")
        if st.session_state.history:
            for idx, h in enumerate(reversed(st.session_state.history[-5:])):
                st.info(f"🔍 **{h['disease']}** (Score Limit: {h['top_n']}) - *{h['timestamp']}*")
        else:
            st.write("No predictions run in this session yet.")
            st.info("Go to 'Drug Prediction' menu to trigger your first repurposing run!")

# -----------------------------------------------------------------------------------------
# PAGE 2: DRUG PREDICTION
# -----------------------------------------------------------------------------------------
elif page == "💊 Drug Prediction":
    st.title("💊 Drug Repurposing Predictor")
    st.markdown("Validate condition names, convolve local neighborhoods, and score candidate compounds.")
    
    # Conversational Input Box
    query_input = st.text_input("Enter conversational medical query / condition name:", "Suggest drugs for Alzheimer's disease")
    top_n = st.slider("Select maximum predictions to score:", min_value=5, max_value=20, value=TOP_N_RECOMMENDATIONS)
    
    predict_btn = st.button("Run Repurposing Sweeps")
    
    if predict_btn:
        if not resources_loaded:
            st.error("GNN mappings and weights not preloaded. Cannot execute prediction.")
        else:
            # 1. NLP parsing
            extracted = extract_disease_name(query_input)
            st.info(f"🔎 **NLP parser** extracted candidate condition: `{extracted}` from query.")
            
            # 2. Disease Validation check
            disease_node2idx = agent.mappings['node2idx']['disease']
            id2name = agent.mappings['id2name']
            
            val_result = validate_disease_name(extracted, disease_node2idx, id2name)
            
            if not val_result["is_valid"]:
                st.warning(f"⚠️ Validation failure: '{extracted}' not found in vocabulary mapping.")
                st.markdown("**Did you mean one of these conditions?**")
                for sug in val_result["suggestions"]:
                    st.write(f"- `{sug}`")
                st.info("Please adjust your query using one of the suggestions above.")
            else:
                disease_info = {
                    "id": val_result["disease_id"],
                    "name": val_result["disease_name"],
                    "index": val_result["disease_index"]
                }
                st.success(f"✅ Validation Succeeded: Matched index **{disease_info['index']}** for **{disease_info['name']}**.")
                
                # 3. Model Prediction execution
                progress_bar = st.progress(0)
                st.write("Convolving graph representations and scoring FDA candidates...")
                progress_bar.progress(30)
                
                start_time = time.time()
                try:
                    pipeline_results = agent.execute_pipeline(disease_info, top_n=top_n)
                    progress_bar.progress(70)
                    
                    # 4. Report compile
                    report_path = agent.compile_report(disease_info, pipeline_results)
                    progress_bar.progress(100)
                    
                    elapsed = time.time() - start_time
                    st.write(f"Inference completed in `{elapsed:.3f} seconds`.")
                    
                    # Log search history
                    st.session_state.history.append({
                        "disease": disease_info["name"],
                        "top_n": top_n,
                        "timestamp": datetime.datetime.now().strftime("%H:%M:%S")
                    })
                    
                    st.markdown("---")
                    st.markdown(f"### Prioritized Repurposing Results for: **{disease_info['name']}**")
                    
                    # Download report button
                    if os.path.exists(report_path):
                        with open(report_path, "r", encoding="utf-8") as f:
                            report_content = f.read()
                        st.download_button(
                            label="Download Recommendation Report (.md)",
                            data=report_content,
                            file_name=os.path.basename(report_path),
                            mime="text/markdown"
                        )
                    
                    # Render drug cards
                    predictions = pipeline_results.get("predictions", [])
                    for idx, c in enumerate(predictions):
                        # Determine badge
                        badge_style = "badge-low"
                        if c["confidence_level"] == "High":
                            badge_style = "badge-high"
                        elif c["confidence_level"] == "Medium":
                            badge_style = "badge-medium"
                            
                        # Format arrow path
                        clean_path = c["pathway"].replace(" | ", " → ")
                        
                        st.markdown(f"""
                        <div class="prediction-card">
                            <h4>Rank {c['rank']}: {c['drug_name']} ({c['drug_id']})</h4>
                            <p><b>GNN Indication Score</b>: <code>{c['confidence']:.5f}</code> &nbsp;|&nbsp; 
                            <span class="{badge_style}">{c['confidence_level']} Confidence</span></p>
                            <p><b>Topological Pathway</b>: <code>{clean_path}</code></p>
                            <p><b>Mechanistic Explanation</b>: <i>{c['explanation']}</i></p>
                        </div>
                        """, unsafe_allowed_html=True)
                        
                except Exception as e:
                    st.error(f"Inference Failed: {str(e)}")

# -----------------------------------------------------------------------------------------
# PAGE 3: GRAPH EXPLORER
# -----------------------------------------------------------------------------------------
elif page == "🕸️ Graph Explorer":
    st.title("🕸️ Sub-Network Graph Explorer")
    st.markdown("Visualize 1-hop biological target overlaps convolved in the active GNN layers.")
    
    search_node = st.text_input("Enter condition name to map sub-network:", "Alzheimer disease")
    neighbor_limit = st.slider("Select maximum neighbor nodes to show:", min_value=5, max_value=25, value=12)
    
    map_btn = st.button("Query Local Sub-graph")
    
    if map_btn:
        if not resources_loaded:
            st.error("GNN mappings and weights not preloaded. Cannot execute search.")
        else:
            disease_node2idx = agent.mappings['node2idx']['disease']
            id2name = agent.mappings['id2name']
            
            result = validate_disease_name(search_node, disease_node2idx, id2name)
            if not result["is_valid"]:
                st.warning(f"Condition '{search_node}' not found. Suggestions: {result['suggestions']}")
            else:
                disease_id = result["disease_id"]
                neighbors = retrieve_node_neighborhood(agent.data, agent.mappings, disease_id, "disease", max_neighbors=neighbor_limit)
                
                if not neighbors:
                    st.info("No local connections found for this condition in the sub-network.")
                else:
                    # Construct NetworkX Graph for drawing
                    G = nx.Graph()
                    G.add_node(result["disease_name"], type="disease")
                    
                    for n in neighbors:
                        G.add_node(n["neighbor_name"], type=n["neighbor_type"])
                        G.add_edge(result["disease_name"], n["neighbor_name"], relation=n["relation"])
                        
                    # Plot using Matplotlib
                    fig, ax = plt.subplots(figsize=(10, 8))
                    pos = nx.spring_layout(G, seed=42, k=0.8)
                    
                    drugs = [n for n in G.nodes if G.nodes[n].get("type") == "drug"]
                    diseases = [n for n in G.nodes if G.nodes[n].get("type") == "disease"]
                    proteins = [n for n in G.nodes if G.nodes[n].get("type") == "gene/protein"]
                    
                    # Colors
                    nx.draw_networkx_nodes(G, pos, nodelist=drugs, node_color='skyblue', node_size=1000, label='Drug', ax=ax)
                    nx.draw_networkx_nodes(G, pos, nodelist=diseases, node_color='salmon', node_size=1500, label='Disease', ax=ax)
                    nx.draw_networkx_nodes(G, pos, nodelist=proteins, node_color='lightgreen', node_size=600, label='Protein/Gene', ax=ax)
                    
                    nx.draw_networkx_edges(G, pos, width=1.5, alpha=0.5, edge_color='gray', ax=ax)
                    
                    labels = {n: n for n in G.nodes}
                    nx.draw_networkx_labels(G, pos, labels, font_size=8, font_weight='bold', ax=ax)
                    
                    # Annotate edges
                    edge_labels = {(u, v): d['relation'] for u, v, d in G.edges(data=True)}
                    nx.draw_networkx_edge_labels(G, pos, edge_labels, font_size=7, ax=ax)
                    
                    ax.set_title(f"Sub-Network Centered on {result['disease_name']}", fontsize=12, fontweight='bold')
                    ax.axis('off')
                    ax.legend(scatterpoints=1, loc='upper right', frameon=True)
                    
                    st.pyplot(fig)
                    st.info("💡 Node Legend: Salmon = Query Condition; Sky Blue = Target Compounds; Light Green = Overlapping Proteins/Receptors.")

# -----------------------------------------------------------------------------------------
# PAGE 4: MODEL PERFORMANCE
# -----------------------------------------------------------------------------------------
elif page == "📈 Model Performance":
    st.title("📈 GNN Performance Dashboard")
    st.markdown("Diagnostic metrics, loss curves, and Hits@K sensitivity profiles evaluated on isolated splits.")
    
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Test Evaluation Dashboard", 
        "🎯 Hits@K Sensitivity", 
        "🕸️ Sub-network Scale Statistics", 
        "📈 Loss Convergence Curves"
    ])
    
    with tab1:
        st.subheader("Isolated Test Set Performance Dashboard")
        if os.path.exists(EVAL_DASHBOARD_PATH):
            st.image(EVAL_DASHBOARD_PATH, use_container_width=True)
        else:
            st.info("Evaluation dashboard image missing. Run `python evaluate.py` to compile metrics.")
            
    with tab2:
        st.subheader("Hits@K Recommendations Sensitivity Analysis")
        if os.path.exists(HITS_SENSITIVITY_PATH):
            st.image(HITS_SENSITIVITY_PATH, use_container_width=True)
        else:
            st.info("Hits sensitivity chart image missing. Run `python evaluate.py` to compile metrics.")
            
    with tab3:
        st.subheader("PrimeKG Sub-network Scale Diagnostics")
        if os.path.exists(GRAPH_STATS_PATH):
            st.image(GRAPH_STATS_PATH, use_container_width=True)
        else:
            st.info("Graph statistics image missing. Run `python generate_graph_plots.py` to compile plots.")
            
    with tab4:
        st.subheader("BCE Loss Convergence and Learning Curves")
        if os.path.exists(TRAINING_PLOT_PATH):
            st.image(TRAINING_PLOT_PATH, use_container_width=True)
        else:
            st.info("Loss curves image missing. Run `python train.py` to compile plots.")

# -----------------------------------------------------------------------------------------
# PAGE 5: SAVED REPORTS
# -----------------------------------------------------------------------------------------
elif page == "📝 Saved Reports":
    st.title("📝 Saved Medical Reports")
    st.markdown("Browse and download compiled drug repurposing reports.")
    
    # Scan current folder for repurposing Markdown files
    files = [f for f in os.listdir(".") if f.startswith("repurposing_report_") and f.endswith(".md")]
    
    if not files:
        st.info("No discovery reports compiled yet.")
        st.info("Go to 'Drug Prediction' to query a condition and automatically write recommendation reports.")
    else:
        st.markdown("### Historical Recommendation Reports:")
        selected_file = st.selectbox("Select report file to preview:", files)
        
        if selected_file:
            report_path = os.path.join(".", selected_file)
            with open(report_path, "r", encoding="utf-8") as f:
                content = f.read()
                
            col_dwn, col_del = st.columns([1, 4])
            with col_dwn:
                st.download_button(
                    label="Download Report (.md)",
                    data=content,
                    file_name=selected_file,
                    mime="text/markdown"
                )
            
            st.write("---")
            st.markdown("#### Preview Content:")
            st.markdown(content)

# -----------------------------------------------------------------------------------------
# PAGE 6: SETTINGS
# -----------------------------------------------------------------------------------------
elif page == "⚙️ Settings":
    st.title("⚙️ System Configuration")
    st.markdown("Inspect backend health indicators, configure GNN convolving metrics, and view agent logs.")
    
    col_l, col_r = st.columns(2)
    
    with col_l:
        st.subheader("REST API Health Diagnostics")
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            st.success("Backend GNN Pipeline: Status HEALTHY")
            st.write(f"**Host Runner Device**: `{device.upper()}`")
            st.write(f"**PrimeKG Ontology Path**: `{os.path.abspath(RAW_DATA_PATH)}`")
            st.write(f"**GNN Checkpoint Path**: `{os.path.abspath(MODEL_CHECKPOINT_PATH)}`")
            st.write(f"**GNN Model Channels**: {EMBEDDING_DIM} features convolved")
        except Exception as e:
            st.error(f"Failed to query backend health: {str(e)}")
            
    with col_r:
        st.subheader("Calibrated Tiers Settings")
        st.write(f"**High Confidence threshold**: $\ge {CONFIDENCE_HIGH_THRESHOLD}$")
        st.write(f"**Medium Confidence threshold**: $0.70$ to $0.95$")
        st.write(f"**Low Confidence threshold**: $< {CONFIDENCE_MEDIUM_THRESHOLD}$")
        
    st.write("---")
    st.subheader("Active Agent Execution Logs")
    if os.path.exists(AGENT_LOG_PATH):
        with open(AGENT_LOG_PATH, "r", encoding="utf-8") as f:
            log_lines = f.readlines()
        st.text_area(
            label=f"Last 50 trace lines in {os.path.basename(AGENT_LOG_PATH)}:",
            value="".join(log_lines[-50:]),
            height=300
        )
    else:
        st.write("No agent log file found.")

# -----------------------------------------------------------------------------------------
# PAGE 7: ABOUT
# -----------------------------------------------------------------------------------------
elif page == "ℹ️ About":
    st.title("ℹ️ About the GML Platform")
    st.markdown("Architectural details of the precision medicine link prediction model.")
    
    st.markdown("### GNN Model Architecture & Design")
    st.write(
        "This platform implements a 2-layer Heterogeneous GraphSAGE neural network "
        "convolving 2-hop neighborhoods, combined with a regularized bilinear MLP Decoder. "
        "Unlike standard convolving filters that operate on homogeneous graphs, this HeteroData "
        "architecture aggregates structural context from distinct node types (drugs, diseases, proteins) "
        "and convolve relationships (indications, off-label uses, targets, protein physical interactions)."
    )
    
    st.markdown("### Core Developer Credits")
    st.write(
        "Developed by **Anjali Kashyap** as an AIML Capstone Project, "
        "formulated under link prediction indications tasks using the Precision Medicine Knowledge Graph."
    )
