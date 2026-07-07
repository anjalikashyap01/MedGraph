import os
import datetime

def generate_medical_report(disease_name, disease_id, predictions, output_dir="."):
    """
    Compiles predictions, Dijkstra shortest pathways, and parameter metadata
    into a professional, downloadable Markdown report.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Format filename safely (replace spaces and special characters)
    safe_name = disease_name.replace(" ", "_").replace("'", "").replace("/", "_")
    filename = f"repurposing_report_{safe_name}.md"
    filepath = os.path.join(output_dir, filename)
    
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC")
    
    md_content = f"""# GNN Drug Repurposing Recommendation Report
**Target Disease**: {disease_name} ({disease_id})
**Generated Timestamp**: {timestamp}
**Model Pipeline Version**: 2.0.0 (Heterogeneous GraphSAGE)

---

## 1. Executive Summary
This document outlines candidate therapeutic compounds recommended for the treatment of **{disease_name}**. The discovery process was executed using a 2-layer Heterogeneous GraphSAGE neural network trained on the Precision Medicine Knowledge Graph (PrimeKG). Candidates were prioritized based on edge prediction probability logits convolved over the GNN.

---

## 2. Top Prioritized Recommendations
The table below ranks the top prioritized candidate drugs, excluding known treatment indications or contraindications.

| Rank | Drug Name | Drug ID | GNN Confidence | Confidence Tier | Path Length |
| :--- | :--- | :--- | :--- | :--- | :--- |
"""
    
    for c in predictions:
        md_content += f"| {c['rank']} | {c['drug_name']} | {c['drug_id']} | {c['confidence']:.5f} | {c['confidence_level']} | {c['hops_count']} |\n"
        
    md_content += """
---

## 3. Explanations & Biological Evidence Pathways
For each recommended candidate, the GNN sub-network was queried using Dijkstra shortest-path pathfinding to identify the target links.

"""
    
    for c in predictions:
        clean_path = c["pathway"].replace(" | ", " &rarr; ")
        md_content += f"""### Rank {c['rank']}: {c['drug_name']} ({c['drug_id']})
*   **Indication Score**: `{c['confidence']:.5f}`
*   **Confidence Tier**: **{c['confidence_level']}**
*   **Evidence Path**: {clean_path}
*   **Mechanistic Hypothesis**:
    > {c['explanation']}
*   **Technical Justification**:
    {c['confidence_justification']}

"""
        
    md_content += """
---

## 4. Discovery Problem Formulation
Drug discovery suffers from high failure rates and escalating costs, a trend known as **Eroom's Law**. Repurposing FDA-approved drugs for novel indications addresses this bottleneck by capitalizing on established safety profiles.
By formulating drug repurposing as a link prediction task on `('drug', 'indication', 'disease')` edges, our GNN convolved the 2-hop neighborhoods of 6,642 drugs and 6,289 diseases in PrimeKG to identify links that are topologically similar to known treatments.

---

## 5. Next-Generation Recommendations
To validate these *in-silico* hypotheses:
1.  **In-Vitro Screening**: Screen candidates in disease-specific cell lines to assay target modulation.
2.  **In-Vivo Assays**: Evaluate therapeutic indices in animal models.
3.  **Electronic Health Records (EHR)**: Audit clinical registries to check if patients taking these candidates for other reasons show reduced disease incidence.
"""

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(md_content)
        
    print(f"[*] Markdown report successfully exported to: {filepath}")
    return filepath
