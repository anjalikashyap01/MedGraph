import os
import json
import pandas as pd

# Import centralized configuration constants
from config import RAW_DATA_PATH

def validate_disease_name(query_disease, disease_node2idx, id2name, threshold=0.3):
    """
    Scans the PrimeKG disease vocabulary.
    - If found: returns a success structured state.
    - If missed: runs character Jaccard overlap to recommend the top 3 closest matches.
    """
    clean_query = query_disease.strip().lower()
    
    # 1. Direct match check
    for d_id, idx in disease_node2idx.items():
        name = id2name.get(d_id, "").strip()
        if name.lower() == clean_query:
            return {
                "is_valid": True,
                "disease_name": name,
                "disease_id": d_id,
                "disease_index": idx,
                "suggestions": []
            }
            
    # 2. Case-insensitive substring fallback check
    for d_id, idx in disease_node2idx.items():
        name = id2name.get(d_id, "").strip()
        if clean_query in name.lower() or name.lower() in clean_query:
            return {
                "is_valid": True,
                "disease_name": name,
                "disease_id": d_id,
                "disease_index": idx,
                "suggestions": []
            }

    # 3. Fuzzy matching Jaccard overlap recommendation routine
    suggestions = []
    query_chars = set(clean_query)
    
    for d_id, idx in disease_node2idx.items():
        name = id2name.get(d_id, "Unknown")
        name_lower = name.lower()
        name_chars = set(name_lower)
        
        # Jaccard index: size of intersection / size of union
        intersection = len(query_chars.intersection(name_chars))
        union = len(query_chars.union(name_chars))
        
        if union == 0:
            continue
            
        jaccard_score = intersection / union
        
        # Substring boost: increase score if query is a substring of the candidate
        if clean_query in name_lower:
            jaccard_score += 0.5
            
        if jaccard_score >= threshold:
            suggestions.append((name, jaccard_score))

    # Sort candidates by overlap score descending
    suggestions = sorted(suggestions, key=lambda x: x[1], reverse=True)
    top_suggestions = [item[0] for item in suggestions[:3]]

    return {
        "is_valid": False,
        "disease_name": query_disease,
        "disease_id": None,
        "disease_index": None,
        "suggestions": top_suggestions
    }

if __name__ == "__main__":
    # Test stub
    print("Testing Validator Module...")
    # Load mappings stub if data loaded
    from data_loader import get_mappings_and_graph
    try:
        data, mappings = get_mappings_and_graph(RAW_DATA_PATH)
        node2idx = mappings['node2idx']
        id2name = mappings['id2name']
        
        # Test exact match
        res = validate_disease_name("Alzheimer disease", node2idx['disease'], id2name)
        print(f"Validation exact match result: {json.dumps(res, indent=2)}")
        
        # Test spelling mistake
        res_typo = validate_disease_name("Alzheemer", node2idx['disease'], id2name)
        print(f"Validation typo match result: {json.dumps(res_typo, indent=2)}")
        
    except Exception as e:
        print(f"Pre-caching files missing: {str(e)}")
