"""
=========================================================================================
BIOMEDICAL VOCABULARY VALIDATOR MODULE (validator.py)
=========================================================================================
This module is the single source of truth for validating disease names against PrimeKG:
1. Validates user queries against preprocessed disease UMLS/Mondo vocabularies.
2. Implements character-level fuzzy suggestion routing for misspelled conditions.
3. Outputs structured validation results (is_valid status, matched ID, index, recommendations).

Separates database vocab validation from NLP parsing (query_parser.py) and GNN execution.
=========================================================================================
"""

import os
import argparse
import json
from typing import Dict, List, Any, Tuple

# Local module imports
from data_loader import get_mappings_and_graph
from config import RAW_DATA_PATH

def load_disease_vocabulary(data_path: str) -> Tuple[Dict[str, int], Dict[str, str]]:
    """
    Loads disease nodes and mapping indexes from the preprocessed cache.
    If cache is missing, it triggers data_loader to build mappings.
    """
    _, mappings = get_mappings_and_graph(data_path)
    disease_node2idx = mappings['node2idx']['disease']
    id2name = mappings['id2name']
    return disease_node2idx, id2name

def get_fuzzy_suggestions(query_disease: str, disease_node2idx: Dict[str, int], 
                          id2name: Dict[str, str], limit: int = 5) -> List[str]:
    """
    Implements a fuzzy Jaccard character-set overlap algorithm to suggest closest matches.
    Used to handle spelling variations and typos gracefully.
    """
    query_lower = query_disease.lower()
    query_chars = set(query_lower)
    all_suggestions = []
    
    for d_id, idx in disease_node2idx.items():
        name = id2name.get(d_id, "")
        name_lower = name.lower()
        
        # Calculate intersection over union of characters
        intersection = len(query_chars & set(name_lower))
        union = len(query_chars | set(name_lower))
        score = intersection / union if union > 0 else 0
        
        # Boost score significantly if the queried term is a substring
        if query_lower in name_lower:
            score += 0.5
            
        if score > 0.15:
            all_suggestions.append((score, name))
            
    # Sort suggestions in descending order of score
    all_suggestions.sort(key=lambda x: x[0], reverse=True)
    return [name for score, name in all_suggestions[:limit]]

def validate_disease_name(disease_query: str, disease_node2idx: Dict[str, int], 
                          id2name: Dict[str, str], limit: int = 5) -> Dict[str, Any]:
    """
    Main validation function. Validates target queries against vocabulary mappings.
    Returns a structured dictionary detailing matches, indices, and alternatives.
    """
    query_clean = disease_query.strip()
    query_lower = query_clean.lower()
    
    exact_matches = []
    partial_matches = []
    
    # Scan dictionary
    for d_id, idx in disease_node2idx.items():
        name = id2name.get(d_id, "").lower()
        if query_lower == name:
            exact_matches.append((d_id, id2name[d_id], idx))
        elif query_lower in name:
            partial_matches.append((d_id, id2name[d_id], idx))
            
    # Resolve best match
    if exact_matches:
        selected = exact_matches[0]
        return {
            "is_valid": True,
            "query": disease_query,
            "disease_name": selected[1],
            "disease_id": selected[0],
            "disease_index": int(selected[2]),
            "suggestions": []
        }
    elif partial_matches:
        selected = partial_matches[0]
        return {
            "is_valid": True,
            "query": disease_query,
            "disease_name": selected[1],
            "disease_id": selected[0],
            "disease_index": int(selected[2]),
            "suggestions": []
        }
    else:
        # Fetch spelling suggestions
        suggestions = get_fuzzy_suggestions(disease_query, disease_node2idx, id2name, limit=limit)
        return {
            "is_valid": False,
            "query": disease_query,
            "disease_name": None,
            "disease_id": None,
            "disease_index": None,
            "suggestions": suggestions
        }

def main(args):
    try:
        # Load vocab mapping
        disease_node2idx, id2name = load_disease_vocabulary(args.data_path)
        
        # Run validator
        result = validate_disease_name(args.query, disease_node2idx, id2name, limit=args.limit)
        
        # Output structured JSON
        print(json.dumps(result, indent=2))
        
    except Exception as e:
        # Graceful error handling
        error_output = {
            "is_valid": False,
            "query": args.query,
            "error": f"Failed to load or validate vocabulary: {str(e)}",
            "suggestions": []
        }
        print(json.dumps(error_output, indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate disease name against PrimeKG mappings")
    parser.add_argument('query', type=str, help="Disease query to validate")
    parser.add_argument('--data_path', type=str, default=RAW_DATA_PATH, help="Path to raw primekg.tab")
    parser.add_argument('--limit', type=int, default=5, help="Number of spelling suggestions to return")
    
    args = parser.parse_args()
    main(args)
