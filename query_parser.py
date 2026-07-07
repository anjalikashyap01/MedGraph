"""
=========================================================================================
BIOMEDICAL NATURAL LANGUAGE QUERY PARSER (query_parser.py)
=========================================================================================
This module provides natural language parsing and entity extraction:
1. Regex-based pattern matching to clean conversational query prefixes.
2. Possessive cleaning (e.g. 'Alzheimer's' -> 'Alzheimer') to match clinical naming.
3. Jaccard-overlap fuzzy suggestions to recover from spelling variations.

Can be imported by agent controllers (agent.py) or run as a standalone script.
=========================================================================================
"""

import re
import logging
from typing import List, Dict, Tuple, Any

logger = logging.getLogger("QueryParser")

def clean_possessives(text: str) -> str:
    """
    Removes possessive markers like "'s" or "s'" from words.
    Example: "Alzheimer's disease" -> "Alzheimer disease"
    """
    return re.sub(r"\'s\b|\bs\'", "", text, flags=re.IGNORECASE).strip()

def extract_disease_name(query: str) -> str:
    """
    Uses regular expression triggers to extract target conditions from natural language text.
    Ignores extra filler words and cleans possessives.
    """
    # 1. Normalize possessive endings first
    query_clean = clean_possessives(query)
    
    # 2. Strip non-alphanumeric punctuation (except spaces, hyphens, and slashes)
    cleaned = re.sub(r'[^\w\s\-\/]', '', query_clean).strip()
    
    # 3. Regular expression patterns for common conversational structures
    patterns = [
        r'\btreat(?:ments?|ing)?\s+for\s+(.+)',
        r'\btreat(?:s|ed|ing)?\s+(.+)',
        r'\brepurpose(?:d)?\s+for\s+(.+)',
        r'\bcandidates?\s+for\s+(.+)',
        r'\bcure(?:s|ed|ing)?\s+for\s+(.+)',
        r'\bcure(?:s|ed|ing)?\s+(.+)',
        r'\bhelp\s+with\s+(.+)',
        r'\btherapy\s+for\s+(.+)',
        r'\bagainst\s+(.+)',
        r'\bfor\s+(.+)'
    ]
    
    for pattern in patterns:
        match = re.search(pattern, cleaned, re.IGNORECASE)
        if match:
            # Return the captured subgroup representing the disease name
            extracted = match.group(1).strip()
            return extracted
            
    # Fallback to the cleaned string if no patterns match
    return cleaned

def suggest_closest_diseases(query_disease: str, disease_node2idx: Dict[str, int], 
                             id2name: Dict[str, str], limit: int = 5) -> List[str]:
    """
    Finds the top N closest matches in the vocabulary based on character set overlaps
    to handle spelling variations gracefully.
    """
    query_lower = query_disease.lower()
    query_chars = set(query_lower)
    all_suggestions = []
    
    for d_id, idx in disease_node2idx.items():
        name = id2name.get(d_id, "")
        name_lower = name.lower()
        
        # Jaccard similarity intersection over union
        intersection = len(query_chars & set(name_lower))
        union = len(query_chars | set(name_lower))
        score = intersection / union if union > 0 else 0
        
        # Boost score if query is a substring of the target name
        if query_lower in name_lower:
            score += 0.5
            
        if score > 0.15: # Filter out very low similarity noise
            all_suggestions.append((score, name))
            
    # Sort suggestions in descending order of similarity score
    all_suggestions.sort(key=lambda x: x[0], reverse=True)
    return [name for score, name in all_suggestions[:limit]]

# -----------------------------------------------------------------------------------------
# Standalone CLI Example & Validation Suite
# -----------------------------------------------------------------------------------------
if __name__ == "__main__":
    print("--- Conversational Query Parser Demo Run ---")
    
    # Mock disease dictionary database for demo matching
    mock_id2name = {
        "disease:1": "Alzheimer disease",
        "disease:2": "Parkinson disease",
        "disease:3": "type 2 diabetes",
        "disease:4": "breast cancer"
    }
    mock_node2idx = {k: i for i, k in enumerate(mock_id2name.keys())}
    
    # Test queries
    test_queries = [
        "What are the top candidates for Parkinson's disease?",
        "suggest treatments for Alzheimer's",
        "Is there a cure for breast cancer?",
        "What can help with type 2 diabetes?",
        "diabetes", # raw fallback
        "suggest candidates for Alzheemer" # misspelled
    ]
    
    for q in test_queries:
        extracted = extract_disease_name(q)
        print(f"\nQuery: '{q}'")
        print(f"Extracted: '{extracted}'")
        
        # Check against mock database
        exact_matches = [name for name in mock_id2name.values() if extracted.lower() in name.lower()]
        if exact_matches:
            print(f"Database Match: '{exact_matches[0]}'")
        else:
            # Suggest close matches
            suggestions = suggest_closest_diseases(extracted, mock_node2idx, mock_id2name)
            print(f"Validation Warn: Not found. Did you mean: {suggestions}")
