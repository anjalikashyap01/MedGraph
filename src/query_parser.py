import re

def extract_disease_name(query):
    """
    Decoupled Natural Language query parser.
    Accepts natural language queries and extracts the disease target name:
    1. Normalizes capitalization to lowercase.
    2. Strips possessive apostrophe-s ('s) from disease names to prevent lookup misses.
    3. Traces target disease using conversational regex templates.
    4. Cleans trailing punctuation.
    """
    if not query:
        return ""
        
    normalized = query.lower()
    
    # Clean possessives (e.g. Parkinson's -> Parkinson)
    # Must clean before removing general punctuation to avoid Alzheimer's -> Alzheimers
    normalized = re.sub(r"\'s\b", "", normalized)
    
    # Conversational pattern list
    patterns = [
        r"suggest drugs for (.*)",
        r"find treatments for (.*)",
        r"what are some candidates for (.*)",
        r"repurposing candidates for (.*)",
        r"therapeutics for (.*)",
        r"treatment of (.*)",
        r"search (.*)"
    ]
    
    disease = normalized
    for pat in patterns:
        match = re.search(pat, normalized)
        if match:
            disease = match.group(1)
            break
            
    # Clean punctuation and extra spaces
    disease = re.sub(r"[^\w\s-]", "", disease)
    disease = disease.strip()
    
    return disease
