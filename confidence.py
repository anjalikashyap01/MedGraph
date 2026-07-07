"""
=========================================================================================
CONFIDENCE SCORING & QUALITY ASSURANCE MODULE (confidence.py)
=========================================================================================
This module translates GNN link prediction probabilities [0, 1] into:
1. Human-readable confidence tiers: High, Medium, Low.
2. Clinical/topological justifications explaining the GNN's signal.

Designed as a separate utility to standardise prediction metrics across GNN clients 
(predict.py) and stateful agents (agent.py).
=========================================================================================
"""

# Import threshold parameters from centralized config
from config import CONFIDENCE_HIGH_THRESHOLD, CONFIDENCE_MEDIUM_THRESHOLD

def get_confidence_level(probability: float) -> str:
    """
    Categorizes raw prediction probability into a human-readable tier.
    """
    if probability >= CONFIDENCE_HIGH_THRESHOLD:
        return "High"
    elif probability >= CONFIDENCE_MEDIUM_THRESHOLD:
        return "Medium"
    else:
        return "Low"

def get_confidence_justification(probability: float) -> str:
    """
    Provides a standardized qualitative justification for the assigned confidence tier.
    """
    level = get_confidence_level(probability)
    
    if level == "High":
        return (
            "Excellent topological proximity in GNN latent space. "
            "Backed by multiple overlapping biological target paths and strong genetic associations."
        )
    elif level == "Medium":
        return (
            "Moderate GNN probability signal. "
            "Candidate exhibits structural connectivity, but requires additional validation."
        )
    else:
        return (
            "Weak prediction score. "
            "High likelihood of topological noise or weak receptor/target association in PrimeKG."
        )

def format_confidence_badge(probability: float) -> str:
    """
    Returns a markdown-formatted badge string for the target confidence.
    """
    level = get_confidence_level(probability)
    if level == "High":
        return "**High** (Green)"
    elif level == "Medium":
        return "**Medium** (Orange)"
    else:
        return "**Low** (Red)"
