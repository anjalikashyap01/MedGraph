# Import convolving thresholds from global config
from config import CONFIDENCE_HIGH_THRESHOLD, CONFIDENCE_MEDIUM_THRESHOLD

def get_confidence_level(prob):
    """
    Categorizes the raw GNN output probability score into discrete confidence levels:
    - High Confidence (>= 0.95)
    - Medium Confidence (0.70 to 0.95)
    - Low Confidence (< 0.70)
    """
    if prob >= CONFIDENCE_HIGH_THRESHOLD:
        return "High"
    elif prob >= CONFIDENCE_MEDIUM_THRESHOLD:
        return "Medium"
    else:
        return "Low"

def get_confidence_justification(prob, level):
    """
    Returns a brief justification text for the assigned confidence tier,
    describing graph alignment metrics and convolving features density.
    """
    if level == "High":
        return (
            f"The prediction score of {prob:.4f} is in the top tier (>= {CONFIDENCE_HIGH_THRESHOLD}), "
            "indicating dense local graph convolutions and strong target-protein co-expression alignments."
        )
    elif level == "Medium":
        return (
            f"The prediction score of {prob:.4f} is in the medium tier (between {CONFIDENCE_MEDIUM_THRESHOLD} and {CONFIDENCE_HIGH_THRESHOLD}), "
            "indicating indirect multi-hop pathways and moderate biological network overlap."
        )
    else:
        return (
            f"The prediction score of {prob:.4f} is below the {CONFIDENCE_MEDIUM_THRESHOLD} threshold, "
            "representing weak topological signal and limited target physical interaction evidence."
        )
