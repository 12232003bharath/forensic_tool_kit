"""
authenticity_score.py

Layer 3: Authenticity Scoring Engine

Purpose:
Combine outputs from:
- metadata_analysis.py
- mfcc_analysis.py
- pitch_analysis.py

Inputs:
- metadata_suspicion_score (0-100)
- mfcc_suspicion_score (0-100)
- biological_suspicion_score (0-100)

Output:
A weighted authenticity result with:
- authenticity_score
- final_suspicion_score
- verdict
- status
- confidence_level
- observations
- summary
- final_assessment
"""

from typing import Dict, List, Any


# -------------------------------
# Utility Functions
# -------------------------------

def clamp_score(score: float) -> float:
    """
    Ensure score stays in 0-100 range.
    """
    return max(0.0, min(100.0, float(score)))


def determine_confidence(
    metadata_score: float,
    mfcc_score: float,
    biological_score: float
) -> str:
    """
    Confidence depends on agreement between the three layers.
    Smaller spread = higher agreement = higher confidence.
    """
    scores = [metadata_score, mfcc_score, biological_score]
    spread = max(scores) - min(scores)

    if spread < 20:
        return "High"
    elif spread < 40:
        return "Medium"
    else:
        return "Low"


def determine_base_status(authenticity_score: float) -> str:
    """
    Technical status derived from authenticity score.
    """
    if authenticity_score >= 80:
        return "authentic"
    elif authenticity_score >= 60:
        return "mostly_authentic"
    elif authenticity_score >= 40:
        return "suspicious"
    else:
        return "likely_synthetic"


def generate_observations(
    metadata_score: float,
    mfcc_score: float,
    biological_score: float,
    verdict: str
) -> List[str]:
    """
    Generate human-readable observations based on score patterns.
    """
    observations = []

    # Metadata observations
    if metadata_score < 30:
        observations.append("Metadata shows low signs of tampering or file-level irregularities.")
    elif metadata_score < 60:
        observations.append("Metadata shows moderate irregularities and should be reviewed carefully.")
    else:
        observations.append("Metadata indicates strong signs of possible editing, reprocessing, or tampering.")

    # MFCC observations
    if mfcc_score < 30:
        observations.append("MFCC acoustic characteristics appear consistent with natural human speech.")
    elif mfcc_score < 60:
        observations.append("MFCC features show some unusual acoustic patterns requiring review.")
    else:
        observations.append("MFCC analysis suggests strong acoustic irregularities often associated with synthetic or manipulated speech.")

    # Biological observations
    if biological_score < 30:
        observations.append("Pitch and biological vocal patterns appear plausible for a human speaker.")
    elif biological_score < 60:
        observations.append("Pitch behavior shows moderate irregularity in biological vocal patterns.")
    else:
        observations.append("Pitch behavior appears biologically implausible and may indicate synthetic generation or heavy manipulation.")

    # Verdict-specific observation
    if verdict == "Highly Authentic":
        observations.append("All major forensic layers align toward a natural and authentic voice sample.")
    elif verdict == "Authentic Voice but Potentially Edited":
        observations.append("The voice appears human, but file-level evidence suggests possible editing or post-processing.")
    elif verdict == "Suspicious / Needs Review":
        observations.append("The forensic indicators are mixed, so the sample should be reviewed manually.")
    elif verdict == "Likely Synthetic":
        observations.append("Multiple signal-level indicators suggest the audio may not originate from a natural human voice.")

    return observations


def determine_verdict(
    metadata_score: float,
    mfcc_score: float,
    biological_score: float,
    authenticity_score: float
) -> str:
    """
    Rule-aware verdict logic.
    This is more intelligent than using score thresholds alone.
    """

    # Case 1: All clean
    if metadata_score < 30 and mfcc_score < 30 and biological_score < 30:
        return "Highly Authentic"

    # Case 2: Voice seems real, but file may be edited
    if metadata_score >= 60 and mfcc_score < 40 and biological_score < 40:
        return "Authentic Voice but Potentially Edited"

    # Case 3: Strong synthetic indicators in voice itself
    if mfcc_score >= 60 and biological_score >= 60:
        return "Likely Synthetic"

    # Case 4: High overall authenticity despite mild noise
    if authenticity_score >= 80 and mfcc_score < 40 and biological_score < 40:
        return "Highly Authentic"

    # Case 5: Very low authenticity
    if authenticity_score < 40:
        return "Likely Synthetic"

    # Default mixed zone
    return "Suspicious / Needs Review"


def determine_final_assessment(
    verdict: str,
    confidence_level: str
) -> str:
    """
    Final assessment sentence for report / frontend display.
    """
    if verdict == "Highly Authentic":
        return f"The audio appears highly authentic with {confidence_level.lower()}-to-{confidence_level.lower()} layer consistency."
    elif verdict == "Authentic Voice but Potentially Edited":
        return f"The voice likely belongs to a real human speaker, but the file shows signs of possible editing. Confidence: {confidence_level}."
    elif verdict == "Suspicious / Needs Review":
        return f"The sample contains mixed forensic indicators and should undergo manual expert review. Confidence: {confidence_level}."
    else:
        return f"The sample shows multiple indicators of synthetic or heavily manipulated audio. Confidence: {confidence_level}."


def determine_summary(
    verdict: str,
    metadata_score: float,
    mfcc_score: float,
    biological_score: float,
    authenticity_score: float
) -> str:
    """
    Generate a short summary paragraph.
    """
    if verdict == "Highly Authentic":
        return (
            f"The audio sample achieved an authenticity score of {authenticity_score:.2f}/100. "
            f"Metadata, MFCC, and biological pitch analysis all indicate low suspicion, "
            f"supporting the conclusion that the sample is highly authentic."
        )

    if verdict == "Authentic Voice but Potentially Edited":
        return (
            f"The audio sample achieved an authenticity score of {authenticity_score:.2f}/100. "
            f"Although the MFCC and biological pitch patterns remain consistent with a natural human voice, "
            f"the metadata layer indicates possible editing or file-level tampering."
        )

    if verdict == "Likely Synthetic":
        return (
            f"The audio sample achieved an authenticity score of {authenticity_score:.2f}/100. "
            f"Strong suspicion in MFCC and biological vocal analysis suggests that the voice may be synthetic "
            f"or heavily manipulated, even if metadata appears partially normal."
        )

    return (
        f"The audio sample achieved an authenticity score of {authenticity_score:.2f}/100. "
        f"The forensic indicators are mixed across metadata, acoustic, and biological layers, "
        f"so the sample should be treated as suspicious and reviewed further."
    )


# -------------------------------
# Main Layer 3 Function
# -------------------------------

def analyze_authenticity(
    metadata_suspicion_score: float,
    mfcc_suspicion_score: float,
    biological_suspicion_score: float
) -> Dict[str, Any]:
    """
    Main Layer 3 analysis function.

    Weights:
    - Metadata:   0.25
    - MFCC:       0.35
    - Biological: 0.40
    """

    # Clamp inputs
    metadata_score = clamp_score(metadata_suspicion_score)
    mfcc_score = clamp_score(mfcc_suspicion_score)
    biological_score = clamp_score(biological_suspicion_score)

    # Weights
    metadata_weight = 0.25
    mfcc_weight = 0.35
    biological_weight = 0.40

    # Weighted suspicion
    final_suspicion_score = round(
        (metadata_score * metadata_weight) +
        (mfcc_score * mfcc_weight) +
        (biological_score * biological_weight),
        2
    )

    # Convert to authenticity
    authenticity_score = round(100.0 - final_suspicion_score, 2)

    # Derived fields
    confidence_level = determine_confidence(metadata_score, mfcc_score, biological_score)
    status = determine_base_status(authenticity_score)
    verdict = determine_verdict(metadata_score, mfcc_score, biological_score, authenticity_score)
    observations = generate_observations(metadata_score, mfcc_score, biological_score, verdict)
    summary = determine_summary(verdict, metadata_score, mfcc_score, biological_score, authenticity_score)
    final_assessment = determine_final_assessment(verdict, confidence_level)

    return {
        "authenticity_score": authenticity_score,
        "final_suspicion_score": final_suspicion_score,
        "verdict": verdict,
        "status": status,
        "confidence_level": confidence_level,
        "input_scores": {
            "metadata_suspicion_score": metadata_score,
            "mfcc_suspicion_score": mfcc_score,
            "biological_suspicion_score": biological_score
        },
        "weighted_breakdown": {
            "metadata_weight": metadata_weight,
            "mfcc_weight": mfcc_weight,
            "biological_weight": biological_weight,
            "metadata_contribution": round(metadata_score * metadata_weight, 2),
            "mfcc_contribution": round(mfcc_score * mfcc_weight, 2),
            "biological_contribution": round(biological_score * biological_weight, 2)
        },
        "observations": observations,
        "summary": summary,
        "final_assessment": final_assessment
    }


# -------------------------------
# Example Testing
# -------------------------------

if __name__ == "__main__":
    test_cases = [
        {
            "name": "Highly Authentic Case",
            "metadata": 20,
            "mfcc": 18,
            "biological": 15
        },
        {
            "name": "Authentic but Edited Case",
            "metadata": 75,
            "mfcc": 22,
            "biological": 18
        },
        {
            "name": "Likely Synthetic Case",
            "metadata": 25,
            "mfcc": 72,
            "biological": 78
        },
        {
            "name": "Suspicious Mixed Case",
            "metadata": 55,
            "mfcc": 48,
            "biological": 52
        }
    ]

    for case in test_cases:
        print("\n" + "=" * 70)
        print(f"TEST CASE: {case['name']}")
        result = analyze_authenticity(
            metadata_suspicion_score=case["metadata"],
            mfcc_suspicion_score=case["mfcc"],
            biological_suspicion_score=case["biological"]
        )

        for key, value in result.items():
            print(f"{key}: {value}")