import json
import os
import metadata_analysis
print("Using metadata_analysis from:", metadata_analysis.__file__)

from metadata_analysis import analyze_metadata
from mfcc_analysis import extract_mfcc
from pitch_analysis import analyze_pitch
from authenticity_score import analyze_authenticity



def safe_score(value, default=50.0):
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default




def run_pipeline(audio_path, debug=True):
    
    audio_path = os.path.abspath(audio_path)
    print("\nRunning Audio Forensic Pipeline...")
    print("Audio File:", audio_path)

    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    metadata_result = analyze_metadata(audio_path)
    print("Layer 1 complete")

    mfcc_result = extract_mfcc(audio_path)
    print("Layer 2A complete")

    pitch_result = analyze_pitch(audio_path, mfcc_result)
    print("Layer 2B complete")

    if debug:
        print("\nRAW METADATA RESULT:")
        print(metadata_result)

        print("\nRAW MFCC RESULT:")
        print(mfcc_result)

        print("\nRAW PITCH RESULT:")
        print(pitch_result)

    metadata_score = safe_score(
        metadata_result.get("metadata_analysis", {}).get("metadata_suspicion_score", 50)
    )
    mfcc_score = safe_score(
        mfcc_result.get("mfcc_analysis", {}).get("mfcc_suspicion_score", 50)
    )
    biological_score = safe_score(
        pitch_result.get("voice_biological_analysis", {}).get("biological_suspicion_score", 50)
    )

    if debug:
        print("\nExtracted Scores:")
        print("Metadata Score   :", metadata_score)
        print("MFCC Score       :", mfcc_score)
        print("Biological Score :", biological_score)

    final_result = analyze_authenticity(
        metadata_suspicion_score=metadata_score,
        mfcc_suspicion_score=mfcc_score,
        biological_suspicion_score=biological_score
    )

    print("Layer 3 complete")

    report = {
        "audio_path": audio_path,
        "metadata_analysis": metadata_result,
        "mfcc_analysis": mfcc_result,
        "pitch_analysis": pitch_result,
        "final_authenticity": final_result
    }

    return report


if __name__ == "__main__":
    audio_path = "samples/converted.wav"
    print("\nDEBUG FILE CHECK")
    print("Exists?", os.path.exists(audio_path))
    print("Absolute path:", os.path.abspath(audio_path))
    report = run_pipeline(audio_path, debug=False)

    print("\nFINAL FORENSIC REPORT\n")
    print(json.dumps(report, indent=4))