"""
mfcc_analysis.py

Layer 2: MFCC & Spectral Forensic Analysis
------------------------------------------
This module extracts MFCC, spectral, and harmonic/noise structure features
from an audio file and produces a rule-based forensic interpretation.

Goal:
Detect overly smooth or unnaturally stable speech patterns that may appear
in synthetic / AI-generated audio.

This module returns:
- raw MFCC and spectral features
- mfcc_suspicion_score
- status
- observations
- summary

Important:
----------
This is a heuristic forensic module.
It does NOT prove an audio is fake.
It only checks whether spectral behavior looks suspiciously stable or unnatural.

Requirements:
-------------
pip install librosa numpy
"""

import numpy as np
import librosa


# ---------------------------------------------------------
# Small constant to avoid division by zero
# ---------------------------------------------------------
EPSILON = 1e-10


# ---------------------------------------------------------
# Helper: safe float conversion
# ---------------------------------------------------------
def safe_float(value, digits=4):
    """
    Convert a numeric value into a normal Python float safely.
    Returns None if conversion fails.
    """
    try:
        return round(float(value), digits)
    except Exception:
        return None


# ---------------------------------------------------------
# Helper: safe list conversion
# ---------------------------------------------------------
def safe_list(array, digits=4):
    """
    Convert a numpy array into a rounded Python list safely.
    Returns None if conversion fails.
    """
    try:
        arr = np.asarray(array, dtype=float)
        return [round(float(x), digits) for x in arr]
    except Exception:
        return None


# ---------------------------------------------------------
# Helper: default response structure
# ---------------------------------------------------------
def default_response(error_message=None):
    """
    Safe fallback response used when audio is invalid, silent, too short,
    or feature extraction fails.
    """
    response = {
        "mfcc_analysis": {
            "error": True,
            "duration_seconds": None,
            "mfcc_mean": None,
            "mfcc_variance": None,
            "mfcc_variance_score": None,
            "spectral_centroid_mean": None,
            "spectral_centroid_std": None,
            "spectral_bandwidth_mean": None,
            "spectral_rolloff_mean": None,
            "spectral_contrast_mean": None,
            "spectral_flatness_mean": None,
            "spectral_flatness_std": None,
            "harmonic_energy": None,
            "percussive_energy": None,
            "harmonic_ratio": None,
            "mfcc_suspicion_score": 50,
            "status": "Analysis Unreliable",
            "observations": [
                error_message if error_message else "Unable to analyze MFCC features reliably"
            ],
            "summary": (
                error_message if error_message
                else "MFCC analysis could not be completed reliably"
            )
        }
    }
    return response


# ---------------------------------------------------------
# Helper: check whether audio is too short
# ---------------------------------------------------------
def is_audio_too_short(audio, min_samples=2048):
    """
    Some frame-based features need a minimum number of samples.
    """
    return audio is None or len(audio) < min_samples


# ---------------------------------------------------------
# Helper: compute signal energy
# ---------------------------------------------------------
def compute_energy(signal):
    """
    Compute average signal energy using mean(square(signal)).
    """
    try:
        if signal is None or len(signal) == 0:
            return None
        return float(np.mean(np.square(signal)))
    except Exception:
        return None


# ---------------------------------------------------------
# Helper: add score
# ---------------------------------------------------------
def add_score(score, observations, condition, points, message):
    """
    Add weighted suspicion points if a condition is true.
    """
    if condition:
        score += points
        observations.append(message)
    return score


# ---------------------------------------------------------
# Helper: convert score to status
# ---------------------------------------------------------
def get_mfcc_status(score):
    """
    Convert numeric MFCC suspicion score into a readable label.
    """
    if score <= 24:
        return "Spectral Pattern Appears Natural"
    elif score <= 54:
        return "Mildly Suspicious Spectral Pattern"
    else:
        return "Suspiciously Stable Spectral Pattern"


# ---------------------------------------------------------
# Helper: compute MFCC suspicion score
# ---------------------------------------------------------
def compute_mfcc_suspicion_score(
    mfcc_variance_score,
    spectral_centroid_std,
    spectral_flatness_mean,
    spectral_flatness_std,
    harmonic_ratio,
    spectral_contrast_mean,
    spectral_bandwidth_mean
):
    """
    Convert spectral / MFCC findings into a weighted suspicion score (0-100).

    Suspicion increases when:
    - MFCC variance is low
    - spectral centroid variation is too low
    - spectral flatness is unusually low/high
    - spectral flatness variation is too stable
    - harmonic ratio is overly high
    - spectral contrast is unusually low
    - bandwidth is unusually narrow

    This is heuristic and explainable, designed for a college forensic project.
    """
    # Small non-zero baseline:
    # avoids overconfident 0 scores when analysis succeeds but no major rules fire
    score = 5
    observations = []

    # ---------------------------------------------------------
    # 1. MFCC variance score
    # Lower MFCC variance may indicate over-stable spectral patterns
    # ---------------------------------------------------------
    if mfcc_variance_score is not None:
        score = add_score(
            score,
            observations,
            mfcc_variance_score < 25,
            22,
            "MFCC variance is lower than expected for natural speech"
        )
        score = add_score(
            score,
            observations,
            25 <= mfcc_variance_score < 50,
            12,
            "MFCC variance is somewhat low"
        )

    # ---------------------------------------------------------
    # 2. Spectral centroid variation
    # Low centroid std can indicate spectral over-smoothness
    # ---------------------------------------------------------
    if spectral_centroid_std is not None:
        score = add_score(
            score,
            observations,
            spectral_centroid_std < 180,
            14,
            "Spectral centroid variation is unusually low"
        )
        score = add_score(
            score,
            observations,
            180 <= spectral_centroid_std < 350,
            7,
            "Spectral centroid variation is somewhat low"
        )

    # ---------------------------------------------------------
    # 3. Spectral flatness mean
    # Very low flatness -> too tonal / too clean
    # Very high flatness -> too noisy / unusual
    # ---------------------------------------------------------
    if spectral_flatness_mean is not None:
        score = add_score(
            score,
            observations,
            spectral_flatness_mean < 0.001,
            10,
            "Spectral flatness is unusually low"
        )
        score = add_score(
            score,
            observations,
            spectral_flatness_mean > 0.08,
            10,
            "Spectral flatness is unusually high"
        )

    # ---------------------------------------------------------
    # 4. Spectral flatness std
    # Very low variation may indicate overly stable texture
    # ---------------------------------------------------------
    if spectral_flatness_std is not None:
        score = add_score(
            score,
            observations,
            spectral_flatness_std < 0.001,
            8,
            "Spectral flatness variation is unusually stable"
        )

    # ---------------------------------------------------------
    # 5. Harmonic ratio
    # High harmonic ratio may indicate suspiciously smooth, over-clean speech
    # ---------------------------------------------------------
    if harmonic_ratio is not None:
        score = add_score(
            score,
            observations,
            harmonic_ratio > 6.0,
            16,
            "Harmonic ratio is unusually high, suggesting overly smooth speech structure"
        )
        score = add_score(
            score,
            observations,
            4.0 < harmonic_ratio <= 6.0,
            8,
            "Harmonic ratio is somewhat elevated"
        )

    # ---------------------------------------------------------
    # 6. Spectral contrast
    # Lower contrast may indicate flatter spectral texture
    # ---------------------------------------------------------
    if spectral_contrast_mean is not None:
        score = add_score(
            score,
            observations,
            spectral_contrast_mean < 15,
            10,
            "Spectral contrast is lower than expected"
        )
        score = add_score(
            score,
            observations,
            15 <= spectral_contrast_mean < 20,
            5,
            "Spectral contrast is mildly low"
        )

    # ---------------------------------------------------------
    # 7. Spectral bandwidth
    # Narrow bandwidth may indicate over-regular speech content
    # ---------------------------------------------------------
    if spectral_bandwidth_mean is not None:
        score = add_score(
            score,
            observations,
            spectral_bandwidth_mean < 1400,
            8,
            "Spectral bandwidth is unusually narrow"
        )

    # ---------------------------------------------------------
    # 8. Interaction rules
    # Stronger than simple threshold-only logic
    # ---------------------------------------------------------
    if (
        mfcc_variance_score is not None and mfcc_variance_score < 25 and
        spectral_centroid_std is not None and spectral_centroid_std < 180
    ):
        score = add_score(
            score,
            observations,
            True,
            8,
            "Both MFCC variability and spectral movement are suspiciously low"
        )

    if (
        harmonic_ratio is not None and harmonic_ratio > 5.5 and
        spectral_flatness_std is not None and spectral_flatness_std < 0.0015
    ):
        score = add_score(
            score,
            observations,
            True,
            7,
            "Speech appears highly harmonic and overly stable in spectral texture"
        )

    if (
        spectral_flatness_mean is not None and spectral_flatness_mean < 0.0015 and
        spectral_contrast_mean is not None and spectral_contrast_mean < 18
    ):
        score = add_score(
            score,
            observations,
            True,
            6,
            "Spectral shape appears overly clean and low in contrast"
        )

    # ---------------------------------------------------------
    # 9. Mild catch-all stability rule
    # Prevents too many near-zero outputs when the signal is valid
    # but still somewhat over-stable
    # ---------------------------------------------------------
    if (
        mfcc_variance_score is not None and mfcc_variance_score < 60 and
        spectral_centroid_std is not None and spectral_centroid_std < 500 and
        score < 15
    ):
        score = add_score(
            score,
            observations,
            True,
            6,
            "Spectral behavior is mildly over-stable for natural conversational speech"
        )

    # Clamp score
    score = max(0, min(100, int(round(score))))

    if not observations:
        observations.append("No strong suspicious spectral stability patterns detected")

    return score, observations


# ---------------------------------------------------------
# Main function
# ---------------------------------------------------------
def extract_mfcc(audio_path):
    """
    Load an audio file and extract MFCC, spectral, and harmonic/noise features.

    Parameters:
        audio_path (str): Path to the input audio file

    Returns:
        dict: Structured MFCC forensic analysis output
    """
    try:
        # ---------------------------------------------------------
        # Step 1: Load audio
        # sr=16000 standardizes the sample rate
        # mono=True converts stereo to mono
        # ---------------------------------------------------------
        audio, sr = librosa.load(audio_path, sr=16000, mono=True)

        if audio is None or len(audio) == 0:
            return default_response("Audio is empty or could not be loaded")

        if np.allclose(audio, 0):
            return default_response("Audio appears silent")

        if is_audio_too_short(audio):
            return default_response("Audio is too short for stable MFCC/spectral analysis")

        duration_seconds = len(audio) / sr if sr else None

        # ---------------------------------------------------------
        # Step 2: Extract MFCC features
        # MFCC captures the spectral fingerprint of speech
        # ---------------------------------------------------------
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sr,
            n_mfcc=13
        )

        if mfcc is None or mfcc.size == 0:
            return default_response("MFCC features could not be computed")

        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_variance = np.var(mfcc, axis=1)
        mfcc_variance_score = np.mean(mfcc_variance)

        # ---------------------------------------------------------
        # Step 3: Extract spectral features
        # ---------------------------------------------------------
        spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)
        spectral_contrast = librosa.feature.spectral_contrast(y=audio, sr=sr)
        spectral_flatness = librosa.feature.spectral_flatness(y=audio)

        spectral_centroid_mean = np.mean(spectral_centroid)
        spectral_centroid_std = np.std(spectral_centroid)
        spectral_bandwidth_mean = np.mean(spectral_bandwidth)
        spectral_rolloff_mean = np.mean(spectral_rolloff)
        spectral_contrast_mean = np.mean(spectral_contrast)
        spectral_flatness_mean = np.mean(spectral_flatness)
        spectral_flatness_std = np.std(spectral_flatness)

        # ---------------------------------------------------------
        # Step 4: Harmonic / percussive separation
        # Harmonic = tonal / regular
        # Percussive = noisy / transient
        # ---------------------------------------------------------
        harmonic_audio, percussive_audio = librosa.effects.hpss(audio)

        harmonic_energy = compute_energy(harmonic_audio)
        percussive_energy = compute_energy(percussive_audio)

        if harmonic_energy is not None and percussive_energy is not None:
            harmonic_ratio = harmonic_energy / (percussive_energy + EPSILON)
        else:
            harmonic_ratio = None

        # ---------------------------------------------------------
        # Step 5: Compute suspicion score + observations
        # ---------------------------------------------------------
        mfcc_suspicion_score, observations = compute_mfcc_suspicion_score(
            mfcc_variance_score=mfcc_variance_score,
            spectral_centroid_std=spectral_centroid_std,
            spectral_flatness_mean=spectral_flatness_mean,
            spectral_flatness_std=spectral_flatness_std,
            harmonic_ratio=harmonic_ratio,
            spectral_contrast_mean=spectral_contrast_mean,
            spectral_bandwidth_mean=spectral_bandwidth_mean
        )

        status = get_mfcc_status(mfcc_suspicion_score)

        if mfcc_suspicion_score <= 24:
            summary = "Spectral and MFCC patterns appear reasonably natural"
        elif mfcc_suspicion_score <= 54:
            summary = "Spectral analysis shows mild suspicious stability"
        else:
            summary = "Spectral analysis shows suspiciously stable or synthetic-like patterns"

        # ---------------------------------------------------------
        # Step 6: Return structured output
        # ---------------------------------------------------------
        return {
            "mfcc_analysis": {
                "error": False,
                "duration_seconds": safe_float(duration_seconds),
                "mfcc_mean": safe_list(mfcc_mean),
                "mfcc_variance": safe_list(mfcc_variance),
                "mfcc_variance_score": safe_float(mfcc_variance_score),
                "spectral_centroid_mean": safe_float(spectral_centroid_mean),
                "spectral_centroid_std": safe_float(spectral_centroid_std),
                "spectral_bandwidth_mean": safe_float(spectral_bandwidth_mean),
                "spectral_rolloff_mean": safe_float(spectral_rolloff_mean),
                "spectral_contrast_mean": safe_float(spectral_contrast_mean),
                "spectral_flatness_mean": safe_float(spectral_flatness_mean, digits=6),
                "spectral_flatness_std": safe_float(spectral_flatness_std, digits=6),
                "harmonic_energy": safe_float(harmonic_energy, digits=6),
                "percussive_energy": safe_float(percussive_energy, digits=6),
                "harmonic_ratio": safe_float(harmonic_ratio),
                "mfcc_suspicion_score": mfcc_suspicion_score,
                "status": status,
                "observations": observations,
                "summary": summary
            }
        }

    except FileNotFoundError:
        return default_response("Audio file not found")

    except Exception as e:
        return default_response(f"Failed to extract MFCC/spectral features: {str(e)}")