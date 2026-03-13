"""
pitch_analysis.py

Layer 2: Biological Voice Analysis
----------------------------------
This module analyzes biological voice characteristics from an audio file and
produces a rule-based forensic-style assessment indicating whether the audio is:

1. Most likely human-generated
2. Possibly AI-generated / suspicious
3. Most likely AI-generated

Important:
----------
- This is a heuristic / rule-based system only.
- It does NOT use machine learning.
- The returned "probability" values are heuristic confidence estimates,
  not calibrated statistical probabilities.

Why these features matter:
--------------------------
1. Pitch:
   Pitch is the perceived highness or lowness of a voice.
   Natural human speech usually contains meaningful pitch movement.

2. Jitter:
   Jitter is the small frame-to-frame variation in pitch.
   Human voices naturally contain tiny instabilities.
   Synthetic voices can sometimes sound too smooth.

3. Shimmer:
   Shimmer is the small frame-to-frame variation in amplitude / energy.
   Human speech naturally varies in loudness.
   AI speech can sometimes be overly stable.

4. Voiced ratio:
   This measures how much of the signal contains valid voiced pitch.
   Extremely weak or overly uniform voiced behavior can be suspicious.

5. Spectral and energy stability:
   AI-generated speech may look suspiciously smooth or over-regular across time.

Requirements:
-------------
pip install librosa numpy
"""

import numpy as np
import librosa


# ---------------------------------------------------------
# Constants
# ---------------------------------------------------------
EPSILON = 1e-10
MIN_AUDIO_SAMPLES = 2048
MIN_VALID_PITCH_FRAMES = 8


# ---------------------------------------------------------
# Helper: safe rounding
# ---------------------------------------------------------
def safe_round(value, digits=4):
    """
    Safely round a numeric value.
    Returns None if conversion fails.
    """
    try:
        if value is None:
            return None
        return round(float(value), digits)
    except Exception:
        return None


# ---------------------------------------------------------
# Helper: default fallback output
# ---------------------------------------------------------
def default_output(message="Unable to analyze audio reliably"):
    """
    Safe fallback response used when audio is silent, too short,
    or pitch extraction fails badly.
    """
    final_assessment = {
        "predicted_class": "Possibly AI-generated / suspicious",
        "synthetic_probability": 50,
        "human_probability": 50,
        "confidence_level": "Low",
        "reason_summary": [message]
    }

    return {
        "voice_biological_analysis": {
            "error": True,
            "duration_seconds": None,
            "average_pitch": None,
            "pitch_variation": None,
            "jitter_score": None,
            "shimmer_score": None,
            "voiced_ratio": None,
            "rms_mean": None,
            "rms_std": None,
            "zcr_mean": None,
            "zcr_std": None,
            "spectral_centroid_mean": None,
            "spectral_centroid_std": None,
            "spectral_flatness_mean": None,
            "spectral_flatness_std": None,
            "mfcc_variance_score": None,
            "harmonic_ratio": None,
            "suspicion_score": 50,
            "biological_suspicion_score": 50,
            "status": "Possibly AI-generated / suspicious",
            "warning_level": "Low",
            "observations": [message],
            "summary": "Biological voice analysis could not be completed reliably",
            "final_assessment": final_assessment
        }
    }


# ---------------------------------------------------------
# Helper: compute mean and std
# ---------------------------------------------------------
def compute_mean_std(values):
    """
    Compute mean and standard deviation safely.
    Returns (mean, std).
    """
    try:
        arr = np.asarray(values, dtype=float).flatten()
        if arr.size == 0:
            return None, None
        return float(np.mean(arr)), float(np.std(arr))
    except Exception:
        return None, None


# ---------------------------------------------------------
# Helper: compute jitter
# ---------------------------------------------------------
def compute_jitter(pitch_values):
    """
    Jitter = average absolute frame-to-frame difference in pitch.
    """
    try:
        if pitch_values is None or len(pitch_values) < 2:
            return None

        pitch_diff = np.abs(np.diff(pitch_values))
        if len(pitch_diff) == 0:
            return None

        return float(np.mean(pitch_diff))
    except Exception:
        return None


# ---------------------------------------------------------
# Helper: compute shimmer from RMS values
# ---------------------------------------------------------
def compute_shimmer(rms_values):
    """
    Shimmer = average absolute frame-to-frame difference in RMS energy.
    """
    try:
        if rms_values is None or len(rms_values) < 2:
            return None

        diff = np.abs(np.diff(rms_values))
        if len(diff) == 0:
            return None

        return float(np.mean(diff))
    except Exception:
        return None


# ---------------------------------------------------------
# Helper: compute voiced ratio
# ---------------------------------------------------------
def compute_voiced_ratio(valid_pitch_count, total_pitch_frames):
    """
    voiced_ratio = number of valid voiced pitch frames / total pitch frames
    """
    try:
        if total_pitch_frames is None or total_pitch_frames <= 0:
            return None
        return float(valid_pitch_count / total_pitch_frames)
    except Exception:
        return None


# ---------------------------------------------------------
# Helper: extract optional values from mfcc_result
# ---------------------------------------------------------
def extract_optional_mfcc_features(mfcc_result):
    """
    Extract optional supporting features from mfcc_result["mfcc_analysis"].
    """
    extracted = {
        "mfcc_variance_score": None,
        "harmonic_ratio": None,
        "mfcc_spectral_flatness_mean": None,
        "mfcc_spectral_flatness_std": None
    }

    try:
        if not mfcc_result or "mfcc_analysis" not in mfcc_result:
            return extracted

        mfcc_data = mfcc_result.get("mfcc_analysis", {})

        if mfcc_data.get("mfcc_variance_score") is not None:
            extracted["mfcc_variance_score"] = float(mfcc_data["mfcc_variance_score"])

        if mfcc_data.get("harmonic_ratio") is not None:
            extracted["harmonic_ratio"] = float(mfcc_data["harmonic_ratio"])

        if mfcc_data.get("spectral_flatness_mean") is not None:
            extracted["mfcc_spectral_flatness_mean"] = float(mfcc_data["spectral_flatness_mean"])

        if mfcc_data.get("spectral_flatness_std") is not None:
            extracted["mfcc_spectral_flatness_std"] = float(mfcc_data["spectral_flatness_std"])

    except Exception:
        return extracted

    return extracted


# ---------------------------------------------------------
# Helper: add score with explanation
# ---------------------------------------------------------
def add_score(score, observations, condition, points, message):
    """
    Add weighted suspicion points if condition is true.
    """
    if condition:
        score += points
        observations.append(message)
    return score


# ---------------------------------------------------------
# Helper: classify score
# ---------------------------------------------------------
def classify_status(score):
    """
    Convert suspicion score into a human-readable class and warning level.
    """
    if score <= 39:
        return "Most likely human-generated", "Low"
    elif score <= 69:
        return "Possibly AI-generated / suspicious", "Medium"
    return "Most likely AI-generated", "High"


# ---------------------------------------------------------
# Helper: final assessment generator
# ---------------------------------------------------------
def generate_final_assessment(suspicion_score, observations, reliability="normal"):
    """
    Convert suspicion score into a final forensic-style assessment.
    """
    suspicion_score = max(0, min(100, int(round(suspicion_score))))

    predicted_class, _ = classify_status(suspicion_score)

    synthetic_probability = suspicion_score
    human_probability = 100 - synthetic_probability

    if reliability == "low":
        confidence_level = "Low"
    else:
        if predicted_class == "Most likely AI-generated" and synthetic_probability >= 80:
            confidence_level = "High"
        elif predicted_class == "Most likely human-generated" and human_probability >= 80:
            confidence_level = "High"
        else:
            confidence_level = "Medium"

    if observations:
        reason_summary = observations[:4]
    else:
        reason_summary = ["No strong suspicious biological stability patterns detected"]

    return {
        "predicted_class": predicted_class,
        "synthetic_probability": synthetic_probability,
        "human_probability": human_probability,
        "confidence_level": confidence_level,
        "reason_summary": reason_summary
    }


# ---------------------------------------------------------
# Helper: weighted heuristic scoring
# ---------------------------------------------------------
def compute_suspicion_score(features, mfcc_features=None):
    """
    Compute a weighted, explainable suspicion score (0 to 100).
    """
    # Small baseline to avoid overconfident zero on successful analysis
    score = 5
    observations = []

    pitch_variation = features.get("pitch_variation")
    jitter_score = features.get("jitter_score")
    shimmer_score = features.get("shimmer_score")
    voiced_ratio = features.get("voiced_ratio")
    rms_std = features.get("rms_std")
    zcr_std = features.get("zcr_std")
    spectral_centroid_std = features.get("spectral_centroid_std")
    spectral_flatness_mean = features.get("spectral_flatness_mean")
    spectral_flatness_std = features.get("spectral_flatness_std")

    mfcc_variance_score = None
    harmonic_ratio = None
    mfcc_flatness_mean = None
    mfcc_flatness_std = None

    if mfcc_features:
        mfcc_variance_score = mfcc_features.get("mfcc_variance_score")
        harmonic_ratio = mfcc_features.get("harmonic_ratio")
        mfcc_flatness_mean = mfcc_features.get("mfcc_spectral_flatness_mean")
        mfcc_flatness_std = mfcc_features.get("mfcc_spectral_flatness_std")

    if pitch_variation is not None:
        score = add_score(
            score, observations,
            pitch_variation < 10,
            18,
            "Pitch variation is lower than expected for natural speech"
        )
        score = add_score(
            score, observations,
            10 <= pitch_variation < 18,
            10,
            "Pitch variation is somewhat low"
        )

    if jitter_score is not None:
        score = add_score(
            score, observations,
            jitter_score < 0.8,
            14,
            "Jitter is unusually low"
        )
        score = add_score(
            score, observations,
            0.8 <= jitter_score < 2.0,
            8,
            "Jitter is lower than expected for natural speech"
        )

    if shimmer_score is not None:
        score = add_score(
            score, observations,
            shimmer_score < 0.003,
            14,
            "Shimmer is unusually low"
        )
        score = add_score(
            score, observations,
            0.003 <= shimmer_score < 0.008,
            7,
            "Shimmer is lower than expected for natural speech"
        )

    if rms_std is not None:
        score = add_score(
            score, observations,
            rms_std < 0.01,
            12,
            "Energy variation is overly stable"
        )
        score = add_score(
            score, observations,
            0.01 <= rms_std < 0.02,
            6,
            "Energy variation is somewhat lower than expected"
        )

    if zcr_std is not None:
        score = add_score(
            score, observations,
            zcr_std < 0.01,
            5,
            "Zero-crossing rate variation is unusually stable"
        )

    if spectral_centroid_std is not None:
        score = add_score(
            score, observations,
            spectral_centroid_std < 180,
            10,
            "Spectral centroid variation is unusually low"
        )
        score = add_score(
            score, observations,
            180 <= spectral_centroid_std < 300,
            5,
            "Spectral centroid variation is somewhat low"
        )

    if spectral_flatness_mean is not None:
        score = add_score(
            score, observations,
            spectral_flatness_mean < 0.001,
            5,
            "Spectral flatness is unusually low"
        )
        score = add_score(
            score, observations,
            spectral_flatness_mean > 0.08,
            7,
            "Spectral flatness is unusually high for natural speech"
        )

    if spectral_flatness_std is not None:
        score = add_score(
            score, observations,
            spectral_flatness_std < 0.001,
            5,
            "Spectral flatness variation is unusually stable"
        )

    if voiced_ratio is not None:
        score = add_score(
            score, observations,
            voiced_ratio < 0.35,
            8,
            "Voiced ratio is weak for normal connected speech"
        )
        score = add_score(
            score, observations,
            voiced_ratio > 0.95,
            6,
            "Voiced ratio is suspiciously uniform"
        )

    if mfcc_variance_score is not None:
        score = add_score(
            score, observations,
            mfcc_variance_score < 25,
            12,
            "MFCC variance is low, suggesting overly stable spectral patterns"
        )
        score = add_score(
            score, observations,
            25 <= mfcc_variance_score < 50,
            6,
            "MFCC variance is somewhat low"
        )

    if harmonic_ratio is not None:
        score = add_score(
            score, observations,
            harmonic_ratio > 6.0,
            10,
            "Harmonic ratio is unusually high, suggesting overly smooth speech structure"
        )
        score = add_score(
            score, observations,
            4.0 < harmonic_ratio <= 6.0,
            5,
            "Harmonic ratio is somewhat elevated"
        )

    if mfcc_flatness_mean is not None:
        score = add_score(
            score, observations,
            mfcc_flatness_mean < 0.001,
            4,
            "Spectral flatness from MFCC layer is unusually low"
        )
        score = add_score(
            score, observations,
            mfcc_flatness_mean > 0.08,
            5,
            "Spectral flatness from MFCC layer is unusually high"
        )

    if mfcc_flatness_std is not None:
        score = add_score(
            score, observations,
            mfcc_flatness_std < 0.001,
            4,
            "MFCC-layer spectral flatness variation is unusually stable"
        )

    if (
        pitch_variation is not None and pitch_variation < 12 and
        jitter_score is not None and jitter_score < 1.5
    ):
        score = add_score(
            score, observations,
            True,
            6,
            "Pitch movement and micro-variation are both unusually stable"
        )

    if (
        shimmer_score is not None and shimmer_score < 0.006 and
        rms_std is not None and rms_std < 0.015
    ):
        score = add_score(
            score, observations,
            True,
            6,
            "Amplitude dynamics are unusually smooth"
        )

    if (
        spectral_centroid_std is not None and spectral_centroid_std < 200 and
        mfcc_variance_score is not None and mfcc_variance_score < 35
    ):
        score = add_score(
            score, observations,
            True,
            6,
            "Both spectral movement and MFCC variability are suspiciously low"
        )

    if (
        harmonic_ratio is not None and harmonic_ratio > 5.5 and
        spectral_flatness_std is not None and spectral_flatness_std < 0.0015
    ):
        score = add_score(
            score, observations,
            True,
            5,
            "Speech appears both highly harmonic and overly stable in texture"
        )

    if (
        voiced_ratio is not None and voiced_ratio > 0.93 and
        jitter_score is not None and jitter_score < 1.2
    ):
        score = add_score(
            score, observations,
            True,
            5,
            "Voiced structure appears unusually continuous and smooth"
        )

    # Mild catch-all for overly stable but not extreme cases
    if (
        pitch_variation is not None and pitch_variation < 22 and
        spectral_centroid_std is not None and spectral_centroid_std < 450 and
        score < 15
    ):
        score = add_score(
            score, observations,
            True,
            6,
            "Biological and spectral behavior are mildly over-stable"
        )

    score = max(0, min(100, int(round(score))))

    if not observations:
        observations.append("No strong suspicious biological stability patterns detected")

    return score, observations


# ---------------------------------------------------------
# Main function
# ---------------------------------------------------------
def analyze_pitch(audio_path, mfcc_result=None):
    """
    Analyze biological voice characteristics and return a forensic-style
    heuristic assessment.

    Parameters:
        audio_path (str): path to audio file
        mfcc_result (dict, optional): output from extract_mfcc(audio_path)

    Returns:
        dict with:
        - extracted pitch/energy/spectral features
        - suspicion score
        - status
        - warning level
        - observations
        - summary
        - final heuristic confidence assessment
    """
    try:
        audio, sr = librosa.load(audio_path, sr=16000, mono=True)

        if audio is None or len(audio) == 0:
            return default_output("Audio is empty or could not be loaded")

        if len(audio) < MIN_AUDIO_SAMPLES:
            return default_output("Audio is too short for reliable biological analysis")

        if np.allclose(audio, 0):
            return default_output("Audio appears silent")

        duration_seconds = len(audio) / sr if sr else None

        frame_length = 1024
        hop_length = 256
        reliability = "normal"

        pitch_values, voiced_flag, voiced_prob = librosa.pyin(
            audio,
            fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("C7"),
            sr=sr,
            frame_length=frame_length,
            hop_length=hop_length
        )

        if pitch_values is None:
            pitch_values = np.array([])

        pitch_array = np.asarray(pitch_values, dtype=float)
        total_pitch_frames = len(pitch_array)
        valid_pitch_values = pitch_array[~np.isnan(pitch_array)]
        valid_pitch_count = len(valid_pitch_values)

        voiced_ratio = compute_voiced_ratio(valid_pitch_count, total_pitch_frames)

        rms = librosa.feature.rms(
            y=audio,
            frame_length=frame_length,
            hop_length=hop_length
        )[0]

        zcr = librosa.feature.zero_crossing_rate(
            y=audio,
            frame_length=frame_length,
            hop_length=hop_length
        )[0]

        spectral_centroid = librosa.feature.spectral_centroid(
            y=audio,
            sr=sr,
            n_fft=frame_length,
            hop_length=hop_length
        )[0]

        spectral_flatness = librosa.feature.spectral_flatness(
            y=audio,
            n_fft=frame_length,
            hop_length=hop_length
        )[0]

        average_pitch = float(np.mean(valid_pitch_values)) if valid_pitch_count > 0 else None
        pitch_variation = float(np.std(valid_pitch_values)) if valid_pitch_count > 0 else None

        jitter_score = compute_jitter(valid_pitch_values) if valid_pitch_count >= 2 else None

        rms_mean, rms_std = compute_mean_std(rms)
        shimmer_score = compute_shimmer(rms)

        zcr_mean, zcr_std = compute_mean_std(zcr)
        spectral_centroid_mean, spectral_centroid_std = compute_mean_std(spectral_centroid)
        spectral_flatness_mean, spectral_flatness_std = compute_mean_std(spectral_flatness)

        mfcc_features = extract_optional_mfcc_features(mfcc_result)
        mfcc_variance_score = mfcc_features.get("mfcc_variance_score")
        harmonic_ratio = mfcc_features.get("harmonic_ratio")

        if valid_pitch_count < MIN_VALID_PITCH_FRAMES:
            reliability = "low"

        if valid_pitch_count == 0:
            reliability = "low"

            observations = [
                "No valid pitch values were detected",
                "Audio may contain silence, weak voicing, heavy noise, or unreliable speech structure"
            ]

            features = {
                "average_pitch": None,
                "pitch_variation": None,
                "jitter_score": None,
                "shimmer_score": shimmer_score,
                "voiced_ratio": voiced_ratio,
                "rms_mean": rms_mean,
                "rms_std": rms_std,
                "zcr_mean": zcr_mean,
                "zcr_std": zcr_std,
                "spectral_centroid_mean": spectral_centroid_mean,
                "spectral_centroid_std": spectral_centroid_std,
                "spectral_flatness_mean": spectral_flatness_mean,
                "spectral_flatness_std": spectral_flatness_std
            }

            suspicion_score, extra_obs = compute_suspicion_score(
                features=features,
                mfcc_features=mfcc_features
            )

            suspicion_score = max(35, suspicion_score)
            observations.extend(extra_obs)

            status, warning_level = classify_status(suspicion_score)
            final_assessment = generate_final_assessment(
                suspicion_score,
                observations,
                reliability=reliability
            )

            if suspicion_score <= 39:
                summary = "Biological voice characteristics appear mostly consistent with natural human speech"
            elif suspicion_score <= 69:
                summary = "Biological analysis shows some suspicious stability and may require further review"
            else:
                summary = "Biological voice characteristics show strong suspicious stability often associated with synthetic speech"

            return {
                "voice_biological_analysis": {
                    "error": False,
                    "duration_seconds": safe_round(duration_seconds, 4),
                    "average_pitch": None,
                    "pitch_variation": None,
                    "jitter_score": None,
                    "shimmer_score": safe_round(shimmer_score, 4),
                    "voiced_ratio": safe_round(voiced_ratio, 4),
                    "rms_mean": safe_round(rms_mean, 4),
                    "rms_std": safe_round(rms_std, 4),
                    "zcr_mean": safe_round(zcr_mean, 4),
                    "zcr_std": safe_round(zcr_std, 4),
                    "spectral_centroid_mean": safe_round(spectral_centroid_mean, 4),
                    "spectral_centroid_std": safe_round(spectral_centroid_std, 4),
                    "spectral_flatness_mean": safe_round(spectral_flatness_mean, 6),
                    "spectral_flatness_std": safe_round(spectral_flatness_std, 6),
                    "mfcc_variance_score": safe_round(mfcc_variance_score, 4),
                    "harmonic_ratio": safe_round(harmonic_ratio, 4),
                    "suspicion_score": suspicion_score,
                    "biological_suspicion_score": suspicion_score,
                    "status": status,
                    "warning_level": "Low",
                    "observations": observations[:8],
                    "summary": summary,
                    "final_assessment": final_assessment
                }
            }

        features = {
            "average_pitch": average_pitch,
            "pitch_variation": pitch_variation,
            "jitter_score": jitter_score,
            "shimmer_score": shimmer_score,
            "voiced_ratio": voiced_ratio,
            "rms_mean": rms_mean,
            "rms_std": rms_std,
            "zcr_mean": zcr_mean,
            "zcr_std": zcr_std,
            "spectral_centroid_mean": spectral_centroid_mean,
            "spectral_centroid_std": spectral_centroid_std,
            "spectral_flatness_mean": spectral_flatness_mean,
            "spectral_flatness_std": spectral_flatness_std
        }

        suspicion_score, observations = compute_suspicion_score(
            features=features,
            mfcc_features=mfcc_features
        )

        if reliability == "low":
            observations.insert(0, "Analysis reliability is reduced because too few voiced frames were detected")

        status, warning_level = classify_status(suspicion_score)

        if reliability == "low":
            warning_level = "Low"

        final_assessment = generate_final_assessment(
            suspicion_score,
            observations,
            reliability=reliability
        )

        if suspicion_score <= 39:
            summary = "Biological voice characteristics appear mostly consistent with natural human speech"
        elif suspicion_score <= 69:
            summary = "Biological analysis shows some suspicious stability and may require further review"
        else:
            summary = "Biological voice characteristics show strong suspicious stability often associated with synthetic speech"

        return {
            "voice_biological_analysis": {
                "error": False,
                "duration_seconds": safe_round(duration_seconds, 4),
                "average_pitch": safe_round(average_pitch, 2),
                "pitch_variation": safe_round(pitch_variation, 2),
                "jitter_score": safe_round(jitter_score, 4),
                "shimmer_score": safe_round(shimmer_score, 4),
                "voiced_ratio": safe_round(voiced_ratio, 4),
                "rms_mean": safe_round(rms_mean, 4),
                "rms_std": safe_round(rms_std, 4),
                "zcr_mean": safe_round(zcr_mean, 4),
                "zcr_std": safe_round(zcr_std, 4),
                "spectral_centroid_mean": safe_round(spectral_centroid_mean, 4),
                "spectral_centroid_std": safe_round(spectral_centroid_std, 4),
                "spectral_flatness_mean": safe_round(spectral_flatness_mean, 6),
                "spectral_flatness_std": safe_round(spectral_flatness_std, 6),
                "mfcc_variance_score": safe_round(mfcc_variance_score, 4),
                "harmonic_ratio": safe_round(harmonic_ratio, 4),
                "suspicion_score": suspicion_score,
                "biological_suspicion_score": suspicion_score,
                "status": status,
                "warning_level": warning_level,
                "observations": observations,
                "summary": summary,
                "final_assessment": final_assessment
            }
        }

    except FileNotFoundError:
        return default_output("Audio file not found")

    except Exception as e:
        return default_output(f"Pitch analysis failed: {str(e)}")