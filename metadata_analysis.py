"""
metadata_analysis.py

Layer 1: Metadata & Structural Integrity
----------------------------------------
This module analyzes audio metadata and structural properties
to detect possible forensic irregularities.

Goal:
- Extract metadata from common audio formats like WAV and MP3
- Detect suspicious indicators such as editing software traces,
  missing metadata, unusual bitrate, and size-duration mismatch
- Return a structured forensic result with:
    - metadata_suspicion_score
    - metadata_status
    - observations

Important:
----------
This module does NOT prove an audio is fake.
It only checks whether the file metadata and structure look suspicious,
edited, or inconsistent.

Requirements:
-------------
pip install mutagen
"""

import os
import mimetypes
import wave
import contextlib
from mutagen import File as MutagenFile


# ---------------------------------------------------------
# Common software names often associated with editing/export
# ---------------------------------------------------------
SUSPICIOUS_SOFTWARE_NAMES = [
    "adobe audition",
    "audacity",
    "ffmpeg",
    "garageband",
    "logic pro",
    "pro tools",
]


# ---------------------------------------------------------
# Helper: convert bytes to MB
# ---------------------------------------------------------
def bytes_to_mb(size_bytes):
    """
    Convert bytes to megabytes, rounded to 2 decimal places.
    """
    return round(size_bytes / (1024 * 1024), 2)


# ---------------------------------------------------------
# Helper: extract file extension
# ---------------------------------------------------------
def get_file_extension(file_path):
    """
    Return file extension without the dot.
    Example: song.wav -> wav
    """
    _, ext = os.path.splitext(file_path)
    return ext.lower().replace(".", "")


# ---------------------------------------------------------
# Helper: extract WAV info directly
# ---------------------------------------------------------
def extract_wav_info(audio_path):
    """
    Extract technical properties directly from a WAV file.

    Returns:
        dict with duration, sample rate, channels, codec, bitrate
    """
    info = {
        "duration_seconds": None,
        "sample_rate_hz": None,
        "channels": None,
        "codec": "PCM",
        "bitrate_kbps": None,
    }

    try:
        with contextlib.closing(wave.open(audio_path, "rb")) as wav_file:
            frames = wav_file.getnframes()
            rate = wav_file.getframerate()
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()

            duration = frames / float(rate) if rate else None
            bits_per_sample = sample_width * 8

            if rate and bits_per_sample and channels:
                bitrate_bps = rate * bits_per_sample * channels
                bitrate_kbps = round(bitrate_bps / 1000)
            else:
                bitrate_kbps = None

            info["duration_seconds"] = round(duration, 2) if duration is not None else None
            info["sample_rate_hz"] = rate
            info["channels"] = channels
            info["bitrate_kbps"] = bitrate_kbps

    except Exception:
        pass

    return info


# ---------------------------------------------------------
# Helper: extract metadata tags from mutagen
# ---------------------------------------------------------
def extract_metadata_tags(mutagen_audio):
    """
    Convert mutagen tags into a simple Python dictionary.
    """
    tags_dict = {}

    try:
        if mutagen_audio is None or mutagen_audio.tags is None:
            return tags_dict

        for key, value in mutagen_audio.tags.items():
            if isinstance(value, list):
                tags_dict[str(key)] = ", ".join(str(v) for v in value)
            else:
                tags_dict[str(key)] = str(value)

    except Exception:
        return tags_dict

    return tags_dict


# ---------------------------------------------------------
# Helper: extract info using mutagen
# ---------------------------------------------------------
def extract_mutagen_info(audio_path):
    """
    Use mutagen to extract technical properties and metadata tags.
    """
    result = {
        "duration_seconds": None,
        "bitrate_kbps": None,
        "sample_rate_hz": None,
        "channels": None,
        "codec": None,
        "metadata_tags": {},
    }

    try:
        audio = MutagenFile(audio_path, easy=False)

        if audio is None:
            return result

        result["metadata_tags"] = extract_metadata_tags(audio)

        if hasattr(audio, "info") and audio.info is not None:
            info = audio.info

            if hasattr(info, "length"):
                result["duration_seconds"] = round(info.length, 2) if info.length is not None else None

            if hasattr(info, "bitrate"):
                result["bitrate_kbps"] = round(info.bitrate / 1000) if info.bitrate else None

            if hasattr(info, "sample_rate"):
                result["sample_rate_hz"] = info.sample_rate

            if hasattr(info, "channels"):
                result["channels"] = info.channels

            if hasattr(info, "codec") and info.codec:
                result["codec"] = str(info.codec)
            else:
                result["codec"] = audio.__class__.__name__

    except Exception:
        pass

    return result


# ---------------------------------------------------------
# Helper: detect editing software names in tags
# ---------------------------------------------------------
def detect_editing_software(metadata_tags):
    """
    Search metadata text for known editing/export software names.
    """
    if not metadata_tags:
        return False, None

    searchable_text = " ".join(
        [str(k) + " " + str(v) for k, v in metadata_tags.items()]
    ).lower()

    for software in SUSPICIOUS_SOFTWARE_NAMES:
        if software in searchable_text:
            return True, software.title()

    return False, None


# ---------------------------------------------------------
# Helper: extract encoder/software info if present
# ---------------------------------------------------------
def extract_possible_encoder(metadata_tags):
    """
    Try to find encoder / software tool information.
    """
    possible_keys = ["encoder", "encoded_by", "software", "tool", "TSSE"]

    if not metadata_tags:
        return None

    for key, value in metadata_tags.items():
        if str(key).lower() in [k.lower() for k in possible_keys]:
            return str(value)

    return None


# ---------------------------------------------------------
# Helper: missing / abnormal metadata flags
# ---------------------------------------------------------
def check_missing_or_abnormal_metadata(file_format, metadata_tags):
    """
    Check whether metadata is absent or unusually limited.
    """
    flags = []

    if metadata_tags is None or len(metadata_tags) == 0:
        if file_format == "mp3":
            flags.append("No metadata tags found in MP3 file")
        elif file_format == "wav":
            flags.append("Very limited or no metadata tags found")

    return flags


# ---------------------------------------------------------
# Helper: duration-size mismatch check
# ---------------------------------------------------------
def check_duration_size_ratio(file_format, file_size_bytes, duration_seconds, bitrate_kbps):
    """
    Check whether file size roughly matches duration and bitrate.

    This is only a heuristic, not strict proof.
    """
    try:
        if file_size_bytes is None or duration_seconds is None or duration_seconds <= 0:
            return False

        if bitrate_kbps is not None and bitrate_kbps > 0:
            expected_size_bytes = (bitrate_kbps * 1000 / 8) * duration_seconds

            lower_bound = expected_size_bytes * 0.5
            upper_bound = expected_size_bytes * 1.5

            return not (lower_bound <= file_size_bytes <= upper_bound)

        if file_format == "wav":
            bytes_per_second = file_size_bytes / duration_seconds
            return bytes_per_second < 1000

    except Exception:
        return False

    return False


# ---------------------------------------------------------
# Helper: unusual bitrate checks
# ---------------------------------------------------------
def check_bitrate_irregularities(file_format, bitrate_kbps):
    """
    Flag suspicious or uncommon bitrate values.
    """
    flags = []

    if bitrate_kbps is None:
        return flags

    if file_format == "mp3":
        if bitrate_kbps < 32 or bitrate_kbps > 320:
            flags.append("Bitrate is outside common MP3 range")

    if file_format == "wav":
        if bitrate_kbps < 128:
            flags.append("Unusually low bitrate for WAV file")

    return flags


# ---------------------------------------------------------
# Helper: compute metadata suspicion score
# ---------------------------------------------------------
def compute_metadata_suspicion_score(
    editing_software_detected,
    metadata_tags,
    duration_size_ratio_flag,
    bitrate_kbps,
    sample_rate_hz,
    channels,
    suspicious_flags,
    possible_encoder_info
):
    """
    Convert metadata findings into a weighted suspicion score (0-100).
    """
    score = 0
    observations = []

    if editing_software_detected:
        score += 30
        observations.append("Editing software found in metadata")

    if possible_encoder_info:
        lowered = possible_encoder_info.lower()
        if any(name in lowered for name in SUSPICIOUS_SOFTWARE_NAMES):
            score += 15
            observations.append(f"Encoder/software information is present: {possible_encoder_info}")

    if metadata_tags is None or len(metadata_tags) == 0:
        score += 12
        observations.append("Metadata is missing or very limited")

    if duration_size_ratio_flag:
        score += 18
        observations.append("Possible mismatch between file size and duration")

    if bitrate_kbps is None:
        score += 5
        observations.append("Bitrate information is unavailable")

    if sample_rate_hz is None:
        score += 5
        observations.append("Sample rate information is unavailable")

    if channels is None:
        score += 4
        observations.append("Channel information is unavailable")

    if suspicious_flags:
        for flag in suspicious_flags:
            if flag == "Editing software found in metadata":
                continue
            score += 6
            observations.append(flag)

    score = max(0, min(100, score))

    if not observations:
        observations.append("No strong metadata-based suspicion detected")

    return score, observations


# ---------------------------------------------------------
# Helper: map score to status
# ---------------------------------------------------------
def get_metadata_status(score):
    """
    Convert numeric suspicion score into a human-readable label.
    """
    if score <= 19:
        return "Metadata Looks Normal"
    elif score <= 49:
        return "Potentially Edited"
    return "Highly Suspicious Metadata"


# ---------------------------------------------------------
# Main function
# ---------------------------------------------------------
def analyze_metadata(audio_path):
    """
    Analyze an audio file and return metadata-related forensic findings.
    """
    try:
        audio_path = os.path.abspath(os.path.normpath(audio_path))

        if not os.path.exists(audio_path):
            return {
                "metadata_analysis": {
                    "error": True,
                    "message": f"File not found: {audio_path}",
                    "metadata_suspicion_score": 50,
                    "metadata_status": "Analysis Failed",
                    "observations": ["Audio file not found"],
                    "suspicious_flags": ["Audio file not found"],
                    "summary": "Metadata analysis could not be completed because the audio file was not found"
                }
            }

        if not os.path.isfile(audio_path):
            return {
                "metadata_analysis": {
                    "error": True,
                    "message": f"Path is not a file: {audio_path}",
                    "metadata_suspicion_score": 50,
                    "metadata_status": "Analysis Failed",
                    "observations": ["Provided path is not a valid file"],
                    "suspicious_flags": ["Invalid file path"],
                    "summary": "Metadata analysis could not be completed because the provided path is invalid"
                }
            }

        file_name = os.path.basename(audio_path)
        file_format = get_file_extension(audio_path)
        file_size_bytes = os.path.getsize(audio_path)
        file_size_mb = bytes_to_mb(file_size_bytes)
        mime_type, _ = mimetypes.guess_type(audio_path)

        mutagen_data = extract_mutagen_info(audio_path)

        duration_seconds = mutagen_data.get("duration_seconds")
        bitrate_kbps = mutagen_data.get("bitrate_kbps")
        sample_rate_hz = mutagen_data.get("sample_rate_hz")
        channels = mutagen_data.get("channels")
        codec = mutagen_data.get("codec")
        metadata_tags = mutagen_data.get("metadata_tags", {})

        if file_format == "wav":
            wav_data = extract_wav_info(audio_path)

            if duration_seconds is None:
                duration_seconds = wav_data["duration_seconds"]

            if sample_rate_hz is None:
                sample_rate_hz = wav_data["sample_rate_hz"]

            if channels is None:
                channels = wav_data["channels"]

            if bitrate_kbps is None:
                bitrate_kbps = wav_data["bitrate_kbps"]

            if codec is None:
                codec = wav_data["codec"]

        possible_encoder_info = extract_possible_encoder(metadata_tags)
        editing_software_detected, detected_software = detect_editing_software(metadata_tags)

        suspicious_flags = []

        if editing_software_detected:
            suspicious_flags.append("Editing software found in metadata")

        missing_flags = check_missing_or_abnormal_metadata(file_format, metadata_tags)
        suspicious_flags.extend(missing_flags)

        duration_size_ratio_flag = check_duration_size_ratio(
            file_format=file_format,
            file_size_bytes=file_size_bytes,
            duration_seconds=duration_seconds,
            bitrate_kbps=bitrate_kbps
        )

        if duration_size_ratio_flag:
            suspicious_flags.append("Possible mismatch between file size and duration")

        bitrate_flags = check_bitrate_irregularities(file_format, bitrate_kbps)
        suspicious_flags.extend(bitrate_flags)

        metadata_suspicion_score, observations = compute_metadata_suspicion_score(
            editing_software_detected=editing_software_detected,
            metadata_tags=metadata_tags,
            duration_size_ratio_flag=duration_size_ratio_flag,
            bitrate_kbps=bitrate_kbps,
            sample_rate_hz=sample_rate_hz,
            channels=channels,
            suspicious_flags=suspicious_flags,
            possible_encoder_info=possible_encoder_info
        )

        metadata_status = get_metadata_status(metadata_suspicion_score)

        if metadata_suspicion_score <= 19:
            summary = "Metadata appears normal based on basic forensic checks"
        elif metadata_suspicion_score <= 49:
            summary = "Metadata suggests possible post-processing or editing"
        else:
            summary = "Metadata shows strong signs of possible editing or structural inconsistency"

        return {
            "metadata_analysis": {
                "error": False,
                "file_name": file_name,
                "format": file_format,
                "file_size_bytes": file_size_bytes,
                "file_size_mb": file_size_mb,
                "duration_seconds": duration_seconds,
                "bitrate_kbps": bitrate_kbps,
                "sample_rate_hz": sample_rate_hz,
                "channels": channels,
                "codec": codec,
                "mime_type": mime_type,
                "metadata_tags": metadata_tags,
                "possible_encoder_info": possible_encoder_info,
                "editing_software_detected": editing_software_detected,
                "detected_software": detected_software,
                "duration_size_ratio_flag": duration_size_ratio_flag,
                "metadata_suspicion_score": metadata_suspicion_score,
                "metadata_status": metadata_status,
                "observations": observations,
                "suspicious_flags": suspicious_flags,
                "summary": summary
            }
        }

    except Exception as e:
        return {
            "metadata_analysis": {
                "error": True,
                "message": "Failed to analyze metadata",
                "details": str(e),
                "metadata_suspicion_score": 50,
                "metadata_status": "Analysis Failed",
                "observations": ["Metadata analysis encountered an unexpected error"],
                "suspicious_flags": ["Metadata analysis failed"],
                "summary": "Metadata analysis could not be completed reliably"
            }
        }