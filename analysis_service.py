"""
analysis_service.py

Framework-free logic for validating an uploaded recording, running it through
PhonationAnalyzer, and building a trend-vs-baseline response. Kept separate from
main.py (the FastAPI layer) so this logic can be tested without needing FastAPI
installed, and so it's reusable if you ever swap web frameworks.
"""

import os
import json
import shutil
import subprocess
import tempfile
from typing import Optional

from phonation_analyzer import PhonationAnalyzer, SessionMetrics, compare_to_baseline

analyzer = PhonationAnalyzer()

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25MB safety cap

# .wav is analyzed directly. The others are phone/voice-memo formats that get
# converted to .wav via ffmpeg before analysis (iPhone Voice Memos exports
# .m4a by default; some older recorders use .caf).
NATIVE_EXTENSION = ".wav"
CONVERTIBLE_EXTENSIONS = {".m4a", ".mp3", ".caf", ".aac", ".ogg"}
ALLOWED_EXTENSIONS = {NATIVE_EXTENSION} | CONVERTIBLE_EXTENSIONS


class ValidationError(Exception):
    """Raised for any problem with the incoming upload. The FastAPI layer maps
    this to an HTTP 400 response."""
    pass


class AnalysisError(Exception):
    """Raised if the audio itself can't be analyzed or converted (corrupt
    file, missing ffmpeg, etc)."""
    pass


def _find_ffmpeg() -> str:
    """Locates an ffmpeg binary to use for format conversion.

    Prefers the `imageio-ffmpeg` package's bundled static binary, since that
    works on hosting platforms (like Render) without needing ffmpeg installed
    at the system level. Falls back to a system `ffmpeg` on PATH if that
    package isn't installed OR if it's installed but can't provide a binary
    (e.g. its first-run download failed, which can happen on some machines).
    """
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        system_ffmpeg = shutil.which("ffmpeg")
        if system_ffmpeg:
            return system_ffmpeg
        raise AnalysisError(
            "ffmpeg is not available. Either install it on your system "
            "(e.g. `brew install ffmpeg` on Mac) or ensure the "
            "'imageio-ffmpeg' package can download its bundled binary."
        )


def validate_and_save_upload(filename: str, contents: bytes) -> str:
    """Validates an uploaded file's basic properties and writes it to a temp
    path, preserving its original extension. Returns the temp file path
    (caller must delete it when done)."""
    if not contents:
        raise ValidationError("Uploaded file is empty.")
    if len(contents) > MAX_UPLOAD_BYTES:
        raise ValidationError("File too large (max 25MB).")

    suffix = os.path.splitext(filename or "")[1].lower()
    if suffix not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise ValidationError(
            f"Unsupported file type '{suffix}'. Supported types: {allowed}."
        )

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        tmp.write(contents)
    finally:
        tmp.close()
    return tmp.name


def convert_to_wav(input_path: str) -> str:
    """Converts a non-wav audio file to a 16kHz mono wav using ffmpeg.
    Deletes the original input file once conversion succeeds or fails.
    Returns the path to the new wav file."""
    ffmpeg_path = _find_ffmpeg()
    output_path = input_path + "_converted.wav"

    cmd = [
        ffmpeg_path, "-y",
        "-i", input_path,
        "-ar", "16000",   # 16kHz sample rate, matches analyzer's expectations
        "-ac", "1",       # mono
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)

    os.unlink(input_path)  # done with the original either way

    if result.returncode != 0 or not os.path.exists(output_path):
        raise AnalysisError(
            f"Could not convert audio to wav (ffmpeg error): {result.stderr[-300:]}"
        )
    return output_path


def ensure_wav(tmp_path: str) -> str:
    """Given a saved temp file of any allowed type, returns a path to a wav
    version of it — converting first if necessary."""
    if tmp_path.lower().endswith(NATIVE_EXTENSION):
        return tmp_path
    return convert_to_wav(tmp_path)


def run_analysis(wav_path: str) -> SessionMetrics:
    """Runs PhonationAnalyzer on a wav file and always cleans it up."""
    try:
        return analyzer.analyze(wav_path)
    except Exception as e:
        raise AnalysisError(f"Could not analyze audio: {e}")
    finally:
        if os.path.exists(wav_path):
            os.unlink(wav_path)


def analyze_upload(filename: str, contents: bytes) -> dict:
    """Full pipeline: validate -> save -> convert if needed -> analyze -> dict."""
    tmp_path = validate_and_save_upload(filename, contents)
    wav_path = ensure_wav(tmp_path)
    metrics = run_analysis(wav_path)
    return metrics.to_dict()


def analyze_upload_with_baseline(filename: str, contents: bytes, baseline_json: str) -> dict:
    """Full pipeline plus a trend comparison against a caller-supplied baseline.

    baseline_json is a JSON string like:
      '{"mean_pi_ms": 210.5, "pct_short_pis": 65.0, "mean_onset_rise_ms": 42.0}'

    This is meant to be the caller's own rolling average (e.g. last 7 sessions),
    not a clinical target. The response is framed as percent change from the
    user's own history — never a grade, never a comparison to other users.
    """
    tmp_path = validate_and_save_upload(filename, contents)
    wav_path = ensure_wav(tmp_path)
    metrics = run_analysis(wav_path)

    try:
        baseline_dict = json.loads(baseline_json)
    except (json.JSONDecodeError, TypeError) as e:
        raise ValidationError(f"Invalid baseline JSON: {e}")

    baseline_metrics = SessionMetrics(
        duration_sec=0,
        num_phonated_intervals=0,
        mean_pi_ms=baseline_dict.get("mean_pi_ms", 0),
        median_pi_ms=0,
        pct_short_pis=baseline_dict.get("pct_short_pis", 0),
        pct_very_short_pis=0,
        mean_onset_rise_ms=baseline_dict.get("mean_onset_rise_ms"),
    )

    trend = compare_to_baseline(metrics, baseline_metrics)

    return {
        "current_session": metrics.to_dict(),
        "trend_vs_baseline": trend,
    }
