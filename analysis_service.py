"""
analysis_service.py

Framework-free logic for validating an uploaded recording, running it through
PhonationAnalyzer, and building a trend-vs-baseline response. Kept separate from
main.py (the FastAPI layer) so this logic can be tested without needing FastAPI
installed, and so it's reusable if you ever swap web frameworks.
"""

import os
import json
import tempfile
from typing import Optional

from phonation_analyzer import PhonationAnalyzer, SessionMetrics, compare_to_baseline

analyzer = PhonationAnalyzer()

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25MB safety cap
ALLOWED_EXTENSIONS = {".wav"}


class ValidationError(Exception):
    """Raised for any problem with the incoming upload. The FastAPI layer maps
    this to an HTTP 400 response."""
    pass


class AnalysisError(Exception):
    """Raised if the audio itself can't be analyzed (corrupt file, etc)."""
    pass


def validate_and_save_upload(filename: str, contents: bytes) -> str:
    """Validates an uploaded file's basic properties and writes it to a temp
    path for the analyzer to read. Returns the temp file path (caller must
    delete it when done)."""
    if not contents:
        raise ValidationError("Uploaded file is empty.")
    if len(contents) > MAX_UPLOAD_BYTES:
        raise ValidationError("File too large (max 25MB).")

    suffix = os.path.splitext(filename or "")[1].lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValidationError(
            f"Unsupported file type '{suffix}'. Please upload a .wav file. "
            f"(Convert m4a/mp3 recordings to wav before uploading — this "
            f"prototype does not do audio format conversion server-side.)"
        )

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    try:
        tmp.write(contents)
    finally:
        tmp.close()
    return tmp.name


def run_analysis(tmp_path: str) -> SessionMetrics:
    """Runs PhonationAnalyzer on a saved temp file and always cleans it up."""
    try:
        return analyzer.analyze(tmp_path)
    except Exception as e:
        raise AnalysisError(f"Could not analyze audio: {e}")
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def analyze_upload(filename: str, contents: bytes) -> dict:
    """Full pipeline: validate -> save -> analyze -> return plain dict."""
    tmp_path = validate_and_save_upload(filename, contents)
    metrics = run_analysis(tmp_path)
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
    metrics = run_analysis(tmp_path)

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
