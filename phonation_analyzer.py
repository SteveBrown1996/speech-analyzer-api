"""
phonation_analyzer.py

A prototype speech-analysis engine that measures PHONATED INTERVALS (PIs) — continuous
stretches of voiced sound — from a speech recording, plus onset "gentleness."

WHY THIS METRIC: Phonated interval analysis is an established, peer-reviewed acoustic
measure from stuttering research (Ingham et al., UC Santa Barbara), not proprietary
technology. It has been independently validated against Praat acoustic analysis with
close agreement (mean difference ~17.6ms across 240 intervals in published validation
studies). This script implements the same underlying idea (autocorrelation-based
voicing detection) using plain numpy/scipy, so it works with zero external audio
dependencies. A drop-in swap to `parselmouth` (Praat's Python bindings) is noted at
the bottom for higher accuracy once you have network access to install it.

DESIGN PHILOSOPHY (important — read before wiring into the app):
This script does NOT produce a pass/fail "on-target" score, a fluency percentage, or
any language implying success/failure. It produces descriptive metrics meant to be
compared against a user's OWN recent history ("today vs. your last 7 sessions"),
supporting a routine-and-reflection experience rather than a grade. Any UI built on
top of this should use trend/noticing language, not scoring language.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional
import json


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class PhonatedInterval:
    start_sec: float
    end_sec: float

    @property
    def duration_ms(self) -> float:
        return (self.end_sec - self.start_sec) * 1000


@dataclass
class SessionMetrics:
    duration_sec: float
    num_phonated_intervals: int
    mean_pi_ms: float
    median_pi_ms: float
    pct_short_pis: float        # % of PIs < 200ms (associated with disfluency in literature)
    pct_very_short_pis: float   # % of PIs < 100ms
    mean_onset_rise_ms: Optional[float]   # avg time to reach 90% of local peak amplitude
    pi_durations_ms: List[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "duration_sec": round(self.duration_sec, 2),
            "num_phonated_intervals": self.num_phonated_intervals,
            "mean_pi_ms": round(self.mean_pi_ms, 1),
            "median_pi_ms": round(self.median_pi_ms, 1),
            "pct_short_pis": round(self.pct_short_pis, 1),
            "pct_very_short_pis": round(self.pct_very_short_pis, 1),
            "mean_onset_rise_ms": round(self.mean_onset_rise_ms, 1) if self.mean_onset_rise_ms else None,
        }


# ---------------------------------------------------------------------------
# Core analyzer
# ---------------------------------------------------------------------------

class PhonationAnalyzer:
    """
    Extracts phonated intervals from a mono speech waveform using autocorrelation-based
    voicing detection (the same family of technique Praat's pitch tracker uses).
    """

    def __init__(
        self,
        frame_len_ms: float = 30.0,
        hop_len_ms: float = 10.0,
        f0_min: float = 75.0,
        f0_max: float = 400.0,
        voicing_threshold: float = 0.35,   # normalized autocorrelation peak strength
        energy_threshold_db: float = -40.0,  # frames quieter than this are never voiced
        min_pause_gap_ms: float = 50.0,     # merge PIs separated by a shorter silent gap
    ):
        self.frame_len_ms = frame_len_ms
        self.hop_len_ms = hop_len_ms
        self.f0_min = f0_min
        self.f0_max = f0_max
        self.voicing_threshold = voicing_threshold
        self.energy_threshold_db = energy_threshold_db
        self.min_pause_gap_ms = min_pause_gap_ms

    # -- loading -------------------------------------------------------
    @staticmethod
    def load_wav(filepath: str):
        """Loads a mono wav file using scipy (no extra dependencies)."""
        from scipy.io import wavfile
        sr, data = wavfile.read(filepath)
        if data.ndim > 1:
            data = data.mean(axis=1)
        data = data.astype(np.float64)
        # normalize to [-1, 1] if integer PCM
        max_val = np.max(np.abs(data)) or 1.0
        if max_val > 1.5:  # heuristic: looks like int16 range, not float
            data = data / 32768.0
        return sr, data

    # -- frame-level voicing detection ----------------------------------
    def _frame_signal(self, x: np.ndarray, sr: int):
        frame_len = int(sr * self.frame_len_ms / 1000)
        hop_len = int(sr * self.hop_len_ms / 1000)
        n_frames = max(0, 1 + (len(x) - frame_len) // hop_len)
        frames = np.zeros((n_frames, frame_len))
        times = np.zeros(n_frames)
        for i in range(n_frames):
            start = i * hop_len
            frames[i] = x[start:start + frame_len]
            times[i] = start / sr
        return frames, times, hop_len / sr

    def _autocorrelation_voicing(self, frame: np.ndarray, sr: int):
        """
        Returns (is_voiced, estimated_f0) for a single frame using normalized
        autocorrelation — a strong periodic peak within the expected pitch range
        indicates voicing (vocal fold vibration); its absence indicates silence,
        breath noise, or unvoiced consonants.
        """
        frame = frame - np.mean(frame)
        energy = np.sqrt(np.mean(frame ** 2))
        energy_db = 20 * np.log10(energy + 1e-10)
        if energy_db < self.energy_threshold_db:
            return False, 0.0

        windowed = frame * np.hanning(len(frame))
        corr = np.correlate(windowed, windowed, mode="full")
        mid = len(corr) // 2
        corr = corr[mid:]
        if corr[0] <= 0:
            return False, 0.0
        corr_norm = corr / corr[0]

        lag_min = int(sr / self.f0_max)
        lag_max = int(sr / self.f0_min)
        lag_max = min(lag_max, len(corr_norm) - 1)
        if lag_min >= lag_max:
            return False, 0.0

        search_region = corr_norm[lag_min:lag_max]
        if len(search_region) == 0:
            return False, 0.0

        peak_idx = int(np.argmax(search_region)) + lag_min
        peak_strength = corr_norm[peak_idx]

        is_voiced = peak_strength >= self.voicing_threshold
        f0 = sr / peak_idx if is_voiced and peak_idx > 0 else 0.0
        return is_voiced, f0

    # -- phonated interval extraction -----------------------------------
    def extract_phonated_intervals(self, x: np.ndarray, sr: int) -> List[PhonatedInterval]:
        frames, times, hop_sec = self._frame_signal(x, sr)
        if len(frames) == 0:
            return []

        voiced_flags = np.array([self._autocorrelation_voicing(f, sr)[0] for f in frames])

        intervals = []
        run_start = None
        for i, is_voiced in enumerate(voiced_flags):
            t = times[i]
            if is_voiced and run_start is None:
                run_start = t
            elif not is_voiced and run_start is not None:
                intervals.append(PhonatedInterval(start_sec=run_start, end_sec=t))
                run_start = None
        if run_start is not None:
            intervals.append(PhonatedInterval(start_sec=run_start, end_sec=times[-1] + hop_sec))

        # merge intervals separated by a very short gap (avoids chopping one voiced
        # sound into fragments due to a single noisy frame)
        merged: List[PhonatedInterval] = []
        min_gap_sec = self.min_pause_gap_ms / 1000
        for interval in intervals:
            if merged and (interval.start_sec - merged[-1].end_sec) < min_gap_sec:
                merged[-1] = PhonatedInterval(start_sec=merged[-1].start_sec, end_sec=interval.end_sec)
            else:
                merged.append(interval)

        return merged

    # -- onset rise time --------------------------------------------------
    def measure_onset_rise_time_ms(
        self, x: np.ndarray, sr: int, interval: PhonatedInterval, window_ms: float = 150
    ) -> Optional[float]:
        """
        Measures how abruptly or gently amplitude ramps up at the start of a phonated
        interval — the acoustic correlate of a 'gentle' vs. 'hard' onset.
        """
        start_sample = int(interval.start_sec * sr)
        window_samples = int(min(window_ms, interval.duration_ms) / 1000 * sr)
        if window_samples < 10 or start_sample + window_samples > len(x):
            return None

        segment = x[start_sample:start_sample + window_samples]
        envelope = np.abs(segment)
        # smooth envelope slightly
        kernel_len = max(1, int(sr * 0.002))
        kernel = np.ones(kernel_len) / kernel_len
        smoothed = np.convolve(envelope, kernel, mode="same")

        peak = np.max(smoothed)
        onset = smoothed[0]
        if peak <= onset:
            return 0.0

        threshold = onset + 0.9 * (peak - onset)
        crossing_indices = np.where(smoothed >= threshold)[0]
        if len(crossing_indices) == 0:
            return window_ms  # never reached 90% -> treat as a slow/gentle ramp
        rise_time_sec = crossing_indices[0] / sr
        return rise_time_sec * 1000

    # -- full session analysis --------------------------------------------
    def analyze(self, filepath: str) -> SessionMetrics:
        sr, x = self.load_wav(filepath)
        intervals = self.extract_phonated_intervals(x, sr)
        durations_ms = [iv.duration_ms for iv in intervals]

        onset_rises = []
        for iv in intervals:
            rt = self.measure_onset_rise_time_ms(x, sr, iv)
            if rt is not None:
                onset_rises.append(rt)

        if durations_ms:
            mean_pi = float(np.mean(durations_ms))
            median_pi = float(np.median(durations_ms))
            pct_short = 100 * sum(d < 200 for d in durations_ms) / len(durations_ms)
            pct_very_short = 100 * sum(d < 100 for d in durations_ms) / len(durations_ms)
        else:
            mean_pi = median_pi = pct_short = pct_very_short = 0.0

        return SessionMetrics(
            duration_sec=len(x) / sr,
            num_phonated_intervals=len(intervals),
            mean_pi_ms=mean_pi,
            median_pi_ms=median_pi,
            pct_short_pis=pct_short,
            pct_very_short_pis=pct_very_short,
            mean_onset_rise_ms=float(np.mean(onset_rises)) if onset_rises else None,
            pi_durations_ms=durations_ms,
        )


# ---------------------------------------------------------------------------
# Personal-trend comparison (NOT pass/fail scoring)
# ---------------------------------------------------------------------------

def compare_to_baseline(current: SessionMetrics, baseline: SessionMetrics) -> dict:
    """
    Frames results as 'how does today compare to your own recent average' —
    this is the language to surface in the app. Never 'you passed', never a
    fluency percentage, never comparison to other users.
    """
    def pct_change(new, old):
        if not old:
            return None
        return round(100 * (new - old) / old, 1)

    return {
        "mean_pi_change_pct": pct_change(current.mean_pi_ms, baseline.mean_pi_ms),
        "short_pi_change_pct": pct_change(current.pct_short_pis, baseline.pct_short_pis),
        "onset_rise_change_pct": pct_change(current.mean_onset_rise_ms, baseline.mean_onset_rise_ms)
            if current.mean_onset_rise_ms and baseline.mean_onset_rise_ms else None,
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    analyzer = PhonationAnalyzer()
    filepath = sys.argv[1] if len(sys.argv) > 1 else "sample.wav"
    metrics = analyzer.analyze(filepath)
    print(json.dumps(metrics.to_dict(), indent=2))

    # NOTE ON UPGRADING ACCURACY:
    # Once you have network access, swap the voicing-detection internals for
    # `parselmouth` (Praat's Python bindings): `pip install praat-parselmouth`.
    # Praat's pitch tracker is the exact tool validated against phonated-interval
    # research in the published literature, and handles noisy/real-world recordings
    # more robustly than the plain autocorrelation approach above. The PhonationAnalyzer
    # class here is structured so you can replace `_autocorrelation_voicing` with a
    # call to `sound.to_pitch()` without touching the rest of the pipeline.
