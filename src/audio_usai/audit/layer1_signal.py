"""Layer 1 — signal-faithfulness metrics.

Five per-clip metrics, all pure functions on a mono float32 numpy array
plus its sample rate. None of these touch a neural front-end model;
they're cheap signal-processing checks that surface the synthetic-vs-real
fingerprint at the audio layer.

Each function returns a single scalar (the metric value for the clip) or
``None`` if the metric cannot be computed (e.g. clip too short).
"""
from __future__ import annotations

from typing import Optional

import numpy as np


# ----------------------------------------------------------------------------
# 1. F0+F1 spectral energy fraction (200--800 Hz)
# ----------------------------------------------------------------------------

def f0f1_energy_fraction(samples: np.ndarray, sr: int,
                         n_fft: int = 1024, hop: int = 256) -> float:
    """Fraction of total spectral energy in the F0+F1 band [200, 800) Hz.

    Real telephone-quality speech sits around 0.65--0.80 on this metric;
    commercial-TTS synth often drops below 0.10 because high-frequency
    energy dominates the rendered output. This is the canonical
    "signal-layer fingerprint" gap of the paper.
    """
    import librosa
    spec = np.abs(librosa.stft(samples, n_fft=n_fft, hop_length=hop)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    total = spec.sum()
    if total == 0:
        return 0.0
    f01_mask = (freqs >= 200) & (freqs < 800)
    return float(spec[f01_mask].sum() / total)


# ----------------------------------------------------------------------------
# 2. Voiced-frame fraction via Praat pitch tracking
# ----------------------------------------------------------------------------

def voicing_fraction(samples: np.ndarray, sr: int) -> Optional[float]:
    """Fraction of analysis frames Praat classifies as voiced (F0 > 0).

    Real call audio sits around 0.10--0.25; commercial-TTS synth often
    sits 0.40--0.80 because the rendered speech lacks silence, breath,
    and unvoiced transients that real speech carries.

    Returns ``None`` if Praat is unavailable or the analysis fails.
    """
    try:
        import parselmouth
    except ImportError:
        return None
    try:
        snd = parselmouth.Sound(samples.astype(np.float64), sampling_frequency=sr)
        pitch = snd.to_pitch()
        f0 = pitch.selected_array["frequency"]
        if len(f0) == 0:
            return None
        return float((f0 > 0).sum() / len(f0))
    except Exception:
        return None


# ----------------------------------------------------------------------------
# 3. Frame-RMS mean over 50 ms windows
# ----------------------------------------------------------------------------

def frame_rms_mean(samples: np.ndarray, sr: int, frame_ms: int = 50) -> float:
    """Mean RMS over non-overlapping ``frame_ms`` frames.

    The metric is unit-less because samples are normalised to ``[-1, 1]``.
    Real call audio sits around 0.008--0.018; TTS synth often clusters
    higher (0.02--0.05) because rendered speech has a wider dynamic range
    than telephone-band-limited real speech.
    """
    frame_size = sr * frame_ms // 1000
    if frame_size == 0:
        return 0.0
    n = len(samples) // frame_size
    if n == 0:
        return 0.0
    frames = samples[: n * frame_size].reshape(n, frame_size)
    return float(np.sqrt(np.mean(frames ** 2, axis=1)).mean())


# ----------------------------------------------------------------------------
# 4. Spectral flatness mean
# ----------------------------------------------------------------------------

def spectral_flatness_mean(samples: np.ndarray, sr: int) -> float:
    """Mean spectral flatness (Wiener entropy) across frames.

    Spectral flatness is the geometric/arithmetic mean ratio of the
    magnitude spectrum: 1.0 = white noise, 0.0 = pure tone. Real speech
    sits around 0.04--0.08; synth often sits below 0.04 because rendered
    speech is more periodic than human-noisy speech.
    """
    import librosa
    flat = librosa.feature.spectral_flatness(y=samples)
    return float(np.mean(flat))


# ----------------------------------------------------------------------------
# 5. Mean VAD speaking-segment duration via Silero VAD
# ----------------------------------------------------------------------------

def vad_seg_duration_mean(samples: np.ndarray, sr: int) -> Optional[float]:
    """Mean duration in seconds of contiguous Silero-VAD speech regions.

    Real call audio sits around 1.0--1.3 s; synth often sits below 0.9 s
    because the VAD fragments mid-utterance on the cleaner synthetic
    signal (the "Pattern B" mid-utterance fragmentation of the paper).
    """
    from .vads import silero_vad_mask, FRAME_S
    from .layer2_routing import mean_seg_duration
    mask = silero_vad_mask(samples, sr)
    if mask is None or not mask:
        return None
    return mean_seg_duration(mask, FRAME_S)


# ----------------------------------------------------------------------------
# Headline metric dict
# ----------------------------------------------------------------------------

LAYER1_METRICS = {
    "f0f1_energy_fraction": f0f1_energy_fraction,
    "voicing_fraction":     voicing_fraction,
    "frame_rms_mean":       frame_rms_mean,
    "spectral_flatness_mean": spectral_flatness_mean,
    "vad_seg_duration_mean": vad_seg_duration_mean,
}


def compute_all(samples: np.ndarray, sr: int) -> dict[str, Optional[float]]:
    """Compute all Layer 1 metrics for a single clip."""
    return {name: fn(samples, sr) for name, fn in LAYER1_METRICS.items()}
