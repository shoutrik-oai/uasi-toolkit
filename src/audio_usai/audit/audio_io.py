"""Audio loading helpers.

We accept mono 8/16/24/48 kHz PCM-16 WAVs (the formats voice-agent stacks
typically produce). All loaders return ``(samples_float32, sample_rate)``
with samples in ``[-1, 1]``.
"""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

SUPPORTED_SAMPLE_RATES = (8000, 16000, 24000, 48000)


def read_mono_f32(wav_path: str | Path) -> tuple[np.ndarray, int]:
    """Read a WAV file as mono float32 in [-1, 1].

    Multichannel WAVs are downmixed by averaging across channels.
    """
    p = Path(wav_path)
    with wave.open(str(p), "rb") as w:
        sr = w.getframerate()
        nch = w.getnchannels()
        sampwidth = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sampwidth != 2:
        raise ValueError(
            f"{p}: expected 16-bit PCM (sampwidth=2), got sampwidth={sampwidth}"
        )
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        samples = samples.reshape(-1, nch).mean(axis=1)
    return samples, sr


def resample_linear(samples: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    """Cheap linear-interpolation resampling.

    Not anti-alias filtered. Adequate for spectral-band-energy and pitch
    estimates we use in Layer 1; for downstream model inference we use the
    model's preferred SR directly via ``ensure_sr``.
    """
    if sr_from == sr_to:
        return samples
    n_in = len(samples)
    n_out = int(round(n_in * sr_to / sr_from))
    if n_out <= 1:
        return samples.copy()
    src_idx = np.linspace(0, n_in - 1, n_out)
    return np.interp(src_idx, np.arange(n_in), samples).astype(np.float32)


def ensure_sr(samples: np.ndarray, sr_have: int, sr_want: int) -> np.ndarray:
    """Return ``samples`` at the requested sample rate, resampling if needed."""
    if sr_have == sr_want:
        return samples
    return resample_linear(samples, sr_have, sr_want)
