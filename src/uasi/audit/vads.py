"""VAD ensemble — three streaming voice activity detectors with a common API.

Each function takes ``(samples_float32, sample_rate)`` and returns a
per-frame boolean speech mask at a fixed 20-ms grid. Optional VADs return
``None`` when their dependency is not installed.

We deliberately wrap three architecturally distinct VAD models so that
the audit's Layer 2 routing-disjoint check is paradigm-level (the failure
holds across VAD families) rather than implementation-specific.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

FRAME_S = 0.02  # 20 ms — the shared frame grid across all VAD models


# ----------------------------------------------------------------------------
# Module-level model caches so we only load each VAD once per process
# ----------------------------------------------------------------------------

_SILERO_MODEL = None
_TEN_VAD_INSTANCE = None


# ----------------------------------------------------------------------------
# Silero VAD (snakers4/silero-vad, ONNX + torch)
# ----------------------------------------------------------------------------

def silero_vad_mask(samples: np.ndarray, sr: int) -> Optional[list[bool]]:
    """Per-20-ms speech mask from Silero VAD.

    Silero accepts 8 kHz or 16 kHz mono float32 in [-1, 1]. We resample
    upstream and then call ``get_speech_timestamps`` to get speech regions,
    then project onto the 20-ms grid.
    """
    try:
        from silero_vad import load_silero_vad, get_speech_timestamps
        import torch
    except ImportError:
        return None
    global _SILERO_MODEL
    if _SILERO_MODEL is None:
        _SILERO_MODEL = load_silero_vad()

    target_sr = 16000 if sr >= 12000 else 8000
    if sr != target_sr:
        from .audio_io import resample_linear
        samples = resample_linear(samples, sr, target_sr)
        sr = target_sr

    tensor = torch.from_numpy(samples.astype(np.float32))
    segments = get_speech_timestamps(tensor, _SILERO_MODEL,
                                     sampling_rate=sr,
                                     return_seconds=True)
    duration_s = len(samples) / sr
    return _segments_to_mask(segments, duration_s, FRAME_S)


# ----------------------------------------------------------------------------
# WebRTC VAD (Google's GMM-based legacy VAD, via webrtcvad pip pkg)
# ----------------------------------------------------------------------------

def webrtc_vad_mask(samples: np.ndarray, sr: int,
                    aggressiveness: int = 2) -> Optional[list[bool]]:
    """Per-20-ms speech mask from WebRTC VAD."""
    try:
        import webrtcvad
    except ImportError:
        return None
    if sr not in (8000, 16000, 32000, 48000):
        from .audio_io import resample_linear
        target_sr = 16000 if sr >= 12000 else 8000
        samples = resample_linear(samples, sr, target_sr)
        sr = target_sr

    v = webrtcvad.Vad(aggressiveness)
    frame_size = sr * 20 // 1000  # 20 ms
    n_frames = len(samples) // frame_size
    pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
    mask: list[bool] = []
    for i in range(n_frames):
        chunk = pcm16[i * frame_size * 2:(i + 1) * frame_size * 2]
        try:
            mask.append(bool(v.is_speech(chunk, sr)))
        except Exception:
            mask.append(False)
    return mask


# ----------------------------------------------------------------------------
# TEN-VAD (deep streaming VAD, optional)
# ----------------------------------------------------------------------------

def ten_vad_mask(samples: np.ndarray, sr: int) -> Optional[list[bool]]:
    """Per-20-ms speech mask from TEN-VAD, or ``None`` if not installed.

    TEN-VAD operates at 16 kHz with its own native hop size; we resample
    decisions onto the 20-ms grid.
    """
    try:
        import ten_vad
    except ImportError:
        return None
    if sr != 16000:
        from .audio_io import resample_linear
        samples = resample_linear(samples, sr, 16000)
        sr = 16000

    global _TEN_VAD_INSTANCE
    if _TEN_VAD_INSTANCE is None:
        _TEN_VAD_INSTANCE = ten_vad.TenVad()
    v = _TEN_VAD_INSTANCE
    hop = int(v.hop_size)
    threshold = float(v.threshold)
    # TEN-VAD expects int16 in [-32768, 32767], not float in [-1, 1]
    pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    n_native = len(pcm16) // hop
    native_probs: list[float] = []
    for i in range(n_native):
        chunk = pcm16[i * hop:(i + 1) * hop]
        prob, _ = v.process(chunk)
        native_probs.append(float(prob))

    frame_size = sr * 20 // 1000
    n_target = len(samples) // frame_size
    native_hop_s = hop / sr
    target_step_s = frame_size / sr
    mask = []
    for i in range(n_target):
        t = (i + 0.5) * target_step_s
        idx = min(int(t / native_hop_s), len(native_probs) - 1)
        mask.append(native_probs[idx] > threshold)
    return mask


# ----------------------------------------------------------------------------
# Shared helpers
# ----------------------------------------------------------------------------

def _segments_to_mask(segments, duration_s: float, frame_s: float) -> list[bool]:
    """Project a list of {'start','end'} second-segments onto a frame mask."""
    n_frames = int(duration_s / frame_s)
    mask = [False] * n_frames
    for seg in segments or []:
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", 0.0))
        i_lo = max(0, int(start / frame_s))
        i_hi = min(n_frames, int(end / frame_s))
        for i in range(i_lo, i_hi):
            mask[i] = True
    return mask


VAD_FUNCTIONS = {
    "silero":   silero_vad_mask,
    "webrtc":   webrtc_vad_mask,
    "ten-vad":  ten_vad_mask,
}


def get_available_vads() -> list[str]:
    """Return the VAD names whose dependencies are installed.

    Probed by calling each with a 0.5 s of silence on a CPU sample;
    ``None`` returns are treated as "not installed".
    """
    available: list[str] = []
    probe = np.zeros(8000, dtype=np.float32)
    for name, fn in VAD_FUNCTIONS.items():
        try:
            res = fn(probe, 16000)
        except Exception:
            res = None
        if res is not None:
            available.append(name)
    return available
