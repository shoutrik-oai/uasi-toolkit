"""Turn-detector wrappers — audio-grounded end-of-turn classifier.

Currently exposes one detector:

    smart_turn_predictions(samples, sr) -> Optional[list[dict]]
        Returns a list of ``{"window_end_s", "probability", "prediction"}`` per
        sliding 8-second window at 1-second stride. Returns ``None`` if no
        smart-turn backend is installed.

Backend: Pipecat's ``LocalSmartTurnAnalyzerV3`` (audio-grounded). If a future
release of uasi-toolkit ships a self-contained ONNX runtime for smart-turn we
can drop the pipecat-ai optional dependency.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

_ST_INSTANCE = None
SMART_TURN_WINDOW_S = 8.0
SMART_TURN_STRIDE_S = 1.0
SMART_TURN_SR = 16000


def _load_smart_turn():
    global _ST_INSTANCE
    if _ST_INSTANCE is not None:
        return _ST_INSTANCE
    try:
        from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import (
            LocalSmartTurnAnalyzerV3,
        )
        from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
    except ImportError:
        return None
    try:
        _ST_INSTANCE = LocalSmartTurnAnalyzerV3(
            sample_rate=SMART_TURN_SR,
            params=SmartTurnParams(stop_secs=0.0),
        )
    except Exception:
        _ST_INSTANCE = None
    return _ST_INSTANCE


def smart_turn_predictions(samples: np.ndarray, sr: int) -> Optional[list[dict]]:
    """Run pipecat smart-turn over sliding 8-s windows at 1-s stride.

    Returns ``None`` if pipecat-ai is not installed; otherwise a list of
    ``{"window_end_s", "probability", "prediction"}`` dicts.
    """
    analyzer = _load_smart_turn()
    if analyzer is None:
        return None
    if sr != SMART_TURN_SR:
        from .audio_io import resample_linear
        samples = resample_linear(samples, sr, SMART_TURN_SR)
        sr = SMART_TURN_SR
    window_samples = int(SMART_TURN_WINDOW_S * sr)
    stride_samples = int(SMART_TURN_STRIDE_S * sr)
    duration_s = len(samples) / sr
    if duration_s < SMART_TURN_WINDOW_S:
        return []
    predictions: list[dict] = []
    n_windows = max(1, 1 + (len(samples) - window_samples) // stride_samples)
    for i in range(n_windows):
        start = i * stride_samples
        chunk = samples[start:start + window_samples]
        if len(chunk) < window_samples:
            chunk = np.pad(chunk, (0, window_samples - len(chunk)))
        try:
            result = analyzer._predict_endpoint(chunk.astype(np.float32))
        except Exception:
            continue
        prob = float(result.get("probability", 0.0))
        predictions.append({
            "window_end_s": round((start + window_samples) / sr, 3),
            "probability": prob,
            "prediction": int(prob > 0.5),
        })
    return predictions


def turn_detector_available() -> bool:
    return _load_smart_turn() is not None
