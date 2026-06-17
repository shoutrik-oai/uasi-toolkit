"""Layer 2 — behavioural routing metrics.

Routing metrics ask whether your simulator *routes through* the agent's
audio front end the same way real audio does. We compute them per-clip
from a VAD speech mask plus (optionally) a ground-truth timeline.

Five metrics are exposed:

  vad_misfire_rate(vad_mask, gt_timeline, duration_s, frame_s)
      Fraction of non-GT-speech time the VAD reports speech. Needs GT.

  vad_recall_on_user_speech(vad_mask, gt_timeline, duration_s, frame_s)
      Fraction of GT-speech time the VAD reports speech. Needs GT.

  n_speech_starts_per_min(vad_mask, frame_s)
      VAD-trigger rate normalised per minute. No GT needed.

  speech_ratio(vad_mask, frame_s)
      Fraction of audio time VAD reports speaking. No GT needed.

  mean_seg_duration(vad_mask, frame_s)
      Mean duration of contiguous VAD-speech regions. No GT needed.

When a manifest omits ``ground_truth.timeline``, the GT-conditioned
metrics return ``None`` and the audit reports only the distributional
ones. When a real-reference manifest carries word-timestamps you can
supply them via :func:`timeline_from_word_timestamps`.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


# ----------------------------------------------------------------------------
# Timeline -> per-frame mask
# ----------------------------------------------------------------------------

def gt_speech_mask(timeline: list[dict], duration_s: float,
                   frame_s: float) -> np.ndarray:
    """Boolean GT-speech mask at the given frame grid."""
    n = int(duration_s / frame_s)
    m = np.zeros(n, dtype=bool)
    for seg in timeline or []:
        kind = seg.get("kind") or ""
        if "speech" not in kind:
            continue
        s = max(0, int(seg["start_s"] / frame_s))
        e = min(n, int(seg["end_s"] / frame_s))
        m[s:e] = True
    return m


# ----------------------------------------------------------------------------
# GT-conditioned metrics (require a ground-truth timeline on the clip)
# ----------------------------------------------------------------------------

def vad_misfire_rate(vad_mask: list[bool], timeline: list[dict],
                     duration_s: float, frame_s: float) -> Optional[float]:
    """Per-second misfire rate against the GT speech mask.

    Misfire = VAD says speech, GT says non-speech. Real production audio
    sits around 0.02; commercial-TTS synth around 0.00 (the VAD does not
    misfire on clean rendered speech because the rendered signal has
    little off-formant content to trigger on).
    """
    if not timeline:
        return None
    gt = gt_speech_mask(timeline, duration_s, frame_s)
    n = min(len(vad_mask), len(gt))
    if n == 0:
        return None
    vad = np.asarray(vad_mask[:n], dtype=bool)
    gt = gt[:n]
    fp_frames = int((vad & ~gt).sum())
    nonspeech_frames = int((~gt).sum())
    if nonspeech_frames == 0:
        return None
    return float(fp_frames * frame_s / (nonspeech_frames * frame_s))


def vad_recall_on_user_speech(vad_mask: list[bool], timeline: list[dict],
                              duration_s: float, frame_s: float) -> Optional[float]:
    """Recall on GT-speech intervals: of the frames marked speech by GT,
    what fraction did the VAD also call speech."""
    if not timeline:
        return None
    gt = gt_speech_mask(timeline, duration_s, frame_s)
    n = min(len(vad_mask), len(gt))
    if n == 0:
        return None
    vad = np.asarray(vad_mask[:n], dtype=bool)
    gt = gt[:n]
    tp_frames = int((vad & gt).sum())
    gt_frames = int(gt.sum())
    if gt_frames == 0:
        return None
    return float(tp_frames / gt_frames)


# ----------------------------------------------------------------------------
# Distributional metrics (no GT needed)
# ----------------------------------------------------------------------------

def n_speech_starts_per_min(vad_mask: list[bool], frame_s: float) -> float:
    """Number of VAD-speech-onsets per minute of audio."""
    if not vad_mask:
        return 0.0
    n_starts = 0
    prev = False
    for s in vad_mask:
        if s and not prev:
            n_starts += 1
        prev = s
    return n_starts / (len(vad_mask) * frame_s / 60.0)


def speech_ratio(vad_mask: list[bool], frame_s: float) -> float:
    """Fraction of audio time VAD reports speaking."""
    if not vad_mask:
        return 0.0
    return float(sum(1 for s in vad_mask if s) / len(vad_mask))


def mean_seg_duration(vad_mask: list[bool], frame_s: float) -> float:
    """Mean duration (seconds) of contiguous VAD-speech segments."""
    if not vad_mask:
        return 0.0
    durations: list[float] = []
    run = 0
    for s in vad_mask:
        if s:
            run += 1
        else:
            if run > 0:
                durations.append(run * frame_s)
                run = 0
    if run > 0:
        durations.append(run * frame_s)
    return float(np.mean(durations)) if durations else 0.0


# ----------------------------------------------------------------------------
# Layer 2 panel: name -> (callable, needs_gt)
# ----------------------------------------------------------------------------

L2_GT_METRICS = {
    "vad_misfire_rate":         vad_misfire_rate,
    "vad_recall_on_user_speech": vad_recall_on_user_speech,
}

L2_DIST_METRICS = {
    "n_speech_starts_per_min":  n_speech_starts_per_min,
    "speech_ratio":             speech_ratio,
    "mean_seg_duration":        mean_seg_duration,
}


# ----------------------------------------------------------------------------
# Smart-turn metrics (audio-grounded; require pipecat-ai optional dep)
# ----------------------------------------------------------------------------

def smart_turn_complete_rate(predictions: list[dict]) -> float:
    """Fraction of smart-turn windows that predict COMPLETE.

    On real call audio sits around 0.40-0.60 (smooth distribution); on
    synth-TTS audio bimodal — clusters near 0 or 0.7. The dataset-level
    median masks the bimodality (Pattern A in the paper). We use the
    median per clip as the headline distributional metric.
    """
    if not predictions:
        return 0.0
    return float(sum(1 for p in predictions if p.get("prediction", 0)) / len(predictions))


def smart_turn_mean_probability(predictions: list[dict]) -> float:
    """Mean of the smart-turn per-window probability."""
    if not predictions:
        return 0.0
    return float(np.mean([p.get("probability", 0.0) for p in predictions]))


L2_ST_METRICS = {
    "smart_turn_complete_rate":     smart_turn_complete_rate,
    "smart_turn_mean_probability":  smart_turn_mean_probability,
}


# ----------------------------------------------------------------------------
# Public convenience: one call computes every Layer 2 metric for a clip.
# Symmetric with layer1_signal.compute_all() so library users can write
# uniform code across both layers.
# ----------------------------------------------------------------------------

def compute_all(vad_mask: list[bool], frame_s: float,
                timeline: Optional[list[dict]] = None,
                duration_s: Optional[float] = None,
                smart_turn_predictions: Optional[list[dict]] = None,
                ) -> dict[str, Optional[float]]:
    """Compute every Layer 2 metric for a single clip.

    Parameters
    ----------
    vad_mask
        Per-frame boolean VAD speech mask at ``frame_s`` cadence.
    frame_s
        Seconds per VAD frame (e.g. 0.02 for 20 ms).
    timeline
        Optional ground-truth speech timeline (list of segments with
        ``kind``, ``start_s``, ``end_s``). GT-conditioned metrics
        (misfire, recall) return ``None`` if omitted.
    duration_s
        Clip duration in seconds. Required for GT-conditioned metrics
        when ``timeline`` is provided; otherwise inferred from the mask.
    smart_turn_predictions
        Optional list of smart-turn per-window dicts. Smart-turn
        metrics return ``None`` if omitted.

    Returns
    -------
    dict[str, Optional[float]]
        Maps metric name to per-clip value. Names match the per-metric
        functions exported by this module.
    """
    if duration_s is None:
        duration_s = len(vad_mask) * frame_s
    out: dict[str, Optional[float]] = {}
    if timeline is not None:
        out["vad_misfire_rate"] = vad_misfire_rate(
            vad_mask, timeline, duration_s, frame_s)
        out["vad_recall_on_user_speech"] = vad_recall_on_user_speech(
            vad_mask, timeline, duration_s, frame_s)
    else:
        out["vad_misfire_rate"] = None
        out["vad_recall_on_user_speech"] = None
    out["n_speech_starts_per_min"] = n_speech_starts_per_min(vad_mask, frame_s)
    out["speech_ratio"]            = speech_ratio(vad_mask, frame_s)
    out["mean_seg_duration"]       = mean_seg_duration(vad_mask, frame_s)
    if smart_turn_predictions is not None:
        out["smart_turn_complete_rate"] = smart_turn_complete_rate(smart_turn_predictions)
        out["smart_turn_mean_probability"] = smart_turn_mean_probability(smart_turn_predictions)
    else:
        out["smart_turn_complete_rate"] = None
        out["smart_turn_mean_probability"] = None
    return out
