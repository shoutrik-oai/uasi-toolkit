"""Profile extractor — extract signal characteristics from K real clips.

Produces a single :class:`Profile` that captures the central tendency +
spread of the reference set on 7 axes (F0, voicing, MFCC envelope, RMS,
noise spectrum, segment durations). This profile drives the downstream
profile applier (session 33+) so generated audio sits inside the
reference's distributions.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import numpy as np

# Defaults match the audit's Layer 1 conventions so the profile and
# the audit are computed on the same grid.
FRAME_S = 0.02
MFCC_N = 40
WELCH_NFFT = 1024


@dataclass
class Profile:
    """Aggregate signal characteristics of K real reference clips."""

    n_clips_profiled: int = 0

    # Pitch (Praat, per-voiced-frame)
    f0_median_hz: Optional[float] = None
    f0_p25_hz: Optional[float] = None
    f0_p75_hz: Optional[float] = None
    f0_std_hz: Optional[float] = None

    # Voicing
    voicing_fraction_median: Optional[float] = None
    voicing_fraction_p25: Optional[float] = None
    voicing_fraction_p75: Optional[float] = None

    # Spectral envelope (cross-clip mean + std of per-clip mean MFCC)
    mfcc_mean: list[float] = field(default_factory=list)
    mfcc_std: list[float] = field(default_factory=list)

    # Frame RMS (50 ms)
    rms_frame_median: Optional[float] = None
    rms_frame_p25: Optional[float] = None
    rms_frame_p75: Optional[float] = None

    # Background noise spectrum (Welch on non-speech segments, dB)
    noise_spectrum_db: list[float] = field(default_factory=list)
    noise_spectrum_freqs: list[float] = field(default_factory=list)

    # Segment durations (Silero VAD speech segments)
    segment_durations_median: Optional[float] = None
    segment_durations_p25: Optional[float] = None
    segment_durations_p75: Optional[float] = None

    def to_dict(self) -> dict:
        return asdict(self)

    def dump_json(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))


# ---------------------------------------------------------------------------
# Per-clip feature extraction
# ---------------------------------------------------------------------------

def _read_mono_f32(wav_path: Path) -> tuple[np.ndarray, int]:
    """Load a WAV file as mono float32 in [-1, 1]."""
    import wave
    with wave.open(str(wav_path), "rb") as w:
        sr = w.getframerate()
        nch = w.getnchannels()
        raw = w.readframes(w.getnframes())
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        samples = samples.reshape(-1, nch).mean(axis=1)
    return samples, sr


def _clip_f0_and_voicing(samples: np.ndarray, sr: int) -> tuple[
    Optional[np.ndarray], Optional[float]]:
    """Return (voiced-only F0 values, voicing-frame fraction) via Praat."""
    try:
        import parselmouth
    except ImportError:
        return None, None
    try:
        snd = parselmouth.Sound(samples.astype(np.float64),
                                sampling_frequency=sr)
        pitch = snd.to_pitch()
        f0 = pitch.selected_array["frequency"]
        if len(f0) == 0:
            return None, None
        voiced = f0[f0 > 0]
        return voiced, float((f0 > 0).sum() / len(f0))
    except Exception:
        return None, None


def _clip_mfcc(samples: np.ndarray, sr: int) -> Optional[np.ndarray]:
    """Per-clip mean MFCC (40 coeffs averaged over time)."""
    import librosa
    try:
        mfcc = librosa.feature.mfcc(y=samples.astype(np.float32),
                                    sr=sr, n_mfcc=MFCC_N)
        return mfcc.mean(axis=1).astype(np.float64)
    except Exception:
        return None


def _clip_rms_frames(samples: np.ndarray, sr: int) -> np.ndarray:
    """50 ms frame RMS values for one clip."""
    frame = sr * 50 // 1000
    if frame == 0 or len(samples) < frame:
        return np.zeros(0, dtype=np.float64)
    n = len(samples) // frame
    frames = samples[:n * frame].reshape(n, frame)
    return np.sqrt(np.mean(frames ** 2, axis=1)).astype(np.float64)


def _clip_vad_mask_and_segments(samples: np.ndarray, sr: int
                                 ) -> tuple[Optional[np.ndarray],
                                            list[tuple[float, float]]]:
    """Reuse the audit's Silero wrapper for a 20 ms boolean mask + segments."""
    try:
        from ..audit.vads import silero_vad_mask
    except ImportError:
        return None, []
    mask = silero_vad_mask(samples, sr)
    if mask is None or not mask:
        return None, []
    arr = np.asarray(mask, dtype=bool)
    segments: list[tuple[float, float]] = []
    run_start = None
    for i, v in enumerate(arr):
        if v and run_start is None:
            run_start = i
        elif not v and run_start is not None:
            segments.append((run_start * FRAME_S, i * FRAME_S))
            run_start = None
    if run_start is not None:
        segments.append((run_start * FRAME_S, len(arr) * FRAME_S))
    return arr, segments


def _clip_noise_spectrum(samples: np.ndarray, sr: int,
                         vad_mask: Optional[np.ndarray]
                         ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Welch PSD computed only on the non-speech regions of the clip."""
    if vad_mask is None or len(vad_mask) == 0:
        return None, None
    expanded = np.repeat(~vad_mask, int(sr * FRAME_S))
    non_speech = samples[:len(expanded)][expanded]
    if len(non_speech) < WELCH_NFFT:
        return None, None
    from scipy.signal import welch
    f, psd = welch(non_speech, fs=sr, nperseg=WELCH_NFFT)
    psd_db = 10.0 * np.log10(psd + 1e-12)
    return f, psd_db


# ---------------------------------------------------------------------------
# Aggregator
# ---------------------------------------------------------------------------

def _safe_pct(arr: np.ndarray, q: float) -> float:
    return float(np.percentile(arr, q))


def _aggregate(f0_pooled: list[float],
               voicing_per_clip: list[float],
               mfcc_per_clip: list[np.ndarray],
               rms_pooled: list[float],
               noise_psd_aligned: list[np.ndarray],
               noise_freqs: Optional[np.ndarray],
               seg_durations_pooled: list[float],
               n_clips: int) -> Profile:
    p = Profile(n_clips_profiled=n_clips)

    if f0_pooled:
        arr = np.asarray(f0_pooled)
        p.f0_median_hz = float(np.median(arr))
        p.f0_p25_hz = _safe_pct(arr, 25)
        p.f0_p75_hz = _safe_pct(arr, 75)
        p.f0_std_hz = float(np.std(arr))

    if voicing_per_clip:
        arr = np.asarray(voicing_per_clip)
        p.voicing_fraction_median = float(np.median(arr))
        p.voicing_fraction_p25 = _safe_pct(arr, 25)
        p.voicing_fraction_p75 = _safe_pct(arr, 75)

    if mfcc_per_clip:
        m = np.stack(mfcc_per_clip, axis=0)
        p.mfcc_mean = m.mean(axis=0).tolist()
        p.mfcc_std = m.std(axis=0).tolist()

    if rms_pooled:
        arr = np.asarray(rms_pooled)
        p.rms_frame_median = float(np.median(arr))
        p.rms_frame_p25 = _safe_pct(arr, 25)
        p.rms_frame_p75 = _safe_pct(arr, 75)

    if noise_psd_aligned and noise_freqs is not None:
        m = np.stack(noise_psd_aligned, axis=0)
        p.noise_spectrum_db = m.mean(axis=0).tolist()
        p.noise_spectrum_freqs = noise_freqs.tolist()

    if seg_durations_pooled:
        arr = np.asarray(seg_durations_pooled)
        p.segment_durations_median = float(np.median(arr))
        p.segment_durations_p25 = _safe_pct(arr, 25)
        p.segment_durations_p75 = _safe_pct(arr, 75)

    return p


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def extract_profile(real_ref_manifest_path: str | Path,
                    *, max_clips: Optional[int] = None) -> Profile:
    """Extract a profile from K real reference clips.

    Args:
        real_ref_manifest_path: Path to a JSON manifest (audit schema).
        max_clips: Optional cap for trial runs.

    Returns:
        A :class:`Profile` aggregating distributions across the reference set.
    """
    manifest = json.loads(Path(real_ref_manifest_path).read_text())
    samples_list = manifest.get("samples") or []
    if max_clips is not None:
        samples_list = samples_list[:max_clips]
    print(f"[audio-usai mimic] profile_extractor on {len(samples_list)} clips...")

    f0_pooled: list[float] = []
    voicing_per_clip: list[float] = []
    mfcc_per_clip: list[np.ndarray] = []
    rms_pooled: list[float] = []
    noise_psd_aligned: list[np.ndarray] = []
    noise_freqs: Optional[np.ndarray] = None
    seg_durations_pooled: list[float] = []

    for i, s in enumerate(samples_list):
        try:
            samples, sr = _read_mono_f32(Path(s["wav_path"]))
        except Exception as e:
            print(f"  SKIP {s.get('id')}: {e}")
            continue
        voiced, voicing_frac = _clip_f0_and_voicing(samples, sr)
        if voiced is not None and len(voiced) > 0:
            f0_pooled.extend(voiced.tolist())
        if voicing_frac is not None:
            voicing_per_clip.append(voicing_frac)
        m = _clip_mfcc(samples, sr)
        if m is not None:
            mfcc_per_clip.append(m)
        rms_arr = _clip_rms_frames(samples, sr)
        if len(rms_arr) > 0:
            rms_pooled.extend(rms_arr.tolist())
        vad_mask, segments = _clip_vad_mask_and_segments(samples, sr)
        if segments:
            for s_start, s_end in segments:
                seg_durations_pooled.append(s_end - s_start)
        f, psd_db = _clip_noise_spectrum(samples, sr, vad_mask)
        if psd_db is not None:
            if noise_freqs is None:
                noise_freqs = f
            if len(psd_db) == len(noise_freqs):
                noise_psd_aligned.append(psd_db)
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(samples_list)} done")

    profile = _aggregate(
        f0_pooled, voicing_per_clip, mfcc_per_clip, rms_pooled,
        noise_psd_aligned, noise_freqs, seg_durations_pooled,
        n_clips=len(samples_list),
    )
    print(f"[audio-usai mimic] profile: n_clips={profile.n_clips_profiled}, "
          f"f0_median={profile.f0_median_hz}, voicing={profile.voicing_fraction_median}, "
          f"rms_median={profile.rms_frame_median}, "
          f"seg_dur_median={profile.segment_durations_median}, "
          f"noise_spectrum_len={len(profile.noise_spectrum_db)}")
    return profile
