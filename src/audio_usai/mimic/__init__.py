"""audio_usai.mimic — example-conditioned user-audio simulator.

Public API (lands across sessions 32-36):
    extract_profile(real_ref_manifest) -> Profile
    apply_profile(audio, sr, profile) -> aligned_audio
    overlay_noise(audio, sr, noise_profile) -> noisy_audio
    apply_telephony_codec(audio, sr, codec_profile) -> coded_audio
    build(real_ref_manifest, template_manifest, out_dir) -> manifest
"""
from __future__ import annotations

from .profile_extractor import Profile, extract_profile

__all__ = ["Profile", "extract_profile"]
