"""audio-usai — User-Audio Simulator Index toolkit.

Public API (stable):
    # Audit side
    audit_simulator(sim_manifest, reference=None) -> Report
    download_reference(name="hvb") -> Path

    # Mimic side
    extract_profile(real_ref_manifest, max_clips=None) -> Profile

CLI: `audio-usai [audit|mimic] <subcommand>`. See README for details.
"""
from __future__ import annotations

__version__ = "0.1.0"
__all__ = [
    "audit_simulator",
    "download_reference",
    "extract_profile",
    "__version__",
]


def audit_simulator(sim_manifest, reference=None):
    """Run the UASI audit on a simulator manifest.

    Args:
        sim_manifest: Path to a JSON manifest listing the simulator's WAV
            clips. See docs/MANIFEST.md for the schema.
        reference: Optional path to a real-audio reference manifest. If
            omitted, auto-downloads Harper Valley Bank.

    Returns:
        A Report object with per-metric pass/fail and a composite verdict.
    """
    from .audit.audit import audit_simulator as _impl
    return _impl(sim_manifest, reference)


def download_reference(name: str = "hvb"):
    """Download a built-in real-audio reference dataset to the local cache.

    Args:
        name: Currently "hvb" (Harper Valley Bank, ~50 caller clips).

    Returns:
        Path to the manifest of the downloaded reference.
    """
    from .audit.reference import download_reference as _impl
    return _impl(name)


def extract_profile(real_ref_manifest_path, *, max_clips=None):
    """Extract a signal-characteristics profile from K real reference clips.

    Args:
        real_ref_manifest_path: Path to a JSON manifest (audit schema).
        max_clips: Optional cap for trial runs.

    Returns:
        A :class:`audio_usai.mimic.profile_extractor.Profile`.
    """
    from .mimic.profile_extractor import extract_profile as _impl
    return _impl(real_ref_manifest_path, max_clips=max_clips)
