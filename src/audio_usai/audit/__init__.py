"""audio_usai.audit — User-Audio Simulator Index audit subpackage.

Public surface lives at the top level (``audio_usai.audit_simulator``,
``audio_usai.download_reference``). This module re-exports the concrete
implementations for callers who want to import them directly.
"""
from __future__ import annotations

from .audit import audit_simulator
from .reference import download_reference

__all__ = ["audit_simulator", "download_reference"]
