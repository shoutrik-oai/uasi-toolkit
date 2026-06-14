"""Auto-download a real-audio reference dataset for the audit.

The default reference is Harper Valley Bank
(https://github.com/cricketclub/gridspace-stanford-harper-valley), an open
call-centre corpus released under CC-BY-4.0. We pull a stratified 50-clip
caller-side sample to a local cache directory and emit a manifest in the
audio-usai schema.

Local cache lives at `~/.cache/audio_usai/<dataset>/` so the download is
one-shot across multiple audits.
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import wave
from pathlib import Path

HVB_REPO = "https://github.com/cricketclub/gridspace-stanford-harper-valley.git"
CACHE_DIR = Path(os.environ.get("AUDIO_USAI_CACHE",
                                 Path.home() / ".cache" / "audio_usai"))
SUPPORTED = {"hvb"}
HVB_SAMPLE_SIZE = 50
HVB_SAMPLE_SEED = 13
HVB_DURATION_MIN_S = 20.0
HVB_DURATION_MAX_S = 120.0


def download_reference(name: str = "hvb") -> Path:
    """Download (or load from cache) a reference dataset.

    Args:
        name: Currently "hvb".

    Returns:
        Path to the manifest.json under the cache directory.
    """
    if name not in SUPPORTED:
        raise ValueError(f"unknown reference {name!r}; supported: {sorted(SUPPORTED)}")
    if name == "hvb":
        return _ensure_hvb()
    raise AssertionError("unreachable")


def _ensure_hvb() -> Path:
    """Clone HVB if not cached, sample 50 caller clips, emit a manifest."""
    cache = CACHE_DIR / "hvb"
    cache.mkdir(parents=True, exist_ok=True)
    manifest_path = cache / "manifest.json"
    if manifest_path.exists():
        return manifest_path

    repo_dir = cache / "repo"
    if not repo_dir.exists():
        print(f"[audio-usai] cloning Harper Valley Bank into {repo_dir}...")
        subprocess.check_call([
            "git", "clone", "--depth", "1", HVB_REPO, str(repo_dir),
        ])
    audio_dir = repo_dir / "data" / "audio" / "caller"
    if not audio_dir.exists():
        raise RuntimeError(
            f"HVB caller audio not found at {audio_dir}. Clone may be incomplete; "
            f"delete {repo_dir} and rerun."
        )

    all_wavs = sorted(audio_dir.glob("*.wav"))
    filtered = []
    for wav in all_wavs:
        try:
            with wave.open(str(wav), "rb") as w:
                sr = w.getframerate()
                dur = w.getnframes() / sr
            if HVB_DURATION_MIN_S <= dur <= HVB_DURATION_MAX_S:
                filtered.append((wav, sr, dur))
        except Exception:
            continue
    if len(filtered) < HVB_SAMPLE_SIZE:
        raise RuntimeError(
            f"only {len(filtered)} HVB caller wavs in the duration window; "
            f"need {HVB_SAMPLE_SIZE}."
        )

    rng = random.Random(HVB_SAMPLE_SEED)
    picks = rng.sample(filtered, HVB_SAMPLE_SIZE)
    samples = [
        {
            "id": f"hvb__{p[0].stem}",
            "wav_path": str(p[0]),
            "sample_rate": int(p[1]),
            "duration_s": round(float(p[2]), 3),
            "kind": "real",
        }
        for p in picks
    ]
    manifest = {
        "name": "hvb_audio_usai_reference_50",
        "source": HVB_REPO,
        "license": "CC-BY-4.0",
        "selection_strategy": (
            f"random sample of {HVB_SAMPLE_SIZE} caller-side clips with "
            f"duration in [{HVB_DURATION_MIN_S}, {HVB_DURATION_MAX_S}] s, "
            f"seed={HVB_SAMPLE_SEED}"
        ),
        "n_samples": len(samples),
        "samples": samples,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"[audio-usai] HVB reference manifest -> {manifest_path}")
    return manifest_path
