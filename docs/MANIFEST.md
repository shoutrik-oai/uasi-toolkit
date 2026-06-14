# Simulator manifest schema

`audio-usai audit` consumes a JSON manifest pointing at your simulator's WAV
clips. The schema is intentionally tiny — only the fields the audit actually
needs.

## Minimum (required)

```json
{
  "name": "my_simulator_v1",
  "n_samples": 50,
  "samples": [
    {
      "id": "clip_001",
      "wav_path": "/abs/path/to/clip_001.wav",
      "sample_rate": 16000,
      "duration_s": 3.06
    },
    {
      "id": "clip_002",
      "wav_path": "/abs/path/to/clip_002.wav",
      "sample_rate": 16000,
      "duration_s": 4.21
    }
  ]
}
```

- `id`: unique within the manifest. Used as the filename stem for per-clip output.
- `wav_path`: absolute path. Mono PCM-16 WAV at 8/16/24/48 kHz.
- `sample_rate`: int Hz. The audit verifies this matches the WAV header.
- `duration_s`: float seconds.

## Optional (improves Layer 2 quality if present)

```json
{
  "samples": [
    {
      "id": "clip_001",
      "wav_path": "...",
      "sample_rate": 16000,
      "duration_s": 3.06,
      "ground_truth": {
        "timeline": [
          {"kind": "speech", "start_s": 0.20, "end_s": 2.85, "text": "..."},
          {"kind": "noise",  "start_s": 2.85, "end_s": 3.06}
        ]
      }
    }
  ]
}
```

`ground_truth.timeline` lets the audit compute **ground-truth-conditioned**
Layer 2 metrics (VAD misfire per non-speech-second, VAD recall on user-speech
intervals) instead of distributional proxies. If omitted, the audit falls back
to distributional comparisons against the real-audio reference.

## Minimum sample size

50 clips per dataset is the floor for stable distribution comparisons. Less
than 50 → audit emits a `LOW_N` warning and the verdict gets less weight.
