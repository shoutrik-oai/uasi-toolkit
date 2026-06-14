# `audio-usai`

**User-Audio Simulator Index** — one toolkit, two halves:

1. **`audio-usai audit`** — measure whether your synthetic-voice user simulator
   behaves like real user audio on the audio front end of a streaming voice
   agent. Pass: safe to use as a regression source. Fail: structurally blind to
   the failure modes the agent will hit in production.
2. **`audio-usai mimic`** — when audit fails, build a better simulator.
   Extracts signal characteristics from K real reference clips and biases
   synthesis to match, so generated audio sits inside the reference's
   distributions on both the signal layer and the front-end routing layer.

If you ship a voice agent and validate it on regression tests where a persona
script is rendered through a commercial TTS, **`audio-usai` tells you whether
those tests predict deployed behaviour** — and gives you a path to fix the
simulator when they don't.

## Install

```bash
pip install audio-usai
```

Optional extras:

```bash
# Full Layer 2 VAD ensemble + offline ASR
pip install "audio-usai[ten-vad,whisper]"

# Mimic-side telephony codec + high-quality vocoder
pip install "audio-usai[codec,vocoder]"

# Everything:
pip install "audio-usai[all]"
```

## Audit your simulator

```bash
audio-usai audit --sim /path/to/your_simulator/manifest.json
```

`manifest.json` is a list of WAV files following the schema in
[docs/MANIFEST.md](docs/MANIFEST.md) (50 clips minimum recommended). On first
run the tool auto-downloads Harper Valley Bank (open call-centre corpus,
~50 caller clips) as the real-audio reference and caches it locally.

Output: a one-page text report + a machine-readable JSON file.

```
UASI report for your_simulator (n=50 clips)
─────────────────────────────────────────
Layer 1 (signal faithfulness):    FAIL on 3 of 5 metrics
  F0+F1 energy fraction:   g = -3.61  ❌ outside |g|<2
  Voicing fraction:        g = +4.13  ❌ outside |g|<2
  Frame RMS mean:          g = +4.95  ❌ outside |g|<2
  VAD seg duration:        g = -1.79  ✅
  Spectral flatness:       g = -1.12  ✅

Layer 2 (routing faithfulness):   FAIL on 3 of 5 metrics
  VAD misfire rate:                FAIL (Silero ❌ WebRTC ❌ TEN-VAD ❌)
  VAD recall on user speech:       FAIL (Silero ❌ WebRTC ❌ TEN-VAD ❌)
  n_speech_starts_per_min:         FAIL (Silero ❌ WebRTC ❌ TEN-VAD ❌)
  speech_ratio:                    WARN  ⚠ (only Silero flags)
  mean_seg_duration:               PASS  ✅

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
VERDICT: UASI-UNSAFE
Do not use as the sole regression-test source for VAD- or
turn-detection-driven agents. The Layer 2 routing metrics fail across
multiple VAD architectures (Silero + WebRTC + TEN-VAD), so the failure
is paradigm-level rather than implementation-specific.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

### What the audit measures

**Two layers, ten metrics.** Layer 1 (5 metrics) checks whether your simulator
*looks* like real call audio on a small audio-only panel. Layer 2 (5 metrics)
checks whether it *routes through* the agent's front end the same way real
audio does — the deployment-relevant question that Layer 1 alone misses.

**Layer 1 — signal faithfulness**

1. F0+F1 spectral energy fraction (200–800 Hz)
2. Voiced-frame fraction (Praat pitch tracking)
3. Frame-RMS mean (50 ms windows)
4. Spectral flatness mean
5. Mean VAD speaking-segment duration (Silero pass)

**Layer 2 — behavioural routing alignment**

1. VAD misfire rate per non-speech-second (ensemble: Silero + WebRTC + TEN-VAD)
2. VAD recall on ground-truth user-speech intervals (same ensemble)
3. n_speech_starts_per_min
4. speech_ratio
5. mean_seg_duration

**Cross-model validation.** Each Layer 2 metric runs against every available
VAD. A metric is FAIL only if every VAD agrees `|g| > threshold`; one-model
disagreement is reported as WARN. This turns the audit from "Silero says so"
into "the streaming-VAD paradigm says so".

### Scoring

- **UASI-safe** iff `ASFS-disjoint = 0` AND `routing-disjoint = 0`
- `ASFS-disjoint` = number of Layer 1 metrics with `|g| > 2`
- `routing-disjoint` = number of Layer 2 metrics where every available VAD
  reports `|g| > 2.5`

Anything else fails on the specific dimensions named — you know exactly which
agent-component your simulator is blind to.

## Build a better simulator with `mimic`

When audit fails, the mimic side extracts a profile from K real reference
clips and applies it to synthesis. Two flavours, one pipeline — the reference
set is the only input that changes.

```bash
# 1. Extract a profile from K real reference clips
audio-usai mimic extract-profile \
    --real-ref ./real_interactions/manifest.json \
    --out      ./profile.json

# 2. Apply the profile to a scenario template set (sessions 33-34)
audio-usai mimic build \
    --real-ref ./real_interactions/manifest.json \
    --template ./scenario_templates/manifest.json \
    --out      ./generated/

# 3. Audit the output against the same reference
audio-usai audit \
    --sim       ./generated/manifest.json \
    --reference ./real_interactions/manifest.json
```

A successful mimic run produces `UASI-SAFE` on the audit step — Layer 1
`|g|<2` and Layer 2 `routing-disjoint=0` across all available VADs.

### Two flavours

| Flavour | Reference set | Use case |
|---|---|---|
| **Generic** | bundled HVB-50 (the same as `audio-usai audit` default) | "Looks like generic call-centre audio". Reproducible release artefact. |
| **Specific** | K = 50-100 caller clips from a specific deployment | Per-deployment audit. Engineer provides their reference manifest. |

See [docs/MIMIC_DESIGN.md](docs/MIMIC_DESIGN.md) for the full pipeline (profile
extractor, synthesiser base, profile applier, noise overlay, telephony codec).
The short version: characterise the reference on 7 axes (F0, voicing, MFCC,
RMS, noise spectrum, codec fingerprint, segment durations), then apply those
characteristics to a synthesis base.

## Reference

If you use `audio-usai` in research, please cite the underlying paper:

```
@inproceedings{anonymous2026uasi,
  title     = {Audio Front-End Decoupling: Why Synthetic-Voice Simulators
               Fail to Predict Real-World Voice Agent Behavior},
  author    = {Anonymous Submission},
  booktitle = {Proceedings of EMNLP 2026 Industry Track},
  year      = {2026},
  note      = {Under review}
}
```

## License

MIT (see `LICENSE`).
