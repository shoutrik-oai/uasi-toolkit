# `audio-usai mimic` — example-conditioned user-audio simulator (design)

Status: **DESIGN** (Track B session 31). Sessions 32-36 implement; 37 writes
results.

## 1. The problem this is solving

Existing user-audio simulators fail the audit (`audio-usai audit` formalises
this). Two main families fail in distinct ways:

- **τ-Voice and other TTS-on-scenario simulators**: signal-layer disjoint
  from real (ASFS-disjoint=3) — synth audio doesn't *sound* like a real
  caller. The TTS voice has the wrong F0+F1 distribution, voicing fraction,
  and frame-RMS.
- **VoiceBench and other real-human-read-speech corpora**: signal-layer
  passes the closest-discriminator (F0+F1) but routing-layer disjoint=2 —
  cleaner sim is the *worse* calibration anchor because its absent noise
  profile decouples downstream front-end decisions from production.

The fix has to attack both layers simultaneously and be **example-conditioned**:
extract a profile from K real interactions, bias synthesis to match, so the
generated audio's distributions hit the production reference's distributions
on both layers.

## 2. Two flavours

- **Generic**: takes a pooled-public real-audio reference (HVB + AppTek +
  Switchboard) and produces a generic "call-centre-like" simulator that any
  team can use as a baseline.
- **Specific**: takes K = 50-100 real interactions from a specific deployment
  and produces audio that mimics that deployment's particular speakers +
  noise + codec. Per-team, much tighter fit.

The same pipeline implements both — only the reference set differs.

## 3. Inputs

```
real_ref_manifest.json     # K real clips (50-100), audio-usai manifest schema
template_manifest.json     # scenario timeline templates (NT/BIU/etc.) à la τ-Voice
output_dir/                # where to write the generated wavs + manifest
```

The template manifest is a τ-Voice-style scenario layout. It specifies
*structural* properties of each clip we want to generate (segment kinds,
durations, persona slot) but leaves the actual rendering to the pipeline.

## 4. Pipeline

```
real_ref clips ──► profile extractor ──► profile (JSON)
                                              │
                                              ▼
template_manifest ──► synthesiser base ──► raw TTS audio ──► profile applier ──► aligned audio
                                                                  │
                                                                  ▼
                                                  noise overlay + telephony codec ──► output wav
```

### 4.1 Profile extractor

Pure signal-processing over the K real clips. Extracted features:

| Feature | Tool | What it captures |
|---|---|---|
| F0 mean + std + distribution | parselmouth (Praat) | Voice pitch register |
| Voicing-frame fraction distribution | parselmouth | How much of the audio is voiced speech |
| Spectral envelope (mel-cepstrum, 40 coeffs) | librosa MFCC | Formant / timbre signature |
| Background noise spectrum | scipy welch on non-speech segments | Off-formant content that drives VAD misfires |
| Frame-RMS distribution + envelope | numpy | Dynamic range + level fingerprint |
| Telephony codec fingerprint | spectrogram band-limit detection | g711/ULAW/8kHz characteristics |
| Segment-duration distribution | Silero VAD + thresholding | How long speakers talk before pausing |

Output: a single `profile.json` with all these characteristics. Small enough
to ship alongside generated audio for reproducibility.

### 4.2 Synthesiser base

For session 32-33 we use **the existing tau-voice corpus** as the synthesiser
base — we already have 466 ElevenLabs-rendered clips with persona/scenario
labels. We don't re-render; we adapt.

For a future v0.2 we can swap in fresh ElevenLabs synthesis with the F0+F1
characteristics chosen at synthesis-time (bias voice selection by F0
proximity to the real profile's distribution).

### 4.3 Profile applier (the hard part)

Take a raw tau-voice clip and apply the extracted profile so the audio sits
inside the real reference's signal-layer + routing-layer distributions.

| Transformation | Approach |
|---|---|
| **Pitch-shift to match F0** | `librosa.effects.pitch_shift` to translate the median F0 toward the reference distribution. Stretch around the speaker-specific mean. |
| **Spectral envelope warp** | Per-frame MFCC alignment — extract template's MFCC, sample reference's MFCC distribution, replace template's with a warped version that preserves intelligibility. |
| **RMS / dynamic-range match** | Per-frame RMS rescaling toward the reference distribution's per-frame RMS percentile curve. |
| **Voicing-fraction injection** | If template's voicing is too high, inject pseudo-unvoiced transient noise (breath, lip-pop simulation) sampled from real reference unvoiced segments. |

The mathematically right way: train a small voice-conversion model. We're
not doing that — we want a deterministic, inspectable transform. Start with
pitch + RMS + spectral envelope; iterate if Layer 1 still fails.

### 4.4 Noise overlay

The paper's central finding from §5.7 (calibration shift) is that **the
noise overlay is what closes the routing-layer gap**, not the speech bytes.
This is the highest-leverage step:

- Sample a continuous noise segment from a non-speech region of a real clip
- RMS-match it to the template clip's noise-floor target
- Mix at SNR drawn from the real reference's SNR distribution
- The noise must be the *production* noise (line hum, room tone, breath),
  not generic AWGN

### 4.5 Telephony codec pass

If the real reference is telephony-band (8 kHz, μ-law), apply the same:

- Resample 24 kHz → 8 kHz
- μ-law encode then decode (introduces quantisation artefacts)
- Resample back to whatever target SR the candidate pipeline expects

`pedalboard` from Spotify ships these out of the box.

## 5. Validation

Each iteration of the pipeline produces a candidate dataset. **The success
criterion is that `audio-usai audit` against the same reference returns:**

- `ASFS-disjoint = 0` (Layer 1 signal panel passes)
- `routing-disjoint = 0` across all 3 VADs (Silero AND WebRTC AND TEN-VAD agree)

If Layer 2 routing-disjoint improves from VoiceBench's 2 down to 0 across
all 3 VADs, the pipeline is working. If it improves on Silero but not WebRTC
or TEN-VAD, we've overfit to Silero's quirks — iterate.

## 6. Session plan

| Session | Output |
|---|---|
| 31 | DESIGN.md + project skeleton + deps test |
| 32 | Profile extractor — extract F0, voicing, MFCC, RMS, noise from K real clips. Verify outputs sensible. |
| 33 | Profile applier — pitch + RMS + spectral on single tau-voice clip. Verify Layer 1 metrics shift toward real. |
| 34 | 10-clip prototype pipeline. Generic flavour (HVB reference). |
| 35 | Pipe prototype output through `audio-usai audit`. Measure Layer 1 + Layer 2 deltas. |
| 36 | **Scale-or-stop decision.** If Layer 2 improves across all 3 VADs (routing-disjoint→0): scale to 100 clips. Else: fall back to τ-Voice++ noise-overlay-only proposal in the paper. |
| 37 | Paper §7 update — from proposal to measured contribution if Track B succeeded. |

## 7. Stop signal

The user agreed to stop and keep the paper's existing §7 τ-Voice++ proposal as
a falsifiable claim if the 10-clip prototype does not move Layer 2 routing-
disjoint across all 3 VADs by session 36. Don't over-claim.
