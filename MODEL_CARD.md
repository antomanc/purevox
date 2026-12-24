# PureVox V4 — Model Card

## Model Summary
- **Name**: PureVox V4 (`voxpure_v4_blind_step.onnx`, `voxpure_v4_enrolled_step.onnx`, `voxpure_v4_speaker_encoder.onnx`)
- **License**: Apache-2.0 (code, weights, ONNX artifacts, runtime)
- **Sample Rate**: 48 kHz mono, 10 ms hop (`480` samples), 20 ms WOLA window (`960` samples, sqrt-Hann 50% overlap), `lookahead_frames = 1` (**30 ms** worst-case algorithmic latency)
- **Parameters**:
  - `VoxPureV4Net` (Blind): **1,587,164** active parameters (`6.57 MB` FP32 ONNX)
  - `VoxPureV4Net` (Enrolled): **1,693,244** parameters (`7.01 MB` FP32 ONNX; adds `74,304` FiLM + `31,776` bottleneck-32 residual adapter parameters with `0.00e+00` blind drift)
  - `SpeakerEnrollmentEncoder` (ECAPA-TDNN): **1,181,552** parameters (`5.86 MB` FP32 ONNX; runs once per enrollment)

## Runtime Latency & PyTorch↔ONNX Parity (1 CPU Core, ONNX Runtime CPUExecutionProvider)

Measured on AMD Ryzen 7 7800X3D pinned to `intra_op_num_threads=1, inter_op_num_threads=1` (`benchmarks/latency_and_parity.json` & `benchmarks/export_*_metrics.json`):

| Artifact | Size | PyTorch↔ONNX E2E Parity | Neural-Only Mean / p99 | Full Pipeline E2E Mean / p99 | 1-Core RTF |
|---|---:|---:|---:|---:|---:|
| `voxpure_v4_blind_step.onnx` | 6.57 MB | `5.32e-08` | `0.469 / 0.672 ms` | `0.803 / 0.834 ms` | `0.080` |
| `voxpure_v4_enrolled_step.onnx` | 7.01 MB | `1.51e-08` | `0.457 / 0.477 ms` | `0.858 / 0.872 ms` | `0.086` |
| `voxpure_v4_speaker_encoder.onnx` | 5.86 MB | `5.66e-07` (`cos 1.000000`) | `8.78 / 8.94 ms` (3s clip) | one-shot enrollment | — |

## Training Curriculum

All datasets are strictly permissive (`CC0`, `CC BY 3.0/4.0`, `Apache-2.0`; see `ATTRIBUTION.md`). Zero non-commercial (`NC`), share-alike (`SA`), or `Sampling+` clips were used. Speaker-disjoint train/val/test splits (`150,568` train clips across 360 speakers; `20,574` val clips across 52 speakers; `4,837` untouched `LibriTTS-R test-clean` clips across 39 speakers).

1. **Stage DF-A / DF-B / DF-C (Base Multi-Tap Complex Deep Filtering)**:
   - Progressive curriculum warming 1-tap base gain → 5-tap L2-bounded (`||h||_2 <= 0.80`) raw-spectrum complex filtering with current-tap dropout (`hist_tap_gain = +2.3–2.4 dB`) and supervised clean-confidence bypass.
2. **Phase 5A (Real-Mic Generalization & Phase Reliability Gate)**:
   - Added smooth upper-band phase reliability gating (eliminating phase-normalization collapse on native 16 kHz USB webcams such as Sony PS3 Eye) and realistic 48→16→48 kHz / 48→24→48 kHz mic simulations.
3. **Phase 5C (Scrubbed Vocal Preservation)**:
   - Audited and removed 692 laughter clips accidentally present in noise/impulse pools; curated uploader-disjoint positive laughter (542 train / 95 val), whisper (105 / 37), and VocalSet (99) target pools + 120 ms speech-onset & gain-drop recovery loss.
4. **Phase 5B-clean (Frozen WavLM-Base+ Perceptual Refinement)**:
   - 1,200 updates with frozen `WAVLM_BASE_PLUS` convolution-dominant feature loss (`λ = 0.075`) and tuned silence/over-suppression weights.
5. **Phase 5D (Bounded Multi-Resolution Spectral + Multi-Period Waveform GAN)**:
   - 2,000 generator updates with MRSD `(512/1024/2048)` + MPD `[2,3,5,7,11]` (`0.05*L_adv + 0.50*L_FM`, 100-step D-warmup, 400-step ramp). Selected `step_02000.pt` EMA after acoustic waveform/spectral audit confirming superior laugh-onset preservation (`-19.5 dBFS`), post-knock recovery (`-24.2 dBFS`), and desk-knock rejection (`-85.6 dBFS`).
6. **Phase 6A (ECAPA-TDNN Speaker Enrollment Encoder)**:
   - 6,000 updates on 354 verified speakers (VCTK + LibriTTS-R + Italian M-AILABS, deduplicating VCTK mic1/mic2 sentence pairs) with 64-mel features, SpecAugment, 50/60 Hz hum + mic-EQ + reverb augmentation, AAM-Softmax + SupCon + clean-aug invariance (`3.96%–4.62%` clean EER / `5.18%` noisy EER on 51 unseen validation speakers).
7. **Phase 6B (Frozen-Blind Personalized FiLM + 3 Bottleneck-32 Adapters)**:
   - 10,000 updates freezing 100% of blind backbone weights (`blind_drift = 0.00e+00`) and training FiLM (`74k`) + 3 enrolled-only bottleneck-32 residual adapters (`32k`) on 6-second identical-mixture counterfactual triples `(Enroll A→A, Enroll B→B, Enroll C→silence)` + long 1.5–4.3 s background-voice-only prefixes.

## Verified Evaluation Results
- **Full `LibriTTS-R test-clean` (4,837 clips, 8.535 h, untouched)** (`benchmarks/test_clean_4837.json`):
  - Clean-Pass SI-SDR: **`55.59 dB`** vs DeepFilterNet3 `33.54 dB` (**`+22.05 dB`**, `95% CI [+21.83, +22.24]`, `98.84%` win rate) vs RNNoise `15.52 dB`.
  - Noisy 0/5/10/15 dB SI-SDR: **`16.06 dB`** vs DeepFilterNet3 `15.76 dB` (**`+0.30 dB`**, `95% CI [+0.23, +0.39]`, macro-speaker `15.87` vs `15.53 dB`, `69.2%` speaker win rate) vs RNNoise `8.95 dB` (`+7.11 dB`, `99.11%` win rate).
- **Real-Mic Development Clips (Apple USB-C 3.5mm + Sony PS3 Eye)** (`benchmarks/real_dev_14_clips.json`):
  - Blind mode crushes Apple desk knocks (`-85.6` vs `-60.2 dBFS`), Apple 50 Hz hum (`-100.7` vs `-73.0 dBFS`), and beats DF3 on 5/6 PS3 Eye clips including post-knock recovery (`-24.2` vs `-25.7 dBFS`) and laughter (`-24.9` vs `-25.9 dBFS`).
  - Enrolled mode crushes loud competing YouTube TV speech to **`-59.7 dBFS`** on Apple USB-C (`-23.8 dB` deeper than DF3, `+33.3 dB` foreground-to-TV separation) and **`-42.1 dBFS` / `-44.0 dBFS` cross-mic** on PS3 Eye.

## Known Limitations & Intended Use
- **Blind mode vs. Enrolled mode on competing speakers**: Like any blind denoiser, Blind Mode cannot reliably erase a loud, dry, close competing voice (e.g., desk speakers playing speech before you speak); use **Enrolled Mode** (`purevox enroll 4`) when isolating your voice from TV or nearby talkers.
- **Very quiet breathy onset sibilants**: On noisy consumer mics, very quiet whisper-initial `/s/` bursts (`< -40 dBFS`) can still experience attenuation compared to louder voiced speech.
- **Enrolled mode single-speaker assumption**: Enrolled mode attenuates non-enrolled voices by design; switch back to `purevox mode blind` when multiple people share the same microphone.
- **Intended Use**: Real-time microphone enhancement for voice calls, streaming, podcasts, dictation, and Linux desktop audio. Not intended for forensic voice identification or biometric authentication.
