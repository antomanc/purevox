# PureVox V4

**Apache-2.0 Open-Source 48 kHz Real-Time Speech Enhancement & Personalized Voice Isolation**

PureVox V4 is a 1.59M-parameter (1.69M enrolled) full-band 48 kHz real-time streaming neural audio enhancer and primary-speaker isolator designed to run on **1 CPU core in `< 0.9 ms` per 10 ms hop** (zero GPU, zero PyTorch at runtime) with **30 ms algorithmic latency** (vs. DeepFilterNet3's 40 ms).

It ships with a turnkey **Linux PipeWire virtual microphone** (`PureVox V4 Clean Mic`) supporting two instant modes:
- **Blind Mode** (`voxpure_v4_blind_step.onnx`, 6.57 MB): Works for any speaker with zero enrollment — removes mains hum (50/60 Hz), desk knocks, mechanical keyboards, fan/room noise, and preserves studio clean speech at **55.6 dB SI-SDR** (`+22.0 dB` over DeepFilterNet3).
- **Enrolled Voice Isolation Mode** (`voxpure_v4_enrolled_step.onnx`, 7.01 MB + `voxpure_v4_speaker_encoder.onnx`, 5.86 MB): Uses a 3-second voiceprint (`~8.8 ms` one-shot ECAPA-TDNN on CPU) to **erase background TV / competing speakers** (`-59.7 dBFS`, `-23.8 dB` deeper than DeepFilterNet3) while keeping **exact `0.00e+00` blind-mode weight parity**.

---

## Benchmarks

### 1. Untouched Held-Out Benchmark — Full `LibriTTS-R test-clean` (4,837 clips, 39 unseen speakers, 8.535 hours)

All baselines evaluated with exact delay compensation (`deep-filter --compensate-delay` + 1,440-sample tail flush for DeepFilterNet3; 480-sample delay alignment for RNNoise) and PureVox V4 evaluated end-to-end through the **production ONNX + CausalHumTracker + StartupDCGuard streaming engine**.

| System | Clean-Pass SI-SDR (4,837 clips) | Noisy 0/5/10/15 dB SI-SDR (4,837 clips) | Macro-Speaker Noisy (39 spk) | Algorithmic Latency | 1-Core CPU E2E (10 ms hop) |
|---|---:|---:|---:|---:|---:|
| RAW Input | — | `7.82 dB` | — | 0 ms | — |
| RNNoise (`sh.rnnn`, aligned) | `15.52 dB` | `8.95 dB` | — | 20 ms | ~0.1 ms |
| DeepFilterNet3 (flushed) | `33.54 dB` (`p05: 25.72`) | `15.76 dB` | `15.53 dB` | 40 ms | ~0.5 ms |
| **PureVox V4 Blind (Native Blood + ONNX C API)** | **`55.59 dB`** (`p05: 41.12`) | **`16.06 dB`** | **`15.87 dB`** | **30 ms** | **`0.374 ms` (`RTF 0.037`)** |
| PureVox V4 Blind (Python + ONNX Runtime) | `55.59 dB` (`p05: 41.12`) | `16.06 dB` | `15.87 dB` | 30 ms | `0.803 ms` (`RTF 0.080`) |

**Paired 95% Bootstrap Confidence Intervals (1,000 resamples, 4,837 clips):**
- **Clean-Pass (`PureVox V4 − DeepFilterNet3`)**: **`+22.05 dB`** (`95% CI [+21.83, +22.24] dB`, win rate **`98.84%`**)
- **Noisy 0/5/10/15 dB (`PureVox V4 − DeepFilterNet3`)**: **`+0.30 dB`** (`95% CI [+0.23, +0.39] dB`, macro-speaker win rate **`69.2%`** — 27/39 unseen speakers)
- **Noisy 0/5/10/15 dB (`PureVox V4 − RNNoise`)**: **`+7.11 dB`** (`95% CI [+7.01, +7.23] dB`, win rate **`99.11%`**)
- **By SNR (`PureVox V4` vs `DeepFilterNet3`)**:
  - `0 dB` (1,210 clips): `11.63` vs `11.72 dB` (tie, `95% CI [-0.27, +0.09]`)
  - `5 dB` (1,209 clips): `14.57` vs `14.64 dB` (tie, `95% CI [-0.22, +0.11]`)
  - `10 dB` (1,209 clips): **`17.45`** vs `17.23 dB` (`+0.22 dB`, `95% CI [+0.09, +0.34]`)
  - `15 dB` (1,209 clips): **`20.59`** vs `19.44 dB` (**`+1.15 dB`**, `95% CI [+0.97, +1.30]`, `70.6%` win rate)

### 2. Real-Microphone Development Recordings (Apple USB-C 3.5mm 48 kHz + Sony PS3 Eye 16 kHz)

> *Transparency note*: These 14 real-mic recordings were used as development diagnostics during training; enrollment uses a strictly separate recording (`clean_speech.wav`), never `bg_voice_tv.wav`.

| Scenario / Metric | RAW | RNNoise | DeepFilterNet3 | **PureVox V4 Blind** | **PureVox V4 Enrolled** |
|---|---:|---:|---:|---:|---:|
| Apple Room Silence / 50 Hz Hum | `-42.5 / -50.8 dBFS` | `-68.9 / -82.0` | `-48.3 / -73.0` | **`-65.5 / -100.7 dBFS`** | **`-73.6 / -107.5 dBFS`** |
| Apple Desk Knock (4.50–4.65 s) | `-23.3 dBFS` | — | `-60.2 dBFS` | **`-85.6 dBFS`** (`-25.4 dB` vs DF3) | — |
| Apple YouTube TV Voice Only (0–3.5 s) | `-29.3 dBFS` | `-41.5 dBFS` | `-35.9 dBFS` | `-31.0 dBFS` | **`-59.7 dBFS`** (`-23.8 dB` vs DF3!) |
| Apple User Voice in TV Mix (5–11.5 s) | `-21.6 dBFS` | `-27.8 dBFS` | `-23.9 dBFS` | **`-22.7 dBFS`** | **`-26.4 dBFS`** (`+33.3 dB` sep.) |
| PS3 Eye YouTube TV Voice (same / cross-mic) | `-25.6 dBFS` | `-29.3 dBFS` | `-32.0 dBFS` | `-27.2 dBFS` | **`-42.1` / `-44.0 dBFS`** |
| PS3 Eye Post-Knock Speech Recovery | `-21.7 dBFS` | `-24.1 dBFS` | `-25.7 dBFS` | **`-24.2 dBFS`** (`+1.5 dB` vs DF3) | **`-22.4 dBFS`** (`+3.3 dB` vs DF3) |
| PS3 Eye Laughter Preservation (9.0–9.96 s) | `-22.1 dBFS` | `-24.6 dBFS` | `-25.9 dBFS` | **`-24.9 dBFS`** (`+1.0 dB` vs DF3) | **`-22.9 dBFS`** (`+3.0 dB` vs DF3) |
| PS3 Eye DNSMOS BAK / OVRL (mean 6 clips) | `3.80 / 2.77` | `3.91 / 2.87` | `3.92 / 2.92` | **`3.93 / 2.90`** (wins 5/6 clips) | `4.00 / 2.73` |
| Apple DNSMOS BAK / OVRL (mean 6 clips) | `3.18 / 2.79` | `3.62 / 2.96` | `4.10 / 3.25` | `4.07 / 3.16` | `4.01 / 3.01` |

### 3. Speaker Encoder & Counterfactual Isolation (51 Held-Out Validation Speakers)
- **ECAPA-TDNN Speaker Encoder (`voxpure_v4_speaker_encoder.onnx`, 5.86 MB)**: `3.96%–4.62%` clean EER, `5.18%` noisy-noisy EER (Phase 6A val), cross-mic Apple↔PS3 cosine similarity **`0.853`** vs YouTube TV **`-0.104`**.
- **Unseen 2-Speaker Counterfactual Triples (60 mixtures, 3 views each)**: **`-17.84 dB`** wrong-speaker rejection on completely unseen speakers, **`+1.30 dB`** SI-SDR over blind mode.

---

## Quick Start (Linux PipeWire Virtual Microphone)

Requirements: PipeWire (`pw-cat`, `pactl`), Python 3.10+ (zero PyTorch required — runtime uses only `numpy`, `onnxruntime`, `soundfile`, `scipy`).

```bash
git clone https://github.com/antomanc/purevox.git
cd purevox
./runtime/install-linux.sh
```

This creates a permanent systemd user service (`purevox-v4.service`), exposes **`PureVox V4 Clean Mic`** as your default PipeWire microphone (works in Discord, Chrome, OBS, Zoom, etc.), and installs the `purevox` CLI:

```bash
purevox status                 # Active mic, mode, and real-time CPU latency
purevox enroll 4               # Record 4s of your voice & enable Voice Isolation
purevox mode enrolled          # Isolate ONLY your voice (erases TV / background talkers)
purevox mode blind             # Universal denoiser (any voice, lossless studio clean-pass)
purevox mic auto               # Or specify: purevox mic Apple / purevox mic OmniVision
```

### Offline WAV Enhancement (CLI)

```bash
# Blind denoising
python3 runtime/voxpure_mic.py --wav noisy.wav --out clean.wav

# Personalized Voice Isolation
python3 runtime/enroll.py --wav my_voice_3s.wav --out voiceprint.npy
python3 runtime/voxpure_mic.py --wav noisy_with_tv.wav --out clean_me.wav --voiceprint voiceprint.npy
```

---

## Architecture Overview

```
48 kHz Mono PCM (480-sample / 10 ms hop)
  │
  ├─► CausalHumTracker (speech-frozen 12-harmonic 50/60 Hz adaptive LMS, 55 Hz tonality probe)
  ├─► Streaming WOLA STFT (n_fft=960, hop=480, 50% sqrt-Hann)
  ├─► StartupDCGuard (USB-ADC capacitor transient guard, 0 false triggers on speech)
  │
  └─► VoxPureV4Net (1.59M blind / 1.69M enrolled, lookahead=1 -> 30 ms algorithmic latency)
        ├─ 192 cells = 128 fine low bins (0..6.35 kHz) + 64 log high cells (6.4..24 kHz)
        ├─ Phase-reliability gated features (prevents 16 kHz webcam upper-band noise collapse)
        ├─ 3× Dual-Path Blocks (full-spectrum frequency-mixing MLP + batched per-group GRU)
        │    └─ Optional Frozen-Blind Speaker FiLM + Bottleneck-32 Residual Adapters (0.0e+00 blind drift)
        ├─ Global Dual-GRU (192→256→256) + supervised clean-confidence bypass (auto-disabled when enrolled)
        └─ 5-tap L2-norm bounded Complex Deep Filter (0..6.35 kHz) + smooth 64-band upper gains
```

See [MODEL_CARD.md](MODEL_CARD.md) for full training stages, loss functions, limitations, and verification details, and [ATTRIBUTION.md](ATTRIBUTION.md) for dataset provenance.

---

## License

Released under the **Apache License 2.0** ([LICENSE](LICENSE)). All training corpora were strictly audited for permissive licensing (`CC0`, `CC BY 3.0/4.0`, `Apache-2.0`). Non-commercial (`CC BY-NC`), share-alike (`CC BY-SA`), and `Sampling+` files were excluded prior to training.
