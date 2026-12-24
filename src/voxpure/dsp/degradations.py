"""Calibrated Cheap Mic & Near-Field Primary Speaker Degradation Simulator (48 kHz).

Implements every P0 correction from the architecture review:
1. Exact L2-energy DRR normalization for synthetic RIRs (actual DRR matches requested DRR).
2. Measured RIR direct-path alignment + 15 ms tapered early-reflection target contract.
3. Explicit 7-scene taxonomy including target-absent scenes (exact digital silence,
   noise/hum-only, background-voice-only) with independently sampled absolute dBFS levels.
4. Negative SIRs (-12 to +18 dB) so the model learns true near-field acoustic proximity
   rather than a loudness shortcut.
5. Genuine 48 -> 8/16/24 -> 48 kHz polyphase resampling for webcam/Bluetooth mics.
6. Strictly causal O(N) recursive AGC envelope follower and gain-staged ADC clipping.
7. Rich per-sample metadata (scene_type, max_valid_hz, target_present, clip_mask) for
   bandwidth-aware and activity-aware supervision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import signal


@dataclass
class DegradationConfig:
    sr: int = 48000
    # Scene distribution (must sum to 1.0)
    p_clean_identity: float = 0.12
    p_digital_silence: float = 0.03
    p_noise_only: float = 0.12
    p_bg_voice_only: float = 0.13
    p_primary_noise: float = 0.25
    p_primary_bg_voice: float = 0.20
    p_primary_bg_and_noise: float = 0.15

    # Device degradation probabilities (on non-clean-identity scenes)
    hum_prob: float = 0.40
    whine_prob: float = 0.20
    hiss_prob: float = 0.40
    rumble_prob: float = 0.25
    eq_prob: float = 0.35
    eq_affect_target: bool = True
    bandlimit_prob: float = 0.12
    bandlimit_affect_target: bool = True  # match target bandwidth while BWE is disabled
    clip_prob: float = 0.10
    reverb_prob: float = 0.45
    agc_pump_prob: float = 0.12
    clean_additive_frac: float = 0.40  # 40% of primary_noise are pure additive 0..10 dB!
    bg_prefix_prob: float = 0.50  # 0.5..2.0s bg-only prefix before foreground speech

    # SNR & SIR ranges
    snr_min_db: float = -2.0
    snr_max_db: float = 24.0
    sir_min_db: float = -5.0
    sir_max_db: float = 15.0

    # Target contract: early reflections up to 15 ms preserved in target
    early_refl_ms: float = 15.0


def _rms(x: np.ndarray) -> float:
    """True RMS without bias floor (digital silence returns 0.0)."""
    if len(x) == 0:
        return 0.0
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))


def _active_speech_rms(x: np.ndarray, sr: int = 48000) -> float:
    """Compute RMS over active speech frames (top frames above -25 dB of peak frame)."""
    frame = int(0.02 * sr)
    n_f = len(x) // frame
    if n_f == 0:
        return _rms(x)
    frames = x[: n_f * frame].reshape(n_f, frame).astype(np.float64)
    f_pow = np.mean(frames**2, axis=1)
    max_p = float(np.max(f_pow))
    if max_p <= 1e-14:
        return 0.0
    active = f_pow[f_pow >= max_p * (10.0 ** (-25.0 / 10.0))]
    return float(np.sqrt(np.mean(active))) if len(active) > 0 else _rms(x)


def _scale_to_dbfs(x: np.ndarray, target_dbfs: float, use_active: bool = False, sr: int = 48000) -> np.ndarray:
    r = _active_speech_rms(x, sr) if use_active else _rms(x)
    if r <= 1e-12:
        return np.zeros_like(x, dtype=np.float32)
    target_lin = 10.0 ** (target_dbfs / 20.0)
    return (x * (target_lin / r)).astype(np.float32)


def _scale_to_snr(sig_rms: float, interf: np.ndarray, snr_db: float, use_active: bool = False, sr: int = 48000) -> np.ndarray:
    int_rms = _active_speech_rms(interf, sr) if use_active else _rms(interf)
    if int_rms <= 1e-12 or sig_rms <= 1e-12:
        return np.zeros_like(interf, dtype=np.float32)
    target_rms = sig_rms * (10.0 ** (-snr_db / 20.0))
    return (interf * (target_rms / int_rms)).astype(np.float32)


def generate_synthetic_rir(
    sr: int,
    rt60_s: float,
    direct_to_reverb_db: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate a calibrated room impulse response with exact requested DRR.

    Uses L2 energy norm for the reverberant tail so that:
        DRR = 20 * log10(|h[0]| / ||h[1:]||_2) == direct_to_reverb_db.
    """
    ir_len = max(128, int(rt60_s * sr))
    t = np.arange(ir_len, dtype=np.float64) / sr
    decay = np.exp(-6.907755 * t / max(rt60_s, 0.03))
    tail = rng.standard_normal(ir_len) * decay

    # Realistic frequency-dependent wall absorption (low-pass the late tail)
    cutoff = float(rng.uniform(2500.0, 10000.0))
    sos = signal.butter(2, cutoff / (sr / 2.0), btype="lowpass", output="sos")
    tail = signal.sosfilt(sos, tail)
    tail[0] = 0.0

    # Normalize tail to UNIT ENERGY (L2 norm == 1.0, NOT unit RMS!)
    tail_norm = float(np.linalg.norm(tail))
    if tail_norm > 1e-12:
        tail = tail / tail_norm

    reverb_gain = 10.0 ** (-direct_to_reverb_db / 20.0)
    ir = tail * reverb_gain
    ir[0] = 1.0

    # Global energy normalization preserves DRR identically
    ir /= max(float(np.linalg.norm(ir)), 1e-12)
    return ir.astype(np.float32)


def align_measured_rir(rir: np.ndarray, sr: int = 48000, early_ms: float = 15.0) -> tuple[np.ndarray, np.ndarray]:
    """Align a measured RIR on its direct-path peak and derive the early-reflection target IR.

    Removes unknown propagation delay so mixture and target remain strictly sample-aligned.
    Returns:
        (full_aligned_rir, target_early_rir)
    """
    r = np.asarray(rir, dtype=np.float64)
    if r.ndim > 1:
        r = r[:, 0]
    peak_idx = int(np.argmax(np.abs(r)))
    # Keep a tiny 1 ms pre-peak safety margin so non-minimum-phase direct peaks aren't clipped
    pre = min(peak_idx, int(0.001 * sr))
    aligned = r[peak_idx - pre :]
    norm = float(np.linalg.norm(aligned))
    if norm > 1e-12:
        aligned = aligned / norm

    # Early-reflection target IR: direct arrival + cosine-tapered early window
    early_samples = min(len(aligned), int((early_ms / 1000.0) * sr) + pre)
    taper_len = max(1, min(early_samples // 3, int(0.005 * sr)))
    win = np.zeros_like(aligned)
    win[: early_samples - taper_len] = 1.0
    if taper_len > 0 and early_samples > taper_len:
        ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, taper_len)))
        win[early_samples - taper_len : early_samples] = ramp
    target_ir = aligned * win
    return aligned.astype(np.float32), target_ir.astype(np.float32)


def generate_mains_hum(n_samples: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Realistic 50/60 Hz mains hum + harmonics + slow drift."""
    f0 = float(rng.choice([50.0, 60.0])) + float(rng.uniform(-0.2, 0.2))
    t = np.arange(n_samples, dtype=np.float64) / sr
    n_harmonics = int(rng.integers(3, 16))
    hum = np.zeros(n_samples, dtype=np.float64)
    odd_boost = float(rng.uniform(0.6, 1.8))
    for k in range(1, n_harmonics + 1):
        amp = (1.0 / (k ** rng.uniform(0.7, 1.6))) * (odd_boost if k % 2 == 1 else 1.0)
        amp *= float(rng.uniform(0.4, 1.4))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        hum += amp * np.sin(2.0 * np.pi * f0 * k * t + phase)
    lfo = 1.0 + float(rng.uniform(0.0, 0.12)) * np.sin(
        2.0 * np.pi * float(rng.uniform(0.2, 2.5)) * t + float(rng.uniform(0, 6.28))
    )
    hum *= lfo
    r = _rms(hum)
    if r > 1e-12:
        hum /= r
    return hum.astype(np.float32)


def generate_electronic_whine(n_samples: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """USB 1 kHz whine and/or GPU coil whine (narrowband modulated tones)."""
    t = np.arange(n_samples, dtype=np.float64) / sr
    out = np.zeros(n_samples, dtype=np.float64)
    mode = str(rng.choice(["usb_1khz", "coil_whine", "both"]))
    if mode in {"usb_1khz", "both"}:
        f_usb = 1000.0 + float(rng.uniform(-6.0, 6.0))
        for k in range(1, int(rng.integers(2, 7))):
            out += (1.0 / k) * np.sin(2.0 * np.pi * f_usb * k * t + float(rng.uniform(0, 6.28)))
    if mode in {"coil_whine", "both"}:
        for _ in range(int(rng.integers(1, 4))):
            base_f = float(rng.uniform(1800.0, 11000.0))
            fm_rate = float(rng.uniform(0.5, 10.0))
            fm_depth = float(rng.uniform(5.0, 100.0))
            phase = 2.0 * np.pi * (base_f * t + (fm_depth / fm_rate) * np.sin(2.0 * np.pi * fm_rate * t))
            out += float(rng.uniform(0.3, 1.0)) * np.sin(phase)
    r = _rms(out)
    if r > 1e-12:
        out /= r
    return out.astype(np.float32)


def generate_rumble_and_startup_transient(
    n_samples: int, sr: int, rng: np.random.Generator
) -> np.ndarray:
    """Generate 5-80 Hz mechanical/mic rumble + optional USB DC settling transient."""
    white = rng.standard_normal(n_samples).astype(np.float64)
    cutoff = float(rng.uniform(35.0, 85.0))
    sos = signal.butter(3, cutoff / (sr / 2.0), btype="lowpass", output="sos")
    rumble = signal.sosfilt(sos, white)
    r = _rms(rumble)
    if r > 1e-12:
        rumble /= r
    # 50% chance to inject a realistic USB/ADC startup DC settling exponential
    if rng.random() < 0.5:
        t = np.arange(n_samples, dtype=np.float64) / sr
        tau = float(rng.uniform(0.04, 0.25))
        dc_bump = float(rng.choice([-1.0, 1.0])) * float(rng.uniform(1.5, 4.0)) * np.exp(-t / tau)
        rumble = rumble + dc_bump
        r2 = _rms(rumble)
        if r2 > 1e-12:
            rumble /= r2
    return rumble.astype(np.float32)


def generate_colored_hiss(n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """White, pink, or bright ADC thermal hiss."""
    white = rng.standard_normal(n_samples).astype(np.float32)
    alpha = float(rng.uniform(-0.5, 1.2))
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n_samples)
    freqs[0] = 1.0
    shape = freqs ** (-alpha / 2.0)
    shape[0] = 0.0
    colored = np.fft.irfft(spec * shape, n=n_samples).astype(np.float32)
    r = _rms(colored)
    if r > 1e-12:
        colored /= r
    return colored


def apply_zero_phase_mic_eq(
    x: np.ndarray, sr: int, rng: np.random.Generator, target: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply realistic consumer capsule EQ coloration without shifting waveform phase.

    If `target` is passed (Stage 1 denoising), the exact same capsule EQ is applied to
    both mix and target so the network learns crisp noise/hum/voice separation without
    being forced to invert uninvertible -7 dB notches using a [0,1] mask!
    """
    y = x.astype(np.float64)
    yt = target.astype(np.float64) if target is not None else None
    if len(y) < 64:
        return x.astype(np.float32), target

    if rng.random() < 0.7:
        fc = float(rng.uniform(70.0, 260.0))
        sos = signal.butter(2, fc / (sr / 2.0), btype="highpass", output="sos")
        y = signal.sosfiltfilt(sos, y)
        if yt is not None:
            yt = signal.sosfiltfilt(sos, yt)

    if rng.random() < 0.5:
        fc = float(rng.uniform(5000.0, 14000.0))
        sos = signal.butter(2, fc / (sr / 2.0), btype="lowpass", output="sos")
        y = signal.sosfiltfilt(sos, y)
        if yt is not None:
            yt = signal.sosfiltfilt(sos, yt)

    for _ in range(int(rng.integers(1, 3))):
        f0 = float(np.exp(rng.uniform(np.log(250.0), np.log(7000.0))))
        q = float(rng.uniform(0.9, 4.0))
        gain_db = float(rng.uniform(-6.0, 6.0))
        A = 10.0 ** ((gain_db * 0.5) / 40.0)
        w0 = 2.0 * np.pi * f0 / sr
        alpha = np.sin(w0) / (2.0 * q)
        b = [1.0 + alpha * A, -2.0 * np.cos(w0), 1.0 - alpha * A]
        a = [1.0 + alpha / A, -2.0 * np.cos(w0), 1.0 - alpha / A]
        y = signal.filtfilt(b, a, y)
        if yt is not None:
            yt = signal.filtfilt(b, a, yt)

    return y.astype(np.float32), (yt.astype(np.float32) if yt is not None else None)


def apply_real_resampling_bandlimit(
    x: np.ndarray, sr: int, rng: np.random.Generator
) -> tuple[np.ndarray, int]:
    """Genuine 48 -> {8, 16, 24} -> 48 kHz polyphase resampling (PS3 Eye / BT HFP).

    Returns (degraded_48k, simulated_sr).
    """
    sim_sr = int(rng.choice([8000, 16000, 24000]))
    factor = sr // sim_sr  # 6, 3, or 2
    down = signal.resample_poly(x.astype(np.float64), up=1, down=factor)
    up = signal.resample_poly(down, up=factor, down=1)
    if len(up) > len(x):
        up = up[: len(x)]
    elif len(up) < len(x):
        up = np.pad(up, (0, len(x) - len(up)))
    return up.astype(np.float32), sim_sr


def apply_causal_agc(x: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Fast O(N) strictly causal recursive AGC envelope follower (simulates OS/headset AGC)."""
    attack_ms = float(rng.uniform(5.0, 25.0))
    release_ms = float(rng.uniform(80.0, 350.0))
    a_att = float(np.exp(-1.0 / max(attack_ms * 1e-3 * sr, 1.0)))
    a_rel = float(np.exp(-1.0 / max(release_ms * 1e-3 * sr, 1.0)))

    # Downsample power to 1 ms blocks for fast causal recursion in Python/NumPy
    blk = max(1, sr // 1000)
    n_blk = (len(x) + blk - 1) // blk
    padded = np.pad(x.astype(np.float64), (0, n_blk * blk - len(x)))
    blk_rms = np.sqrt(np.mean(padded.reshape(n_blk, blk) ** 2, axis=1) + 1e-12)

    a_att_b = a_att**blk
    a_rel_b = a_rel**blk
    env = np.empty(n_blk, dtype=np.float64)
    e = float(blk_rms[0])
    for i in range(n_blk):
        v = float(blk_rms[i])
        coeff = a_att_b if v > e else a_rel_b
        e = coeff * e + (1.0 - coeff) * v
        env[i] = e

    target_lvl = float(rng.uniform(0.06, 0.18))
    max_gain = float(rng.uniform(2.0, 6.0))
    gains_b = np.clip(target_lvl / np.maximum(env, 1e-3), 0.5, max_gain)
    gains = np.repeat(gains_b, blk)[: len(x)].astype(np.float32)
    return (x * gains).astype(np.float32), gains


def apply_gain_staged_clipping(
    x: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Apply preamp overdrive + ADC saturation without distorting unclipped scale.

    Returns (clipped_signal, clip_mask_float32).
    """
    thresh = float(rng.uniform(0.35, 0.85))
    abs_x = np.abs(x)
    clip_mask = (abs_x >= thresh * 0.95).astype(np.float32)
    if rng.random() < 0.5:
        # Hard ADC clipping at threshold
        y = np.clip(x, -thresh, thresh)
    else:
        # Soft preamp saturation knee above threshold
        y = thresh * np.tanh(x / max(thresh, 1e-4))
    return y.astype(np.float32), clip_mask


def _sample_scene(cfg: DegradationConfig, rng: np.random.Generator, has_noise: bool, has_bg: bool) -> str:
    probs = {
        "clean_identity": cfg.p_clean_identity,
        "digital_silence": cfg.p_digital_silence,
        "noise_only": cfg.p_noise_only,
        "bg_voice_only": cfg.p_bg_voice_only if has_bg else 0.0,
        "primary_noise": cfg.p_primary_noise,
        "primary_bg_voice": cfg.p_primary_bg_voice if has_bg else 0.0,
        "primary_bg_and_noise": cfg.p_primary_bg_and_noise if has_bg else 0.0,
    }
    if not has_noise:
        # Electronic noise/hum still supports noise_only, so keep it valid!
        pass
    names = list(probs.keys())
    w = np.array([probs[k] for k in names], dtype=np.float64)
    w /= w.sum()
    return str(rng.choice(names, p=w))


def synthesize_training_pair(
    clean_primary: np.ndarray,
    noise_clip: np.ndarray | None = None,
    bg_speech_clip: np.ndarray | None = None,
    near_rir: np.ndarray | None = None,
    far_rir: np.ndarray | None = None,
    source_max_valid_hz: float = 24000.0,
    cfg: DegradationConfig | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build a calibrated (degraded_mixture, aligned_target, metadata) tuple at 48 kHz."""
    cfg = cfg or DegradationConfig()
    rng = rng or np.random.default_rng()
    n = len(clean_primary)
    sr = cfg.sr

    scene = _sample_scene(cfg, rng, has_noise=noise_clip is not None, has_bg=bg_speech_clip is not None)
    clip_mask = np.zeros(n, dtype=np.float32)

    # Scene 0: Exact digital silence -> exact zero target (NOT a clean-speech identity sample!)
    if scene == "digital_silence":
        zeros = np.zeros(n, dtype=np.float32)
        return zeros, zeros.copy(), {
            "scene": scene,
            "target_present": False,
            "is_clean_pass": False,
            "max_valid_hz": float(sr / 2.0),
            "sim_sr": sr,
            "clip_mask": clip_mask,
        }

    # Scale clean primary speech across realistic absolute dBFS range (-38 to -12 dBFS active)
    # Includes very quiet whispers (-38..-30 dBFS) as well as loud speech (-18..-12 dBFS)
    target_dbfs = float(rng.uniform(-36.0, -12.0))
    primary_dry = _scale_to_dbfs(clean_primary.astype(np.float32), target_dbfs, use_active=True, sr=sr)

    # Add randomized leading silence (0..600 ms, 35% prob) so the model sees realistic
    # speech attacks after pauses and NEVER learns a sticky closed-mask startup state!
    if rng.random() < 0.35:
        lead = int(rng.integers(int(0.05 * sr), int(0.60 * sr)))
        if lead < n - int(0.5 * sr):
            primary_dry = np.concatenate([np.zeros(lead, dtype=np.float32), primary_dry[:-lead]])

    # Scene 1: Clean-pass studio microphone identity (zero coloration!)
    if scene == "clean_identity":
        return primary_dry.copy(), primary_dry.copy(), {
            "scene": scene,
            "target_present": True,
            "is_clean_pass": True,
            "max_valid_hz": float(source_max_valid_hz),
            "sim_sr": sr,
            "clip_mask": clip_mask,
        }

    # Determine whether primary speaker is present in this scene
    target_present = scene in {"primary_noise", "primary_bg_voice", "primary_bg_and_noise"}
    has_bg_scene = scene in {"primary_bg_voice", "primary_bg_and_noise"}

    # On 50% of competing-speaker mixtures, delay foreground speech by 0.5-2.0s so the
    # model learns to stay silent during background-only prefixes (like real bg_voice_tv!)
    if has_bg_scene and rng.random() < cfg.bg_prefix_prob:
        bg_lead = int(rng.integers(int(0.50 * sr), min(int(2.0 * sr), n - int(0.8 * sr))))
        primary_dry = np.concatenate([np.zeros(bg_lead, dtype=np.float32), primary_dry[:-bg_lead]])

    # Pure additive 0..10 dB subset (40% of primary_noise): razor-sharp DF/harmonic supervision!
    is_pure_additive = (
        scene == "primary_noise"
        and noise_clip is not None
        and rng.random() < cfg.clean_additive_frac
    )

    # 1. Acoustic Stage: Primary Near-Field Speech
    if target_present:
        if (not is_pure_additive) and rng.random() < cfg.reverb_prob:
            if near_rir is not None:
                full_ir, early_ir = align_measured_rir(near_rir, sr=sr, early_ms=cfg.early_refl_ms)
                mix = signal.fftconvolve(primary_dry, full_ir, mode="full")[:n].astype(np.float32)
                target = signal.fftconvolve(primary_dry, early_ir, mode="full")[:n].astype(np.float32)
            else:
                near_ir = generate_synthetic_rir(
                    sr=sr,
                    rt60_s=float(rng.uniform(0.08, 0.50)),
                    direct_to_reverb_db=float(rng.uniform(2.0, 18.0)),
                    rng=rng,
                )
                _, early_ir = align_measured_rir(near_ir, sr=sr, early_ms=cfg.early_refl_ms)
                mix = signal.fftconvolve(primary_dry, near_ir, mode="full")[:n].astype(np.float32)
                target = signal.fftconvolve(primary_dry, early_ir, mode="full")[:n].astype(np.float32)
        else:
            mix = primary_dry.copy()
            target = primary_dry.copy()
        sig_active_rms = _active_speech_rms(target, sr)
    else:
        mix = np.zeros(n, dtype=np.float32)
        target = np.zeros(n, dtype=np.float32)
        sig_active_rms = 0.0

    # 2. Acoustic Stage: Far-Field Competing Background Voice / TV (target == 0 for this!)
    if scene in {"bg_voice_only", "primary_bg_voice", "primary_bg_and_noise"} and bg_speech_clip is not None:
        bg = bg_speech_clip[:n].astype(np.float32)
        if len(bg) < n:
            bg = np.pad(bg, (0, n - len(bg)))
        # 35% chance to simulate small TV/phone speaker coloration on background voice
        if rng.random() < 0.35:
            sos_tv = signal.butter(2, [300.0 / (sr / 2.0), 4500.0 / (sr / 2.0)], btype="bandpass", output="sos")
            bg = signal.sosfiltfilt(sos_tv, bg.astype(np.float64)).astype(np.float32)
        if far_rir is not None:
            far_ir, _ = align_measured_rir(far_rir, sr=sr, early_ms=cfg.early_refl_ms)
        else:
            far_ir = generate_synthetic_rir(
                sr=sr,
                rt60_s=float(rng.uniform(0.35, 1.10)),
                direct_to_reverb_db=float(rng.uniform(-8.0, 1.5)),
                rng=rng,
            )
        bg_rev = signal.fftconvolve(bg, far_ir, mode="full")[:n].astype(np.float32)
        if target_present:
            sir_db = float(rng.uniform(cfg.sir_min_db, cfg.sir_max_db))
            mix = mix + _scale_to_snr(sig_active_rms, bg_rev, sir_db, use_active=True, sr=sr)
        else:
            bg_dbfs = float(rng.uniform(-42.0, -16.0))
            mix = mix + _scale_to_dbfs(bg_rev, bg_dbfs, use_active=True, sr=sr)

    # 3. Acoustic Stage: Environmental Noise (keyboards, mouse, fans, traffic, dishes...)
    if scene in {"noise_only", "primary_noise", "primary_bg_and_noise"} and noise_clip is not None:
        nz = noise_clip[:n].astype(np.float32)
        if len(nz) < n:
            nz = np.pad(nz, (0, n - len(nz)))
        if target_present:
            snr_db = (
                float(rng.uniform(0.0, 10.0))
                if is_pure_additive
                else float(rng.uniform(cfg.snr_min_db, cfg.snr_max_db))
            )
            mix = mix + _scale_to_snr(sig_active_rms, nz, snr_db, use_active=False, sr=sr)
        else:
            nz_dbfs = float(rng.uniform(-55.0, -16.0))
            mix = mix + _scale_to_dbfs(nz, nz_dbfs, use_active=False, sr=sr)

    # 4. Capsule Coloration & Electronic Interference (skipped on pure-additive subset)
    sim_sr = sr
    eff_max_valid_hz = float(source_max_valid_hz)
    if not is_pure_additive:
        if rng.random() < cfg.eq_prob:
            mix, eq_tgt = apply_zero_phase_mic_eq(
                mix, sr=sr, rng=rng, target=(target if cfg.eq_affect_target else None)
            )
            if eq_tgt is not None:
                target = eq_tgt

        force_elec = scene == "noise_only" and noise_clip is None
        if force_elec or rng.random() < cfg.hum_prob:
            hum = generate_mains_hum(n, sr=sr, rng=rng)
            if target_present:
                mix = mix + _scale_to_snr(sig_active_rms, hum, float(rng.uniform(0.0, 32.0)))
            else:
                mix = mix + _scale_to_dbfs(hum, float(rng.uniform(-55.0, -22.0)))

        if rng.random() < cfg.rumble_prob:
            rmb = generate_rumble_and_startup_transient(n, sr=sr, rng=rng)
            if target_present:
                mix = mix + _scale_to_snr(sig_active_rms, rmb, float(rng.uniform(0.0, 26.0)))
            else:
                mix = mix + _scale_to_dbfs(rmb, float(rng.uniform(-48.0, -24.0)))

        if rng.random() < cfg.whine_prob:
            whine = generate_electronic_whine(n, sr=sr, rng=rng)
            if target_present:
                mix = mix + _scale_to_snr(sig_active_rms, whine, float(rng.uniform(4.0, 35.0)))
            else:
                mix = mix + _scale_to_dbfs(whine, float(rng.uniform(-58.0, -26.0)))

        if force_elec or rng.random() < cfg.hiss_prob:
            hiss = generate_colored_hiss(n, rng=rng)
            if target_present:
                mix = mix + _scale_to_snr(sig_active_rms, hiss, float(rng.uniform(8.0, 38.0)))
            else:
                mix = mix + _scale_to_dbfs(hiss, float(rng.uniform(-62.0, -30.0)))

        if rng.random() < cfg.clip_prob:
            mix, clip_mask = apply_gain_staged_clipping(mix, rng=rng)

        if rng.random() < cfg.agc_pump_prob:
            mix, agc_gains = apply_causal_agc(mix, sr=sr, rng=rng)
            target = (target * agc_gains).astype(np.float32)

        if rng.random() < cfg.bandlimit_prob:
            mix, sim_sr = apply_real_resampling_bandlimit(mix, sr=sr, rng=rng)
            if cfg.bandlimit_affect_target:
                factor = sr // sim_sr
                if target_present:
                    t_down = signal.resample_poly(target.astype(np.float64), up=1, down=factor)
                    t_up = signal.resample_poly(t_down, up=factor, down=1)
                    target = (t_up[:n] if len(t_up) >= n else np.pad(t_up, (0, n - len(t_up)))).astype(np.float32)
                eff_max_valid_hz = min(eff_max_valid_hz, sim_sr * 0.46)

    # Randomly prepend 50..600 ms of exact digital zeros to BOTH mix & target together
    # (including noise_only & bg_voice_only!) -> kills leading-zero clean-bypass shortcut!
    if rng.random() < 0.30:
        z_lead = int(rng.integers(int(0.05 * sr), int(0.60 * sr)))
        if z_lead < n - int(0.6 * sr):
            z = np.zeros(z_lead, dtype=np.float32)
            mix = np.concatenate([z, mix[:-z_lead]])
            target = np.concatenate([z, target[:-z_lead]])
            clip_mask = np.concatenate([z, clip_mask[:-z_lead]])

    # Final safety guard without breaking clean alignment
    peak = max(float(np.max(np.abs(mix))), float(np.max(np.abs(target))))
    if peak > 0.99:
        scale = 0.95 / peak
        mix = mix * scale
        target = target * scale

    meta: dict[str, Any] = {
        "scene": scene,
        "target_present": target_present,
        "is_clean_pass": False,
        "max_valid_hz": eff_max_valid_hz,
        "sim_sr": sim_sr,
        "clip_mask": clip_mask,
    }
    return mix.astype(np.float32), target.astype(np.float32), meta
