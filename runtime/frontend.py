"""Standalone zero-PyTorch real-time 48 kHz streaming engine for PureVox V4.

Dependencies: numpy, onnxruntime only.
Latency: 10 ms hop, 20 ms WOLA window, +10 ms neural lookahead = 30 ms total algorithmic
latency (vs DeepFilterNet3's 40 ms), running in ~0.45 ms per 10 ms hop on 1 CPU core.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort


class CausalHumTracker:
    """Phase-continuous speech-safe adaptive 50/60 Hz harmonic notch canceller (48 kHz mono)."""

    def __init__(
        self,
        sr: int = 48000,
        harmonics: tuple[int, ...] = tuple(range(1, 13)),
        mu_silence: float = 0.08,
        mu_speech: float = 0.0,
        acquire_thresh_db: float = 7.0,
        track_thresh_db: float = 4.0,
        min_persist_frames: int = 18,
    ) -> None:
        self.sr = sr
        self.harmonics = harmonics
        self.mu_silence = mu_silence
        self.mu_speech = mu_speech
        self.acquire_thresh_db = acquire_thresh_db
        self.track_thresh_db = track_thresh_db
        self.min_persist_frames = min_persist_frames
        self.reset()

    def reset(self) -> None:
        n_h = len(self.harmonics)
        self.w50_c = np.zeros(n_h, dtype=np.float64)
        self.w50_s = np.zeros(n_h, dtype=np.float64)
        self.w60_c = np.zeros(n_h, dtype=np.float64)
        self.w60_s = np.zeros(n_h, dtype=np.float64)
        self.w55_c = np.zeros(n_h, dtype=np.float64)
        self.w55_s = np.zeros(n_h, dtype=np.float64)
        self.sample_idx = 0
        self.bg_energy: float | None = None
        self.hum50_power = 0.0
        self.hum60_power = 0.0
        self.ref55_power = 0.0
        self.active_grid = 0
        self.persist_count = 0
        self.locked = False
        self.confidence = 0.0

    def process_block(self, block: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        x = np.asarray(block, dtype=np.float64)
        n = len(x)
        if n == 0:
            return block.astype(np.float32), {"active_grid": 0.0, "confidence": 0.0}

        t = (self.sample_idx + np.arange(n, dtype=np.float64)) / self.sr
        self.sample_idx += n

        blk_pow = float(np.mean(x * x))
        if blk_pow < 1e-13:
            return x.astype(np.float32), {
                "active_grid": float(self.active_grid),
                "confidence": float(self.confidence),
                "hum_db": -120.0,
            }

        if self.bg_energy is None:
            self.bg_energy = max(blk_pow, 1e-10)
        elif blk_pow < self.bg_energy:
            self.bg_energy = 0.80 * self.bg_energy + 0.20 * blk_pow
        else:
            self.bg_energy = 0.996 * self.bg_energy + 0.004 * blk_pow

        is_speech_like = (blk_pow > max(self.bg_energy * 3.5, 1e-6)) or (blk_pow > 4e-3)
        mu = self.mu_speech if is_speech_like else self.mu_silence

        def _eval_and_update(f0: float, wc: np.ndarray, ws: np.ndarray, do_update: bool) -> tuple[np.ndarray, float]:
            est = np.zeros(n, dtype=np.float64)
            cos_m = np.empty((len(self.harmonics), n), dtype=np.float64)
            sin_m = np.empty((len(self.harmonics), n), dtype=np.float64)
            for idx, k in enumerate(self.harmonics):
                ang = 2.0 * np.pi * (f0 * k) * t
                c = np.cos(ang)
                s = np.sin(ang)
                cos_m[idx] = c
                sin_m[idx] = s
                est += wc[idx] * c + ws[idx] * s
            if do_update and mu > 0.0:
                err = x - est
                step = mu * (n / 480.0)
                for idx in range(len(self.harmonics)):
                    gc = float(np.mean(err * cos_m[idx])) * 2.0
                    gs = float(np.mean(err * sin_m[idx])) * 2.0
                    wc[idx] = 0.9998 * wc[idx] + step * gc
                    ws[idx] = 0.9998 * ws[idx] + step * gs
            return est, float(0.5 * np.sum(wc * wc + ws * ws))

        do_upd = (not is_speech_like) and (mu > 0.0)
        est50, pow50 = _eval_and_update(50.0, self.w50_c, self.w50_s, do_upd)
        est60, pow60 = _eval_and_update(60.0, self.w60_c, self.w60_s, do_upd)
        _, pow55 = _eval_and_update(55.0, self.w55_c, self.w55_s, do_upd)

        if do_upd:
            self.hum50_power = 0.90 * self.hum50_power + 0.10 * pow50
            self.hum60_power = 0.90 * self.hum60_power + 0.10 * pow60
            self.ref55_power = 0.90 * self.ref55_power + 0.10 * pow55

            dom_pow = max(self.hum50_power, self.hum60_power)
            other_pow = max(min(self.hum50_power, self.hum60_power), self.ref55_power)
            grid_sep_db = 10.0 * np.log10((dom_pow + 1e-12) / (other_pow + 1e-12))

            thresh = self.track_thresh_db if self.locked else self.acquire_thresh_db
            if grid_sep_db > thresh and dom_pow > 1e-9:
                cand_grid = 50 if self.hum50_power >= self.hum60_power else 60
                if self.active_grid in (0, cand_grid):
                    self.active_grid = cand_grid
                    self.persist_count += 1
                    if self.persist_count >= self.min_persist_frames:
                        self.locked = True
                else:
                    self.persist_count = max(0, self.persist_count - 2)
            else:
                self.persist_count = max(0, self.persist_count - 1)
                if self.persist_count == 0:
                    self.locked = False

            target_conf = float(np.clip((grid_sep_db - self.track_thresh_db) / 4.0, 0.0, 1.0)) if self.locked else 0.0
            self.confidence = 0.80 * self.confidence + 0.20 * target_conf
        else:
            dom_pow = max(self.hum50_power, self.hum60_power)

        if self.locked and self.active_grid == 50 and self.confidence > 0.01:
            y = x - self.confidence * est50
        elif self.locked and self.active_grid == 60 and self.confidence > 0.01:
            y = x - self.confidence * est60
        else:
            y = x

        return y.astype(np.float32), {
            "active_grid": float(self.active_grid),
            "confidence": float(self.confidence),
            "hum_db": float(10.0 * np.log10(dom_pow + 1e-12)),
        }


class StartupDCGuard:
    """Narrowly scoped causal USB-ADC startup near-DC transient guard."""

    def __init__(
        self,
        n_fft: int = 960,
        dc_ratio_thresh: float = 0.55,
        rms_thresh_dbfs: float = -40.0,
        inspect_frames: int = 5,
        suppress_frames: int = 30,
    ) -> None:
        self.parseval_denom = float(n_fft) * float(n_fft // 2)
        self.dc_ratio_thresh = dc_ratio_thresh
        self.rms_thresh_dbfs = rms_thresh_dbfs
        self.inspect_frames = inspect_frames
        self.suppress_frames = suppress_frames
        self.reset()

    def reset(self) -> None:
        self.saw_initial_zero = False
        self.started_nonzero = False
        self.nonzero_frames_seen = 0
        self.triggered = False
        self.suppress_remaining = 0

    def process_spectrum(self, spec_re: np.ndarray, spec_im: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
        mag2 = spec_re.astype(np.float64) ** 2 + spec_im.astype(np.float64) ** 2
        total_parseval = 2.0 * float(np.sum(mag2)) - float(mag2[0]) - float(mag2[-1])

        if not self.started_nonzero:
            if total_parseval == 0.0:
                self.saw_initial_zero = True
                return spec_re, spec_im, False
            self.started_nonzero = True

        if not self.saw_initial_zero:
            return spec_re, spec_im, False

        reset_neural = False
        dc_ratio = float(mag2[0]) / (total_parseval + 1e-12)
        rms_dbfs = 10.0 * np.log10(total_parseval / self.parseval_denom + 1e-12)

        if not self.triggered and self.nonzero_frames_seen < self.inspect_frames:
            self.nonzero_frames_seen += 1
            if dc_ratio > self.dc_ratio_thresh and rms_dbfs > self.rms_thresh_dbfs:
                self.triggered = True
                self.suppress_remaining = self.suppress_frames
                reset_neural = True

        if self.suppress_remaining > 0:
            self.suppress_remaining -= 1
            att = 1.0 - float(np.clip((dc_ratio - self.dc_ratio_thresh) / 0.10, 0.0, 1.0))
            out_re = spec_re.copy()
            out_im = spec_im.copy()
            out_re[0] *= att
            out_im[0] *= att
            return out_re, out_im, reset_neural

        return spec_re, spec_im, reset_neural


class StreamingWolaNumpy:
    """Exact 960/480 sqrt-Hann 50% overlap-add matching PyTorch StreamingWOLA."""

    def __init__(self, n_fft: int = 960, hop_length: int = 480) -> None:
        self.n_fft = n_fft
        self.hop_length = hop_length
        # Periodic Hann window matching torch.hann_window(n_fft, periodic=True).sqrt()
        n = np.arange(n_fft, dtype=np.float64)
        self.win = np.sqrt(0.5 - 0.5 * np.cos(2.0 * np.pi * n / float(n_fft))).astype(np.float32)
        self.reset()

    def reset(self) -> None:
        self.in_prev = np.zeros(self.hop_length, dtype=np.float32)
        self.ola_tail = np.zeros(self.hop_length, dtype=np.float32)

    def analyze_hop(self, hop: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        frame = np.concatenate([self.in_prev, hop], axis=0)
        self.in_prev = hop.copy()
        spec = np.fft.rfft(frame * self.win, n=self.n_fft)
        return spec.real.astype(np.float32), spec.imag.astype(np.float32)

    def synthesize_hop(self, re: np.ndarray, im: np.ndarray) -> np.ndarray:
        frame = np.fft.irfft(re.astype(np.float64) + 1j * im.astype(np.float64), n=self.n_fft).astype(np.float32)
        frame *= self.win
        out = self.ola_tail + frame[: self.hop_length]
        self.ola_tail = frame[self.hop_length :].copy()
        return out


class PureVoxStreamingEngine:
    """Pure NumPy + ONNX Runtime 48 kHz real-time speech enhancer & primary voice isolator."""

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        sr: int = 48000,
        n_fft: int = 960,
        hop_length: int = 480,
        use_hum_tracker: bool = True,
        use_startup_dc_guard: bool = True,
        spk_emb: np.ndarray | None = None,
        spk_valid: float | None = None,
        ort_threads: int = 1,
    ) -> None:
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.hum = CausalHumTracker(sr=sr) if use_hum_tracker else None
        self.wola = StreamingWolaNumpy(n_fft=n_fft, hop_length=hop_length)
        self.dc_guard = StartupDCGuard(n_fft=n_fft) if use_startup_dc_guard else None

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = ort_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

        self.state_names: list[str] = []
        self.state_shapes: list[tuple[int, ...]] = []
        self.has_spk = False
        for inp in self.sess.get_inputs():
            if inp.name in ("spec_re", "spec_im"):
                continue
            if inp.name in ("spk_emb", "spk_valid"):
                self.has_spk = True
                continue
            self.state_names.append(inp.name)
            self.state_shapes.append(tuple(int(d) for d in inp.shape))

        self.lookahead_frames = 1 if len(self.state_names) >= 16 else 0
        self.spk_emb: np.ndarray | None = None
        self.spk_valid = 0.0
        self.set_speaker(spk_emb, spk_valid)
        self.reset()

    def set_speaker(self, spk_emb: np.ndarray | None, spk_valid: float | None = None) -> None:
        if spk_emb is None:
            self.spk_emb = None
            self.spk_valid = 0.0 if spk_valid is None else float(spk_valid)
            return
        arr = np.asarray(spk_emb, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        norm = float(np.linalg.norm(arr))
        if norm > 1e-8:
            arr = arr / norm
        self.spk_emb = arr.astype(np.float32, copy=True)
        self.spk_valid = 1.0 if spk_valid is None else float(spk_valid)

    def reset(self) -> None:
        if self.hum is not None:
            self.hum.reset()
        self.wola.reset()
        if self.dc_guard is not None:
            self.dc_guard.reset()
        self._reset_neural_state()

    def _reset_neural_state(self) -> None:
        self.states = [np.zeros(sh, dtype=np.float32) for sh in self.state_shapes]

    def process_hop(self, hop_pcm: np.ndarray) -> tuple[np.ndarray, float]:
        x = np.asarray(hop_pcm, dtype=np.float32)
        if self.hum is not None:
            x, _ = self.hum.process_block(x)
        re_np, im_np = self.wola.analyze_hop(x)
        if self.dc_guard is not None:
            re_np, im_np, should_reset = self.dc_guard.process_spectrum(re_np, im_np)
            if should_reset:
                self._reset_neural_state()

        feed = {"spec_re": re_np[None, :], "spec_im": im_np[None, :]}
        if self.has_spk:
            if self.spk_emb is not None and self.spk_valid > 0.0:
                feed["spk_emb"] = self.spk_emb
                feed["spk_valid"] = np.array([self.spk_valid], dtype=np.float32)
            else:
                feed["spk_emb"] = np.zeros((1, 128), dtype=np.float32)
                feed["spk_valid"] = np.array([0.0], dtype=np.float32)
        for name, arr in zip(self.state_names, self.states):
            feed[name] = arr

        out = self.sess.run(None, feed)
        self.states = out[3:]
        emitted = self.wola.synthesize_hop(out[0][0], out[1][0])
        # Transparent soft-knee limiter only above 0.98 (zero distortion below 0.98, prevents hard clipping on plosives)
        mag = np.abs(emitted)
        over = mag > 0.98
        if np.any(over):
            emitted = emitted.copy()
            emitted[over] = np.sign(emitted[over]) * (0.98 + 0.02 * np.tanh((mag[over] - 0.98) / 0.02))
        return emitted.astype(np.float32), float(out[2][0])

    def process_waveform(self, wav: np.ndarray) -> np.ndarray:
        self.reset()
        la = self.lookahead_frames
        x = np.asarray(wav, dtype=np.float32)
        orig_len = len(x)
        hop = self.hop_length
        n_hops = (orig_len + hop - 1) // hop
        pad_len = n_hops * hop - orig_len
        x_pad = np.pad(x, (0, pad_len + hop * (1 + la)))
        blocks = []
        for i in range(n_hops + 1 + la):
            blk, _ = self.process_hop(x_pad[i * hop : (i + 1) * hop])
            if la == 1 and i == 0:
                for idx in (9, 10, 11, 12, 13):
                    if idx < len(self.states):
                        self.states[idx] = np.zeros_like(self.states[idx])
                self.wola.ola_tail.fill(0.0)
                continue
            blocks.append(blk)
        full = np.concatenate(blocks, axis=0)
        return full[hop : hop + orig_len].astype(np.float32)
