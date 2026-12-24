"""Production real-time streaming frontend for VoxPure (48 kHz, 10 ms hop).

Combines strictly causal deterministic DSP guards with frame-by-frame neural inference
(supporting both PyTorch `VoxPureNet` and ONNX Runtime `voxpure_*_step.onnx`):
1. `CausalHumTracker` (optional): 12-harmonic 50/60 Hz adaptive LMS mains hum canceller.
2. `StreamingWOLA`: 960/480 sqrt-Hann 50% overlap-add (zero future lookahead).
3. `StartupDCGuard` (optional): narrowly scoped USB-ADC startup near-DC transient
   detector & suppressor (only armed after initial exact digital silence; zero impact
   on normal speech or steady-state phase).
4. Neural `step_frame` (PyTorch or ONNX Runtime).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from voxpure.dsp.hum_tracker import CausalHumTracker
from voxpure.dsp.stft import StreamingWOLA


class StartupDCGuard:
    """Narrowly scoped causal USB-ADC startup near-DC transient guard.

    Why this exists:
    - Consumer USB-C/3.5mm audio dongles (e.g., Apple USB-C adapter) often emit
      ~50 ms of exact digital zeros on stream open, followed by a large near-DC
      capacitor charging transient (>99% energy below 100 Hz).
    - Without this guard, an initial digital-zero prefix followed by a smooth
      low-frequency step can temporarily fool causal recurrent states.
    - Unlike a permanent causal high-pass filter (which destroys clean-pass phase
      and collapses clean SI-SDR from >50 dB to ~13 dB), this guard ONLY arms
      after initial exact digital silence, inspects the first 5 nonzero frames,
      and is completely transparent during all normal speech and steady-state audio.
    """

    def __init__(
        self,
        n_fft: int = 960,
        dc_ratio_thresh: float = 0.55,
        rms_thresh_dbfs: float = -40.0,
        inspect_frames: int = 5,
        suppress_frames: int = 30,
    ) -> None:
        self.n_fft = n_fft
        # For 50% sqrt-Hann window, sum(w^2) == n_fft / 2; Parseval denom = n_fft * (n_fft / 2)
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
        """Inspect one frame's 1D spectrum (481,) and optionally suppress startup DC bin.

        Returns:
            (mod_re, mod_im, reset_neural_state)
        """
        mag2 = spec_re.astype(np.float64) ** 2 + spec_im.astype(np.float64) ** 2
        total_parseval = 2.0 * float(np.sum(mag2)) - float(mag2[0]) - float(mag2[-1])

        if not self.started_nonzero:
            if total_parseval == 0.0:
                self.saw_initial_zero = True
                return spec_re, spec_im, False
            self.started_nonzero = True

        # If stream did not start with exact digital silence, stay completely transparent
        if not self.saw_initial_zero:
            return spec_re, spec_im, False

        reset_neural = False
        dc_ratio = float(mag2[0]) / (total_parseval + 1e-12)
        mean_sq = total_parseval / self.parseval_denom
        rms_dbfs = 10.0 * np.log10(mean_sq + 1e-12)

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


class VoxPureStreamer:
    """Unified 48 kHz causal streaming engine (PyTorch or ONNX Runtime backend)."""

    def __init__(
        self,
        *,
        model: Any | None = None,
        onnx_path: str | Path | None = None,
        sr: int = 48000,
        n_fft: int = 960,
        hop_length: int = 480,
        lookahead_frames: int | None = None,
        use_hum_tracker: bool = True,
        use_startup_dc_guard: bool = True,
        enable_df: bool = True,
        enable_bwe: bool = False,
        spk_emb: np.ndarray | torch.Tensor | None = None,
        spk_valid: float | None = None,
        device: str = "cpu",
        ort_threads: int = 1,
    ) -> None:
        if (model is None) == (onnx_path is None):
            raise ValueError("Provide exactly one of `model` (PyTorch) or `onnx_path` (ONNX).")

        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.use_hum_tracker = use_hum_tracker
        self.use_startup_dc_guard = use_startup_dc_guard
        self.enable_df = enable_df
        self.enable_bwe = enable_bwe
        self.device = torch.device(device)

        self.hum = CausalHumTracker(sr=sr) if use_hum_tracker else None
        self.wola = StreamingWOLA(n_fft=n_fft, hop_length=hop_length, device="cpu")
        self.dc_guard = StartupDCGuard(n_fft=n_fft) if use_startup_dc_guard else None

        self.model = model
        self.ort_sess = None
        self._ort_init_shapes: list[tuple[int, ...]] = []
        self._ort_state_names: list[str] = []
        self._ort_has_spk = False
        if onnx_path is not None:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = ort_threads
            opts.inter_op_num_threads = 1
            self.ort_sess = ort.InferenceSession(
                str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            for inp in self.ort_sess.get_inputs():
                if inp.name in ("spec_re", "spec_im"):
                    continue
                if inp.name in ("spk_emb", "spk_valid"):
                    self._ort_has_spk = True
                    continue
                self._ort_state_names.append(inp.name)
                self._ort_init_shapes.append(tuple(int(d) for d in inp.shape))

        if lookahead_frames is not None:
            self.lookahead_frames = int(lookahead_frames)
        elif model is not None:
            self.lookahead_frames = int(getattr(getattr(model, "cfg", None), "lookahead_frames", 0))
        else:
            # V4 stateful ONNX has 16 states when lookahead_frames=1 (states 14,15 are prev feat/spec)
            self.lookahead_frames = 1 if len(self._ort_state_names) >= 16 else 0

        self._spk_emb_np: np.ndarray | None = None
        self._spk_emb_t: torch.Tensor | None = None
        self._spk_valid_f: float = 0.0
        self.set_speaker(spk_emb, spk_valid)
        self.reset()

    def set_speaker(
        self,
        spk_emb: np.ndarray | torch.Tensor | None,
        spk_valid: float | None = None,
    ) -> None:
        """Set or clear the enrolled 128-d L2-normalized speaker embedding."""
        if spk_emb is None:
            self._spk_emb_np = None
            self._spk_emb_t = None
            self._spk_valid_f = 0.0 if spk_valid is None else float(spk_valid)
            return
        if isinstance(spk_emb, torch.Tensor):
            arr = spk_emb.detach().cpu().float().numpy()
        else:
            arr = np.asarray(spk_emb, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        self._spk_emb_np = arr.astype(np.float32, copy=True)
        self._spk_emb_t = torch.from_numpy(self._spk_emb_np).to(self.device)
        self._spk_valid_f = 1.0 if spk_valid is None else float(spk_valid)

    def reset(self) -> None:
        if self.hum is not None:
            self.hum.reset()
        self.wola.reset()
        if self.dc_guard is not None:
            self.dc_guard.reset()
        self._reset_neural_state()

    def _reset_neural_state(self) -> None:
        if self.model is not None:
            self._pt_state = self.model.init_state(batch_size=1, device=self.device)
        else:
            self._ort_state = [np.zeros(sh, dtype=np.float32) for sh in self._ort_init_shapes]

    def process_hop(self, hop_pcm: np.ndarray) -> tuple[np.ndarray, float]:
        """Process exactly 480 samples (10 ms @ 48 kHz) causally.

        Returns:
            (emitted_hop_480, vad_prob)
        """
        x = np.asarray(hop_pcm, dtype=np.float32)
        if self.hum is not None:
            x, _ = self.hum.process_block(x)

        spec = self.wola.analyze_hop(torch.from_numpy(x))
        re_np = spec.real.numpy().astype(np.float32)
        im_np = spec.imag.numpy().astype(np.float32)

        if self.dc_guard is not None:
            re_np, im_np, should_reset = self.dc_guard.process_spectrum(re_np, im_np)
            if should_reset:
                self._reset_neural_state()

        if self.model is not None:
            re_t = torch.from_numpy(re_np).unsqueeze(0).to(self.device)
            im_t = torch.from_numpy(im_np).unsqueeze(0).to(self.device)
            with torch.no_grad():
                if self._spk_emb_t is not None:
                    sv_t = torch.tensor([self._spk_valid_f], dtype=torch.float32, device=self.device)
                    o_re, o_im, vad_t, self._pt_state = self.model.step_frame(
                        re_t, im_t, self._pt_state, spk_emb=self._spk_emb_t, spk_valid=sv_t
                    )
                else:
                    o_re, o_im, vad_t, self._pt_state = self.model.step_frame(
                        re_t, im_t, self._pt_state
                    )
            out_spec = torch.complex(o_re[0].cpu(), o_im[0].cpu())
            vad = float(vad_t[0].item())
        else:
            feed = {"spec_re": re_np[None, :], "spec_im": im_np[None, :]}
            if self._ort_has_spk:
                if self._spk_emb_np is not None:
                    feed["spk_emb"] = self._spk_emb_np
                    feed["spk_valid"] = np.array([self._spk_valid_f], dtype=np.float32)
                else:
                    feed["spk_emb"] = np.zeros((1, 128), dtype=np.float32)
                    feed["spk_valid"] = np.array([0.0], dtype=np.float32)
            for name, arr in zip(self._ort_state_names, self._ort_state):
                feed[name] = arr
            ort_out = self.ort_sess.run(None, feed)
            out_spec = torch.complex(torch.from_numpy(ort_out[0][0]), torch.from_numpy(ort_out[1][0]))
            vad = float(ort_out[2][0])
            self._ort_state = ort_out[3:]

        emitted = self.wola.synthesize_hop(out_spec).numpy()
        return emitted, vad

    def process_waveform(self, wav: np.ndarray, lookahead_frames: int | None = None) -> np.ndarray:
        """Process an arbitrary-length mono 48 kHz waveform with exact WOLA + lookahead alignment."""
        self.reset()
        la = self.lookahead_frames if lookahead_frames is None else int(lookahead_frames)
        x = np.asarray(wav, dtype=np.float32)
        orig_len = len(x)
        hop = self.hop_length
        n_hops = (orig_len + hop - 1) // hop
        pad_len = n_hops * hop - orig_len
        # +1 flush hop for WOLA tail, +la extra flush hops for lookahead buffering!
        x_pad = np.pad(x, (0, pad_len + hop * (1 + la)))
        blocks = []
        for i in range(n_hops + 1 + la):
            blk, _ = self.process_hop(x_pad[i * hop : (i + 1) * hop])
            # For la=1, frame 0 primes feature/spec caches; keep GRU states clean on first output
            if la == 1 and i == 0:
                if self.model is not None and len(self._pt_state) >= 14:
                    for idx in (9, 10, 11, 12, 13):
                        self._pt_state[idx] = torch.zeros_like(self._pt_state[idx])
                elif self.ort_sess is not None and len(self._ort_state) >= 14:
                    for idx in (9, 10, 11, 12, 13):
                        self._ort_state[idx] = np.zeros_like(self._ort_state[idx])
                self.wola.ola_tail.zero_()
                continue
            blocks.append(blk)
        full = np.concatenate(blocks, axis=0)
        # Strip exact 1-hop WOLA pipeline delay to align identically with batch forward!
        return full[hop : hop + orig_len].astype(np.float32)
