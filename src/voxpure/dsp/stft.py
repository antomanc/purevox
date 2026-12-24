"""48 kHz streaming WOLA (STFT/iSTFT) and smooth overlapping ERB filterbank.

Design guarantees:
- Exact 50% overlap COLA with periodic sqrt-Hann window (win=960, hop=480 -> 20ms/10ms).
- Exact sample-level parity between offline batch STFT/iSTFT and frame-by-frame
  StreamingWOLA (1-hop = 10 ms frame emission delay, 20 ms worst-case sample latency).
- Smooth overlapping triangular ERB filterbank with exact partition of unity on
  every FFT bin (zero boxcar boundary discontinuities) and preserved low-frequency
  resolution.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def hz_to_erb(freq_hz: np.ndarray) -> np.ndarray:
    return 21.4 * np.log10(1.0 + 0.00437 * freq_hz)


def erb_to_hz(erb: np.ndarray) -> np.ndarray:
    return (10.0 ** (erb / 21.4) - 1.0) / 0.00437


def build_erb_filterbank(
    sr: int = 48000,
    n_fft: int = 960,
    n_erb: int = 48,
    min_bins_per_band: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create smooth overlapping triangular ERB analysis & synthesis matrices.

    Returns:
        fwd_fb: (n_bins, n_erb) energy-averaging analysis matrix (columns sum to 1).
        inv_fb: (n_erb, n_bins) smooth interpolation synthesis matrix (columns sum to 1,
                exact partition of unity on every single FFT bin!).
        centers_hz: (n_erb,) physical center frequency of each ERB band in Hz.
    """
    n_bins = n_fft // 2 + 1
    bin_hz = sr / n_fft
    erb_min = float(hz_to_erb(np.array([0.0]))[0])
    erb_max = float(hz_to_erb(np.array([sr / 2.0]))[0])

    # Place band centers linearly in ERB space, enforcing strictly increasing bin positions
    centers_erb = np.linspace(erb_min, erb_max, n_erb)
    centers_bin = erb_to_hz(centers_erb) / bin_hz
    centers_bin[0] = 0.0
    for i in range(1, n_erb):
        centers_bin[i] = max(centers_bin[i], centers_bin[i - 1] + min_bins_per_band)
    # Rescale if enforced spacing exceeded Nyquist
    if centers_bin[-1] > n_bins - 1:
        scale = (n_bins - 1) / centers_bin[-1]
        centers_bin = centers_bin * scale
    centers_bin[-1] = float(n_bins - 1)

    bins = np.arange(n_bins, dtype=np.float64)
    # Piecewise-linear hat (triangular) basis functions anchored at centers_bin:
    # By construction, for every bin k in [0, n_bins-1], the hats of its two
    # bracketing centers sum identically to 1.0 -> exact partition of unity!
    weights = np.zeros((n_erb, n_bins), dtype=np.float64)
    for i in range(n_erb):
        c = centers_bin[i]
        if i > 0:
            left = centers_bin[i - 1]
            mask_l = (bins >= left) & (bins <= c)
            if c > left:
                weights[i, mask_l] = (bins[mask_l] - left) / (c - left)
        else:
            weights[i, bins <= c] = 1.0

        if i < n_erb - 1:
            right = centers_bin[i + 1]
            mask_r = (bins >= c) & (bins <= right)
            if right > c:
                weights[i, mask_r] = (right - bins[mask_r]) / (right - c)
        else:
            weights[i, bins >= c] = 1.0

    # Normalize synthesis columns strictly to 1.0 (guard floating point rounding)
    col_sum = np.maximum(weights.sum(axis=0, keepdims=True), 1e-12)
    inv_fb = (weights / col_sum).astype(np.float32)  # (n_erb, n_bins)

    # Analysis matrix: normalized band power average
    row_sum = np.maximum(inv_fb.sum(axis=1, keepdims=True), 1e-12)
    fwd_fb = (inv_fb / row_sum).T.astype(np.float32)  # (n_bins, n_erb)
    centers_hz = (centers_bin * bin_hz).astype(np.float32)
    return fwd_fb, inv_fb, centers_hz


class StreamingSTFT(nn.Module):
    """Exact WOLA STFT/iSTFT supporting both batch offline and 1-hop streaming parity.

    Framing convention (strictly causal WOLA, zero future lookahead beyond current hop):
    - Input waveform x of length L is left-padded by `hop_length` (480 zeros) and
      right-padded to a multiple of `hop_length` + one trailing flush hop so every
      input sample receives full 50% sqrt-Hann COLA weight.
    - Frame t covers input samples `[t*hop - hop, t*hop + hop)` (previous 480 + current 480).
    - Emitted block t (480 samples) equals the overlap-add of previous frame's second half
      and current frame's first half -> corresponds to input samples `[t*hop - hop, t*hop)`,
      i.e., an exact deterministic 1-hop (480-sample = 10 ms) pipeline delay, and
      20 ms worst-case acquisition+window latency for the first sample of a hop.
    """

    def __init__(self, n_fft: int = 960, hop_length: int = 480) -> None:
        super().__init__()
        assert n_fft == 2 * hop_length, "StreamingSTFT assumes 50% overlap (n_fft == 2 * hop)"
        self.n_fft = n_fft
        self.hop_length = hop_length
        win = torch.hann_window(n_fft, periodic=True).sqrt()
        self.register_buffer("window", win)

    def stft(self, x: torch.Tensor) -> torch.Tensor:
        """Offline batch WOLA analysis matching StreamingWOLA frame-for-frame.

        Args:
            x: (B, L) real float32 waveform.
        Returns:
            spec: complex (B, F=481, T_frames) where T_frames = ceil(L / hop) + 1.
        """
        hop = self.hop_length
        orig_len = x.shape[-1]
        n_hops = (orig_len + hop - 1) // hop
        pad_right = n_hops * hop - orig_len + hop  # pad to hop multiple + 1 flush hop
        x_pad = F.pad(x, (hop, pad_right))
        # Unfold into overlapping 960-sample frames with stride 480 -> (B, T_frames, 960)
        frames = x_pad.unfold(dimension=-1, size=self.n_fft, step=hop)
        windowed = frames * self.window
        spec = torch.fft.rfft(windowed, n=self.n_fft, dim=-1)  # (B, T_frames, F)
        return spec.transpose(1, 2).contiguous()  # (B, F, T_frames)

    def istft(self, spec: torch.Tensor, length: int | None = None) -> torch.Tensor:
        """Offline batch WOLA synthesis matching StreamingWOLA frame-for-frame.

        Args:
            spec: complex (B, F=481, T_frames).
            length: original waveform length L to trim to (after stripping the 1-hop delay).
        Returns:
            wav: (B, L) real float32 waveform (aligned with input x).
        """
        hop = self.hop_length
        frames = torch.fft.irfft(spec.transpose(1, 2), n=self.n_fft, dim=-1)  # (B, T, 960)
        frames = frames * self.window

        b, t_frames, _ = frames.shape
        out_len = (t_frames + 1) * hop
        out = frames.new_zeros(b, out_len)
        # Overlap-add first half and second half cleanly (vectorized, differentiable)
        first_half = frames[:, :, :hop].reshape(b, t_frames * hop)
        second_half = frames[:, :, hop:].reshape(b, t_frames * hop)
        out[:, : t_frames * hop] = out[:, : t_frames * hop] + first_half
        out[:, hop : (t_frames + 1) * hop] = out[:, hop : (t_frames + 1) * hop] + second_half

        # Strip the initial `hop` zero-pad (1-hop WOLA delay)
        aligned = out[:, hop:]
        if length is not None:
            aligned = aligned[:, :length]
        return aligned


class StreamingWOLA:
    """Zero-allocation-style frame-by-frame WOLA processor (480-sample hops)."""

    def __init__(self, n_fft: int = 960, hop_length: int = 480, device: str = "cpu") -> None:
        assert n_fft == 2 * hop_length
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.device = torch.device(device)
        self.window = torch.hann_window(n_fft, periodic=True, device=self.device).sqrt()
        self.reset()

    def reset(self) -> None:
        self.in_prev = torch.zeros(self.hop_length, device=self.device, dtype=torch.float32)
        self.ola_tail = torch.zeros(self.hop_length, device=self.device, dtype=torch.float32)
        self.frame_idx = 0

    def analyze_hop(self, hop_pcm: torch.Tensor) -> torch.Tensor:
        """hop_pcm: (480,) -> complex spectrum (481,)."""
        frame = torch.cat([self.in_prev, hop_pcm], dim=0)
        self.in_prev = hop_pcm.clone()
        spec = torch.fft.rfft(frame * self.window, n=self.n_fft)
        return spec

    def synthesize_hop(self, spec: torch.Tensor) -> torch.Tensor:
        """spec: complex (481,) -> emitted 480-sample PCM block (delayed by 1 hop)."""
        time_frame = torch.fft.irfft(spec, n=self.n_fft) * self.window
        emitted = self.ola_tail + time_frame[: self.hop_length]
        self.ola_tail = time_frame[self.hop_length :].clone()
        self.frame_idx += 1
        return emitted
