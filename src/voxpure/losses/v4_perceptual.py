"""VoxPure V4 Phase 5A & 5B Perceptual Speech-Preservation Losses (Astra 6.3 High Blueprint).

Implements:
1. Phase 5A (`SpeechPreservationLoss`):
   - `L_keep`: 20 ms windowed speech envelope retention loss (Huber_3 on >2 dB under-attenuation),
     with 2x weight immediately after silence, gain drops, or impulsive impacts!
   - `L_onset`: 80 ms post-onset waveform preservation (directly fixes laugh & whisper onset cuts!).
   - `L_HF`: 6.4-12 kHz valid-bin compressed magnitude preservation.
2. Phase 5B (`WavLMPerceptualLoss`):
   - Frozen `torchaudio.pipelines.WAVLM_BASE_PLUS` convolution-dominant feature loss (FINALLY style):
     `0.60 * D_conv + 0.25 * D_layer1 + 0.15 * D_layer3` in strict FP32 with differentiable
     anti-aliased 48 -> 16 kHz resampling (`sinc_interp_hann`, width=32, rolloff=0.947).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio


class SpeechPreservationLoss(nn.Module):
    """Phase 5A speech-envelope retention, onset preservation & 6.4-12 kHz HF preservation."""

    def __init__(self, sr: int = 48000) -> None:
        super().__init__()
        self.sr = sr
        self.n_fft = 960
        self.hop = 480
        self.register_buffer("win", torch.hann_window(self.n_fft, periodic=True))
        freqs = torch.linspace(0.0, sr / 2.0, self.n_fft // 2 + 1)
        self.register_buffer("freqs", freqs)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mix: torch.Tensor,
        impulse: torch.Tensor | None,
        target_present: torch.Tensor,
        max_valid_hz: torch.Tensor,
        speech_active_20ms: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        pred = pred.float()
        target = target.float()
        mix = mix.float()
        b, n_samp = target.shape

        # --- 1. L_keep: 20 ms windows, 10 ms hop ---
        win_len = 960
        hop = 480
        if n_samp >= win_len and target_present.any():
            t_f = target.unfold(-1, win_len, hop)  # (B, F, 960)
            p_f = pred.unfold(-1, win_len, hop)
            m_f = mix.unfold(-1, win_len, hop)

            r_t = torch.sqrt(t_f.pow(2).mean(dim=-1) + 1e-12)
            r_p = torch.sqrt(p_f.pow(2).mean(dim=-1) + 1e-12)
            r_err = torch.sqrt((m_f - t_f).pow(2).mean(dim=-1) + 1e-12)

            # Relative target activity (or pre-gain-drop activity if passed!)
            if speech_active_20ms is not None:
                act = speech_active_20ms[:, : r_t.shape[1]].float()
            else:
                # Relative threshold: active if >= -40 dB below utterance peak AND > 1e-5 RMS
                utt_peak = r_t.amax(dim=-1, keepdim=True).clamp_min(1e-4)
                act = ((r_t > utt_peak * 0.01) & (r_t > 1e-5)).float()

            # Exclude target-absent clips AND frames where interference massively overwhelms target (< -10 dB local SIR)
            dom_ok = (r_t > 0.3 * r_err).float()
            mask = act * dom_ok * target_present.float().unsqueeze(1)

            # 2x frame weight right after silence or impacts!
            prev_quiet = F.pad((act[:, :-1] < 0.5).float(), (1, 0), value=1.0)
            after_sil = prev_quiet * act
            after_imp = torch.zeros_like(act)
            if impulse is not None:
                i_f = impulse.float().unfold(-1, win_len, hop)
                has_i = (i_f.pow(2).mean(dim=-1) > 1e-6).float().unsqueeze(1)
                after_imp = F.max_pool1d(F.pad(has_i, (8, 0)), kernel_size=9, stride=1).squeeze(1)
            w_frame = mask * (1.0 + ((after_sil + after_imp) > 0.5).float())

            # Penalize under-attenuation exceeding 2 dB cleanly with Huber_3
            atten_db = 20.0 * torch.log10((r_t + 1e-6) / (r_p + 1e-6))
            excess = F.relu(atten_db - 2.0)
            huber = F.huber_loss(excess, torch.zeros_like(excess), delta=3.0, reduction="none")
            l_keep = (w_frame * huber).sum() / (10.0 * w_frame.sum() + 1e-6)

            # --- 2. L_onset: 120 ms (12 frames) following speech onset OR sudden energy recovery! ---
            prev_rt = F.pad(r_t[:, :-1], (1, 0))
            sudden_rec = ((r_t > 3.0 * prev_rt) & (r_t > 1e-4)).float()
            onsets = (((after_sil > 0.5) | (sudden_rec > 0.5)).float()).unsqueeze(1)
            onset_120ms = (F.max_pool1d(F.pad(onsets, (11, 0)), kernel_size=12, stride=1).squeeze(1) > 0.5) & (mask > 0.5)
            if onset_120ms.any():
                rel_sq = (p_f[onset_120ms] - t_f[onset_120ms]).pow(2).mean(dim=-1) / (
                    t_f[onset_120ms].pow(2).mean(dim=-1) + 1e-8
                )
                l_onset = torch.log1p(10.0 * rel_sq).mean()
            else:
                l_onset = pred.new_tensor(0.0)
        else:
            l_keep = pred.new_tensor(0.0)
            l_onset = pred.new_tensor(0.0)

        # --- 3. L_HF: 6.4-12 kHz valid-bin compressed magnitude preservation ---
        elig = target_present & (max_valid_hz > 6800.0)
        if elig.any():
            ps = torch.stft(pred[elig], self.n_fft, hop_length=self.hop, window=self.win, return_complex=True)
            ts = torch.stft(target[elig], self.n_fft, hop_length=self.hop, window=self.win, return_complex=True)
            pm = (ps.real.pow(2) + ps.imag.pow(2) + 1e-7).pow(0.15)
            tm = (ts.real.pow(2) + ts.imag.pow(2) + 1e-7).pow(0.15)
            hf_band = (self.freqs >= 6400.0) & (self.freqs <= 12000.0)
            bw = (self.freqs.unsqueeze(0) <= max_valid_hz[elig].unsqueeze(1)) & hf_band.unsqueeze(0)
            bw_f = bw.float().unsqueeze(-1)
            diff = pm - tm
            # Slightly emphasize HF preservation against dulling (under_weight=2.0)
            w_hf = torch.where(diff < 0, 2.0, 1.0) * bw_f
            l_hf = (w_hf * diff.pow(2)).sum() / (bw_f.sum() * float(ps.shape[-1])).clamp_min(1.0)
        else:
            l_hf = pred.new_tensor(0.0)

        return {"l_keep": l_keep, "l_onset": l_onset, "l_hf": l_hf}


class WavLMPerceptualLoss(nn.Module):
    """Frozen WavLM Base+ convolution-dominant perceptual loss (strict FP32, training-only)."""

    def __init__(self, device: torch.device | str = "cpu") -> None:
        super().__init__()
        bundle = torchaudio.pipelines.WAVLM_BASE_PLUS
        self.teacher = bundle.get_model().eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.resample = torchaudio.transforms.Resample(
            orig_freq=48000,
            new_freq=16000,
            resampling_method="sinc_interp_hann",
            lowpass_filter_width=32,
            rolloff=0.947,
        )
        self.to(device)

    def train(self, mode: bool = True) -> "WavLMPerceptualLoss":
        # CRITICAL: Always keep frozen teacher in strict eval() mode!
        super().train(mode)
        self.teacher.eval()
        return self

    def _extract_feats(self, wav48: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        wav16 = self.resample(wav48.float())
        conv, lengths = self.teacher.feature_extractor(wav16, None)
        layers = self.teacher.encoder.extract_features(conv, lengths, num_layers=3)
        return conv, layers[0], layers[2]

    def forward(
        self,
        pred_48k: torch.Tensor,
        target_48k: torch.Tensor,
        target_present: torch.Tensor,
        is_clean_pass: torch.Tensor,
        max_examples: int = 8,
    ) -> torch.Tensor:
        """Compute 0.60*D_conv + 0.25*D_1 + 0.15*D_3 on active degraded examples."""
        elig = target_present & (~is_clean_pass) & (target_48k.float().pow(2).mean(dim=-1) > 1e-7)
        idx = torch.nonzero(elig, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            return pred_48k.new_tensor(0.0, dtype=torch.float32)
        if idx.numel() > max_examples:
            idx = idx[:max_examples]

        p_sel = pred_48k[idx].float()
        t_sel = target_48k[idx].float()

        with torch.amp.autocast("cuda", enabled=False):
            with torch.no_grad():
                t_conv, t_l1, t_l3 = self._extract_feats(t_sel)
                # Build active speech frame mask on WavLM's ~20 ms (320-sample @ 16k) grid
                t_16 = self.resample(t_sel)
                n_f = t_conv.shape[1]
                hop16 = max(1, t_16.shape[-1] // n_f)
                t_frames = t_16[:, : n_f * hop16].view(t_sel.shape[0], n_f, hop16)
                f_rms = torch.sqrt(t_frames.pow(2).mean(dim=-1) + 1e-12)
                utt_peak = f_rms.amax(dim=-1, keepdim=True).clamp_min(1e-4)
                act_mask = ((f_rms > utt_peak * 0.02) & (f_rms > 1e-5)).float()  # (Be, T_w)

            p_conv, p_l1, p_l3 = self._extract_feats(p_sel)

            def _norm_dist(pf: torch.Tensor, tf: torch.Tensor) -> torch.Tensor:
                # pf, tf: (Be, T_w, C)
                frame_l2 = torch.sqrt((pf - tf).pow(2).mean(dim=-1) + 1e-8)  # (Be, T_w)
                ref_scale = torch.sqrt(tf.pow(2).mean(dim=(1, 2), keepdim=False) + 1e-6).detach().unsqueeze(1)
                normed = frame_l2 / ref_scale
                return (normed * act_mask).sum() / act_mask.sum().clamp_min(1.0)

            d_conv = _norm_dist(p_conv, t_conv)
            d_1 = _norm_dist(p_l1, t_l1)
            d_3 = _norm_dist(p_l3, t_l3)
            return 0.60 * d_conv + 0.25 * d_1 + 0.15 * d_3
