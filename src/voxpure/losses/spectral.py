"""P0/P1 Composite Loss for VoxPureNet v3.1 (Astra 6.3 High B2/C breakthrough spec).

Upgrades:
- Direct pre-bypass complex low-band DF supervision (`L_df`):
  C(z) = z / (|z| + 1e-5)^0.7, weighted 3.0x on 0-500 Hz (bins 0-9), 1.5x on 500-2000 Hz
  (bins 10-39), 1.0x on 2-6 kHz (bins 40-119), directly targeting the +6.6 dB sub-250 Hz gap!
- Excludes digital-zero frames from clean_bce (eliminates leading-zero shortcut!).
- 3x foreground-negative VAD weight on first 300 ms of target-absent scenes (kills startup leaks!).
- Unity regularization on clean DF real gain + zero regularization on DF imag/past taps.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from voxpure.dsp.stft import StreamingSTFT, build_erb_filterbank


class VoxPureCompositeLoss(nn.Module):
    def __init__(
        self,
        sr: int = 48000,
        fft_sizes: tuple[int, ...] = (480, 960, 1920),
        hop_sizes: tuple[int, ...] = (240, 480, 960),
        n_df_bins: int = 120,
        compress: float = 0.3,
        under_weight: float = 2.0,
        over_weight: float = 1.0,
        spec_weight: float = 3.0,
        cplx_weight: float = 3.0,
        df_cplx_weight: float = 4.0,
        wav_l1_weight: float = 2.0,
        sisdr_weight: float = 0.12,
        silence_weight: float = 0.35,
        bg_prefix_weight: float = 0.0,
        clean_id_weight: float = 0.15,
        clean_sdr_weight: float = 0.03,
        onset_weight: float = 0.15,
        erb_irm_weight: float = 0.50,
        vad_weight: float = 0.20,
        vad_int_weight: float = 0.15,
        clean_bce_weight: float = 0.35,
        df_clean_reg_weight: float = 0.01,
    ) -> None:
        super().__init__()
        self.sr = sr
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.n_df_bins = n_df_bins
        self.compress = compress
        self.under_weight = under_weight
        self.over_weight = over_weight
        self.spec_weight = spec_weight
        self.cplx_weight = cplx_weight
        self.df_cplx_weight = df_cplx_weight
        self.wav_l1_weight = wav_l1_weight
        self.sisdr_weight = sisdr_weight
        self.silence_weight = silence_weight
        self.bg_prefix_weight = bg_prefix_weight
        self.clean_id_weight = clean_id_weight
        self.clean_sdr_weight = clean_sdr_weight
        self.onset_weight = onset_weight
        self.erb_irm_weight = erb_irm_weight
        self.vad_weight = vad_weight
        self.vad_int_weight = vad_int_weight
        self.clean_bce_weight = clean_bce_weight
        self.df_clean_reg_weight = df_clean_reg_weight

        self.ref_stft = StreamingSTFT(n_fft=960, hop_length=480)
        fwd_erb, _, erb_hz = build_erb_filterbank(sr=sr, n_fft=960, n_erb=48)
        self.register_buffer("erb_fwd", torch.from_numpy(fwd_erb))
        self.register_buffer("erb_hz", torch.from_numpy(erb_hz))

        # Frequency weights for direct low-band DF supervision (bins 0..119 = 0..6000 Hz)
        df_w = torch.ones(n_df_bins, dtype=torch.float32)
        df_w[:10] = 3.0  # 0..500 Hz (massive fundamental + rumble headroom!)
        df_w[10:40] = 1.5  # 500..2000 Hz (formants & low harmonics)
        self.register_buffer("df_bin_weights", df_w)
        self.register_buffer("df_bin_hz", torch.arange(n_df_bins, dtype=torch.float32) * (sr / 960.0))

        for n_fft in fft_sizes:
            self.register_buffer(f"win_{n_fft}", torch.hann_window(n_fft, periodic=True))
            freqs = torch.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
            self.register_buffer(f"freqs_{n_fft}", freqs)

    def _mr_asymmetric_spectral_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        max_valid_hz: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        eps = 1e-7
        mag_total = pred.new_tensor(0.0)
        cplx_total = pred.new_tensor(0.0)

        for n_fft, hop in zip(self.fft_sizes, self.hop_sizes):
            win = getattr(self, f"win_{n_fft}")
            freqs = getattr(self, f"freqs_{n_fft}")
            bw_mask = (freqs.unsqueeze(0) <= max_valid_hz.unsqueeze(1)).float().unsqueeze(-1)

            p_spec = torch.stft(pred, n_fft, hop_length=hop, window=win, return_complex=True)
            t_spec = torch.stft(target, n_fft, hop_length=hop, window=win, return_complex=True)

            p_mag = torch.sqrt(p_spec.real.pow(2) + p_spec.imag.pow(2) + eps * eps)
            t_mag = torch.sqrt(t_spec.real.pow(2) + t_spec.imag.pow(2) + eps * eps)

            p_c = p_mag.pow(self.compress)
            t_c = t_mag.pow(self.compress)

            diff = t_c - p_c
            under = F.relu(diff).pow(2)
            over = F.relu(-diff).pow(2)
            is_speech_bin = (t_mag > 1e-4).float()
            w_u = is_speech_bin * self.under_weight + (1.0 - is_speech_bin) * 1.0
            w_o = is_speech_bin * self.over_weight + (1.0 - is_speech_bin) * 1.3
            t_frames = float(p_spec.shape[-1])
            asym = (w_u * under + w_o * over) * bw_mask
            mag_total = mag_total + asym.sum() / (bw_mask.sum() * t_frames).clamp_min(1.0)

            cplx_bw = (
                (
                    freqs.unsqueeze(0)
                    <= torch.minimum(
                        max_valid_hz, max_valid_hz.new_full(max_valid_hz.shape, 8000.0)
                    ).unsqueeze(1)
                )
                .float()
                .unsqueeze(-1)
            )
            p_re = (p_spec.real / p_mag) * p_c
            p_im = (p_spec.imag / p_mag) * p_c
            t_re = (t_spec.real / t_mag) * t_c
            t_im = (t_spec.imag / t_mag) * t_c
            cplx_err = ((p_re - t_re).pow(2) + (p_im - t_im).pow(2)) * cplx_bw
            cplx_total = cplx_total + cplx_err.sum() / (cplx_bw.sum() * t_frames).clamp_min(1.0)

        n = float(len(self.fft_sizes))
        return mag_total / n, cplx_total / n

    def _direct_df_complex_loss(
        self,
        low_spec: torch.Tensor,
        target_wav: torch.Tensor,
        target_present: torch.Tensor,
        is_clean_pass: torch.Tensor,
        max_valid_hz: torch.Tensor,
    ) -> torch.Tensor:
        """Direct complex compressed loss on pre-bypass DF output (bins 0..119 = 0..6 kHz)."""
        elig = target_present & (~is_clean_pass) & (target_wav.pow(2).mean(dim=-1) > 1e-7)
        if not elig.any():
            return target_wav.new_tensor(0.0)

        y_low = low_spec[elig].to(torch.complex64)
        with torch.no_grad():
            s_full = self.ref_stft.stft(target_wav[elig])
            s_low = s_full[:, : self.n_df_bins, :].to(torch.complex64)

        t_min = min(y_low.shape[-1], s_low.shape[-1])
        y_low = y_low[:, :, :t_min]
        s_low = s_low[:, :, :t_min]

        # C(z) = z / (|z| + 1e-5)^0.7  (compressed complex magnitude^0.3 * unit_phase)
        y_scale = (torch.sqrt(y_low.real.pow(2) + y_low.imag.pow(2) + 1e-12) + 1e-5).pow(0.7)
        s_scale = (torch.sqrt(s_low.real.pow(2) + s_low.imag.pow(2) + 1e-12) + 1e-5).pow(0.7)
        err_sq = (y_low.real / y_scale - s_low.real / s_scale).pow(2) + (
            y_low.imag / y_scale - s_low.imag / s_scale
        ).pow(2)

        bw = (self.df_bin_hz.unsqueeze(0) <= max_valid_hz[elig].unsqueeze(1)).float()  # (Be, F)
        w = (bw * self.df_bin_weights.unsqueeze(0)).unsqueeze(-1)  # (Be, F, 1)
        return (err_sq * w).sum() / (w.sum() * float(t_min)).clamp_min(1.0)

    @staticmethod
    def _compute_sisdr_vec(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
        p = pred - pred.mean(dim=-1, keepdim=True)
        t = target - target.mean(dim=-1, keepdim=True)
        alpha = (p * t).sum(dim=-1, keepdim=True) / (t.pow(2).sum(dim=-1, keepdim=True) + eps)
        proj = alpha * t
        noise = p - proj
        return 10.0 * torch.log10(
            (proj.pow(2).sum(dim=-1) + eps) / (noise.pow(2).sum(dim=-1) + eps)
        )

    def _active_sisdr_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        target_present: torch.Tensor,
        is_clean_pass: torch.Tensor,
    ) -> torch.Tensor:
        active = target_present & (~is_clean_pass) & (target.pow(2).mean(dim=-1) > 1e-7)
        if not active.any():
            return pred.new_tensor(0.0)
        sdr = self._compute_sisdr_vec(pred[active], target[active])
        return (25.0 - sdr.clamp(-20.0, 25.0)).mean()

    def _clean_identity_and_sdr_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        target_present: torch.Tensor,
        is_clean_pass: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        clean = is_clean_pass & target_present & (target.pow(2).mean(dim=-1) > 1e-7)
        if not clean.any():
            z = pred.new_tensor(0.0)
            return z, z
        p, t = pred[clean], target[clean]
        rel_mse = (p - t).pow(2).mean(dim=-1) / (t.pow(2).mean(dim=-1) + 1e-8)
        clean_id = torch.log1p(1000.0 * rel_mse).mean()
        sdr = self._compute_sisdr_vec(p, t)
        clean_sdr_hinge = F.relu(32.0 - sdr).mean()
        return clean_id, clean_sdr_hinge

    def _onset_protection_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        target_present: torch.Tensor,
    ) -> torch.Tensor:
        active_utts = target_present & (target.pow(2).mean(dim=-1) > 1e-7)
        if not active_utts.any():
            return pred.new_tensor(0.0)
        p, t = pred[active_utts], target[active_utts]
        n_init = min(int(0.30 * self.sr), t.shape[-1])
        t_init_e = t[:, :n_init].pow(2).mean(dim=-1)
        has_init = t_init_e > 1e-6
        losses = []
        if has_init.any():
            rel_init = (p[has_init, :n_init] - t[has_init, :n_init]).pow(2).mean(dim=-1) / (
                t_init_e[has_init] + 1e-8
            )
            losses.append(torch.log1p(200.0 * rel_init).mean())

        win = int(0.10 * self.sr)
        n_w = t.shape[-1] // win
        if n_w >= 2:
            t_w = t[:, : n_w * win].view(t.shape[0], n_w, win)
            p_w = p[:, : n_w * win].view(p.shape[0], n_w, win)
            e_w = t_w.pow(2).mean(dim=-1)
            prev_quiet = F.pad(e_w[:, :-1] < 1e-6, (1, 0), value=True)
            is_attack = prev_quiet & (e_w > 1e-5)
            if is_attack.any():
                rel_att = (p_w - t_w).pow(2).mean(dim=-1)[is_attack] / (e_w[is_attack] + 1e-8)
                losses.append(torch.log1p(200.0 * rel_att).mean())

        return sum(losses) / len(losses) if losses else pred.new_tensor(0.0)

    def _erb_irm_loss(
        self,
        erb_mask: torch.Tensor,
        mix_wav: torch.Tensor,
        target_wav: torch.Tensor,
        target_present: torch.Tensor,
        is_clean_pass: torch.Tensor,
        max_valid_hz: torch.Tensor,
    ) -> torch.Tensor:
        with torch.no_grad():
            s_spec = self.ref_stft.stft(target_wav)
            n_spec = self.ref_stft.stft(mix_wav - target_wav)
            s_pow = s_spec.real.pow(2) + s_spec.imag.pow(2)
            n_pow = n_spec.real.pow(2) + n_spec.imag.pow(2)
            ps = torch.matmul(s_pow.transpose(1, 2), self.erb_fwd).transpose(1, 2)
            pn = torch.matmul(n_pow.transpose(1, 2), self.erb_fwd).transpose(1, 2)
            ideal = torch.sqrt(ps / (ps + pn + 1e-8)).clamp(0.0, 1.0)
            clean_m = (is_clean_pass & target_present).view(-1, 1, 1)
            absent_m = (~target_present).view(-1, 1, 1)
            ideal = torch.where(clean_m, torch.ones_like(ideal), ideal)
            ideal = torch.where(absent_m, torch.zeros_like(ideal), ideal)
            w_eng = torch.log1p((ps + pn) * 100.0) + 0.1
            bw_erb = (self.erb_hz.unsqueeze(0) <= max_valid_hz.unsqueeze(1)).float().unsqueeze(-1)
            weight = w_eng * bw_erb

        t_min = min(erb_mask.shape[-1], ideal.shape[-1])
        err = F.smooth_l1_loss(erb_mask[:, :, :t_min], ideal[:, :, :t_min], beta=0.05, reduction="none")
        w = weight[:, :, :t_min]
        return (err * w).sum() / w.sum().clamp_min(1.0)

    @staticmethod
    def _target_absent_loss(pred: torch.Tensor, target_present: torch.Tensor) -> torch.Tensor:
        absent = ~target_present
        if not absent.any():
            return pred.new_tensor(0.0)
        p = pred[absent]
        mse = p.pow(2).mean(dim=-1)
        log_e = torch.log1p(mse * 1e6) * 0.1
        peak = p.abs().amax(dim=-1)
        return (mse * 10.0 + log_e + peak * 0.25).mean()

    def _bg_prefix_silence_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mix_wav: torch.Tensor | None,
        target_present: torch.Tensor,
        is_clean_pass: torch.Tensor,
    ) -> torch.Tensor:
        """Supervise background-only 100 ms windows inside mixed speech clips!"""
        if mix_wav is None or self.bg_prefix_weight <= 0.0:
            return pred.new_tensor(0.0)
        elig = target_present & (~is_clean_pass)
        if not elig.any():
            return pred.new_tensor(0.0)
        win = int(0.10 * self.sr)
        n_w = target.shape[-1] // win
        if n_w < 1:
            return pred.new_tensor(0.0)
        p_w = pred[elig, : n_w * win].view(-1, n_w, win)
        t_w = target[elig, : n_w * win].view(-1, n_w, win)
        m_w = mix_wav[elig, : n_w * win].float().view(-1, n_w, win)

        t_pow = t_w.pow(2).mean(dim=-1)
        m_pow = m_w.pow(2).mean(dim=-1)
        bg_only = (t_pow < 1e-10) & (m_pow > 1e-6)
        if not bg_only.any():
            return pred.new_tensor(0.0)
        p_sel = p_w[bg_only]
        mse = p_sel.pow(2).mean(dim=-1)
        log_e = torch.log1p(mse * 1e6) * 0.1
        peak = p_sel.abs().amax(dim=-1)
        return (mse * 10.0 + log_e + peak * 0.25).mean()

    def _parseval_frame_power(self, wav: torch.Tensor, n_frames: int) -> torch.Tensor:
        hop = self.ref_stft.hop_length
        n_fft = self.ref_stft.n_fft
        orig_len = wav.shape[-1]
        n_hops = (orig_len + hop - 1) // hop
        pad_right = n_hops * hop - orig_len + hop
        x_pad = F.pad(wav, (hop, pad_right))
        frames = x_pad.unfold(dimension=-1, size=n_fft, step=hop)
        win_sq = self.ref_stft.window.pow(2)
        return ((frames.pow(2) * win_sq).sum(dim=-1) / win_sq.sum())[:, :n_frames]

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        target_wav: torch.Tensor,
        mix_wav: torch.Tensor | None = None,
        target_present: torch.Tensor | None = None,
        is_clean_pass: torch.Tensor | None = None,
        max_valid_hz: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        pred = outputs["wav"].float()
        tgt = target_wav.float()
        b = pred.shape[0]

        if target_present is None:
            target_present = tgt.pow(2).mean(dim=-1) > 1e-9
        if is_clean_pass is None:
            is_clean_pass = torch.zeros(b, dtype=torch.bool, device=pred.device)
        if max_valid_hz is None:
            max_valid_hz = torch.full((b,), self.sr / 2.0, device=pred.device)
        else:
            max_valid_hz = max_valid_hz.float()

        mag_loss, cplx_loss = self._mr_asymmetric_spectral_loss(pred, tgt, max_valid_hz)
        wav_l1 = F.l1_loss(pred, tgt)
        sisdr_loss = self._active_sisdr_loss(pred, tgt, target_present, is_clean_pass)
        sil_loss = self._target_absent_loss(pred, target_present)
        bg_prefix_loss = self._bg_prefix_silence_loss(pred, tgt, mix_wav, target_present, is_clean_pass)
        clean_id, clean_sdr = self._clean_identity_and_sdr_loss(pred, tgt, target_present, is_clean_pass)
        onset_loss = self._onset_protection_loss(pred, tgt, target_present)

        # Direct pre-bypass complex DF loss (bins 0..119 = 0..6 kHz, 3x weighted 0..500 Hz!)
        if "low_spec" in outputs and self.df_cplx_weight > 0:
            df_cplx = self._direct_df_complex_loss(
                outputs["low_spec"], tgt, target_present, is_clean_pass, max_valid_hz
            )
        else:
            df_cplx = pred.new_tensor(0.0)

        if mix_wav is not None and "erb_mask" in outputs:
            erb_irm = self._erb_irm_loss(
                outputs["erb_mask"].float(),
                mix_wav.float(),
                tgt,
                target_present,
                is_clean_pass,
                max_valid_hz,
            )
        else:
            erb_irm = pred.new_tensor(0.0)

        # Parseval-calibrated foreground VAD BCE (+ 3x startup negative weight on target-absent!)
        vad_logits = outputs["vad_fg_logits"].float()
        n_f = vad_logits.shape[1]
        tgt_pow = self._parseval_frame_power(tgt, n_f)
        vad_tgt = (tgt_pow > 6.3e-6).float()
        vad_bce = F.binary_cross_entropy_with_logits(vad_logits, vad_tgt, reduction="none")
        vad_w = torch.ones_like(vad_bce)
        # First 300 ms (30 frames) of genuine non-silent target-absent clips get 3x weight
        if mix_wav is not None:
            mix_pow = self._parseval_frame_power(mix_wav.float(), n_f)
            is_nz_frame = mix_pow > 1e-11
            absent_nz = (~target_present).unsqueeze(1) & is_nz_frame
            vad_w[:, : min(30, n_f)] = torch.where(
                absent_nz[:, : min(30, n_f)],
                torch.full_like(vad_w[:, : min(30, n_f)], 3.0),
                vad_w[:, : min(30, n_f)],
            )
        else:
            is_nz_frame = torch.ones((b, n_f), dtype=torch.bool, device=pred.device)
        vad_loss = (vad_bce * vad_w).sum() / vad_w.sum().clamp_min(1.0)

        # Parseval-calibrated interference activity BCE
        if mix_wav is not None and "vad_int_logits" in outputs:
            vad_int_logits = outputs["vad_int_logits"].float()
            interf_pow = self._parseval_frame_power(mix_wav.float() - tgt, vad_int_logits.shape[1])
            vad_int_tgt = (interf_pow > 6.3e-6).float()
            vad_int_loss = F.binary_cross_entropy_with_logits(vad_int_logits, vad_int_tgt)
        else:
            vad_int_loss = pred.new_tensor(0.0)

        # Clean-confidence conditional bypass BCE (EXCLUDING digital-zero frames -> kills startup shortcut!)
        if "clean_logits" in outputs:
            clean_logits = outputs["clean_logits"].float()
            is_pos = (is_clean_pass & target_present).float().unsqueeze(1).expand_as(clean_logits)
            bce_raw = F.binary_cross_entropy_with_logits(clean_logits, is_pos, reduction="none")
            w_neg = torch.where(is_pos > 0.5, torch.ones_like(bce_raw), torch.full_like(bce_raw, 2.0))
            valid_f = is_nz_frame[:, : clean_logits.shape[1]].float()
            w_cln = w_neg * valid_f
            clean_bce = (bce_raw * w_cln).sum() / w_cln.sum().clamp_min(1.0)
        else:
            clean_bce = pred.new_tensor(0.0)

        # Regularize DF toward unity (g_re -> 1, imag/past -> 0) on genuine clean examples
        clean_m = is_clean_pass & target_present
        if "df_g_re" in outputs and clean_m.any():
            df_reg = (outputs["df_g_re"][clean_m].float() - 1.0).pow(2).mean()
            if "df_other" in outputs:
                df_reg = df_reg + outputs["df_other"][clean_m].float().pow(2).mean()
        else:
            df_reg = pred.new_tensor(0.0)

        total = (
            self.spec_weight * mag_loss
            + self.cplx_weight * cplx_loss
            + self.df_cplx_weight * df_cplx
            + self.wav_l1_weight * wav_l1
            + self.sisdr_weight * sisdr_loss
            + self.silence_weight * sil_loss
            + self.bg_prefix_weight * bg_prefix_loss
            + self.clean_id_weight * clean_id
            + self.clean_sdr_weight * clean_sdr
            + self.onset_weight * onset_loss
            + self.erb_irm_weight * erb_irm
            + self.vad_weight * vad_loss
            + self.vad_int_weight * vad_int_loss
            + self.clean_bce_weight * clean_bce
            + self.df_clean_reg_weight * df_reg
        )
        return {
            "total": total,
            "mag": mag_loss,
            "cplx": cplx_loss,
            "df_cplx": df_cplx,
            "wav_l1": wav_l1,
            "sisdr": sisdr_loss,
            "silence": sil_loss,
            "bg_prefix": bg_prefix_loss,
            "clean_id": clean_id,
            "clean_sdr": clean_sdr,
            "onset": onset_loss,
            "erb_irm": erb_irm,
            "vad": vad_loss,
            "vad_int": vad_int_loss,
            "clean_bce": clean_bce,
        }
