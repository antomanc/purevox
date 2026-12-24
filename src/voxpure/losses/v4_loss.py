"""VoxPure V4 Composite Loss — 4-Res STFT, Direct Complex DF, Phase-Diff & Impulse-Adjacent Preservation.

Implements Astra 6.3 High's §9.1 blueprint (all computations in FP32):
- 4-resolution compressed MR-STFT (`fft = 240, 480, 960, 1920` -> adds 5 ms transient resolution!).
- Direct pre-bypass low-band DF complex supervision (`bins 0..127 = 0..6.35 kHz`, weighted 3x on 0..500 Hz).
- Phase-difference consistency (normalized complex + inter-frame + adjacent-frequency phase diffs).
- Impulse-adjacent speech preservation & transient rejection (penalizes residual click AND speech
  envelope hollowing during + 80 ms after every impulsive event!).
- Continuous local clean-confidence BCE, Parseval FG/Int/Impulse VAD BCE, target-absent & BG-prefix silence.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from voxpure.dsp.stft import StreamingSTFT
from voxpure.models.voxpure_v4 import build_highband_log_filterbank


class VoxPureV4Loss(nn.Module):
    def __init__(
        self,
        sr: int = 48000,
        fft_sizes: tuple[int, ...] = (240, 480, 960, 1920),
        hop_sizes: tuple[int, ...] = (120, 240, 480, 960),
        n_low_bins: int = 128,
        n_high_cells: int = 64,
        compress: float = 0.3,
        under_weight: float = 1.5,
        over_weight: float = 1.0,
        spec_weight: float = 2.5,
        cplx_weight: float = 3.0,
        df_cplx_weight: float = 2.0,
        phase_diff_weight: float = 0.15,
        wav_l1_weight: float = 1.0,
        sisdr_weight: float = 0.15,
        coarse_gain_weight: float = 0.25,
        clean_id_weight: float = 0.10,
        clean_sdr_weight: float = 0.03,
        onset_weight: float = 0.12,
        silence_weight: float = 0.40,
        bg_prefix_weight: float = 0.20,
        impulse_pres_weight: float = 0.35,
        vad_weight: float = 0.20,
        vad_int_weight: float = 0.15,
        impulse_bce_weight: float = 0.10,
        clean_bce_weight: float = 0.20,
    ) -> None:
        super().__init__()
        self.sr = sr
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.n_low_bins = n_low_bins
        self.n_high_cells = n_high_cells
        self.compress = compress
        self.under_weight = under_weight
        self.over_weight = over_weight
        self.spec_weight = spec_weight
        self.cplx_weight = cplx_weight
        self.df_cplx_weight = df_cplx_weight
        self.phase_diff_weight = phase_diff_weight
        self.wav_l1_weight = wav_l1_weight
        self.sisdr_weight = sisdr_weight
        self.coarse_gain_weight = coarse_gain_weight
        self.clean_id_weight = clean_id_weight
        self.clean_sdr_weight = clean_sdr_weight
        self.onset_weight = onset_weight
        self.silence_weight = silence_weight
        self.bg_prefix_weight = bg_prefix_weight
        self.impulse_pres_weight = impulse_pres_weight
        self.vad_weight = vad_weight
        self.vad_int_weight = vad_int_weight
        self.impulse_bce_weight = impulse_bce_weight
        self.clean_bce_weight = clean_bce_weight

        self.ref_stft = StreamingSTFT(n_fft=960, hop_length=480)
        hi_fwd, _, hi_centers = build_highband_log_filterbank(n_low_bins, 481, n_high_cells)
        self.register_buffer("hi_fwd", torch.from_numpy(hi_fwd))
        self.register_buffer("hi_hz", torch.from_numpy(hi_centers * (sr / 960.0)))

        # Direct low-band DF weights (0..6.35 kHz: 3x on 0..500 Hz, 1.5x on 500..2kHz)
        df_w = torch.ones(n_low_bins, dtype=torch.float32)
        df_w[:10] = 3.0
        df_w[10:40] = 1.5
        self.register_buffer("df_bin_weights", df_w)
        self.register_buffer("df_bin_hz", torch.arange(n_low_bins, dtype=torch.float32) * (sr / 960.0))

        for n_fft in fft_sizes:
            self.register_buffer(f"win_{n_fft}", torch.hann_window(n_fft, periodic=True))
            self.register_buffer(f"freqs_{n_fft}", torch.linspace(0.0, sr / 2.0, n_fft // 2 + 1))

    def _mr_stft_loss(
        self, pred: torch.Tensor, target: torch.Tensor, max_valid_hz: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        eps = 1e-7
        mag_tot = pred.new_tensor(0.0)
        cplx_tot = pred.new_tensor(0.0)
        for n_fft, hop in zip(self.fft_sizes, self.hop_sizes):
            win = getattr(self, f"win_{n_fft}")
            freqs = getattr(self, f"freqs_{n_fft}")
            bw = (freqs.unsqueeze(0) <= max_valid_hz.unsqueeze(1)).float().unsqueeze(-1)

            ps = torch.stft(pred, n_fft, hop_length=hop, window=win, return_complex=True)
            ts = torch.stft(target, n_fft, hop_length=hop, window=win, return_complex=True)
            pm = torch.sqrt(ps.real.pow(2) + ps.imag.pow(2) + eps)
            tm = torch.sqrt(ts.real.pow(2) + ts.imag.pow(2) + eps)

            pm_c = pm.pow(self.compress)
            tm_c = tm.pow(self.compress)
            diff = pm_c - tm_c
            w_asym = torch.where(diff < 0, self.under_weight, self.over_weight)
            denom = (bw.sum() * float(ps.shape[-1])).clamp_min(1.0)
            mag_tot = mag_tot + (w_asym * diff.pow(2) * bw).sum() / denom

            p_re = (ps.real / pm) * pm_c
            p_im = (ps.imag / pm) * pm_c
            t_re = (ts.real / tm) * tm_c
            t_im = (ts.imag / tm) * tm_c
            cplx_tot = cplx_tot + (((p_re - t_re).pow(2) + (p_im - t_im).pow(2)) * bw).sum() / denom

        n = float(len(self.fft_sizes))
        return mag_tot / n, cplx_tot / n

    def _direct_df_and_phase_loss(
        self,
        low_spec: torch.Tensor,
        target_wav: torch.Tensor,
        target_present: torch.Tensor,
        is_clean_pass: torch.Tensor,
        max_valid_hz: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        elig = target_present & (~is_clean_pass) & (target_wav.pow(2).mean(dim=-1) > 1e-7)
        if not elig.any():
            z = target_wav.new_tensor(0.0)
            return z, z

        with torch.no_grad():
            s_low = self.ref_stft.stft(target_wav[elig])[:, : self.n_low_bins, :].to(torch.complex64)
        y_low = low_spec[elig].to(torch.complex64)
        t_min = min(y_low.shape[-1], s_low.shape[-1])
        y_low, s_low = y_low[:, :, :t_min], s_low[:, :, :t_min]

        # Input-relative scale stabilization
        y_mag = torch.sqrt(y_low.real.pow(2) + y_low.imag.pow(2) + 1e-12)
        s_mag = torch.sqrt(s_low.real.pow(2) + s_low.imag.pow(2) + 1e-12)
        y_sc = (y_mag + 1e-4).pow(0.7)
        s_sc = (s_mag + 1e-4).pow(0.7)
        err_sq = (y_low.real / y_sc - s_low.real / s_sc).pow(2) + (y_low.imag / y_sc - s_low.imag / s_sc).pow(2)

        bw = (self.df_bin_hz.unsqueeze(0) <= max_valid_hz[elig].unsqueeze(1)).float()
        w = (bw * self.df_bin_weights.unsqueeze(0)).unsqueeze(-1)
        df_cplx = (err_sq * w).sum() / (w.sum() * float(t_min)).clamp_min(1.0)

        # Phase-difference consistency on active speech bins (target mag > 1e-3)
        act = (s_mag > 1e-3).float() * bw.unsqueeze(-1)
        yr_u = y_low.real / (y_mag + 1e-5)
        yi_u = y_low.imag / (y_mag + 1e-5)
        sr_u = s_low.real / (s_mag + 1e-5)
        si_u = s_low.imag / (s_mag + 1e-5)

        # Inter-frame phase increment: u_t * conj(u_{t-1})
        yt_re = yr_u[:, :, 1:] * yr_u[:, :, :-1] + yi_u[:, :, 1:] * yi_u[:, :, :-1]
        yt_im = yi_u[:, :, 1:] * yr_u[:, :, :-1] - yr_u[:, :, 1:] * yi_u[:, :, :-1]
        st_re = sr_u[:, :, 1:] * sr_u[:, :, :-1] + si_u[:, :, 1:] * si_u[:, :, :-1]
        st_im = si_u[:, :, 1:] * sr_u[:, :, :-1] - sr_u[:, :, 1:] * si_u[:, :, :-1]
        m_t = act[:, :, 1:] * act[:, :, :-1]
        ph_t = (((yt_re - st_re).pow(2) + (yt_im - st_im).pow(2)) * m_t).sum() / m_t.sum().clamp_min(1.0)

        # Adjacent-frequency phase increment: u_f * conj(u_{f-1})
        yf_re = yr_u[:, 1:, :] * yr_u[:, :-1, :] + yi_u[:, 1:, :] * yi_u[:, :-1, :]
        yf_im = yi_u[:, 1:, :] * yr_u[:, :-1, :] - yr_u[:, 1:, :] * yi_u[:, :-1, :]
        sf_re = sr_u[:, 1:, :] * sr_u[:, :-1, :] + si_u[:, 1:, :] * si_u[:, :-1, :]
        sf_im = si_u[:, 1:, :] * sr_u[:, :-1, :] - sr_u[:, 1:, :] * si_u[:, :-1, :]
        m_f = act[:, 1:, :] * act[:, :-1, :]
        ph_f = (((yf_re - sf_re).pow(2) + (yf_im - sf_im).pow(2)) * m_f).sum() / m_f.sum().clamp_min(1.0)

        return df_cplx, 0.5 * (ph_t + ph_f)

    def _coarse_gain_loss(
        self,
        base_g: torch.Tensor,
        hi_g64: torch.Tensor,
        mix_wav: torch.Tensor,
        target_wav: torch.Tensor,
        target_present: torch.Tensor,
        is_clean_pass: torch.Tensor,
        max_valid_hz: torch.Tensor,
    ) -> torch.Tensor:
        with torch.no_grad():
            s_spec = self.ref_stft.stft(target_wav)
            n_spec = self.ref_stft.stft(mix_wav - target_wav)
            ps = s_spec.real.pow(2) + s_spec.imag.pow(2)
            pn = n_spec.real.pow(2) + n_spec.imag.pow(2)

            ps_lo, pn_lo = ps[:, : self.n_low_bins, :], pn[:, : self.n_low_bins, :]
            ps_hi = torch.matmul(ps[:, self.n_low_bins :, :].transpose(1, 2), self.hi_fwd).transpose(1, 2)
            pn_hi = torch.matmul(pn[:, self.n_low_bins :, :].transpose(1, 2), self.hi_fwd).transpose(1, 2)

            id_lo = torch.sqrt(ps_lo / (ps_lo + pn_lo + 1e-8)).clamp(0.0, 1.0)
            id_hi = torch.sqrt(ps_hi / (ps_hi + pn_hi + 1e-8)).clamp(0.0, 1.0)

            clean_m = (is_clean_pass & target_present).view(-1, 1, 1)
            abs_m = (~target_present).view(-1, 1, 1)
            id_lo = torch.where(clean_m, torch.ones_like(id_lo), torch.where(abs_m, torch.zeros_like(id_lo), id_lo))
            id_hi = torch.where(clean_m, torch.ones_like(id_hi), torch.where(abs_m, torch.zeros_like(id_hi), id_hi))

            bw_lo = (self.df_bin_hz.unsqueeze(0) <= max_valid_hz.unsqueeze(1)).float().unsqueeze(-1)
            bw_hi = (self.hi_hz.unsqueeze(0) <= max_valid_hz.unsqueeze(1)).float().unsqueeze(-1)
            w_lo = (torch.log1p((ps_lo + pn_lo) * 100.0) + 0.1) * bw_lo
            w_hi = (torch.log1p((ps_hi + pn_hi) * 100.0) + 0.1) * bw_hi

        t_m = min(base_g.shape[-1], id_lo.shape[-1])
        l_lo = (F.smooth_l1_loss(base_g[:, :, :t_m], id_lo[:, :, :t_m], beta=0.05, reduction="none") * w_lo[:, :, :t_m]).sum() / w_lo[:, :, :t_m].sum().clamp_min(1.0)
        l_hi = (F.smooth_l1_loss(hi_g64[:, :, :t_m], id_hi[:, :, :t_m], beta=0.05, reduction="none") * w_hi[:, :, :t_m]).sum() / w_hi[:, :, :t_m].sum().clamp_min(1.0)
        return 0.5 * (l_lo + l_hi)

    def _impulse_preservation_loss(
        self, pred: torch.Tensor, target: torch.Tensor, impulse: torch.Tensor
    ) -> torch.Tensor:
        """Directly penalize both click bleed AND speech hollowing during/after impacts (+80 ms)!"""
        win = 480  # 10 ms windows
        n_w = target.shape[-1] // win
        if n_w < 10:
            return pred.new_tensor(0.0)
        p_w = pred[:, : n_w * win].view(-1, n_w, win)
        t_w = target[:, : n_w * win].view(-1, n_w, win)
        i_w = impulse[:, : n_w * win].view(-1, n_w, win)

        imp_e = i_w.pow(2).mean(dim=-1)  # (B, n_w)
        has_imp = imp_e > 1e-6
        if not has_imp.any():
            return pred.new_tensor(0.0)

        # Dilate impact mask forward by 8 frames (80 ms post-impact speech recovery window!)
        imp_f = has_imp.float().unsqueeze(1)  # (B, 1, n_w)
        # Causal forward dilation: max over [t-8..t]
        padded = F.pad(imp_f, (8, 0))
        post_imp = F.max_pool1d(padded, kernel_size=9, stride=1).squeeze(1) > 0.5

        t_e = t_w.pow(2).mean(dim=-1)
        p_e = p_w.pow(2).mean(dim=-1)

        losses = []
        # 1. Quiet-target + impact -> kill residual click!
        quiet_imp = has_imp & (t_e < 1e-7)
        if quiet_imp.any():
            losses.append(torch.log1p(p_e[quiet_imp] * 1e5).mean() * 0.25)

        # 2. Speech present during or within 80 ms after impact -> preserve speech envelope & waveform!
        sp_near_imp = post_imp & (t_e > 1e-5)
        if sp_near_imp.any():
            rel_err = (p_w[sp_near_imp] - t_w[sp_near_imp]).pow(2).mean(dim=-1) / (t_e[sp_near_imp] + 1e-8)
            losses.append(torch.log1p(100.0 * rel_err).mean() * 0.35)

        return sum(losses) / len(losses) if losses else pred.new_tensor(0.0)

    @staticmethod
    def _sisdr_vec(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
        p = pred - pred.mean(dim=-1, keepdim=True)
        t = target - target.mean(dim=-1, keepdim=True)
        alpha = (p * t).sum(dim=-1, keepdim=True) / (t.pow(2).sum(dim=-1, keepdim=True) + eps)
        proj = alpha * t
        return 10.0 * torch.log10((proj.pow(2).sum(dim=-1) + eps) / ((p - proj).pow(2).sum(dim=-1) + eps))

    def _parseval_frame_power(self, wav: torch.Tensor, n_frames: int) -> torch.Tensor:
        hop = self.ref_stft.hop_length
        n_fft = self.ref_stft.n_fft
        orig_len = wav.shape[-1]
        n_hops = (orig_len + hop - 1) // hop
        x_pad = F.pad(wav, (hop, n_hops * hop - orig_len + hop))
        frames = x_pad.unfold(dimension=-1, size=n_fft, step=hop)
        win_sq = self.ref_stft.window.pow(2)
        return ((frames.pow(2) * win_sq).sum(dim=-1) / win_sq.sum())[:, :n_frames]

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        target_wav: torch.Tensor,
        mix_wav: torch.Tensor,
        impulse_wav: torch.Tensor | None = None,
        target_present: torch.Tensor | None = None,
        is_clean_pass: torch.Tensor | None = None,
        max_valid_hz: torch.Tensor | None = None,
        clean_frame_tgt: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        pred = outputs["wav"].float()
        tgt = target_wav.float()
        mix = mix_wav.float()
        b = pred.shape[0]
        if target_present is None:
            target_present = tgt.pow(2).mean(dim=-1) > 1e-9
        if is_clean_pass is None:
            is_clean_pass = torch.zeros(b, dtype=torch.bool, device=pred.device)
        if max_valid_hz is None:
            max_valid_hz = torch.full((b,), self.sr / 2.0, device=pred.device)
        else:
            max_valid_hz = max_valid_hz.float()

        mag_loss, cplx_loss = self._mr_stft_loss(pred, tgt, max_valid_hz)
        df_cplx, phase_diff = self._direct_df_and_phase_loss(
            outputs["low_spec"], tgt, target_present, is_clean_pass, max_valid_hz
        )
        wav_l1 = F.l1_loss(pred, tgt)

        # Active degraded SI-SDR hinge
        act = target_present & (~is_clean_pass) & (tgt.pow(2).mean(dim=-1) > 1e-7)
        if act.any():
            sisdr_loss = (25.0 - self._sisdr_vec(pred[act], tgt[act]).clamp(-20.0, 25.0)).mean()
        else:
            sisdr_loss = pred.new_tensor(0.0)

        # Clean identity & 35 dB SI-SDR hinge
        cln = is_clean_pass & target_present & (tgt.pow(2).mean(dim=-1) > 1e-7)
        if cln.any():
            rel_mse = (pred[cln] - tgt[cln]).pow(2).mean(dim=-1) / (tgt[cln].pow(2).mean(dim=-1) + 1e-8)
            clean_id = torch.log1p(1000.0 * rel_mse).mean()
            clean_sdr = F.relu(35.0 - self._sisdr_vec(pred[cln], tgt[cln])).mean()
        else:
            clean_id = pred.new_tensor(0.0)
            clean_sdr = pred.new_tensor(0.0)

        # Coarse gain supervision
        coarse_gain = self._coarse_gain_loss(
            outputs["base_g"].float(),
            outputs["hi_g64"].float(),
            mix,
            tgt,
            target_present,
            is_clean_pass,
            max_valid_hz,
        )

        # Target-absent silence loss
        absent = ~target_present
        if absent.any():
            pa = pred[absent]
            mse_a = pa.pow(2).mean(dim=-1)
            sil_loss = (mse_a * 10.0 + torch.log1p(mse_a * 1e6) * 0.1 + pa.abs().amax(dim=-1) * 0.25).mean()
        else:
            sil_loss = pred.new_tensor(0.0)

        # Windowed BG-only prefix silence loss (100 ms windows inside mixed scenes)
        elig_bg = target_present & (~is_clean_pass)
        bg_pref = pred.new_tensor(0.0)
        if elig_bg.any() and self.bg_prefix_weight > 0:
            win100 = int(0.10 * self.sr)
            n_w = tgt.shape[-1] // win100
            pw = pred[elig_bg, : n_w * win100].view(-1, n_w, win100)
            tw = tgt[elig_bg, : n_w * win100].view(-1, n_w, win100)
            mw = mix[elig_bg, : n_w * win100].view(-1, n_w, win100)
            bg_m = (tw.pow(2).mean(dim=-1) < 1e-10) & (mw.pow(2).mean(dim=-1) > 1e-6)
            if bg_m.any():
                ps = pw[bg_m]
                ms = ps.pow(2).mean(dim=-1)
                bg_pref = (ms * 10.0 + torch.log1p(ms * 1e6) * 0.1 + ps.abs().amax(dim=-1) * 0.25).mean()

        # Impulse-adjacent speech preservation & transient rejection
        imp_loss = (
            self._impulse_preservation_loss(pred, tgt, impulse_wav.float())
            if impulse_wav is not None
            else pred.new_tensor(0.0)
        )

        # Control head BCEs (FG VAD, Interference VAD, Impulse Event, Local Continuous Clean)
        n_f = outputs["vad_fg_logits"].shape[1]
        tgt_pow = self._parseval_frame_power(tgt, n_f)
        mix_pow = self._parseval_frame_power(mix, n_f)
        int_pow = self._parseval_frame_power(mix - tgt, n_f)
        is_nz = (mix_pow > 1e-11).float()

        vad_loss = F.binary_cross_entropy_with_logits(
            outputs["vad_fg_logits"].float(), (tgt_pow > 6.3e-6).float()
        )
        vad_int_loss = F.binary_cross_entropy_with_logits(
            outputs["vad_int_logits"].float(), (int_pow > 6.3e-6).float()
        )
        if impulse_wav is not None:
            imp_pow = self._parseval_frame_power(impulse_wav.float(), n_f)
            imp_bce = F.binary_cross_entropy_with_logits(
                outputs["impulse_logits"].float(), (imp_pow > 1e-5).float()
            )
        else:
            imp_bce = pred.new_tensor(0.0)

        if clean_frame_tgt is not None:
            c_tgt = clean_frame_tgt[:, :n_f].float()
            c_bce_raw = F.binary_cross_entropy_with_logits(
                outputs["clean_logits"].float(), c_tgt, reduction="none"
            )
            w_c = torch.where(c_tgt > 0.5, torch.ones_like(c_bce_raw), torch.full_like(c_bce_raw, 2.0)) * is_nz
            clean_bce = (c_bce_raw * w_c).sum() / w_c.sum().clamp_min(1.0)
        else:
            clean_bce = pred.new_tensor(0.0)

        total = (
            self.spec_weight * mag_loss
            + self.cplx_weight * cplx_loss
            + self.df_cplx_weight * df_cplx
            + self.phase_diff_weight * phase_diff
            + self.wav_l1_weight * wav_l1
            + self.sisdr_weight * sisdr_loss
            + self.coarse_gain_weight * coarse_gain
            + self.clean_id_weight * clean_id
            + self.clean_sdr_weight * clean_sdr
            + self.silence_weight * sil_loss
            + self.bg_prefix_weight * bg_pref
            + self.impulse_pres_weight * imp_loss
            + self.vad_weight * vad_loss
            + self.vad_int_weight * vad_int_loss
            + self.impulse_bce_weight * imp_bce
            + self.clean_bce_weight * clean_bce
        )
        return {
            "total": total,
            "mag": mag_loss,
            "cplx": cplx_loss,
            "df_cplx": df_cplx,
            "phase_diff": phase_diff,
            "sisdr": sisdr_loss,
            "coarse_g": coarse_gain,
            "silence": sil_loss,
            "bg_pref": bg_pref,
            "imp_pres": imp_loss,
            "vad": vad_loss,
            "clean_bce": clean_bce,
        }
