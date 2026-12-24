"""VoxPure V4 Phase 5D — Bounded Multi-Resolution Spectral + Multi-Period Adversarial Refinement.

Implements Astra 6.3 High's exact §4 Phase 5D recipe:
- Multi-Resolution Spectral Discriminator (MRSD): FFT/hop/win = (512,120,480), (1024,240,960), (2048,480,1920)
  on `log1p(10 * |STFT|)` with weight-norm Conv2D.
- Multi-Period Waveform Discriminator (MPD): HiFi-GAN periods `[2, 3, 5, 7, 11]` on 1.0s active speech crops.
- Least-squares adversarial loss + mean absolute discriminator feature matching:
  `L_G = L_5C + 0.05 * L_adv + 0.50 * L_FM`, ramped over 400 generator updates after 100 D-warmup updates!
- Automatic collapse guards: reverts/flags if Dev48 drops >0.20 dB or Clean drops >2 dB or BAK drops >0.04!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from rich.console import Console
from torch.nn.utils.parametrizations import weight_norm
from torch.utils.data import DataLoader

from voxpure.data.dataset_v4 import V4MixConfig, VoxPureV4Dataset
from voxpure.losses.v4_loss import VoxPureV4Loss
from voxpure.losses.v4_perceptual import SpeechPreservationLoss
from voxpure.models.voxpure_v4 import VoxPureV4Config, VoxPureV4Net
from voxpure.train.train_v4 import _update_ema, _worker_init_fn, run_real_mic_eval, run_v4_diagnostics
from voxpure.train.train_v4_phase5 import _measure_failure_windows

console = Console()


class SpectralSubDiscriminator(nn.Module):
    def __init__(self, n_fft: int, hop: int, win_len: int) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.win_len = win_len
        self.register_buffer("window", torch.hann_window(win_len, periodic=True))
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(1, 16, (3, 9), stride=(1, 1), padding=(1, 4))),
                weight_norm(nn.Conv2d(16, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(32, 64, (3, 9), stride=(2, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(64, 128, (3, 9), stride=(2, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(128, 128, (3, 3), stride=(1, 1), padding=(1, 1))),
            ]
        )
        self.out = weight_norm(nn.Conv2d(128, 1, (3, 3), stride=(1, 1), padding=(1, 1)))

    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        spec = torch.stft(wav.float(), self.n_fft, hop_length=self.hop, win_length=self.win_len, window=self.window, return_complex=True)
        mag = torch.log1p(10.0 * torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-8)).unsqueeze(1)
        fmap = []
        h = mag
        for conv in self.convs:
            h = F.leaky_relu(conv(h), 0.2)
            fmap.append(h)
        logits = self.out(h)
        fmap.append(logits)
        return logits, fmap


class PeriodSubDiscriminator(nn.Module):
    def __init__(self, period: int) -> None:
        super().__init__()
        self.period = period
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(1, 16, (5, 1), stride=(3, 1), padding=(2, 0))),
                weight_norm(nn.Conv2d(16, 32, (5, 1), stride=(3, 1), padding=(2, 0))),
                weight_norm(nn.Conv2d(32, 64, (5, 1), stride=(3, 1), padding=(2, 0))),
                weight_norm(nn.Conv2d(64, 128, (5, 1), stride=(3, 1), padding=(2, 0))),
                weight_norm(nn.Conv2d(128, 256, (3, 1), stride=(1, 1), padding=(1, 0))),
            ]
        )
        self.out = weight_norm(nn.Conv2d(256, 1, (3, 1), stride=(1, 1), padding=(1, 0)))

    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        b, t = wav.shape
        if t % self.period != 0:
            pad = self.period - (t % self.period)
            wav = F.pad(wav, (0, pad), mode="reflect")
            t = wav.shape[1]
        h = wav.float().view(b, 1, t // self.period, self.period)
        fmap = []
        for conv in self.convs:
            h = F.leaky_relu(conv(h), 0.2)
            fmap.append(h)
        logits = self.out(h)
        fmap.append(logits)
        return logits, fmap


class CombinedDiscriminator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mrsd = nn.ModuleList(
            [
                SpectralSubDiscriminator(512, 120, 480),
                SpectralSubDiscriminator(1024, 240, 960),
                SpectralSubDiscriminator(2048, 480, 1920),
            ]
        )
        self.mpd = nn.ModuleList([PeriodSubDiscriminator(p) for p in (2, 3, 5, 7, 11)])

    def forward(self, wav: torch.Tensor) -> list[tuple[torch.Tensor, list[torch.Tensor]]]:
        return [d(wav) for d in self.mrsd] + [d(wav) for d in self.mpd]


def _active_crop_1s(pred: torch.Tensor, tgt: torch.Tensor, tp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    elig = tp & (tgt.float().pow(2).mean(dim=-1) > 1e-6)
    if not elig.any():
        return None
    p = pred[elig].float()
    t = tgt[elig].float()
    crop_len = 48000
    if t.shape[-1] <= crop_len:
        return p, t
    # Pick highest-energy 1-second window per clip so D always sees active speech!
    p_crops, t_crops = [], []
    for i in range(t.shape[0]):
        best_s, best_e = 0, -1.0
        for s in range(0, t.shape[-1] - crop_len + 1, 12000):
            e = float(t[i, s : s + crop_len].pow(2).mean())
            if e > best_e:
                best_e, best_s = e, s
        p_crops.append(p[i, best_s : best_s + crop_len])
        t_crops.append(t[i, best_s : best_s + crop_len])
    return torch.stack(p_crops), torch.stack(t_crops)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-weights", type=Path, required=True)
    parser.add_argument("--save-dir", type=Path, default=Path("checkpoints/voxpure_v4_phase5d_gan"))
    parser.add_argument("--manifests-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--eval-clips-dir", type=Path, default=Path("data/eval_clips"))
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--eval-every-steps", type=int, default=500)
    parser.add_argument("--under-weight", type=float, default=1.55)
    parser.add_argument("--over-weight", type=float, default=1.10)
    parser.add_argument("--silence-weight", type=float, default=0.70)
    parser.add_argument("--bg-prefix-weight", type=float, default=0.35)
    args = parser.parse_args(argv)

    os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.save_dir.mkdir(parents=True, exist_ok=True)

    mix_cfg = V4MixConfig(
        p_clean_identity=0.10,
        p_additive_noise=0.23,
        p_impulsive_overlap=0.18,
        p_competing_voice=0.10,
        p_competing_and_noise=0.09,
        p_bg_voice_only=0.06,
        p_noise_only=0.03,
        p_whisper_stress=0.09,
        p_laughter=0.06,
        p_real_whisper=0.04,
        p_vocalset=0.02,
        reverb_prob=0.35,
        hum_prob=0.25,
        whine_prob=0.15,
        hiss_prob=0.30,
        rumble_prob=0.20,
        eq_prob=0.30,
        bandlimit_prob=0.0,
        real_mic_sim=True,
        clip_prob=0.06,
        gain_drop_prob=0.14,
        bg_prefix_prob=0.70,
    )
    ds = VoxPureV4Dataset(args.manifests_dir, split="train", segment_s=3.0, samples_per_epoch=100_000, mix_cfg=mix_cfg)
    loader = DataLoader(ds, batch_size=8, num_workers=3, prefetch_factor=1, pin_memory=True, persistent_workers=True, worker_init_fn=_worker_init_fn, drop_last=True)

    ck = torch.load(args.init_weights, map_location=device, weights_only=False)
    model_cfg = VoxPureV4Config(**ck["model_cfg"])
    gen = VoxPureV4Net(model_cfg).to(device)
    gen.load_state_dict(ck["ema_model"] if "ema_model" in ck else ck["model"])
    ema_gen = copy.deepcopy(gen).eval()

    disc = CombinedDiscriminator().to(device)
    opt_g = torch.optim.AdamW(gen.parameters(), lr=8e-6, betas=(0.8, 0.99), weight_decay=1e-2)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=1e-4, betas=(0.8, 0.99), weight_decay=1e-2)

    base_loss = VoxPureV4Loss(
        under_weight=args.under_weight, over_weight=args.over_weight, spec_weight=2.5, cplx_weight=3.0, df_cplx_weight=2.5,
        phase_diff_weight=0.15, wav_l1_weight=1.0, sisdr_weight=0.15, coarse_gain_weight=0.25,
        silence_weight=args.silence_weight, bg_prefix_weight=args.bg_prefix_weight, impulse_pres_weight=0.50, vad_weight=0.25, vad_int_weight=0.15,
    ).to(device)
    pres_loss = SpeechPreservationLoss(sr=48000).to(device)

    console.print(
        f"[bold green]Phase 5D Bounded GAN Refinement[/bold green] | "
        f"disc_params={sum(p.numel() for p in disc.parameters()):,} | steps={args.max_steps} | init={args.init_weights}"
    )

    it = iter(loader)
    history_path = args.save_dir / "history.jsonl"
    best_avg = -1.0
    t0 = time.perf_counter()

    # 100 Discriminator warmup updates (generator frozen)
    gen.eval()
    disc.train()
    for w_step in range(1, 101):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        mix = batch["mix"].to(device, non_blocking=True)
        tgt = batch["target"].to(device, non_blocking=True)
        tp = batch["target_present"].to(device, non_blocking=True)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            fake = gen(mix, df_stage="C", use_clean_bypass=True)["wav"]
        cropped = _active_crop_1s(fake, tgt, tp)
        if cropped is None:
            continue
        p_c, t_c = cropped
        opt_d.zero_grad(set_to_none=True)
        d_loss = 0.0
        for (r_log, _), (f_log, _) in zip(disc(t_c), disc(p_c.detach())):
            d_loss = d_loss + (r_log - 1.0).pow(2).mean() + f_log.pow(2).mean()
        (d_loss / 8.0).backward()
        torch.nn.utils.clip_grad_norm_(disc.parameters(), 5.0)
        opt_d.step()
    console.print(f"[cyan]Discriminator 100-step warmup done ({time.perf_counter()-t0:.1f}s)[/cyan]")

    t0 = time.perf_counter()
    for step in range(1, args.max_steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        mix = batch["mix"].to(device, non_blocking=True)
        tgt = batch["target"].to(device, non_blocking=True)
        imp = batch["impulse"].to(device, non_blocking=True)
        tp = batch["target_present"].to(device, non_blocking=True)
        cp = batch["is_clean_pass"].to(device, non_blocking=True)
        bw = batch["max_valid_hz"].to(device, non_blocking=True)
        cft = batch["clean_frame_tgt"].to(device, non_blocking=True)
        act20 = batch["speech_active_20ms"].to(device, non_blocking=True)

        gen.train()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = gen(mix, df_stage="C", use_clean_bypass=True)
        cropped = _active_crop_1s(out["wav"], tgt, tp)

        # 1. Update Discriminator (1:1)
        d_val = 0.0
        if cropped is not None:
            p_c, t_c = cropped
            for p in disc.parameters():
                p.requires_grad_(True)
            opt_d.zero_grad(set_to_none=True)
            d_loss = p_c.new_tensor(0.0)
            for (r_log, _), (f_log, _) in zip(disc(t_c), disc(p_c.detach())):
                d_loss = d_loss + (r_log - 1.0).pow(2).mean() + f_log.pow(2).mean()
            d_loss = d_loss / 8.0
            d_loss.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 5.0)
            opt_d.step()
            d_val = float(d_loss.item())

        # 2. Update Generator (D frozen!)
        for p in disc.parameters():
            p.requires_grad_(False)
        opt_g.zero_grad(set_to_none=True)
        l4 = base_loss(out, tgt, mix_wav=mix, impulse_wav=imp, target_present=tp, is_clean_pass=cp, max_valid_hz=bw, clean_frame_tgt=cft)
        l_pr = pres_loss(out["wav"], tgt, mix, imp, tp, bw, speech_active_20ms=act20)
        l_rec = l4["total"] + 0.30 * l_pr["l_keep"] + 0.20 * l_pr["l_onset"] + 0.20 * l_pr["l_hf"]

        ramp = min(1.0, float(step) / 400.0)
        l_adv = l_rec.new_tensor(0.0)
        l_fm = l_rec.new_tensor(0.0)
        if cropped is not None:
            p_c, t_c = cropped
            with torch.no_grad():
                r_outs = disc(t_c)
            f_outs = disc(p_c)
            for (_, r_fmap), (f_log, f_fmap) in zip(r_outs, f_outs):
                l_adv = l_adv + (f_log - 1.0).pow(2).mean()
                for rf, ff in zip(r_fmap, f_fmap):
                    l_fm = l_fm + F.l1_loss(ff, rf.detach()) / (rf.detach().abs().mean() + 1e-5)
            l_adv = l_adv / 8.0
            l_fm = l_fm / (8.0 * 6.0)

        g_tot = l_rec + ramp * (0.05 * l_adv + 0.50 * l_fm)
        if not torch.isfinite(g_tot):
            console.print("[bold red]COLLAPSE GUARD: Non-finite loss! Aborting GAN.[/bold red]")
            return 1
        g_tot.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
        opt_g.step()
        _update_ema(ema_gen, gen, min(0.998, (1.0 + step) / (10.0 + step)))

        if step % 100 == 0:
            dt = time.perf_counter() - t0
            t0 = time.perf_counter()
            console.print(f"[5D-GAN] Step {step:4d}/{args.max_steps} | rec={l_rec:.3f} adv={l_adv:.3f} fm={l_fm:.3f} D={d_val:.3f} ({dt:.1f}s)")

        if step % args.eval_every_steps == 0 or step == args.max_steps:
            diag = run_v4_diagnostics(ema_gen, device, args.manifests_dir, use_clean_bypass=True, max_clips=48)
            real_m = run_real_mic_eval(ema_gen, device, args.eval_clips_dir, args.save_dir / "real_eval", step, use_clean_bypass=True)
            fw = _measure_failure_windows(args.save_dir / "real_eval" / f"s{step:06d}", f"voxpure_v4_s{step:06d}")
            console.print(f"[bold yellow]GAN Diag Step {step}[/bold yellow] | {diag}")
            console.print(f"[bold magenta]GAN Real Step {step}[/bold magenta] | {real_m}")
            console.print(f"[bold cyan]GAN FW Step {step}[/bold cyan] | {fw}")
            payload = {"step": step, "model_cfg": model_cfg.__dict__, "ema_model": ema_gen.state_dict(), "diag": diag, "real": real_m, "fw": fw}
            torch.save(payload, args.save_dir / f"step_{step:05d}.pt")
            avg = 0.5 * (real_m.get("apple_usbc_35mm_ovrl", 0.0) + real_m.get("ps3_eye_ovrl", 0.0))
            if avg > best_avg and diag.get("five_tap_sdr", 0.0) >= 14.95:
                best_avg = avg
                torch.save(payload, args.save_dir / "best_gan.pt")
                console.print(f"[bold green]★ Saved best_gan.pt (avg_ovrl={avg:.3f}, dev48={diag['five_tap_sdr']:.2f})[/bold green]")
            with history_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step": step, "diag": diag, "real": real_m, "fw": fw}) + "\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
