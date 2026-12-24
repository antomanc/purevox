"""Production Trainer for VoxPureNet V4-Base (1.59M Unified Full-Band/Sub-Band Architecture).

Implements Astra 6.3 High's phased execution plan:
- `--stage additive` (Phase 2):
  - Steps 0..2000:   DF-A (base gain + current complex tap, clean bypass OFF)
  - Steps 2000..7000: DF-B (all 5 taps + 20% current-tap dropout forcing temporal taps!)
  - Steps 7000+:     DF-C (full unrestricted 5-tap + continuous local clean bypass)
- `--stage full` (Phase 4): Full V4 scene distribution (18% impulsive keyboards/knocks,
  38% competing TV/voices + dry playback, 25% additive noise, whisper/PS3-Eye stress).
- Logs independent DF diagnostics (`coarse_sisdr`, `single_tap_sisdr`, `five_tap_sisdr`,
  `hist_tap_gain_db`, `hist_coef_rms`) + real-mic DNSMOS using the EXACT production DSP
  pipeline (`CausalHumTracker + StartupDCGuard`)!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from rich.console import Console
from scipy.signal import resample_poly
from torch.utils.data import DataLoader

from voxpure.data.dataset_v4 import V4MixConfig, VoxPureV4Dataset
from voxpure.dsp.frontend import StartupDCGuard
from voxpure.dsp.hum_tracker import CausalHumTracker
from voxpure.dsp.stft import StreamingWOLA
from voxpure.eval.benchmark import compute_si_sdr, evaluate_clips
from voxpure.losses.v4_loss import VoxPureV4Loss
from voxpure.models.voxpure_v4 import VoxPureV4Config, VoxPureV4Net

console = Console()


def _worker_init_fn(worker_id: int) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    np.random.seed(int(time.time() * 1000) % (2**31) + worker_id * 1013)


@torch.no_grad()
def _update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.mul_(decay).add_(p, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.copy_(b)


def _read_48k_clip(path: str, target_len: int = 144000, tile: bool = False) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x[:, 0]
    if sr != 48000:
        g = math.gcd(sr, 48000)
        x = resample_poly(x, 48000 // g, sr // g).astype(np.float32)
    if tile and len(x) < target_len:
        x = np.tile(x, int(math.ceil(target_len / max(len(x), 1))))
    elif len(x) < target_len:
        x = np.pad(x, (0, target_len - len(x)))
    return x[:target_len].astype(np.float32)


def _make_v4_prod_enhancer(
    model: VoxPureV4Net,
    device: torch.device,
    use_hum_tracker: bool = True,
    use_startup_dc_guard: bool = True,
    use_clean_bypass: bool = True,
):
    """Exact production inference pipeline (HumTracker + StartupDCGuard + V4 forward)."""
    model_eval = model.eval()

    def _run(audio: np.ndarray, sr: int) -> np.ndarray:
        x = audio.astype(np.float32)
        if use_hum_tracker:
            x = CausalHumTracker(sr=sr).process_waveform(x)

        # Apply StartupDCGuard causally on the WOLA spectrum (exact match to streaming!)
        t_in = torch.from_numpy(x).unsqueeze(0).to(device)
        with torch.no_grad():
            spec = model_eval.stft.stft(t_in)  # (1, 481, T)
            if use_startup_dc_guard:
                guard = StartupDCGuard(n_fft=model_eval.cfg.n_fft)
                re_np = spec[0].real.cpu().numpy().copy()
                im_np = spec[0].imag.cpu().numpy().copy()
                reset_at = None
                for fi in range(re_np.shape[1]):
                    mr, mi, do_rst = guard.process_spectrum(re_np[:, fi], im_np[:, fi])
                    re_np[:, fi] = mr
                    im_np[:, fi] = mi
                    if do_rst and reset_at is None:
                        reset_at = fi
                spec = torch.complex(
                    torch.from_numpy(re_np).unsqueeze(0).to(device),
                    torch.from_numpy(im_np).unsqueeze(0).to(device),
                )
            out = model_eval.forward_spec(spec, df_stage="C", use_clean_bypass=use_clean_bypass)
            wav = model_eval.stft.istft(out["spec"], length=len(x))[0].cpu().numpy()
        return np.asarray(wav, dtype=np.float32)

    return _run


@torch.no_grad()
def run_v4_diagnostics(
    ema_model: VoxPureV4Net,
    device: torch.device,
    manifests_dir: Path,
    use_clean_bypass: bool = True,
    max_clips: int = 48,
) -> dict[str, float]:
    """Evaluate multi-speaker additive dev bank with independent DF tap decomposition."""
    ema_model.eval()
    dev_bank_path = manifests_dir / "dev_bank_256.json"
    items = []
    if dev_bank_path.exists():
        items = json.loads(dev_bank_path.read_text(encoding="utf-8"))[:max_clips]
    else:
        # Fallback to speaker-balanced val manifest
        val_sp = [json.loads(l) for l in (manifests_dir / "speech_val.jsonl").read_text().splitlines() if l.strip()]
        val_nz = [json.loads(l) for l in (manifests_dir / "noise_val.jsonl").read_text().splitlines() if l.strip()]
        by_spk: dict[str, dict] = {}
        for r in val_sp:
            if r["speaker"] not in by_spk and float(r.get("duration_s", 0.0)) >= 2.2:
                by_spk[r["speaker"]] = r
        for i, sp_r in enumerate(list(by_spk.values())[:max_clips]):
            items.append({"speech": sp_r, "noise": val_nz[i % len(val_nz)], "snr_db": 5.0})

    if not items:
        return {}

    cln_raw_s, cln_hum_s, coarse_s, single_s, five_s, hist_rms_l = [], [], [], [], [], []
    la = ema_model.cfg.lookahead_frames

    for it in items:
        c = _read_48k_clip(it["speech"]["path"], 144000, tile=False)
        c = c * 0.2 / max(float(np.max(np.abs(c))), 1e-6)
        nz = _read_48k_clip(it["noise"]["path"], 144000, tile=True)
        snr_db = float(it.get("snr_db", 5.0))
        nz = nz * (float(np.sqrt(np.mean(c * c))) / max(float(np.sqrt(np.mean(nz * nz))), 1e-6)) * (10.0 ** (-snr_db / 20.0))
        mix = (c + nz).astype(np.float32)

        t_c = torch.from_numpy(c).unsqueeze(0).to(device)
        t_ch = torch.from_numpy(CausalHumTracker(48000).process_waveform(c)).unsqueeze(0).to(device)
        t_m = torch.from_numpy(mix).unsqueeze(0).to(device)

        p_cln = ema_model(t_c, df_stage="C", use_clean_bypass=use_clean_bypass)["wav"][0].cpu().numpy()
        p_cln_h = ema_model(t_ch, df_stage="C", use_clean_bypass=use_clean_bypass)["wav"][0].cpu().numpy()
        cln_raw_s.append(compute_si_sdr(p_cln, c))
        cln_hum_s.append(compute_si_sdr(p_cln_h, c))

        # Independent DF decomposition: coarse real mask vs single complex tap vs full 5-tap DF
        spec_m = ema_model.stft.stft(t_m)
        out_5 = ema_model.forward_spec(spec_m, df_stage="C", use_clean_bypass=use_clean_bypass)
        out_1 = ema_model.forward_spec(spec_m, df_stage="A", use_clean_bypass=use_clean_bypass)

        # Coarse mask only (zero all DF taps!)
        n_low = ema_model.cfg.n_low_bins
        hi_mask = torch.matmul(out_5["hi_g64"].transpose(1, 2), ema_model.hi_inv).transpose(1, 2)
        coarse_spec = torch.cat(
            [spec_m[:, :n_low, :] * out_5["base_g"], spec_m[:, n_low:, :] * hi_mask], dim=1
        )
        p_coarse = ema_model.stft.istft(coarse_spec, length=len(c))[0].cpu().numpy()
        p_1 = ema_model.stft.istft(out_1["spec"], length=len(c))[0].cpu().numpy()
        p_5 = ema_model.stft.istft(out_5["spec"], length=len(c))[0].cpu().numpy()

        coarse_s.append(compute_si_sdr(p_coarse, c))
        single_s.append(compute_si_sdr(p_1, c))
        five_s.append(compute_si_sdr(p_5, c))

        # Historical/future tap RMS (exclude cur_idx = la)
        h_re, h_im = out_5["h_re"], out_5["h_im"]
        other_idx = [k for k in range(ema_model.cfg.df_order) if k != la]
        h_other_sq = (h_re[..., other_idx].pow(2) + h_im[..., other_idx].pow(2)).mean().sqrt().item()
        hist_rms_l.append(h_other_sq)

    m_coarse = float(np.mean(coarse_s))
    m_single = float(np.mean(single_s))
    m_five = float(np.mean(five_s))
    return {
        "n_clips": len(items),
        "clean_sdr": round(float(np.mean(cln_raw_s)), 2),
        "clean_prod_sdr": round(float(np.mean(cln_hum_s)), 2),
        "coarse_sdr": round(m_coarse, 2),
        "single_tap_sdr": round(m_single, 2),
        "five_tap_sdr": round(m_five, 2),
        "df_total_gain_db": round(m_five - m_coarse, 2),
        "hist_tap_gain_db": round(m_five - m_single, 2),
        "hist_coef_rms": round(float(np.mean(hist_rms_l)), 4),
    }


def run_real_mic_eval(
    ema_model: VoxPureV4Net,
    device: torch.device,
    eval_clips_dir: Path,
    out_dir: Path,
    step: int,
    use_clean_bypass: bool = True,
) -> dict[str, float]:
    clips = sorted(eval_clips_dir.rglob("*.wav"))
    if not clips:
        return {}
    enh_name = f"voxpure_v4_s{step:06d}"
    results = evaluate_clips(
        clips,
        out_dir=out_dir / f"s{step:06d}",
        extra_enhancers={
            enh_name: _make_v4_prod_enhancer(
                ema_model, device, use_hum_tracker=True, use_startup_dc_guard=True, use_clean_bypass=use_clean_bypass
            )
        },
    )
    vp = [r for r in results if r.enhancer == enh_name]
    metrics: dict[str, float] = {}
    for mic in sorted({r.mic for r in vp}):
        sub = [r for r in vp if r.mic == mic]
        sp = [r for r in sub if r.dnsmos_ovrl is not None]
        sil = next((r for r in sub if r.scenario == "room_silence"), None)
        bg = next((r for r in sub if r.scenario == "bg_voice_tv"), None)
        if sp:
            metrics[f"{mic}_ovrl"] = round(float(np.mean([r.dnsmos_ovrl for r in sp])), 3)
            metrics[f"{mic}_sig"] = round(float(np.mean([r.dnsmos_sig for r in sp])), 3)
            metrics[f"{mic}_bak"] = round(float(np.mean([r.dnsmos_bak for r in sp])), 3)
        if sil:
            metrics[f"{mic}_sil_rms"] = sil.out_rms_dbfs
            metrics[f"{mic}_hum50_abs"] = sil.out_hum50_abs_dbfs
        if bg and bg.bg_only_rms_dbfs is not None:
            metrics[f"{mic}_bg_rms"] = bg.bg_only_rms_dbfs
    return metrics


def _build_stage_config(stage: str) -> tuple[V4MixConfig, VoxPureV4Loss]:
    if stage == "additive":
        # Phase 2: Focus cleanly on additive denoising + complex DF learning + mild impulses
        mix = V4MixConfig(
            p_clean_identity=0.10,
            p_additive_noise=0.65,
            p_impulsive_overlap=0.12,
            p_competing_voice=0.04,
            p_competing_and_noise=0.02,
            p_bg_voice_only=0.02,
            p_noise_only=0.05,
            p_whisper_stress=0.00,
            reverb_prob=0.15,
            hum_prob=0.20,
            whine_prob=0.10,
            hiss_prob=0.25,
            rumble_prob=0.15,
            eq_prob=0.15,
            bandlimit_prob=0.05,
            clip_prob=0.03,
            gain_drop_prob=0.03,
        )
        loss = VoxPureV4Loss(
            under_weight=1.5,
            over_weight=1.0,
            spec_weight=2.5,
            cplx_weight=3.0,
            df_cplx_weight=2.5,
            phase_diff_weight=0.15,
            wav_l1_weight=1.0,
            sisdr_weight=0.15,
            coarse_gain_weight=0.25,
            silence_weight=0.35,
            bg_prefix_weight=0.15,
            impulse_pres_weight=0.35,
        )
    else:  # Phase 4: Full Transients + Primary Voice Isolation + PS3-Eye Stress (keeps strong 35% additive!)
        mix = V4MixConfig(
            p_clean_identity=0.08,
            p_additive_noise=0.35,
            p_impulsive_overlap=0.18,
            p_competing_voice=0.15,
            p_competing_and_noise=0.10,
            p_bg_voice_only=0.08,
            p_noise_only=0.03,
            p_whisper_stress=0.03,
            reverb_prob=0.35,
            hum_prob=0.25,
            whine_prob=0.15,
            hiss_prob=0.30,
            rumble_prob=0.20,
            eq_prob=0.30,
            bandlimit_prob=0.12,
            clip_prob=0.06,
            gain_drop_prob=0.12,
            bg_prefix_prob=0.70,
        )
        loss = VoxPureV4Loss(
            under_weight=1.7,
            over_weight=1.0,
            spec_weight=2.5,
            cplx_weight=3.0,
            df_cplx_weight=2.5,
            phase_diff_weight=0.15,
            wav_l1_weight=1.0,
            sisdr_weight=0.15,
            coarse_gain_weight=0.25,
            silence_weight=0.45,
            bg_prefix_weight=0.25,
            impulse_pres_weight=0.40,
            vad_weight=0.25,
            vad_int_weight=0.15,
        )
    return mix, loss


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train VoxPureNet V4-Base (1.59M)")
    parser.add_argument("--manifests-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--eval-clips-dir", type=Path, default=Path("data/eval_clips"))
    parser.add_argument("--save-dir", type=Path, default=Path("checkpoints/voxpure_v4_base"))
    parser.add_argument("--stage", type=str, choices=["additive", "full"], default="additive")
    parser.add_argument("--lookahead", type=int, choices=[0, 1], default=1)
    parser.add_argument("--max-steps", type=int, default=25000)
    parser.add_argument("--microbatch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=3)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--ema-max-decay", type=float, default=0.999)
    parser.add_argument("--eval-every-steps", type=int, default=2000)
    parser.add_argument("--real-eval-every-steps", type=int, default=4000)
    parser.add_argument("--df-a-steps", type=int, default=2000)
    parser.add_argument("--df-b-steps", type=int, default=7000)
    parser.add_argument("--init-weights", type=Path, default=None)
    parser.add_argument(
        "--dampen-hist-init",
        action="store_true",
        help="Scale untrained historical/future DF tap rows (k != lookahead) by 0.05x on warm-start from DF-A",
    )
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args(argv)

    os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.save_dir.mkdir(parents=True, exist_ok=True)

    mix_cfg, loss_fn = _build_stage_config(args.stage)
    loss_fn = loss_fn.to(device)

    train_ds = VoxPureV4Dataset(
        args.manifests_dir,
        split="train",
        segment_s=3.0,
        samples_per_epoch=200_000,  # large virtual epoch; step-controlled
        mix_cfg=mix_cfg,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.microbatch,
        shuffle=False,
        num_workers=args.num_workers,
        prefetch_factor=1 if args.num_workers > 0 else None,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        worker_init_fn=_worker_init_fn,
        drop_last=True,
    )

    model_cfg = VoxPureV4Config(lookahead_frames=args.lookahead, enable_spk_film=True)
    model = VoxPureV4Net(model_cfg).to(device)

    if args.init_weights is not None and args.init_weights.exists():
        ck = torch.load(args.init_weights, map_location=device, weights_only=False)
        model.load_state_dict(ck.get("ema_model", ck["model"]))
        if args.dampen_hist_init:
            with torch.no_grad():
                # low_dec[-1].weight shape: (8 * 11, 128) -> (8, 11, 128)
                # channel 0 = base_g, channels 1+2k / 2+2k = tap k (re/im); keep k == lookahead untouched!
                w = model.low_dec[-1].weight.view(model_cfg.cells_per_group, 1 + 2 * model_cfg.df_order, -1)
                b = model.low_dec[-1].bias.view(model_cfg.cells_per_group, 1 + 2 * model_cfg.df_order)
                for k in range(model_cfg.df_order):
                    if k != model_cfg.lookahead_frames:
                        w[:, 1 + 2 * k : 3 + 2 * k, :].mul_(0.05)
                        b[:, 1 + 2 * k : 3 + 2 * k].zero_()
            console.print("[cyan]Dampened untrained historical/future DF tap rows (0.05x) for smooth DF-B start[/cyan]")
        console.print(f"[cyan]Warm-start V4 da {args.init_weights}[/cyan]")

    ema_model = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)

    def lr_lambda(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(1, args.warmup_steps))
        prog = (step - args.warmup_steps) / float(max(1, args.max_steps - args.warmup_steps))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    global_step = 0
    best_5db = -99.0
    best_real_ovrl = -1.0
    best_bg_iso = 0.0

    if args.resume is not None and args.resume.exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema_model.load_state_dict(ck.get("ema_model", ck["model"]))
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        global_step = int(ck.get("global_step", 0))
        best_5db = float(ck.get("best_5db", best_5db))
        best_real_ovrl = float(ck.get("best_real_ovrl", best_real_ovrl))
        best_bg_iso = float(ck.get("best_bg_iso", best_bg_iso))
        console.print(f"[cyan]Ripreso checkpoint V4 da {args.resume} (step={global_step})[/cyan]")

    console.print(
        f"[bold green]VoxPureNet V4-Base ({args.stage}, la={args.lookahead})[/bold green] | "
        f"params={model.count_parameters():,} | eff_bs={args.microbatch}x{args.grad_accum}={args.microbatch*args.grad_accum} | "
        f"speakers={len(train_ds.speakers)}, noises={len(train_ds.noise)}, impulses={len(train_ds.impulses)}"
    )

    history_path = args.save_dir / "history.jsonl"
    data_iter = iter(train_loader)
    t_log = time.perf_counter()
    running: dict[str, float] = {}
    n_logged = 0

    model.train()
    while global_step < args.max_steps:
        # Determine DF curriculum stage
        if args.stage == "additive":
            if global_step < args.df_a_steps:
                df_st, drop_p, use_bypass = "A", 0.0, False
            elif global_step < args.df_b_steps:
                df_st, drop_p, use_bypass = "B", 0.20, False
            else:
                df_st, drop_p, use_bypass = "C", 0.0, True
        else:
            df_st, drop_p, use_bypass = "C", 0.0, True

        opt.zero_grad(set_to_none=True)
        step_losses: dict[str, float] = {}

        for _ in range(args.grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)

            mix = batch["mix"].to(device, non_blocking=True)
            tgt = batch["target"].to(device, non_blocking=True)
            imp = batch["impulse"].to(device, non_blocking=True)
            tp = batch["target_present"].to(device, non_blocking=True)
            cp = batch["is_clean_pass"].to(device, non_blocking=True)
            bw = batch["max_valid_hz"].to(device, non_blocking=True)
            cft = batch["clean_frame_tgt"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(
                    mix,
                    df_stage=df_st,
                    cur_tap_drop_prob=drop_p,
                    use_clean_bypass=use_bypass,
                )
                losses = loss_fn(
                    out,
                    tgt,
                    mix_wav=mix,
                    impulse_wav=imp,
                    target_present=tp,
                    is_clean_pass=cp,
                    max_valid_hz=bw,
                    clean_frame_tgt=cft,
                )
            (losses["total"] / float(args.grad_accum)).backward()
            for k, v in losses.items():
                step_losses[k] = step_losses.get(k, 0.0) + float(v.item()) / float(args.grad_accum)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
        sched.step()
        global_step += 1

        ema_decay = min(args.ema_max_decay, (1.0 + global_step) / (10.0 + global_step))
        _update_ema(ema_model, model, decay=ema_decay)

        for k, v in step_losses.items():
            running[k] = running.get(k, 0.0) + v
        n_logged += 1

        if global_step % 100 == 0 or global_step == 50:
            dt = time.perf_counter() - t_log
            vram_gb = (
                torch.cuda.max_memory_allocated(device) / (1024**3)
                if device.type == "cuda"
                else 0.0
            )
            console.print(
                f"Step {global_step:5d}/{args.max_steps} [{df_st}] lr={sched.get_last_lr()[0]:.2e} | "
                f"tot={running['total']/n_logged:.3f} mag={running['mag']/n_logged:.4f} "
                f"df_c={running['df_cplx']/n_logged:.4f} sdr={25.0 - running['sisdr']/n_logged:.2f}dB "
                f"imp={running['imp_pres']/n_logged:.3f} | {dt:.1f}s ({vram_gb:.1f}GB)"
            )
            running.clear()
            n_logged = 0
            t_log = time.perf_counter()

        if global_step % args.eval_every_steps == 0 or global_step == args.max_steps:
            diag = run_v4_diagnostics(
                ema_model, device, args.manifests_dir, use_clean_bypass=use_bypass, max_clips=48
            )
            console.print(f"[bold yellow]Dev Diag Step {global_step}[/bold yellow] | {diag}")

            real_m: dict[str, float] = {}
            if global_step % args.real_eval_every_steps == 0 or global_step == args.max_steps:
                real_m = run_real_mic_eval(
                    ema_model,
                    device,
                    args.eval_clips_dir,
                    args.save_dir / "real_eval",
                    global_step,
                    use_clean_bypass=use_bypass,
                )
                console.print(f"[bold magenta]Real Mics Step {global_step}[/bold magenta] | {real_m}")

            payload = {
                "global_step": global_step,
                "stage": args.stage,
                "df_stage": df_st,
                "model_cfg": model_cfg.__dict__,
                "model": model.state_dict(),
                "ema_model": ema_model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "best_5db": max(best_5db, diag.get("five_tap_sdr", -99.0)),
                "best_real_ovrl": best_real_ovrl,
                "best_bg_iso": best_bg_iso,
                "diag": diag,
                "real_metrics": real_m,
            }
            torch.save(payload, args.save_dir / "latest.pt")

            if diag.get("five_tap_sdr", -99.0) > best_5db:
                best_5db = diag["five_tap_sdr"]
                payload["best_5db"] = best_5db
                torch.save(payload, args.save_dir / "best_5db.pt")
                console.print(
                    f"[bold green]★ Nuovo best_5db.pt (five_tap={best_5db:.2f} dB, "
                    f"hist_gain={diag.get('hist_tap_gain_db', 0):+.2f} dB)[/bold green]"
                )

            if real_m and "apple_usbc_35mm_ovrl" in real_m:
                avg_ovrl = 0.5 * (
                    real_m["apple_usbc_35mm_ovrl"] + real_m.get("ps3_eye_ovrl", real_m["apple_usbc_35mm_ovrl"])
                )
                if avg_ovrl > best_real_ovrl:
                    best_real_ovrl = avg_ovrl
                    payload["best_real_ovrl"] = best_real_ovrl
                    torch.save(payload, args.save_dir / "best_real_ovrl.pt")
                    console.print(f"[bold green]★ Nuovo best_real_ovrl.pt (avg_ovrl={best_real_ovrl:.3f})[/bold green]")

                avg_bg = 0.5 * (real_m.get("apple_usbc_35mm_bg_rms", 0.0) + real_m.get("ps3_eye_bg_rms", 0.0))
                if avg_bg < best_bg_iso and real_m.get("apple_usbc_35mm_sig", 0.0) >= 3.25:
                    best_bg_iso = avg_bg
                    payload["best_bg_iso"] = best_bg_iso
                    torch.save(payload, args.save_dir / "best_bg_iso.pt")
                    console.print(f"[bold green]★ Nuovo best_bg_iso.pt (avg_bg={best_bg_iso:.1f} dBFS)[/bold green]")

            with history_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step": global_step, "df_stage": df_st, "diag": diag, "real": real_m}) + "\n")

            model.train()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
