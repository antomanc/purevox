"""Production trainer for VoxPureNet v3.1 (Phases A, B, B2, C) on AMD RX 9070 XT.

Supports:
- Differential LR (higher LR on DF branch vs pretrained ERB backbone).
- Initial backbone freeze (`--freeze-backbone-steps`) when waking up new Raw-Spectrum DF.
- Shape-safe warm-start (cleanly expands 3ch -> 5ch df_stem with zero-init phase channels
  and optional `--reset-df-out` zero-init for raw-spectrum DF migration).
- Multi-speaker fixed 5 dB reference bank evaluating ERB-only vs ERB+DF every epoch.
- Independent best checkpoints: `best.pt`, `best_5db.pt`, `best_real_ovrl.pt`, `best_bg_iso.pt`.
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
from torch.utils.data import DataLoader

from voxpure.data.dataset import VoxPureStreamingDataset
from voxpure.dsp.degradations import DegradationConfig
from voxpure.dsp.hum_tracker import CausalHumTracker
from voxpure.eval.benchmark import compute_si_sdr, evaluate_clips
from voxpure.losses.spectral import VoxPureCompositeLoss
from voxpure.models.voxpure_net import VoxPureConfig, VoxPureNet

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


def _load_warm_start(
    model: VoxPureNet,
    ckpt_path: Path,
    device: torch.device,
    reset_df_out: bool = False,
) -> None:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    src = ckpt.get("ema_model", ckpt["model"])
    dst = model.state_dict()
    loaded, adapted, skipped = 0, 0, 0
    for k, v in src.items():
        if reset_df_out and k.startswith("df_out.2."):
            skipped += 1
            continue
        if k not in dst:
            skipped += 1
            continue
        if dst[k].shape == v.shape:
            dst[k].copy_(v)
            loaded += 1
        elif k == "df_stem.conv.weight" and dst[k].shape[1] == 5 and v.shape[1] == 3:
            # Copy pretrained 3 channels; keep new inter-frame phase channels 3..4 at exact 0.0
            dst[k].zero_()
            dst[k][:, :3].copy_(v)
            adapted += 1
        else:
            skipped += 1
    model.load_state_dict(dst)
    console.print(
        f"[cyan]Warm-start da {ckpt_path}: loaded={loaded}, adapted={adapted}, skipped={skipped}[/cyan]"
    )


def _make_voxpure_enhancer(
    model: VoxPureNet,
    device: torch.device,
    use_hum_tracker: bool = True,
    enable_df: bool = True,
    enable_bwe: bool = False,
):
    model_eval = model.eval()

    def _run(audio: np.ndarray, sr: int) -> np.ndarray:
        x = audio.astype(np.float32)
        if use_hum_tracker:
            x = CausalHumTracker(sr=sr).process_waveform(x)
        with torch.no_grad():
            t_in = torch.from_numpy(x).unsqueeze(0).to(device)
            out = model_eval(t_in, enable_df=enable_df, enable_bwe=enable_bwe)["wav"][0].cpu().numpy()
        return np.asarray(out, dtype=np.float32)

    return _run


def run_multispeaker_ref_bank(
    ema_model: VoxPureNet,
    device: torch.device,
    val_ds: VoxPureStreamingDataset,
    enable_df: bool,
    enable_bwe: bool,
) -> dict[str, float]:
    """Evaluate a speaker-balanced 16-clip fixed validation bank (ERB-only vs ERB+DF)."""
    # Pick 1 clip per distinct speaker (VCTK full-band + Italian) for balanced coverage
    by_spk: dict[str, dict] = {}
    for r in val_ds.speech:
        spk = r["speaker"]
        if spk not in by_spk and float(r.get("duration_s", 0.0)) >= 2.2:
            by_spk[spk] = r
    chosen_speech = list(by_spk.values())[:16]
    if not chosen_speech or not val_ds.noise:
        return {}

    # Mix half ACE noises (if present) and half Freesound noises deterministically
    ace_n = [r for r in val_ds.noise if "ace" in str(r.get("corpus", "")).lower()]
    fs_n = [r for r in val_ds.noise if "ace" not in str(r.get("corpus", "")).lower()]

    cln_sdrs, onset_sdrs, erb_sdrs, df_sdrs = [], [], [], []
    ema_model.eval()
    with torch.no_grad():
        for i, sp_rec in enumerate(chosen_speech):
            c, sr = sf.read(sp_rec["path"], dtype="float32")
            if c.ndim > 1:
                c = c[:, 0]
            c = np.pad(c, (0, max(0, 144000 - len(c))))[:144000]
            c = c * 0.2 / max(float(np.max(np.abs(c))), 1e-6)

            pool = ace_n if (ace_n and i % 3 == 0) else (fs_n or val_ds.noise)
            nz_rec = pool[(i * 7) % len(pool)]
            nz, _ = sf.read(nz_rec["path"], dtype="float32")
            if nz.ndim > 1:
                nz = nz[:, 0]
            nz = np.tile(nz, int(np.ceil(144000 / max(len(nz), 1))))[:144000]
            nz = nz * (np.sqrt(np.mean(c**2)) / max(float(np.sqrt(np.mean(nz**2))), 1e-6)) * (10.0 ** (-5.0 / 20.0))
            mix = (c + nz).astype(np.float32)

            t_c = torch.from_numpy(c).unsqueeze(0).to(device)
            t_m = torch.from_numpy(mix).unsqueeze(0).to(device)
            p_cln = ema_model(t_c, enable_df=enable_df, enable_bwe=enable_bwe)["wav"][0].cpu().numpy()
            c_pad = np.concatenate([np.zeros(24000, np.float32), c])
            p_on = ema_model(torch.from_numpy(c_pad).unsqueeze(0).to(device), enable_df=enable_df, enable_bwe=enable_bwe)["wav"][0].cpu().numpy()[24000:]
            p_erb = ema_model(t_m, enable_df=False, enable_bwe=enable_bwe)["wav"][0].cpu().numpy()
            p_df = ema_model(t_m, enable_df=True, enable_bwe=enable_bwe)["wav"][0].cpu().numpy()

            cln_sdrs.append(compute_si_sdr(p_cln, c))
            onset_sdrs.append(compute_si_sdr(p_on, c))
            erb_sdrs.append(compute_si_sdr(p_erb, c))
            df_sdrs.append(compute_si_sdr(p_df, c))

    mean_erb = float(np.mean(erb_sdrs))
    mean_df = float(np.mean(df_sdrs))
    return {
        "n_spk": len(chosen_speech),
        "ref_clean_sdr": round(float(np.mean(cln_sdrs)), 2),
        "ref_onset_sdr": round(float(np.mean(onset_sdrs)), 2),
        "ref_5db_erb": round(mean_erb, 2),
        "ref_5db_df": round(mean_df, 2),
        "df_gain_db": round(mean_df - mean_erb, 2),
    }


def run_real_clip_eval(
    ema_model: VoxPureNet,
    device: torch.device,
    eval_clips_dir: Path,
    out_dir: Path,
    epoch: int,
    enable_df: bool = True,
    enable_bwe: bool = False,
) -> dict[str, float]:
    clips = sorted(eval_clips_dir.rglob("*.wav"))
    if not clips:
        return {}
    enh_name = f"voxpure_ep{epoch:03d}"
    results = evaluate_clips(
        clips,
        out_dir=out_dir / f"ep{epoch:03d}",
        extra_enhancers={
            enh_name: _make_voxpure_enhancer(
                ema_model, device, use_hum_tracker=True, enable_df=enable_df, enable_bwe=enable_bwe
            ),
        },
    )
    vp = [r for r in results if r.enhancer == enh_name]
    metrics: dict[str, float] = {}
    for mic in sorted({r.mic for r in vp}):
        sub = [r for r in vp if r.mic == mic]
        speech = [r for r in sub if r.dnsmos_ovrl is not None]
        sil = next((r for r in sub if r.scenario == "room_silence"), None)
        bg = next((r for r in sub if r.scenario == "bg_voice_tv"), None)
        if speech:
            metrics[f"{mic}_ovrl"] = round(float(np.mean([r.dnsmos_ovrl for r in speech])), 3)
            metrics[f"{mic}_sig"] = round(float(np.mean([r.dnsmos_sig for r in speech])), 3)
            metrics[f"{mic}_bak"] = round(float(np.mean([r.dnsmos_bak for r in speech])), 3)
        if sil:
            metrics[f"{mic}_sil_rms"] = sil.out_rms_dbfs
            metrics[f"{mic}_hum50_abs"] = sil.out_hum50_abs_dbfs
        if bg and bg.bg_only_rms_dbfs is not None:
            metrics[f"{mic}_bg_rms"] = bg.bg_only_rms_dbfs
    return metrics


def _build_phase_configs(phase: str) -> tuple[DegradationConfig, VoxPureCompositeLoss]:
    if phase == "A":
        deg = DegradationConfig(
            p_clean_identity=0.25,
            p_digital_silence=0.02,
            p_noise_only=0.08,
            p_bg_voice_only=0.00,
            p_primary_noise=0.65,
            p_primary_bg_voice=0.00,
            p_primary_bg_and_noise=0.00,
            hum_prob=0.30,
            whine_prob=0.15,
            hiss_prob=0.30,
            rumble_prob=0.20,
            reverb_prob=0.00,
            eq_prob=0.00,
            bandlimit_prob=0.00,
            clip_prob=0.00,
            agc_pump_prob=0.00,
            clean_additive_frac=0.50,
            snr_min_db=-2.0,
            snr_max_db=15.0,
        )
        loss = VoxPureCompositeLoss(df_cplx_weight=0.0, erb_irm_weight=1.0, sisdr_weight=0.05)
    elif phase in {"B", "B2"}:
        deg = DegradationConfig(
            p_clean_identity=0.20,
            p_digital_silence=0.01,
            p_noise_only=0.09,
            p_bg_voice_only=0.05,
            p_primary_noise=0.55,
            p_primary_bg_voice=0.05,
            p_primary_bg_and_noise=0.05,
            hum_prob=0.40,
            whine_prob=0.20,
            hiss_prob=0.40,
            rumble_prob=0.25,
            reverb_prob=0.40,
            eq_prob=0.35,
            eq_affect_target=True,
            bandlimit_prob=0.10,
            bandlimit_affect_target=True,
            clip_prob=0.08,
            agc_pump_prob=0.10,
            clean_additive_frac=0.40,
            bg_prefix_prob=0.50,
            snr_min_db=-2.0,
            snr_max_db=22.0,
            sir_min_db=0.0,
            sir_max_db=16.0,
        )
        loss = VoxPureCompositeLoss(
            spec_weight=3.0,
            cplx_weight=3.0,
            df_cplx_weight=4.0,
            wav_l1_weight=2.0,
            sisdr_weight=0.12,
            erb_irm_weight=0.50,
            silence_weight=0.35,
            vad_weight=0.20,
            vad_int_weight=0.15,
            clean_bce_weight=0.35,
            df_clean_reg_weight=0.01,
        )
    else:  # Phase C: Primary Near-Field Voice Isolation + Speech Preservation (Astra 6.3 High recipe)
        deg = DegradationConfig(
            p_clean_identity=0.18,
            p_digital_silence=0.01,
            p_noise_only=0.07,
            p_bg_voice_only=0.16,
            p_primary_noise=0.36,
            p_primary_bg_voice=0.12,
            p_primary_bg_and_noise=0.10,
            hum_prob=0.40,
            whine_prob=0.20,
            hiss_prob=0.40,
            rumble_prob=0.25,
            reverb_prob=0.45,
            eq_prob=0.40,
            eq_affect_target=True,
            bandlimit_prob=0.10,
            bandlimit_affect_target=True,
            clip_prob=0.08,
            agc_pump_prob=0.10,
            clean_additive_frac=0.60,
            bg_prefix_prob=0.80,
            snr_min_db=-2.0,
            snr_max_db=20.0,
            sir_min_db=0.0,
            sir_max_db=15.0,
        )
        loss = VoxPureCompositeLoss(
            under_weight=2.5,
            over_weight=1.0,
            spec_weight=4.0,
            cplx_weight=3.0,
            df_cplx_weight=2.0,
            wav_l1_weight=2.0,
            sisdr_weight=0.12,
            silence_weight=0.80,
            bg_prefix_weight=0.30,
            clean_id_weight=0.15,
            clean_sdr_weight=0.03,
            onset_weight=0.15,
            erb_irm_weight=0.50,
            vad_weight=0.50,
            vad_int_weight=0.20,
            clean_bce_weight=0.35,
            df_clean_reg_weight=0.01,
        )
    return deg, loss


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train VoxPureNet v3.1 (Phase A / B / B2 / C)")
    parser.add_argument("--manifests-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--eval-clips-dir", type=Path, default=Path("data/eval_clips"))
    parser.add_argument("--save-dir", type=Path, default=Path("checkpoints/voxpure_v3"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--samples-per-epoch", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4, help="Backbone peak LR")
    parser.add_argument("--df-lr", type=float, default=None, help="Optional higher peak LR for DF branch")
    parser.add_argument("--freeze-backbone-steps", type=int, default=0)
    parser.add_argument("--ema-max-decay", type=float, default=0.995)
    parser.add_argument("--base-channels", type=int, default=48)
    parser.add_argument("--dp-hidden", type=int, default=64)
    parser.add_argument("--n-dp-blocks", type=int, default=3)
    parser.add_argument("--df-channels", type=int, default=32)
    parser.add_argument("--df-hidden", type=int, default=64)
    parser.add_argument("--phase", type=str, choices=["A", "B", "B2", "C"], default="B2")
    parser.add_argument("--enable-bwe", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--init-weights", type=Path, default=None)
    parser.add_argument("--reset-df-out", action="store_true", help="Keep final DF proj zero-init on warm-start")
    parser.add_argument("--eval-every", type=int, default=2)
    args = parser.parse_args(argv)

    os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.save_dir.mkdir(parents=True, exist_ok=True)

    enable_df = args.phase != "A"
    enable_bwe = bool(args.enable_bwe)
    deg_cfg, loss_fn = _build_phase_configs(args.phase)
    loss_fn = loss_fn.to(device)

    train_ds = VoxPureStreamingDataset(
        args.manifests_dir,
        split="train",
        segment_s=3.0,
        samples_per_epoch=args.samples_per_epoch,
        deg_cfg=deg_cfg,
    )
    val_ds = VoxPureStreamingDataset(
        args.manifests_dir,
        split="val",
        segment_s=3.0,
        deg_cfg=deg_cfg,
        hum_tracker_prob=0.0,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        prefetch_factor=2 if args.num_workers > 0 else None,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        worker_init_fn=_worker_init_fn,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=max(1, args.num_workers // 2),
        prefetch_factor=2,
        pin_memory=device.type == "cuda",
        worker_init_fn=_worker_init_fn,
    )

    model_cfg = VoxPureConfig(
        base_channels=args.base_channels,
        dp_hidden=args.dp_hidden,
        n_dp_blocks=args.n_dp_blocks,
        df_channels=args.df_channels,
        df_hidden=args.df_hidden,
    )
    model = VoxPureNet(model_cfg).to(device)

    if args.init_weights is not None and args.init_weights.exists():
        _load_warm_start(model, args.init_weights, device, reset_df_out=args.reset_df_out)

    ema_model = copy.deepcopy(model).eval()

    # Differential parameter groups (DF branch vs ERB/backbone)
    df_lr = args.df_lr if args.df_lr is not None else args.lr
    df_params, bb_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(("df_",)):
            df_params.append(p)
        else:
            bb_params.append(p)

    opt = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": args.lr},
            {"params": df_params, "lr": df_lr},
        ],
        weight_decay=1e-2,
    )

    total_steps = args.epochs * len(train_loader)
    warmup_steps = min(200, total_steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    start_epoch = 1
    global_step = 0
    best_val_loss = float("inf")
    best_real_ovrl = -1.0
    best_5db_sdr = -99.0
    best_bg_iso = 0.0  # more negative dBFS is better!

    if args.resume is not None and args.resume.exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        ema_model.load_state_dict(ckpt.get("ema_model", ckpt["model"]))
        if "opt" in ckpt and args.phase == ckpt.get("phase", args.phase):
            opt.load_state_dict(ckpt["opt"])
            sched.load_state_dict(ckpt["sched"])
            start_epoch = int(ckpt["epoch"]) + 1
            global_step = int(ckpt.get("global_step", 0))
            best_val_loss = float(ckpt.get("best_val_loss", best_val_loss))
        console.print(f"[cyan]Ripreso checkpoint da {args.resume} (epoca {start_epoch})[/cyan]")

    console.print(
        f"[bold green]VoxPureNet v3.1 Phase {args.phase}[/bold green] (df={enable_df}, bwe={enable_bwe}) | "
        f"params={model.count_parameters():,} | lr_bb={args.lr:.1e}, lr_df={df_lr:.1e} | "
        f"freeze_bb={args.freeze_backbone_steps} steps | train={len(train_ds)} clips/ep"
    )

    history_path = args.save_dir / "history.jsonl"

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        running: dict[str, float] = {}
        n_batches = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            # Freeze/unfreeze ERB backbone cleanly during initial DF warmup steps
            freeze_now = global_step < args.freeze_backbone_steps
            for p in bb_params:
                p.requires_grad_(not freeze_now)

            mix = batch["mix"].to(device, non_blocking=True)
            tgt = batch["target"].to(device, non_blocking=True)
            tp = batch["target_present"].to(device, non_blocking=True)
            cp = batch["is_clean_pass"].to(device, non_blocking=True)
            bw = batch["max_valid_hz"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(mix, enable_df=enable_df, enable_bwe=enable_bwe)
                losses = loss_fn(
                    out, tgt, mix_wav=mix, target_present=tp, is_clean_pass=cp, max_valid_hz=bw
                )

            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            global_step += 1
            ema_decay = min(args.ema_max_decay, (1.0 + global_step) / (10.0 + global_step))
            _update_ema(ema_model, model, decay=ema_decay)

            for k, v in losses.items():
                running[k] = running.get(k, 0.0) + float(v.item())
            n_batches += 1

            if step_idx % 100 == 0 or step_idx == len(train_loader):
                dt = time.perf_counter() - t_ep
                console.print(
                    f"Ep {epoch:02d}/{args.epochs} [{step_idx:4d}/{len(train_loader)}] "
                    f"lr_df={sched.get_last_lr()[1]:.2e} | tot={running['total']/n_batches:.4f} "
                    f"mag={running['mag']/n_batches:.4f} df_c={running['df_cplx']/n_batches:.4f} "
                    f"sil={running['silence']/n_batches:.4f} ({dt:.1f}s)"
                )

        # Validation
        ema_model.eval()
        val_losses: dict[str, float] = {}
        val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                mix = batch["mix"].to(device, non_blocking=True)
                tgt = batch["target"].to(device, non_blocking=True)
                tp = batch["target_present"].to(device, non_blocking=True)
                cp = batch["is_clean_pass"].to(device, non_blocking=True)
                bw = batch["max_valid_hz"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out = ema_model(mix, enable_df=enable_df, enable_bwe=enable_bwe)
                    losses = loss_fn(
                        out, tgt, mix_wav=mix, target_present=tp, is_clean_pass=cp, max_valid_hz=bw
                    )
                for k, v in losses.items():
                    val_losses[k] = val_losses.get(k, 0.0) + float(v.item())
                val_batches += 1

        val_avg = {k: round(v / max(val_batches, 1), 4) for k, v in val_losses.items()}
        console.print(
            f"[bold cyan]Val Ep {epoch:02d}[/bold cyan] | "
            f"tot={val_avg['total']:.4f} mag={val_avg['mag']:.4f} df_c={val_avg['df_cplx']:.4f} "
            f"irm={val_avg['erb_irm']:.4f} sisdr={25.0 - val_avg['sisdr']:.2f}dB"
        )

        ref_metrics = run_multispeaker_ref_bank(ema_model, device, val_ds, enable_df, enable_bwe)
        if ref_metrics:
            console.print(f"[bold yellow]Ref Bank Ep {epoch:02d}[/bold yellow] | {ref_metrics}")

        real_metrics: dict[str, float] = {}
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            real_metrics = run_real_clip_eval(
                ema_model,
                device,
                args.eval_clips_dir,
                args.save_dir / "real_eval",
                epoch,
                enable_df=enable_df,
                enable_bwe=enable_bwe,
            )
            if real_metrics:
                console.print(f"[bold magenta]Real Mics Ep {epoch:02d}[/bold magenta] | {real_metrics}")

        ckpt_payload = {
            "epoch": epoch,
            "phase": args.phase,
            "enable_df": enable_df,
            "enable_bwe": enable_bwe,
            "global_step": global_step,
            "best_val_loss": min(best_val_loss, val_avg["total"]),
            "model_cfg": model_cfg.__dict__,
            "model": model.state_dict(),
            "ema_model": ema_model.state_dict(),
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "val_metrics": val_avg,
            "ref_metrics": ref_metrics,
            "real_metrics": real_metrics,
        }
        torch.save(ckpt_payload, args.save_dir / "latest.pt")
        if val_avg["total"] < best_val_loss:
            best_val_loss = val_avg["total"]
            torch.save(ckpt_payload, args.save_dir / "best.pt")
            console.print(f"[bold green]★ Nuovo best.pt (val_total={best_val_loss:.4f})[/bold green]")

        if ref_metrics and ref_metrics.get("ref_5db_df", -99.0) > best_5db_sdr:
            best_5db_sdr = ref_metrics["ref_5db_df"]
            torch.save(ckpt_payload, args.save_dir / "best_5db.pt")
            console.print(
                f"[bold green]★ Nuovo best_5db.pt (5dB_df={best_5db_sdr:.2f} dB, "
                f"df_gain={ref_metrics.get('df_gain_db', 0):+.2f} dB)[/bold green]"
            )

        if real_metrics and "apple_usbc_35mm_ovrl" in real_metrics:
            avg_ovrl = 0.5 * (
                real_metrics["apple_usbc_35mm_ovrl"]
                + real_metrics.get("ps3_eye_ovrl", real_metrics["apple_usbc_35mm_ovrl"])
            )
            if avg_ovrl > best_real_ovrl:
                best_real_ovrl = avg_ovrl
                torch.save(ckpt_payload, args.save_dir / "best_real_ovrl.pt")
                console.print(f"[bold green]★ Nuovo best_real_ovrl.pt (avg_ovrl={best_real_ovrl:.3f})[/bold green]")

            bg_a = real_metrics.get("apple_usbc_35mm_bg_rms", 0.0)
            bg_p = real_metrics.get("ps3_eye_bg_rms", 0.0)
            avg_bg = 0.5 * (bg_a + bg_p)
            if avg_bg < best_bg_iso and real_metrics.get("apple_usbc_35mm_sig", 0.0) >= 3.20:
                best_bg_iso = avg_bg
                torch.save(ckpt_payload, args.save_dir / "best_bg_iso.pt")
                console.print(f"[bold green]★ Nuovo best_bg_iso.pt (avg_bg={best_bg_iso:.1f} dBFS)[/bold green]")

        with history_path.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "epoch": epoch,
                        "train_total": round(running["total"] / max(n_batches, 1), 4),
                        "val": val_avg,
                        "ref": ref_metrics,
                        "real": real_metrics,
                    }
                )
                + "\n"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
