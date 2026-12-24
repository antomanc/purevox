"""VoxPure V4 Phase 5A (PS3/Weak-Speech/Phase-Reliability) & Phase 5B (Frozen WavLM Base+ Perceptual).

Implements Astra 6.3 High's exact §5 blueprint:
- `--stage 5A` (2,000 updates, ~10 min):
  - Activates `phase_reliability_gate=True` (eliminates 16 kHz PS3-Eye upper-band phase trap!)
  - Activates `real_mic_sim=True` (55% full, 25% 48->16->48, 10% 48->24->48, 10% analog LP)
  - 15% whisper/laugh/weak-speech stress with pre-gain-drop activity preservation
  - Adds `0.20*L_keep + 0.12*L_onset + 0.20*L_HF` speech-preservation losses!
- `--stage 5B` (6,000 updates, ~40 min):
  - Adds frozen `torchaudio.pipelines.WAVLM_BASE_PLUS` convolution-dominant perceptual loss
    (`0.60*D_conv + 0.25*D_1 + 0.15*D_3`), ramping `lambda_w: 0 -> 0.15` over 750 steps!
- Logs BOTH Dev48 + full Real Mics (Apple + PS3 Eye) + the exact 3 perceptual failure windows
  Astra audited (Apple laugh 9.0-9.96s, PS3 whisper 4.5-5.15s, PS3 clean 1.9-2.7s)!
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

from voxpure.data.dataset_v4 import V4MixConfig, VoxPureV4Dataset
from voxpure.losses.v4_loss import VoxPureV4Loss
from voxpure.losses.v4_perceptual import SpeechPreservationLoss, WavLMPerceptualLoss
from voxpure.models.voxpure_v4 import VoxPureV4Config, VoxPureV4Net
from voxpure.train.train_v4 import (
    _update_ema,
    _worker_init_fn,
    run_real_mic_eval,
    run_v4_diagnostics,
)

console = Console()


def _measure_failure_windows(eval_dir: Path, enh_name: str) -> dict[str, float]:
    """Measure ALL critical speech-preservation failure intervals audited by Astra 6.3 High."""
    out: dict[str, float] = {}
    checks = [
        ("apple_laugh_db", f"{enh_name}/apple_usbc_35mm/20261222_164626_whisper_laugh.wav", 9.00, 9.96),
        ("apple_s_init_db", f"{enh_name}/apple_usbc_35mm/20261222_164626_whisper_laugh.wav", 4.70, 4.90),
        ("ps3_clean1_db", f"{enh_name}/ps3_eye/20261222_164626_clean_speech.wav", 1.90, 2.70),
        ("ps3_sassi_db", f"{enh_name}/ps3_eye/20261222_164626_whisper_laugh.wav", 4.50, 5.15),
        ("ps3_knocks_rec_db", f"{enh_name}/ps3_eye/20261222_164626_impulsive_knocks.wav", 4.70, 5.10),
        ("ps3_laugh_db", f"{enh_name}/ps3_eye/20261222_164626_whisper_laugh.wav", 9.00, 9.96),
    ]
    for key, rel, t0, t1 in checks:
        p = eval_dir / rel
        if p.exists():
            x, sr = sf.read(p, dtype="float32")
            seg = x[int(t0 * sr) : int(t1 * sr)]
            rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
            out[key] = round(20.0 * math.log10(rms + 1e-12), 1)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, choices=["5A", "5B", "5C"], required=True)
    parser.add_argument("--init-weights", type=Path, required=True)
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument("--manifests-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--eval-clips-dir", type=Path, default=Path("data/eval_clips"))
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--microbatch", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lambda-wavlm", type=float, default=0.15)
    parser.add_argument("--wavlm-ramp-steps", type=int, default=750)
    parser.add_argument("--wavlm-examples", type=int, default=4)
    parser.add_argument("--eval-every-steps", type=int, default=1000)
    parser.add_argument("--under-weight", type=float, default=None)
    parser.add_argument("--over-weight", type=float, default=1.0)
    parser.add_argument("--silence-weight", type=float, default=0.45)
    parser.add_argument("--bg-prefix-weight", type=float, default=0.25)
    args = parser.parse_args(argv)

    os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.save_dir.mkdir(parents=True, exist_ok=True)

    is_5b = args.stage == "5B"
    is_5c = args.stage == "5C"
    max_steps = args.max_steps or (6000 if is_5b else (3600 if is_5c else 2000))
    microbatch = args.microbatch or (8 if is_5b else 12)
    grad_accum = args.grad_accum or (3 if is_5b else 2)
    peak_lr = args.lr or (3e-5 if (is_5b or is_5c) else 6e-5)
    final_lr_ratio = (5e-6 / peak_lr) if (is_5b or is_5c) else (3e-5 / peak_lr)
    warmup = 250 if is_5b else 150
    ema_max = 0.9985 if is_5b else 0.998

    if is_5c or is_5b:
        # Clean scrubbed Astra §3 Phase 5C distribution (curated laughter + real whisper + VocalSet!)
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
    else:
        mix_cfg = V4MixConfig(
            p_clean_identity=0.10,
            p_additive_noise=0.26,
            p_impulsive_overlap=0.18,
            p_competing_voice=0.12,
            p_competing_and_noise=0.10,
            p_bg_voice_only=0.06,
            p_noise_only=0.03,
            p_whisper_stress=0.15,
            reverb_prob=0.35,
            hum_prob=0.25,
            whine_prob=0.15,
            hiss_prob=0.30,
            rumble_prob=0.20,
            eq_prob=0.30,
            bandlimit_prob=0.0,
            real_mic_sim=True,
            clip_prob=0.06,
            gain_drop_prob=0.12,
            bg_prefix_prob=0.70,
        )

    train_ds = VoxPureV4Dataset(
        args.manifests_dir, split="train", segment_s=3.0, samples_per_epoch=200_000, mix_cfg=mix_cfg
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=microbatch,
        shuffle=False,
        num_workers=3,
        prefetch_factor=1,
        pin_memory=device.type == "cuda",
        persistent_workers=True,
        worker_init_fn=_worker_init_fn,
        drop_last=True,
    )

    ck = torch.load(args.init_weights, map_location=device, weights_only=False)
    cfg_dict = dict(ck["model_cfg"])
    cfg_dict["phase_reliability_gate"] = True  # ENABLE smooth reliability-gated phase features!
    model_cfg = VoxPureV4Config(**cfg_dict)
    model = VoxPureV4Net(model_cfg).to(device)
    model.load_state_dict(ck.get("ema_model", ck["model"]))
    ema_model = copy.deepcopy(model).eval()

    base_loss = VoxPureV4Loss(
        under_weight=args.under_weight if args.under_weight is not None else (1.9 if (is_5c or is_5b) else 1.7),
        over_weight=args.over_weight,
        spec_weight=2.5,
        cplx_weight=3.0,
        df_cplx_weight=2.5,
        phase_diff_weight=0.15,
        wav_l1_weight=1.0,
        sisdr_weight=0.15,
        coarse_gain_weight=0.25,
        silence_weight=args.silence_weight,
        bg_prefix_weight=args.bg_prefix_weight,
        impulse_pres_weight=0.50 if (is_5c or is_5b) else 0.40,
        vad_weight=0.25,
        vad_int_weight=0.15,
    ).to(device)
    w_keep = 0.30 if (is_5c or is_5b) else 0.20
    w_onset = 0.20 if (is_5c or is_5b) else 0.12
    w_hf = 0.20
    pres_loss = SpeechPreservationLoss(sr=48000).to(device)
    wavlm_loss = WavLMPerceptualLoss(device=device) if is_5b else None

    opt = torch.optim.AdamW(model.parameters(), lr=peak_lr, weight_decay=1e-2)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(max(1, warmup))
        prog = (step - warmup) / float(max(1, max_steps - warmup))
        return final_lr_ratio + (1.0 - final_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    console.print(
        f"[bold green]VoxPure V4 Phase {args.stage}[/bold green] (phase_rel_gate=True, real_mic_sim=True, "
        f"wavlm={is_5b}) | eff_bs={microbatch}x{grad_accum}={microbatch*grad_accum} | "
        f"lr={peak_lr:.1e} | steps={max_steps} | init={args.init_weights}"
    )

    history_path = args.save_dir / "history.jsonl"
    data_iter = iter(train_loader)
    t_log = time.perf_counter()
    running: dict[str, float] = {}
    n_logged = 0
    best_avg_ovrl = -1.0
    best_5db = -99.0

    model.train()
    for global_step in range(1, max_steps + 1):
        opt.zero_grad(set_to_none=True)
        lam_w = (
            args.lambda_wavlm * min(1.0, float(global_step) / float(max(1, args.wavlm_ramp_steps)))
            if is_5b
            else 0.0
        )
        step_log: dict[str, float] = {}

        for _ in range(grad_accum):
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
            act20 = batch["speech_active_20ms"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(mix, df_stage="C", use_clean_bypass=True)
                l4 = base_loss(
                    out, tgt, mix_wav=mix, impulse_wav=imp, target_present=tp,
                    is_clean_pass=cp, max_valid_hz=bw, clean_frame_tgt=cft,
                )
                l_pr = pres_loss(
                    out["wav"], tgt, mix, imp, tp, bw, speech_active_20ms=act20
                )
                tot = l4["total"] + w_keep * l_pr["l_keep"] + w_onset * l_pr["l_onset"] + w_hf * l_pr["l_hf"]

            if wavlm_loss is not None and lam_w > 0.0:
                l_w = wavlm_loss(out["wav"], tgt, tp, cp, max_examples=args.wavlm_examples)
                tot = tot + lam_w * l_w
            else:
                l_w = tot.new_tensor(0.0)

            (tot / float(grad_accum)).backward()

            step_log["tot"] = step_log.get("tot", 0.0) + float(tot.item()) / grad_accum
            step_log["sdr"] = step_log.get("sdr", 0.0) + (25.0 - float(l4["sisdr"].item())) / grad_accum
            step_log["keep"] = step_log.get("keep", 0.0) + float(l_pr["l_keep"].item()) / grad_accum
            step_log["onset"] = step_log.get("onset", 0.0) + float(l_pr["l_onset"].item()) / grad_accum
            step_log["wavlm"] = step_log.get("wavlm", 0.0) + float(l_w.item()) / grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        ema_decay = min(ema_max, (1.0 + global_step) / (10.0 + global_step))
        _update_ema(ema_model, model, decay=ema_decay)

        for k, v in step_log.items():
            running[k] = running.get(k, 0.0) + v
        n_logged += 1

        if global_step % 100 == 0 or global_step == 50:
            dt = time.perf_counter() - t_log
            vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            console.print(
                f"[{args.stage}] Step {global_step:5d}/{max_steps} lr={sched.get_last_lr()[0]:.2e} | "
                f"tot={running['tot']/n_logged:.3f} sdr={running['sdr']/n_logged:.2f}dB "
                f"keep={running['keep']/n_logged:.3f} on={running['onset']/n_logged:.3f} "
                f"wlm={running['wavlm']/n_logged:.3f} (λ={lam_w:.3f}) | {dt:.1f}s ({vram:.1f}GB)"
            )
            running.clear()
            n_logged = 0
            t_log = time.perf_counter()

        if global_step % args.eval_every_steps == 0 or global_step == max_steps:
            diag = run_v4_diagnostics(ema_model, device, args.manifests_dir, use_clean_bypass=True, max_clips=48)
            console.print(f"[bold yellow]Dev Diag Step {global_step}[/bold yellow] | {diag}")
            real_m = run_real_mic_eval(
                ema_model, device, args.eval_clips_dir, args.save_dir / "real_eval", global_step, use_clean_bypass=True
            )
            fw = _measure_failure_windows(args.save_dir / "real_eval" / f"s{global_step:06d}", f"voxpure_v4_s{global_step:06d}")
            console.print(f"[bold magenta]Real Mics Step {global_step}[/bold magenta] | {real_m}")
            console.print(f"[bold cyan]Failure Windows Step {global_step}[/bold cyan] | {fw}")

            payload = {
                "global_step": global_step,
                "stage": args.stage,
                "model_cfg": model_cfg.__dict__,
                "model": model.state_dict(),
                "ema_model": ema_model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "diag": diag,
                "real_metrics": real_m,
                "failure_windows": fw,
            }
            torch.save(payload, args.save_dir / "latest.pt")
            torch.save(payload, args.save_dir / f"step_{global_step:05d}.pt")

            if diag.get("five_tap_sdr", -99.0) > best_5db:
                best_5db = diag["five_tap_sdr"]
                torch.save(payload, args.save_dir / "best_5db.pt")

            if "apple_usbc_35mm_ovrl" in real_m and "ps3_eye_ovrl" in real_m:
                avg_o = 0.5 * (real_m["apple_usbc_35mm_ovrl"] + real_m["ps3_eye_ovrl"])
                if avg_o > best_avg_ovrl:
                    best_avg_ovrl = avg_o
                    torch.save(payload, args.save_dir / "best_real_ovrl.pt")
                    console.print(
                        f"[bold green]★ Nuovo best_real_ovrl.pt "
                        f"(Apple={real_m['apple_usbc_35mm_ovrl']:.3f}, PS3={real_m['ps3_eye_ovrl']:.3f}, avg={avg_o:.3f})[/bold green]"
                    )

            with history_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step": global_step, "diag": diag, "real": real_m, "fw": fw}) + "\n")
            model.train()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
