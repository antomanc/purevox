"""Export trained VoxPure V4 checkpoints to stateful streaming ONNX (blind, enrolled, speaker encoder)."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

from voxpure.dsp.frontend import VoxPureStreamer
from voxpure.models.speaker_encoder import SpeakerEnrollmentEncoder
from voxpure.models.voxpure_v4 import VoxPureV4Config, VoxPureV4Net


class StatefulV4BlindOnnxStep(nn.Module):
    def __init__(self, model: VoxPureV4Net, use_clean_bypass: bool = True) -> None:
        super().__init__()
        self.model = model
        self.use_clean_bypass = use_clean_bypass

    def forward(
        self,
        spec_re: torch.Tensor,
        spec_im: torch.Tensor,
        s0: torch.Tensor,
        s1: torch.Tensor,
        s2: torch.Tensor,
        s3: torch.Tensor,
        s4: torch.Tensor,
        s5: torch.Tensor,
        s6: torch.Tensor,
        s7: torch.Tensor,
        s8: torch.Tensor,
        s9: torch.Tensor,
        s10: torch.Tensor,
        s11: torch.Tensor,
        s12: torch.Tensor,
        s13: torch.Tensor,
        s14: torch.Tensor,
        s15: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        out_re, out_im, vad, ns = self.model.step_frame(
            spec_re,
            spec_im,
            [s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15],
            use_clean_bypass=self.use_clean_bypass,
        )
        return (out_re, out_im, vad, *ns)


class StatefulV4EnrolledOnnxStep(nn.Module):
    def __init__(self, model: VoxPureV4Net, use_clean_bypass: bool = True) -> None:
        super().__init__()
        self.model = model
        self.use_clean_bypass = use_clean_bypass

    def forward(
        self,
        spec_re: torch.Tensor,
        spec_im: torch.Tensor,
        spk_emb: torch.Tensor,
        spk_valid: torch.Tensor,
        s0: torch.Tensor,
        s1: torch.Tensor,
        s2: torch.Tensor,
        s3: torch.Tensor,
        s4: torch.Tensor,
        s5: torch.Tensor,
        s6: torch.Tensor,
        s7: torch.Tensor,
        s8: torch.Tensor,
        s9: torch.Tensor,
        s10: torch.Tensor,
        s11: torch.Tensor,
        s12: torch.Tensor,
        s13: torch.Tensor,
        s14: torch.Tensor,
        s15: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        out_re, out_im, vad, ns = self.model.step_frame(
            spec_re,
            spec_im,
            [s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15],
            spk_emb=spk_emb,
            spk_valid=spk_valid,
            use_clean_bypass=self.use_clean_bypass,
        )
        return (out_re, out_im, vad, *ns)


class SpeakerEncoderOnnxWrapper(nn.Module):
    """ONNX-safe wrapper for SpeakerEnrollmentEncoder (replaces complex STFT with exact real Conv1d DFT).

    Input: `wav_48k` of shape (1, L) where L >= 48000 (e.g., 3s = 144000 samples).
    Output: `spk_emb` of shape (1, 128), L2-normalized.
    """

    def __init__(self, encoder: SpeakerEnrollmentEncoder) -> None:
        super().__init__()
        self.encoder = encoder
        n_fft = encoder.n_fft
        n_bins = n_fft // 2 + 1
        win = encoder.window.detach().cpu().float()
        t = torch.arange(n_fft, dtype=torch.float32)
        k = torch.arange(n_bins, dtype=torch.float32)[:, None]
        angle = 2.0 * math.pi * k * t[None, :] / float(n_fft)
        cos_k = (torch.cos(angle) * win[None, :]).unsqueeze(1)  # (257, 1, 512)
        sin_k = (-torch.sin(angle) * win[None, :]).unsqueeze(1)  # (257, 1, 512)
        self.register_buffer("dft_cos", cos_k)
        self.register_buffer("dft_sin", sin_k)

    def forward(self, wav_48k: torch.Tensor) -> torch.Tensor:
        x16 = self.encoder.resample(wav_48k)  # (B, L16)
        pad = self.encoder.n_fft // 2
        # Match torch.stft default center=True reflect padding
        x_pad = F.pad(x16.unsqueeze(1), (pad, pad), mode="reflect")
        re = F.conv1d(x_pad, self.dft_cos, stride=self.encoder.hop)
        im = F.conv1d(x_pad, self.dft_sin, stride=self.encoder.hop)
        pow_spec = re * re + im * im  # (B, 257, T)
        mel = torch.matmul(pow_spec.transpose(1, 2), self.encoder.mel_fb).transpose(1, 2)
        log_mel = torch.log(mel.clamp_min(1e-7))
        log_mel = log_mel - log_mel.mean(dim=-1, keepdim=True)
        return self.encoder.forward_from_mel(log_mel)


def _load_state_dict(ckpt: dict, prefer_encoder: bool = False) -> dict:
    if prefer_encoder:
        for k in ("ema_encoder", "encoder"):
            if k in ckpt and ckpt[k] is not None:
                return ckpt[k]
    for k in ("ema_model", "model", "ema_encoder", "encoder"):
        if k in ckpt and ckpt[k] is not None:
            return ckpt[k]
    raise KeyError(f"Checkpoint missing model weights; keys={list(ckpt.keys())}")


def export_step_model(ckpt_path: Path, out_path: Path, mode: str, verify_frames: int) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = VoxPureV4Config(**ckpt["model_cfg"])
    model = VoxPureV4Net(cfg).eval()
    model.load_state_dict(_load_state_dict(ckpt))

    st = model.init_state(1, "cpu")
    dre = torch.randn(1, cfg.n_fft // 2 + 1) * 0.1
    dim = torch.randn(1, cfg.n_fft // 2 + 1) * 0.1
    out_n = ["out_re", "out_im", "vad"] + [f"ns{i}" for i in range(len(st))]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if mode == "blind":
        wrapper = StatefulV4BlindOnnxStep(model).eval()
        in_n = ["spec_re", "spec_im"] + [f"s{i}" for i in range(len(st))]
        dummy = (dre, dim, *st)
    elif mode == "enrolled":
        wrapper = StatefulV4EnrolledOnnxStep(model).eval()
        in_n = ["spec_re", "spec_im", "spk_emb", "spk_valid"] + [f"s{i}" for i in range(len(st))]
        d_emb = F.normalize(torch.randn(1, cfg.spk_emb_dim), dim=-1)
        d_val = torch.ones(1, dtype=torch.float32)
        dummy = (dre, dim, d_emb, d_val, *st)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    torch.onnx.export(
        wrapper,
        dummy,
        str(out_path),
        input_names=in_n,
        output_names=out_n,
        opset_version=17,
        dynamo=False,
    )
    mb = out_path.stat().st_size / 1e6
    print(f"Exported V4 {mode} stateful ONNX: {out_path} ({mb:.2f} MB)")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(out_path), sess_options=opts, providers=["CPUExecutionProvider"])

    torch.manual_seed(42)
    wav = torch.randn(1, cfg.hop_length * verify_frames) * 0.1
    sp = model.stft.stft(wav)
    pt_st = model.init_state(1, "cpu")
    ort_st = [t.numpy() for t in model.init_state(1, "cpu")]
    emb = F.normalize(torch.randn(1, cfg.spk_emb_dim), dim=-1) if mode == "enrolled" else None
    sv = torch.ones(1, dtype=torch.float32) if mode == "enrolled" else None

    max_spec, max_vad = 0.0, 0.0
    lats = []
    for fi in range(verify_frames):
        r, im = sp[:, :, fi].real, sp[:, :, fi].imag
        with torch.no_grad():
            pr, pi, pv, pt_st = model.step_frame(r, im, pt_st, spk_emb=emb, spk_valid=sv)
        feed = {"spec_re": r.numpy(), "spec_im": im.numpy(), **{f"s{i}": a for i, a in enumerate(ort_st)}}
        if mode == "enrolled":
            feed["spk_emb"] = emb.numpy()
            feed["spk_valid"] = sv.numpy()
        t0 = time.perf_counter()
        oo = sess.run(None, feed)
        lats.append((time.perf_counter() - t0) * 1000.0)
        ort_st = oo[3:]
        max_spec = max(max_spec, float(np.max(np.abs(pr.numpy() - oo[0]))), float(np.max(np.abs(pi.numpy() - oo[1]))))
        max_vad = max(max_vad, float(np.max(np.abs(pv.numpy() - oo[2]))))

    # Full end-to-end VoxPureStreamer waveform parity (ONNX vs PyTorch batch!)
    streamer_onnx = VoxPureStreamer(
        onnx_path=out_path,
        lookahead_frames=cfg.lookahead_frames,
        use_hum_tracker=False,
        use_startup_dc_guard=False,
        spk_emb=emb,
        spk_valid=1.0 if mode == "enrolled" else 0.0,
    )
    y_onnx = streamer_onnx.process_waveform(wav[0].numpy())
    with torch.no_grad():
        y_pt = model(wav, spk_emb=emb, spk_valid=sv)["wav"][0].numpy()
    wav_parity = float(np.max(np.abs(y_pt - y_onnx)))

    arr = np.array(lats[10:])
    metrics = {
        "mode": mode,
        "onnx_path": str(out_path),
        "size_mb": round(mb, 3),
        "params": model.count_parameters(),
        "max_spec_diff": max_spec,
        "max_vad_diff": max_vad,
        "e2e_wav_parity": wav_parity,
        "cpu_1core_mean_ms": float(arr.mean()),
        "cpu_1core_p50_ms": float(np.median(arr)),
        "cpu_1core_p99_ms": float(np.percentile(arr, 99)),
        "rtf_1core": float(arr.mean() / 10.0),
    }
    print(
        f"Parity OK ({mode}): max_spec={max_spec:.2e}, max_vad={max_vad:.2e}, e2e_wav={wav_parity:.2e}\n"
        f"1-core CPU latency (per 10 ms hop): mean={arr.mean():.3f} ms, "
        f"p50={np.median(arr):.3f} ms, p99={np.percentile(arr, 99):.3f} ms (RTF={arr.mean()/10.0:.3f})"
    )
    assert max_spec < 1e-4 and max_vad < 1e-4 and wav_parity < 1e-4
    return metrics


def export_speaker_encoder(ckpt_path: Path, out_path: Path) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    enc = SpeakerEnrollmentEncoder().eval()
    enc.load_state_dict(_load_state_dict(ckpt, prefer_encoder=True))
    wrapper = SpeakerEncoderOnnxWrapper(enc).eval()

    dummy = torch.randn(1, 48000 * 3) * 0.1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(out_path),
        input_names=["wav_48k"],
        output_names=["spk_emb"],
        dynamic_axes={"wav_48k": {1: "num_samples"}},
        opset_version=17,
        dynamo=False,
    )
    mb = out_path.stat().st_size / 1e6
    print(f"Exported SpeakerEncoder ONNX: {out_path} ({mb:.2f} MB)")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(out_path), sess_options=opts, providers=["CPUExecutionProvider"])

    # Verify parity across two different utterance lengths (2.0s and 3.5s)
    max_diff = 0.0
    lats = []
    for secs in (2.0, 3.0, 3.5):
        w = torch.randn(1, int(48000 * secs)) * 0.15
        with torch.no_grad():
            pt_emb = enc(w).numpy()
        t0 = time.perf_counter()
        ort_emb = sess.run(None, {"wav_48k": w.numpy()})[0]
        lats.append((time.perf_counter() - t0) * 1000.0)
        max_diff = max(max_diff, float(np.max(np.abs(pt_emb - ort_emb))))

    cos_sim = float(np.sum(pt_emb * ort_emb))
    metrics = {
        "mode": "encoder",
        "onnx_path": str(out_path),
        "size_mb": round(mb, 3),
        "params": enc.count_parameters(),
        "max_emb_diff": max_diff,
        "cosine_sim": cos_sim,
        "cpu_1core_3s_ms": float(lats[1]),
    }
    print(f"Encoder Parity OK: max_diff={max_diff:.2e}, cos={cos_sim:.7f}, 3s 1-core CPU={lats[1]:.2f} ms")
    assert max_diff < 1e-4 and cos_sim > 0.99999
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=["blind", "enrolled", "encoder"], default="blind")
    parser.add_argument("--verify-frames", type=int, default=200)
    parser.add_argument("--metrics-json", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.mode == "encoder":
        metrics = export_speaker_encoder(args.ckpt, args.out)
    else:
        metrics = export_step_model(args.ckpt, args.out, args.mode, args.verify_frames)

    if args.metrics_json is not None:
        args.metrics_json.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_json.write_text(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
