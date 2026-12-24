#!/usr/bin/env python3
"""Enroll a user's voice for PureVox V4 Personalized Voice Isolation (ONNX, ~5 ms CPU).

Examples:
  # From a clean 3-5 second WAV recording:
  python3 enroll.py --wav my_voice.wav --out ~/.config/purevox/voiceprint.npy

  # Record 4 seconds live from your default PipeWire microphone:
  python3 enroll.py --record 4 --out ~/.config/purevox/voiceprint.npy
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly


DEFAULT_ENCODER = Path(__file__).resolve().parent.parent / "models" / "voxpure_v4_speaker_encoder.onnx"
DEFAULT_OUT = Path.home() / ".config" / "purevox" / "voiceprint.npy"


def load_wav_48k(path: Path) -> np.ndarray:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 48000:
        from math import gcd

        g = gcd(48000, sr)
        wav = resample_poly(wav, 48000 // g, sr // g).astype(np.float32)
    return wav


def record_pipewire_48k(seconds: float, target: str | None = None) -> np.ndarray:
    cmd = ["pw-cat", "--record", "--raw", "--rate", "48000", "--channels", "1", "--format", "f32", "-"]
    if target:
        cmd.insert(3, "--target")
        cmd.insert(4, target)
    n_samples = int(round(seconds * 48000))
    n_bytes = n_samples * 4
    print(f"Recording {seconds:.1f}s from PipeWire microphone — speak naturally now...", file=sys.stderr)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    chunks = []
    got = 0
    try:
        while got < n_bytes:
            buf = proc.stdout.read(min(19200, n_bytes - got))
            if not buf:
                break
            chunks.append(buf)
            got += len(buf)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
    raw = b"".join(chunks)[:n_bytes]
    wav = np.frombuffer(raw, dtype=np.float32).copy()
    print(f"Captured {len(wav)/48000.0:.2f}s (RMS={20*np.log10(np.sqrt(np.mean(wav*wav))+1e-12):.1f} dBFS)", file=sys.stderr)
    return wav


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create a PureVox V4 128-d voiceprint (.npy)")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--wav", type=Path, help="Input WAV/FLAC file of your voice (3-10s clean speech)")
    src.add_argument("--record", type=float, help="Record N seconds live from PipeWire default mic")
    parser.add_argument("--target-mic", type=str, default=None, help="Optional PipeWire source name for --record")
    parser.add_argument("--encoder", type=Path, default=DEFAULT_ENCODER, help="Speaker encoder ONNX path")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output .npy voiceprint path")
    args = parser.parse_args(argv)

    wav = load_wav_48k(args.wav) if args.wav else record_pipewire_48k(args.record, target=args.target_mic)
    if len(wav) < 48000:
        raise SystemExit("Need at least 1.0 second of speech audio for enrollment.")
    # Trim to up to 8s of active speech
    wav = wav[: 48000 * 8]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(args.encoder), sess_options=opts, providers=["CPUExecutionProvider"])

    t0 = time.perf_counter()
    emb = sess.run(None, {"wav_48k": wav[None, :].astype(np.float32)})[0][0]
    ms = (time.perf_counter() - t0) * 1000.0
    emb = (emb / max(float(np.linalg.norm(emb)), 1e-8)).astype(np.float32)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(args.out), emb)
    print(f"Saved voiceprint ({emb.shape}, L2={np.linalg.norm(emb):.5f}) to {args.out} in {ms:.2f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
