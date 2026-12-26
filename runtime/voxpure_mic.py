#!/usr/bin/env python3
"""PureVox V4 Real-Time PipeWire Virtual Microphone & Offline WAV Processor.

Zero PyTorch dependency — uses pure NumPy + ONNX Runtime (~0.45 ms per 10 ms hop on 1 CPU core).

Examples:
  # Offline WAV enhancement (blind mode):
  python3 voxpure_mic.py --wav noisy.wav --out clean.wav

  # Offline WAV with Personalized Voice Isolation (erases TV/background speakers!):
  python3 voxpure_mic.py --wav noisy_tv.wav --out clean_me.wav --voiceprint ~/.config/purevox/voiceprint.npy

  # Live PipeWire processing (normally launched via ./start-pipewire.sh):
  python3 voxpure_mic.py --live --virtual-sink purevox_v4_mic
"""

from __future__ import annotations

import argparse
import signal
import subprocess
import sys
import time
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from frontend import PureVoxStreamingEngine


MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def run_offline(args: argparse.Namespace) -> int:
    wav, sr = sf.read(str(args.wav), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 48000:
        g = gcd(48000, sr)
        wav = resample_poly(wav, 48000 // g, sr // g).astype(np.float32)

    spk_emb = np.load(str(args.voiceprint)) if args.voiceprint else None
    model_path = args.model or (
        MODELS_DIR / ("voxpure_v4_enrolled_step.onnx" if spk_emb is not None else "voxpure_v4_blind_step.onnx")
    )
    engine = PureVoxStreamingEngine(
        model_path,
        use_hum_tracker=not args.no_hum_tracker,
        use_startup_dc_guard=not args.no_dc_guard,
        spk_emb=spk_emb,
        spk_valid=1.0 if spk_emb is not None else 0.0,
        ort_threads=args.threads,
    )
    t0 = time.perf_counter()
    out = engine.process_waveform(wav)
    elapsed = time.perf_counter() - t0
    dur = len(wav) / 48000.0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.out), out, 48000, subtype="FLOAT")
    print(
        f"Enhanced {dur:.2f}s -> {args.out} in {elapsed*1000:.1f} ms "
        f"(RTF={elapsed/max(dur, 1e-6):.4f}, mode={'enrolled' if spk_emb is not None else 'blind'})"
    )
    return 0


def resolve_hardware_mic(preferred: str | None, virtual_sink: str) -> str:
    """Resolve a real hardware PipeWire source name, never returning monitors or our own virtual mic."""
    out = subprocess.check_output(["pactl", "list", "short", "sources"], text=True)
    hw_sources: list[str] = []
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        name = parts[1].strip()
        if ".monitor" in name or name == virtual_sink or "easyeffects" in name or "purevox" in name:
            continue
        hw_sources.append(name)

    if preferred and preferred != "auto":
        if preferred in hw_sources:
            return preferred
        low = preferred.lower()
        for s in hw_sources:
            if low in s.lower():
                return s
        print(f"Warning: requested mic '{preferred}' not found; falling back to auto.", file=sys.stderr, flush=True)

    # Prefer USB/headset mics (PS3 Eye / Apple USB-C / generic USB) over internal analog inputs
    for kw in ("OmniVision", "Apple", "USB", "usb", "alsa_input"):
        for s in hw_sources:
            if kw in s:
                return s
    if not hw_sources:
        raise RuntimeError("No hardware PipeWire microphone source found!")
    return hw_sources[0]


def run_live(args: argparse.Namespace) -> int:
    spk_emb = np.load(str(args.voiceprint)) if args.voiceprint else None
    model_path = args.model or (
        MODELS_DIR / ("voxpure_v4_enrolled_step.onnx" if spk_emb is not None else "voxpure_v4_blind_step.onnx")
    )
    engine = PureVoxStreamingEngine(
        model_path,
        use_hum_tracker=not args.no_hum_tracker,
        use_startup_dc_guard=not args.no_dc_guard,
        spk_emb=spk_emb,
        spk_valid=1.0 if spk_emb is not None else 0.0,
        ort_threads=args.threads,
    )

    hw_mic = resolve_hardware_mic(args.input_mic, args.virtual_sink)
    # Prevent WirePlumber's stream-restore from overriding our explicit --target
    # (otherwise the playback stream can end up on the default speakers/headphones,
    # causing the user to hear their own microphone instead of feeding the virtual bus).
    pin_target_props = [
        "-P", "state.restore-target=false",
        "-P", "node.dont-move=true",
        "-P", "node.dont-fallback=true",
    ]

    import shutil
    import threading

    stdbuf = shutil.which("stdbuf")
    parec_bin = shutil.which("parec")
    pacat_bin = shutil.which("pacat")
    out_client_name = "purevox_v4_internal_out"
    expected_target_port = f"{args.virtual_sink}:playback_MONO"

    def _link_guard_loop() -> None:
        """Keep purevox_v4_internal_out strictly isolated to purevox_v4_bus (blocks screen-share & headphone bleed)."""
        src_port = f"{out_client_name}:output_MONO"
        while not stop_flag:
            try:
                out_txt = subprocess.check_output(["pw-link", "-l"], text=True, stderr=subprocess.DEVNULL)
                in_src = False
                for line in out_txt.splitlines():
                    if not line.startswith(" "):
                        in_src = line.strip() == src_port
                        continue
                    if in_src and "|->" in line:
                        dst = line.split("|->", 1)[1].strip()
                        if dst and dst != expected_target_port:
                            subprocess.run(
                                ["pw-link", "-d", src_port, dst],
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                            )
                            print(f"[link-guard] Unlinked stray capture/sink '{dst}' from {src_port}", flush=True)
            except Exception:
                pass
            for _ in range(10):
                if stop_flag:
                    break
                time.sleep(0.2)

    if parec_bin and pacat_bin:
        # pipewire-pulse async ring-buffered streams with adaptive clock-drift resampling (0 XRUNS!)
        rec_cmd = [
            *([stdbuf, "-o0"] if stdbuf else []),
            parec_bin,
            "--raw",
            f"--device={hw_mic}",
            "--rate=48000",
            "--channels=1",
            "--format=float32le",
            "--latency-msec=10",
            "--process-time-msec=10",
            "--client-name=purevox_v4_internal_in",
            "--stream-name=purevox_v4_internal_in",
            "--property=media.role=filter",
            "--property=state.restore-target=false",
            "--property=node.dont-move=true",
            "--property=node.dont-fallback=true",
        ]
        play_cmd = [
            *([stdbuf, "-i0"] if stdbuf else []),
            pacat_bin,
            "--playback",
            "--raw",
            f"--device={args.virtual_sink}",
            "--rate=48000",
            "--channels=1",
            "--format=float32le",
            "--latency-msec=40",
            "--process-time-msec=10",
            f"--client-name={out_client_name}",
            f"--stream-name={out_client_name}",
            "--property=media.role=filter",
            "--property=state.restore-target=false",
            "--property=node.dont-move=true",
            "--property=node.dont-fallback=true",
        ]
    else:
        rec_cmd = [
            *([stdbuf, "-o0"] if stdbuf else []),
            "pw-cat",
            "--record",
            "--raw",
            "--target",
            hw_mic,
            *pin_target_props,
            "--rate",
            "48000",
            "--channels",
            "1",
            "--format",
            "f32",
            "--latency",
            "10ms",
            "-",
        ]
        play_cmd = [
            *([stdbuf, "-i0"] if stdbuf else []),
            "pw-cat",
            "--playback",
            "--raw",
            "--media-category=Filter",
            "--media-role=DSP",
            "--target",
            args.virtual_sink,
            *pin_target_props,
            "-P", f"node.name={out_client_name}",
            "-P", "application.name=PureVox V4 Internal",
            "--rate",
            "48000",
            "--channels",
            "1",
            "--format",
            "f32",
            "--latency",
            "40ms",
            "-",
        ]

    stop_flag = False

    def _sig(_signum, _frame):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    rec = subprocess.Popen(rec_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
    play = subprocess.Popen(play_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
    guard_thread = threading.Thread(target=_link_guard_loop, daemon=True)
    guard_thread.start()

    hop_bytes = 480 * 4
    # Pre-fill 20 ms (2 silent hops) into the 40 ms playback ring buffer to absorb OS/PipeWire jitter (0 underruns!)
    play.stdin.write(b"\x00" * (hop_bytes * 2))

    frames = 0
    lat_sum = 0.0
    lat_max = 0.0
    mode = "ENROLLED" if spk_emb is not None else "BLIND"
    print(
        f"PureVox V4 LIVE [{mode}] ({model_path.name}) | in='{hw_mic}' -> virtual='{args.virtual_sink}'",
        flush=True,
    )

    try:
        while not stop_flag:
            # Read exact hop_bytes reliably even with bufsize=0 unbuffered pipe
            buf = bytearray()
            while len(buf) < hop_bytes:
                chunk = rec.stdout.read(hop_bytes - len(buf))
                if not chunk:
                    break
                buf.extend(chunk)
            if len(buf) < hop_bytes:
                break
            hop = np.frombuffer(buf, dtype=np.float32)
            t0 = time.perf_counter()
            out, vad = engine.process_hop(hop)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            play.stdin.write(out.tobytes())

            frames += 1
            lat_sum += dt_ms
            if dt_ms > lat_max:
                lat_max = dt_ms
            if frames % 500 == 0:
                hum_g = int(engine.hum.active_grid) if engine.hum and engine.hum.locked else 0
                print(
                    f"[{frames/100:.0f}s] hop_cpu={lat_sum/500:.3f}ms (max={lat_max:.2f}ms) | "
                    f"vad={vad:.2f} | hum_lock={hum_g}Hz",
                    flush=True,
                )
                lat_sum = 0.0
                lat_max = 0.0
    finally:
        for p in (rec, play):
            p.terminate()
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                p.kill()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PureVox V4 Real-Time Mic & Offline Enhancer")
    parser.add_argument("--live", action="store_true", help="Run live PipeWire virtual-mic processing loop")
    parser.add_argument("--wav", type=Path, default=None, help="Offline input WAV path")
    parser.add_argument("--out", type=Path, default=None, help="Offline output WAV path")
    parser.add_argument("--model", type=Path, default=None, help="Override ONNX step model path")
    parser.add_argument("--voiceprint", type=Path, default=None, help="Optional 128-d .npy voiceprint for enrolled isolation")
    parser.add_argument("--input-mic", type=str, default=None, help="Optional PipeWire input mic node name")
    parser.add_argument("--virtual-sink", type=str, default="purevox_v4_mic", help="Target PipeWire virtual mic node name")
    parser.add_argument("--no-hum-tracker", action="store_true", help="Disable causal 50/60 Hz hum tracker")
    parser.add_argument("--no-dc-guard", action="store_true", help="Disable USB-ADC startup DC guard")
    parser.add_argument("--threads", type=int, default=1, help="ONNX Runtime CPU threads (default: 1)")
    args = parser.parse_args(argv)

    if args.live:
        return run_live(args)
    if args.wav is None or args.out is None:
        parser.error("Provide --live OR both --wav and --out.")
    return run_offline(args)


if __name__ == "__main__":
    raise SystemExit(main())
