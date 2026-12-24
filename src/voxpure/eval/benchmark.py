"""Baseline & model evaluation harness for VoxPure.

Runs registered audio enhancers (raw, RNNoise, DeepFilterNet3, VoxPure checkpoints/ONNX)
over real or synthetic 48 kHz WAV clips, measuring:
- DNSMOS P.835 perceptual scores (SIG / BAK / OVRL, 1.0–5.0 scale)
- CPU Real-Time Factor (RTF)
- Noise floor suppression (p10 dBFS delta)
- 50 Hz mains hum attenuation
- Background-voice rejection on bg_voice_tv clips (first 3.5s bg-only RMS)
- Optional reference SI-SDR when clean targets exist
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf
from rich.console import Console
from rich.table import Table

from voxpure.eval.dnsmos import DnsmosScorer
from voxpure.eval.recorder import SAMPLE_RATE, analyze_audio

console = Console()


@dataclass
class EnhancerResult:
    enhancer: str
    mic: str
    clip: str
    scenario: str
    duration_s: float
    process_time_s: float
    rtf: float
    dnsmos_sig: float | None
    dnsmos_bak: float | None
    dnsmos_ovrl: float | None
    in_noise_floor_db: float
    out_noise_floor_db: float
    noise_floor_drop_db: float
    in_hum50_db: float
    out_hum50_db: float
    in_hum50_abs_dbfs: float
    out_hum50_abs_dbfs: float
    out_rms_dbfs: float
    out_peak_dbfs: float
    out_clipping_pct: float
    bg_only_rms_dbfs: float | None = None
    si_sdr_db: float | None = None


def compute_si_sdr(estimate: np.ndarray, reference: np.ndarray, eps: float = 1e-8) -> float:
    n = min(len(estimate), len(reference))
    est = estimate[:n].astype(np.float64) - np.mean(estimate[:n])
    ref = reference[:n].astype(np.float64) - np.mean(reference[:n])
    alpha = np.dot(est, ref) / (np.dot(ref, ref) + eps)
    proj = alpha * ref
    noise = est - proj
    return float(10.0 * np.log10((np.dot(proj, proj) + eps) / (np.dot(noise, noise) + eps)))


def load_mono_48k(path: Path) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio[:, 0]
    if sr != SAMPLE_RATE:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(path),
                    "-ar",
                    str(SAMPLE_RATE),
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_f32le",
                    str(tmp_path),
                ],
                check=True,
            )
            audio, _ = sf.read(tmp_path, dtype="float32")
        finally:
            tmp_path.unlink(missing_ok=True)
    return np.asarray(audio, dtype=np.float32)


def enhance_passthrough(audio: np.ndarray, sr: int) -> np.ndarray:
    del sr
    return audio.copy()


def make_ffmpeg_arnndn_enhancer(
    model_path: Path = Path("tools/baselines/sh.rnnn"),
) -> Callable[[np.ndarray, int], np.ndarray] | None:
    if not model_path.exists():
        return None

    def _run(audio: np.ndarray, sr: int) -> np.ndarray:
        orig_len = len(audio)
        # Pad by 960 zero samples (2 RNNoise frames) so ffmpeg arnndn never emits NaN on final partial frame
        pad_len = ((orig_len + 479) // 480) * 480 - orig_len + 960
        padded = np.pad(audio, (0, pad_len), mode="constant")
        with tempfile.TemporaryDirectory() as td:
            in_wav = Path(td) / "in.wav"
            out_wav = Path(td) / "out.wav"
            sf.write(in_wav, padded, sr, subtype="FLOAT")
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(in_wav),
                    "-af",
                    f"arnndn=m={model_path.resolve()}",
                    "-c:a",
                    "pcm_f32le",
                    str(out_wav),
                ],
                check=True,
            )
            out, _ = sf.read(out_wav, dtype="float32")
            # RNNoise has an exact 1-frame (480-sample) WOLA delay -> strip leading 480 samples
            out = np.asarray(out[480 : 480 + orig_len], dtype=np.float32)
            if len(out) < orig_len:
                out = np.pad(out, (0, orig_len - len(out)))
            if not np.isfinite(out).all():
                raise RuntimeError("RNNoise output still contains nonfinite samples!")
            return out

    return _run


def make_deepfilternet_enhancer() -> Callable[[np.ndarray, int], np.ndarray] | None:
    candidates = [
        Path("tools/baselines/deep-filter"),
        Path(shutil.which("deep-filter") or ""),
        Path(shutil.which("deepFilter") or ""),
    ]
    cli = next((p for p in candidates if p.is_file()), None)
    if cli is None:
        return None

    def _run(audio: np.ndarray, sr: int) -> np.ndarray:
        orig_len = len(audio)
        # Flush DF3's 1,440-sample (30 ms) delay tail so --compensate-delay returns exact orig_len!
        padded = np.pad(audio, (0, 1440), mode="constant")
        with tempfile.TemporaryDirectory() as td:
            in_wav = Path(td) / "clip.wav"
            out_dir = Path(td) / "out"
            out_dir.mkdir()
            sf.write(in_wav, padded, sr, subtype="FLOAT")
            subprocess.run(
                [str(cli.resolve()), "--compensate-delay", str(in_wav), "-o", str(out_dir)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            out_files = list(out_dir.glob("*.wav"))
            if not out_files:
                raise RuntimeError("deep-filter produced no output WAV")
            out, _ = sf.read(out_files[0], dtype="float32")
            out = np.asarray(out[:orig_len], dtype=np.float32)
            if len(out) < orig_len:
                out = np.pad(out, (0, orig_len - len(out)))
            return out

    return _run


def _infer_scenario(clip_name: str) -> str:
    stem = Path(clip_name).stem
    parts = stem.split("_", 2)
    return parts[2] if len(parts) >= 3 and parts[0].isdigit() else stem


def evaluate_clips(
    clips: list[Path],
    out_dir: Path,
    clean_dir: Path | None = None,
    extra_enhancers: dict[str, Callable[[np.ndarray, int], np.ndarray]] | None = None,
) -> list[EnhancerResult]:
    enhancers: dict[str, Callable[[np.ndarray, int], np.ndarray]] = {
        "raw": enhance_passthrough,
    }
    rnnoise_fn = make_ffmpeg_arnndn_enhancer()
    if rnnoise_fn is not None:
        enhancers["rnnoise"] = rnnoise_fn
    df_fn = make_deepfilternet_enhancer()
    if df_fn is not None:
        enhancers["deepfilternet3"] = df_fn
    if extra_enhancers:
        enhancers.update(extra_enhancers)

    dnsmos_path = Path("tools/baselines/sig_bak_ovr.onnx")
    scorer = DnsmosScorer(dnsmos_path) if dnsmos_path.exists() else None

    results: list[EnhancerResult] = []
    out_dir.mkdir(parents=True, exist_ok=True)

    for clip in clips:
        audio = load_mono_48k(clip)
        in_diag = analyze_audio(audio, SAMPLE_RATE)
        mic_label = clip.parent.name
        scenario = _infer_scenario(clip.name)

        clean_ref = None
        if clean_dir is not None:
            candidate = clean_dir / clip.name
            if candidate.exists():
                clean_ref = load_mono_48k(candidate)

        for name, fn in enhancers.items():
            t0 = time.perf_counter()
            enhanced = fn(audio, SAMPLE_RATE)
            dt = time.perf_counter() - t0
            if not np.isfinite(enhanced).all():
                raise ValueError(f"Enhancer '{name}' produced nonfinite values on {clip.name}")

            out_diag = analyze_audio(enhanced, SAMPLE_RATE)
            si_sdr = compute_si_sdr(enhanced, clean_ref) if clean_ref is not None else None

            # DNSMOS on speech clips (meaningless on pure silence)
            if scorer is not None and scenario != "room_silence":
                mos = scorer.score(enhanced, SAMPLE_RATE)
                sig, bak, ovrl = mos.sig, mos.bak, mos.ovrl
            else:
                sig = bak = ovrl = None

            # Measure first 3.5s on bg_voice_tv (background speech only — lower is better!)
            bg_only_rms = None
            if scenario == "bg_voice_tv" and len(enhanced) >= int(3.5 * SAMPLE_RATE):
                seg = enhanced[: int(3.5 * SAMPLE_RATE)]
                bg_only_rms = round(
                    float(20.0 * np.log10(np.sqrt(np.mean(seg**2) + 1e-10))), 1
                )

            if name != "raw":
                save_path = out_dir / name / mic_label / clip.name
                save_path.parent.mkdir(parents=True, exist_ok=True)
                sf.write(save_path, enhanced, SAMPLE_RATE, subtype="FLOAT")

            results.append(
                EnhancerResult(
                    enhancer=name,
                    mic=mic_label,
                    clip=clip.name,
                    scenario=scenario,
                    duration_s=in_diag.duration_s,
                    process_time_s=round(dt, 4),
                    rtf=round(dt / max(in_diag.duration_s, 1e-6), 4),
                    dnsmos_sig=sig,
                    dnsmos_bak=bak,
                    dnsmos_ovrl=ovrl,
                    in_noise_floor_db=in_diag.noise_floor_p10_dbfs,
                    out_noise_floor_db=out_diag.noise_floor_p10_dbfs,
                    noise_floor_drop_db=round(
                        in_diag.noise_floor_p10_dbfs - out_diag.noise_floor_p10_dbfs, 1
                    ),
                    in_hum50_db=in_diag.hum_50hz_db_above_local,
                    out_hum50_db=out_diag.hum_50hz_db_above_local,
                    in_hum50_abs_dbfs=in_diag.hum_50hz_abs_dbfs,
                    out_hum50_abs_dbfs=out_diag.hum_50hz_abs_dbfs,
                    out_rms_dbfs=out_diag.rms_dbfs,
                    out_peak_dbfs=out_diag.peak_dbfs,
                    out_clipping_pct=out_diag.clipping_ratio_pct,
                    bg_only_rms_dbfs=bg_only_rms,
                    si_sdr_db=round(si_sdr, 2) if si_sdr is not None else None,
                )
            )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VoxPure baseline & model benchmark harness")
    parser.add_argument("--clips-dir", type=Path, default=Path("data/eval_clips"))
    parser.add_argument("--clean-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/eval"))
    args = parser.parse_args(argv)

    clips = sorted(args.clips_dir.rglob("*.wav"))
    if not clips:
        console.print(f"[yellow]Nessun file .wav trovato in {args.clips_dir}[/yellow]")
        return 0

    results = evaluate_clips(clips, args.out_dir, clean_dir=args.clean_dir)

    table = Table(title="VoxPure Real-World Torture Benchmark")
    table.add_column("Mic", style="magenta")
    table.add_column("Scenario", style="bold")
    table.add_column("Modello", style="cyan")
    table.add_column("SIG", justify="right")
    table.add_column("BAK", justify="right")
    table.add_column("OVRL", justify="right", style="bold green")
    table.add_column("Floor dB", justify="right")
    table.add_column("Hum50 dB", justify="right")
    table.add_column("BG-Only", justify="right")
    table.add_column("RTF", justify="right")

    for r in results:
        table.add_row(
            r.mic,
            r.scenario,
            r.enhancer,
            f"{r.dnsmos_sig:.2f}" if r.dnsmos_sig is not None else "-",
            f"{r.dnsmos_bak:.2f}" if r.dnsmos_bak is not None else "-",
            f"{r.dnsmos_ovrl:.2f}" if r.dnsmos_ovrl is not None else "-",
            f"{r.out_noise_floor_db:.1f}",
            f"{r.out_hum50_db:+.1f}",
            f"{r.bg_only_rms_dbfs:.1f}" if r.bg_only_rms_dbfs is not None else "-",
            f"{r.rtf:.3f}",
        )
    console.print(table)

    # Summary by mic x enhancer
    summary = Table(title="Media DNSMOS per Microfono e Modello (escl. room_silence)")
    summary.add_column("Mic", style="magenta")
    summary.add_column("Modello", style="cyan")
    summary.add_column("Avg SIG", justify="right")
    summary.add_column("Avg BAK", justify="right")
    summary.add_column("Avg OVRL", justify="right", style="bold green")
    summary.add_column("Silence RMS", justify="right")
    summary.add_column("BG-Voice RMS", justify="right")

    mics = sorted({r.mic for r in results})
    models = list(dict.fromkeys(r.enhancer for r in results))
    for mic in mics:
        for mod in models:
            sub = [r for r in results if r.mic == mic and r.enhancer == mod]
            speech = [r for r in sub if r.dnsmos_ovrl is not None]
            sil = next((r for r in sub if r.scenario == "room_silence"), None)
            bg = next((r for r in sub if r.scenario == "bg_voice_tv"), None)
            summary.add_row(
                mic,
                mod,
                f"{np.mean([r.dnsmos_sig for r in speech]):.2f}" if speech else "-",
                f"{np.mean([r.dnsmos_bak for r in speech]):.2f}" if speech else "-",
                f"{np.mean([r.dnsmos_ovrl for r in speech]):.2f}" if speech else "-",
                f"{sil.out_rms_dbfs:.1f} dB" if sil else "-",
                f"{bg.bg_only_rms_dbfs:.1f} dB" if (bg and bg.bg_only_rms_dbfs is not None) else "-",
            )
    console.print(summary)

    report_path = args.out_dir / "report.json"
    report_path.write_text(
        json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8"
    )
    console.print(f"[green]Report salvato:[/green] {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
