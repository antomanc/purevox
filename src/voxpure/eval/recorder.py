"""Guided raw microphone recorder for building a real-world torture-test eval suite.

Captures directly from PipeWire hardware sources (bypassing EasyEffects/filters),
saves 48 kHz mono float32 WAV clips, computes instant signal diagnostics (peak,
RMS, clipping, noise floor, 50/60 Hz hum), and logs metadata to manifest.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf
from rich.console import Console
from rich.table import Table

console = Console()

SAMPLE_RATE = 48000

SCENARIOS: dict[str, dict[str, str]] = {
    "room_silence": {
        "title": "Silenzio puro (solo rumore di fondo / ronzio / ventole)",
        "instruction": "Non parlare per tutta la clip. Lascia il microfono aperto normalmente per catturare noise floor, ventole e ronzio 50 Hz.",
    },
    "clean_speech": {
        "title": "Voce naturale normale (riferimento)",
        "instruction": "Parla normalmente a distanza d'uso su Discord (anche in italiano o dialetto, con pause brevi tra le frasi).",
    },
    "keyboard_mouse": {
        "title": "Voce + tastiera meccanica e click mouse",
        "instruction": "Parla mentre scrivi energicamente sulla tastiera e fai click ripetuti col mouse vicino al microfono.",
    },
    "bg_voice_tv": {
        "title": "Voce primaria + voce in sottofondo / TV / YouTube",
        "instruction": "Fai partire un video YouTube parlato o una seconda persona a 1.5-3 metri, poi alterna 3s silenzio (solo sottofondo) e 5s parlando tu.",
    },
    "whisper_laugh": {
        "title": "Sussurri, consonanti sibilanti e risate",
        "instruction": "Sussurra una frase, pronuncia parole con molte S/F/T ('sassi scivolosi sotto la finestra') e fai una risata naturale.",
    },
    "loud_plosives": {
        "title": "Voce forte / quasi clipping + soffio / P e B ravvicinate",
        "instruction": "Parla piu' forte (come in un momento concitato in call) e pronuncia P/B vicino al mic ('pappa buona, bomba potente').",
    },
    "impulsive_knocks": {
        "title": "Rumori impulsivi (colpi sul tavolo, battito di mani, sedia)",
        "instruction": "Parla mentre batti le mani, dai piccoli colpi alla scrivania o muovi la sedia.",
    },
    "freeform": {
        "title": "Test libero personalizzato",
        "instruction": "Registra qualsiasi condizione specifica tu voglia testare.",
    },
}


@dataclass
class AudioSource:
    name: str
    description: str
    sample_spec: str
    channels: int
    rate: int
    is_monitor: bool
    is_virtual: bool


@dataclass
class ClipDiagnostics:
    duration_s: float
    sample_rate: int
    rms_dbfs: float
    peak_dbfs: float
    clipping_ratio_pct: float
    noise_floor_p10_dbfs: float
    hum_50hz_db_above_local: float
    hum_50hz_abs_dbfs: float
    hum_60hz_db_above_local: float
    high_band_energy_ratio_db: float


def list_pipewire_sources(include_all: bool = False) -> list[AudioSource]:
    """Query PipeWire/PulseAudio sources via pactl."""
    proc = subprocess.run(
        ["pactl", "list", "sources"],
        check=True,
        capture_output=True,
        text=True,
    )
    sources: list[AudioSource] = []
    cur: dict[str, str] = {}

    def flush() -> None:
        if not cur.get("Name"):
            return
        name = cur["Name"]
        desc = cur.get("Description", name)
        spec = cur.get("Sample Specification", "")
        channels = 1
        rate = SAMPLE_RATE
        for tok in spec.split():
            if tok.endswith("ch") and tok[:-2].isdigit():
                channels = int(tok[:-2])
            elif tok.endswith("Hz") and tok[:-2].isdigit():
                rate = int(tok[:-2])
        is_monitor = ".monitor" in name
        is_virtual = "easyeffects" in name.lower() or "null" in name.lower()
        if include_all or (not is_monitor and not is_virtual):
            sources.append(
                AudioSource(
                    name=name,
                    description=desc,
                    sample_spec=spec,
                    channels=channels,
                    rate=rate,
                    is_monitor=is_monitor,
                    is_virtual=is_virtual,
                )
            )

    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if line.startswith("Source #"):
            flush()
            cur = {}
        elif ":" in line:
            k, v = line.split(":", 1)
            k = k.strip()
            if k in {"Name", "Description", "Sample Specification"}:
                cur[k] = v.strip()
    flush()
    return sources


def analyze_audio(audio: np.ndarray, sr: int) -> ClipDiagnostics:
    """Compute quick DSP diagnostics on a mono float32 recording."""
    eps = 1e-10
    duration_s = float(len(audio) / sr)
    rms = float(np.sqrt(np.mean(audio**2) + eps))
    peak = float(np.max(np.abs(audio)) + eps)
    rms_dbfs = 20.0 * np.log10(rms)
    peak_dbfs = 20.0 * np.log10(peak)
    clipping_ratio_pct = float(np.mean(np.abs(audio) >= 0.995) * 100.0)

    # Frame RMS (20 ms) for 10th-percentile noise floor estimate
    frame_len = int(0.02 * sr)
    n_frames = max(1, len(audio) // frame_len)
    frames = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms_db = 20.0 * np.log10(np.sqrt(np.mean(frames**2, axis=1) + eps))
    noise_floor_p10_dbfs = float(np.percentile(frame_rms_db, 10))

    # Welch-style averaged PSD (1s Hann windows -> 1 Hz resolution) for 50/60 Hz hum
    n_fft = sr
    step = sr // 2
    if len(audio) >= n_fft:
        win = np.hanning(n_fft).astype(np.float32)
        starts = range(0, len(audio) - n_fft + 1, step)
        psd = np.mean(
            [np.abs(np.fft.rfft(audio[s : s + n_fft] * win)) ** 2 for s in starts],
            axis=0,
        )
    else:
        win = np.hanning(len(audio)).astype(np.float32)
        psd = np.abs(np.fft.rfft(audio * win, n=n_fft)) ** 2

    psd_db = 10.0 * np.log10(psd + eps)

    def tone_prominence(freq_hz: int) -> float:
        target = float(np.max(psd_db[max(1, freq_hz - 1) : freq_hz + 2]))
        left = psd_db[max(1, freq_hz - 8) : max(2, freq_hz - 3)]
        right = psd_db[freq_hz + 4 : freq_hz + 9]
        local_bg = float(np.median(np.concatenate([left, right])))
        return target - local_bg

    hum_50 = tone_prominence(50)
    hum_60 = tone_prominence(60)

    # Absolute coherent 50 Hz tone RMS in dBFS (Hann-windowed coherent detector)
    t_ax = np.arange(len(audio), dtype=np.float64) / sr
    win_c = np.hanning(len(audio))
    c50 = np.sum(audio.astype(np.float64) * win_c * np.exp(-2j * np.pi * 50.0 * t_ax))
    amp50 = 2.0 * abs(c50) / max(float(np.sum(win_c)), 1e-12)
    hum_50_abs_dbfs = 20.0 * np.log10(amp50 / np.sqrt(2.0) + eps)

    # High-band (8-20 kHz) vs mid-band (300-4000 Hz) energy ratio -> spots 16 kHz / muffled mics
    mid_e = float(np.mean(psd[300:4000]) + eps)
    high_e = float(np.mean(psd[8000:20000]) + eps)
    high_ratio_db = 10.0 * np.log10(high_e / mid_e)

    return ClipDiagnostics(
        duration_s=round(duration_s, 2),
        sample_rate=sr,
        rms_dbfs=round(rms_dbfs, 1),
        peak_dbfs=round(peak_dbfs, 1),
        clipping_ratio_pct=round(clipping_ratio_pct, 3),
        noise_floor_p10_dbfs=round(noise_floor_p10_dbfs, 1),
        hum_50hz_db_above_local=round(hum_50, 1),
        hum_50hz_abs_dbfs=round(hum_50_abs_dbfs, 1),
        hum_60hz_db_above_local=round(hum_60, 1),
        high_band_energy_ratio_db=round(high_ratio_db, 1),
    )


def record_clip(
    source: AudioSource,
    output_path: Path,
    duration_s: float,
    countdown_s: int = 3,
    channel_index: int = 0,
) -> ClipDiagnostics:
    """Record raw audio from PipeWire and save as 48 kHz mono float32 WAV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if countdown_s > 0:
        for i in range(countdown_s, 0, -1):
            console.print(f"[bold yellow]Registrazione tra {i}...[/bold yellow]")
            time.sleep(1.0)

    console.print(
        f"[bold red]● REC[/bold red] {duration_s:.1f}s da [cyan]{source.description}[/cyan]..."
    )

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        raw_wav = Path(tmp.name)

    try:
        # Capture directly from hardware source via pw-record at native rate/channels
        cmd = [
            "pw-record",
            "--target",
            source.name,
            "--rate",
            str(source.rate),
            "--channels",
            str(source.channels),
            "--format",
            "f32",
            str(raw_wav),
        ]
        proc = subprocess.Popen(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
        )
        try:
            time.sleep(duration_s)
        finally:
            proc.terminate()
            try:
                _, stderr = proc.communicate(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                _, stderr = proc.communicate()

        if not raw_wav.exists() or raw_wav.stat().st_size < 1024:
            raise RuntimeError(
                f"pw-record ha prodotto un file vuoto/invalido. stderr: {stderr}"
            )

        # Convert to 48 kHz mono float32 WAV cleanly with ffmpeg (high-quality soxr/swr)
        # If multi-channel array (e.g., 4ch PS3 Eye), pick channel 0 (single-mic realism)
        pan_filter = f"pan=mono|c0=c{channel_index}" if source.channels > 1 else "anull"
        ff_cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(raw_wav),
            "-af",
            pan_filter,
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "1",
            "-c:a",
            "pcm_f32le",
            str(output_path),
        ]
        subprocess.run(ff_cmd, check=True)
    finally:
        raw_wav.unlink(missing_ok=True)

    audio, sr = sf.read(output_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio[:, 0]
    return analyze_audio(audio, sr)


def update_manifest(
    clips_dir: Path,
    clip_path: Path,
    mic_label: str,
    source: AudioSource,
    scenario: str,
    notes: str,
    diag: ClipDiagnostics,
) -> Path:
    manifest_path = clips_dir / "manifest.json"
    if manifest_path.exists():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        data = {"clips": []}

    entry = {
        "file": str(clip_path.relative_to(clips_dir)),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mic_label": mic_label,
        "source_name": source.name,
        "source_description": source.description,
        "native_sample_spec": source.sample_spec,
        "scenario": scenario,
        "notes": notes,
        "diagnostics": asdict(diag),
    }
    data["clips"].append(entry)
    manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return manifest_path


def print_sources(sources: list[AudioSource]) -> None:
    table = Table(title="Microfoni PipeWire Rilevati")
    table.add_column("#", style="cyan", justify="right")
    table.add_column("Descrizione", style="bold")
    table.add_column("Formato Nativo", style="green")
    table.add_column("Nome PipeWire", style="dim")
    for idx, src in enumerate(sources):
        table.add_row(str(idx), src.description, src.sample_spec, src.name)
    console.print(table)


def print_scenarios() -> None:
    table = Table(title="Scenari Torture-Test")
    table.add_column("ID", style="cyan")
    table.add_column("Titolo", style="bold")
    table.add_column("Cosa fare")
    for key, meta in SCENARIOS.items():
        table.add_row(key, meta["title"], meta["instruction"])
    console.print(table)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VoxPure guided microphone recorder")
    parser.add_argument("--list-mics", action="store_true", help="List available raw microphones")
    parser.add_argument("--list-scenarios", action="store_true", help="List recording scenarios")
    parser.add_argument("--all-sources", action="store_true", help="Include monitors/virtual sources")
    parser.add_argument("--mic", type=str, help="Mic index (0, 1, ...) or substring of PipeWire name/description")
    parser.add_argument("--mic-label", type=str, default="", help="Short readable label (e.g. apple_dongle, ps3_eye)")
    parser.add_argument("--scenario", type=str, default="freeform", choices=list(SCENARIOS.keys()))
    parser.add_argument("--duration", type=float, default=10.0, help="Recording duration in seconds")
    parser.add_argument("--countdown", type=int, default=3, help="Countdown seconds before recording")
    parser.add_argument("--channel", type=int, default=0, help="Channel index for multi-channel mics")
    parser.add_argument("--notes", type=str, default="", help="Optional notes for manifest")
    parser.add_argument("--out-dir", type=Path, default=Path("data/eval_clips"))
    args = parser.parse_args(argv)

    sources = list_pipewire_sources(include_all=args.all_sources)

    if args.list_mics:
        print_sources(sources)
        return 0
    if args.list_scenarios:
        print_scenarios()
        return 0

    if not sources:
        console.print("[red]Nessun microfono hardware trovato via pactl.[/red]")
        return 1

    # Match microphone
    selected: AudioSource | None = None
    if args.mic is None:
        print_sources(sources)
        console.print("\nUsa --mic <indice o nome> --scenario <id> per registrare.")
        return 0

    if args.mic.isdigit() and int(args.mic) < len(sources):
        selected = sources[int(args.mic)]
    else:
        needle = args.mic.lower()
        for src in sources:
            if needle in src.name.lower() or needle in src.description.lower():
                selected = src
                break

    if selected is None:
        console.print(f"[red]Microfono non trovato: {args.mic}[/red]")
        print_sources(sources)
        return 1

    mic_label = args.mic_label or (
        "".join(c if c.isalnum() else "_" for c in selected.description.lower())
        .strip("_")[:24]
    )
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    clip_path = args.out_dir / mic_label / f"{ts}_{args.scenario}.wav"

    meta = SCENARIOS[args.scenario]
    console.print(f"\n[bold cyan]Scenario:[/bold cyan] {meta['title']}")
    console.print(f"[bold]Istruzioni:[/bold] {meta['instruction']}\n")

    diag = record_clip(
        source=selected,
        output_path=clip_path,
        duration_s=args.duration,
        countdown_s=args.countdown,
        channel_index=args.channel,
    )
    manifest_path = update_manifest(
        clips_dir=args.out_dir,
        clip_path=clip_path,
        mic_label=mic_label,
        source=selected,
        scenario=args.scenario,
        notes=args.notes,
        diag=diag,
    )

    console.print(f"\n[bold green]✓ Salvato:[/bold green] {clip_path}")
    console.print(
        f"  Durata: {diag.duration_s}s | RMS: {diag.rms_dbfs} dBFS | Peak: {diag.peak_dbfs} dBFS | "
        f"Clipping: {diag.clipping_ratio_pct}%"
    )
    console.print(
        f"  Noise floor (p10): {diag.noise_floor_p10_dbfs} dBFS | "
        f"Hum 50 Hz: +{diag.hum_50hz_db_above_local} dB | Hum 60 Hz: +{diag.hum_60hz_db_above_local} dB | "
        f"High-band (8-20kHz): {diag.high_band_energy_ratio_db} dB"
    )
    console.print(f"  Manifest aggiornato: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
