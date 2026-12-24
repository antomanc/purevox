"""Interactive guided recording studio TUI for VoxPure real-world torture tests.

Features:
- Captures RAW hardware PipeWire streams directly (100% bypasses EasyEffects & browser DSP).
- Supports simultaneous multi-mic capture (synchronized paired takes across all mics!).
- Live Rich countdown + progress bar, instant DSP diagnostics (noise floor, 50Hz hum, clipping).
- Instant playback via pw-play, redo, or skip on every take.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import soundfile as sf
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

from voxpure.eval.recorder import (
    SAMPLE_RATE,
    AudioSource,
    ClipDiagnostics,
    analyze_audio,
    list_pipewire_sources,
    update_manifest,
)

console = Console()

SESSION_TAKES: list[dict[str, object]] = [
    {
        "id": "room_silence",
        "title": "1/7 — Silenzio & Ronzio PC",
        "duration": 8.0,
        "instruction": (
            "Non parlare e non toccare tastiera/mouse per 8 secondi.\n"
            "Serve a misurare con precisione il ronzio del PC, le ventole e il noise floor."
        ),
    },
    {
        "id": "clean_speech",
        "title": "2/7 — Voce naturale (italiano / dialetto)",
        "duration": 10.0,
        "instruction": (
            "Parla normalmente come su Discord (anche con inflessioni o dialetto!).\n"
            "Fai una pausa di ~2 secondi a meta' frase cosi' testiamo anche i silenzi tra parole."
        ),
    },
    {
        "id": "keyboard_mouse",
        "title": "3/7 — Voce + Tastiera e Click Mouse",
        "duration": 10.0,
        "instruction": (
            "Parla in modo continuo mentre scrivi energicamente sulla tastiera\n"
            "e fai qualche click rapido col mouse."
        ),
    },
    {
        "id": "whisper_laugh",
        "title": "4/7 — Sussurro, Sibilanti (S/F/T) e Risata",
        "duration": 10.0,
        "instruction": (
            "1) Sussurra una frase breve\n"
            "2) Di' chiaramente: 'Sassi scivolosi sotto la finestra, fischia forte il vento'\n"
            "3) Fai una risata naturale (verifichiamo che il modello NON tagli le risate!)."
        ),
    },
    {
        "id": "loud_plosives",
        "title": "5/7 — Voce forte / Plosive (P, B) / Anti-clipping",
        "duration": 8.0,
        "instruction": (
            "Alza un po' la voce (come in un momento concitato in call) e pronuncia:\n"
            "'Pappa buona, bomba potente, passa subito la palla!'"
        ),
    },
    {
        "id": "bg_voice_tv",
        "title": "6/7 — Isolamento Voce Primaria (voce/video in sottofondo)",
        "duration": 12.0,
        "instruction": (
            "Metti un video YouTube parlato dal telefono a 1-2 metri di distanza (o saltalo con 's').\n"
            "Primi 4s: stai ZITTO (solo voce del video).\n"
            "Ultimi 8s: PARLA TU normalmente sopra il video."
        ),
    },
    {
        "id": "impulsive_knocks",
        "title": "7/7 — Rumori impulsivi (battito mani, colpi tavolo)",
        "duration": 8.0,
        "instruction": (
            "Parla normalmente mentre batti 2 volte le mani, dai 2 colpetti alla scrivania\n"
            "o sposti leggermente la sedia."
        ),
    },
]


def _make_mic_label(src: AudioSource, idx: int) -> str:
    desc = src.description.lower()
    if "apple" in src.name.lower() or "usb-c to 3.5mm" in desc:
        return "apple_usbc_35mm"
    if "playstation eye" in desc or "omnivision" in src.name.lower():
        return "ps3_eye"
    slug = "".join(c if c.isalnum() else "_" for c in desc).strip("_")
    return slug[:24] or f"mic_{idx}"


def record_simultaneous(
    sources: list[tuple[str, AudioSource]],
    out_paths: list[Path],
    duration_s: float,
    countdown_s: int = 3,
    channel_index: int = 0,
) -> list[ClipDiagnostics]:
    """Capture multiple PipeWire hardware mics simultaneously and convert to 48k mono f32."""
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)

    for i in range(countdown_s, 0, -1):
        console.print(f"  [bold yellow]Pronto... {i}[/bold yellow]")
        time.sleep(1.0)

    tmp_files: list[Path] = []
    procs: list[subprocess.Popen[str]] = []

    try:
        for _, src in sources:
            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            tmp.close()
            raw_path = Path(tmp.name)
            tmp_files.append(raw_path)
            cmd = [
                "pw-record",
                "--target",
                src.name,
                "--rate",
                str(src.rate),
                "--channels",
                str(src.channels),
                "--format",
                "f32",
                str(raw_path),
            ]
            procs.append(
                subprocess.Popen(
                    cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
                )
            )

        with Progress(
            TextColumn("[bold red]● REC[/bold red]"),
            BarColumn(bar_width=36),
            TextColumn("{task.completed:.1f}/{task.total:.1f}s"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("rec", total=duration_s)
            t0 = time.perf_counter()
            while True:
                elapsed = time.perf_counter() - t0
                if elapsed >= duration_s:
                    progress.update(task, completed=duration_s)
                    break
                progress.update(task, completed=elapsed)
                time.sleep(0.05)

        for proc in procs:
            proc.terminate()
        for proc in procs:
            try:
                proc.communicate(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()

        diagnostics: list[ClipDiagnostics] = []
        for (_, src), raw_path, out_path in zip(sources, tmp_files, out_paths):
            if not raw_path.exists() or raw_path.stat().st_size < 1024:
                raise RuntimeError(
                    f"Registrazione fallita per {src.description} (file vuoto)."
                )
            pan_filter = (
                f"pan=mono|c0=c{channel_index}" if src.channels > 1 else "anull"
            )
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(raw_path),
                    "-af",
                    pan_filter,
                    "-ar",
                    str(SAMPLE_RATE),
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_f32le",
                    str(out_path),
                ],
                check=True,
            )
            audio, sr = sf.read(out_path, dtype="float32")
            if audio.ndim > 1:
                audio = audio[:, 0]
            diagnostics.append(analyze_audio(audio, sr))
        return diagnostics
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
        for tmp_path in tmp_files:
            tmp_path.unlink(missing_ok=True)


def _print_diag_table(
    labels: list[str], diags: list[ClipDiagnostics], paths: list[Path]
) -> None:
    table = Table(title="Analisi Immediata Clip")
    table.add_column("Mic", style="cyan", no_wrap=True)
    table.add_column("RMS", justify="right")
    table.add_column("Peak", justify="right")
    table.add_column("Clip %", justify="right")
    table.add_column("Noise Floor", justify="right")
    table.add_column("Hum 50Hz", justify="right")
    table.add_column("High 8-20k", justify="right")
    table.add_column("File", style="dim")

    for label, d, p in zip(labels, diags, paths):
        clip_style = "bold red" if d.clipping_ratio_pct > 0.1 else "green"
        hum_style = "bold yellow" if d.hum_50hz_db_above_local > 6.0 else "white"
        table.add_row(
            label,
            f"{d.rms_dbfs:.1f} dB",
            f"{d.peak_dbfs:.1f} dB",
            f"[{clip_style}]{d.clipping_ratio_pct:.2f}%[/{clip_style}]",
            f"{d.noise_floor_p10_dbfs:.1f} dB",
            f"[{hum_style}]{d.hum_50hz_db_above_local:+.1f} dB[/{hum_style}]",
            f"{d.high_band_energy_ratio_db:.1f} dB",
            p.name,
        )
    console.print(table)


def _play_wav(path: Path) -> None:
    console.print(f"[cyan]▶ Riproduzione:[/cyan] {path.name} (Ctrl+C per fermare)")
    try:
        subprocess.run(["pw-play", str(path)], check=False)
    except KeyboardInterrupt:
        pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="VoxPure interactive guided multi-mic recording session"
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/eval_clips"))
    parser.add_argument("--countdown", type=int, default=3)
    args = parser.parse_args(argv)

    sources = list_pipewire_sources(include_all=False)
    if not sources:
        console.print("[bold red]Nessun microfono hardware rilevato![/bold red]")
        return 1

    console.print(
        Panel.fit(
            "[bold cyan]VoxPure — Studio di Registrazione Guidata[/bold cyan]\n"
            "Cattura RAW diretta da PipeWire (bypassa EasyEffects e filtri browser).\n"
            "Durata totale sessione: ~2 minuti.",
            border_style="cyan",
        )
    )

    table = Table(title="Microfoni Hardware Rilevati")
    table.add_column("#", style="cyan", justify="right")
    table.add_column("Label", style="bold")
    table.add_column("Descrizione")
    table.add_column("Formato Nativo", style="green")
    labeled_sources = [(_make_mic_label(s, i), s) for i, s in enumerate(sources)]
    for i, (label, s) in enumerate(labeled_sources):
        table.add_row(str(i), label, s.description, s.sample_spec)
    console.print(table)

    if len(labeled_sources) > 1:
        console.print(
            "\n[bold]Quali microfoni vuoi registrare?[/bold]\n"
            "  [cyan]a[/cyan] = TUTTI in simultanea (consigliato: 1 sola passata, clip perfettamente sincronizzate!)\n"
            "  oppure inserisci un indice (es. [cyan]0[/cyan] o [cyan]1[/cyan]):"
        )
        choice = input("Scelta [a]: ").strip().lower() or "a"
        if choice == "a":
            selected = labeled_sources
        elif choice.isdigit() and int(choice) < len(labeled_sources):
            selected = [labeled_sources[int(choice)]]
        else:
            console.print("[yellow]Scelta non valida, uso tutti i microfoni.[/yellow]")
            selected = labeled_sources
    else:
        selected = labeled_sources

    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    recorded_count = 0

    for take in SESSION_TAKES:
        take_id = str(take["id"])
        title = str(take["title"])
        duration = float(take["duration"])
        instruction = str(take["instruction"])

        while True:
            console.print(
                Panel(
                    f"[bold]{instruction}[/bold]\n\n"
                    f"Durata: [cyan]{duration:.0f}s[/cyan] | "
                    f"Mic attivi: [green]{', '.join(lbl for lbl, _ in selected)}[/green]",
                    title=f"[bold yellow]{title}[/bold yellow]",
                    border_style="yellow",
                )
            )
            cmd = input("Premi [INVIO] per registrare, [s] salta, [q] esci: ").strip().lower()
            if cmd == "q":
                console.print(
                    f"\n[bold green]Sessione terminata ({recorded_count} clip salvate).[/bold green]"
                )
                return 0
            if cmd == "s":
                console.print("[dim]Scenario saltato.[/dim]\n")
                break

            out_paths = [
                args.out_dir / lbl / f"{session_id}_{take_id}.wav"
                for lbl, _ in selected
            ]
            diags = record_simultaneous(
                sources=selected,
                out_paths=out_paths,
                duration_s=duration,
                countdown_s=args.countdown,
            )
            _print_diag_table([lbl for lbl, _ in selected], diags, out_paths)

            # Review loop
            while True:
                play_opts = " / ".join(
                    f"[{i + 1}] ascolta {lbl}" for i, (lbl, _) in enumerate(selected)
                )
                ans = (
                    input(
                        f"Azione -> [INVIO] accetta e continua | {play_opts} | [r] rifai | [q] esci: "
                    )
                    .strip()
                    .lower()
                )
                if ans == "":
                    for (lbl, src), p, d in zip(selected, out_paths, diags):
                        update_manifest(
                            clips_dir=args.out_dir,
                            clip_path=p,
                            mic_label=lbl,
                            source=src,
                            scenario=take_id,
                            notes=f"session={session_id}",
                            diag=d,
                        )
                        recorded_count += 1
                    console.print("[bold green]✓ Salvata! Avanti.[/bold green]\n")
                    break
                if ans == "r":
                    for p in out_paths:
                        p.unlink(missing_ok=True)
                    console.print("[yellow]↻ Rifacciamo questo take.[/yellow]")
                    break
                if ans == "q":
                    console.print(
                        f"\n[bold green]Uscita ({recorded_count} clip salvate).[/bold green]"
                    )
                    return 0
                if ans.isdigit() and 1 <= int(ans) <= len(out_paths):
                    _play_wav(out_paths[int(ans) - 1])
                else:
                    console.print("[dim]Comando non riconosciuto.[/dim]")

            if ans == "":
                break

    console.print(
        Panel.fit(
            f"[bold green]Sessione completata! {recorded_count} clip salvate in {args.out_dir}[/bold green]\n"
            "Torna in chat e scrivimi 'fatto': analizzo subito tutte le clip e ci lancio sopra le baseline!",
            border_style="green",
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
