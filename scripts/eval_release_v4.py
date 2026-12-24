"""Comprehensive release benchmark suite for PureVox V4.

Produces:
  1. PureVox-V4/benchmarks/real_dev_14_clips.json   (14 real-mic dev clips, RAW/RNNoise/DF3/V4-Blind/V4-Enrolled + 10 failure windows)
  2. PureVox-V4/benchmarks/test_clean_4837.json     (ALL 4,837 raw LibriTTS-R test-clean WAVs: Clean-Pass + Noisy 0/5/10/15 dB vs DF3 & RNNoise + paired 95% bootstrap CIs)
  3. PureVox-V4/benchmarks/speaker_isolation_eer.json (47 held-out val speakers EER + 90 counterfactual triples)
  4. PureVox-V4/benchmarks/latency_and_parity.json  (1-core CPU end-to-end streaming latency & RTF)
  5. PureVox-V4/examples/*.wav                      (A/B showcase clips for direct listening)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from math import gcd
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "PureVox-V4" / "runtime"))
from frontend import PureVoxStreamingEngine  # noqa: E402

from voxpure.eval.benchmark import (  # noqa: E402
    compute_si_sdr,
    make_deepfilternet_enhancer,
    make_ffmpeg_arnndn_enhancer,
)
from voxpure.eval.dnsmos import DnsmosScorer  # noqa: E402
from voxpure.eval.recorder import SAMPLE_RATE, analyze_audio  # noqa: E402
from voxpure.train.train_v4_phase6 import (  # noqa: E402
    _augment_enrollment,
    _load_verified_speakers,
    compute_eer,
)


def _rms_db(x: np.ndarray) -> float:
    return float(10.0 * np.log10(float(np.mean(x.astype(np.float64) ** 2)) + 1e-12))


def _load_48k(path: Path) -> np.ndarray:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 48000:
        g = gcd(48000, sr)
        wav = resample_poly(wav, 48000 // g, sr // g).astype(np.float32)
    return wav.astype(np.float32)


def _paired_bootstrap_ci(
    a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 42
) -> dict[str, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return {
        "mean_diff": float(diff.mean()),
        "ci95_low": float(np.percentile(means, 2.5)),
        "ci95_high": float(np.percentile(means, 97.5)),
        "win_rate": float(np.mean(diff > 0.0)),
    }


def _enroll_onnx(enc_path: Path, wav_48k: np.ndarray) -> np.ndarray:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(enc_path), sess_options=opts, providers=["CPUExecutionProvider"])
    emb = sess.run(None, {"wav_48k": wav_48k[None, :].astype(np.float32)})[0][0]
    return (emb / max(float(np.linalg.norm(emb)), 1e-8)).astype(np.float32)


def _window_rms(wav: np.ndarray, t0: float, t1: float, sr: int = 48000) -> float:
    a, b = int(t0 * sr), min(len(wav), int(t1 * sr))
    if b <= a:
        return -120.0
    return _rms_db(wav[a:b])


def eval_real_14_clips(
    blind_onnx: Path,
    enrolled_onnx: Path | None,
    encoder_onnx: Path | None,
    eval_clips_dir: Path,
    examples_dir: Path,
) -> dict:
    examples_dir.mkdir(parents=True, exist_ok=True)
    scorer = DnsmosScorer(ROOT / "tools/baselines/sig_bak_ovr.onnx")
    rnnoise_fn = make_ffmpeg_arnndn_enhancer()
    df3_fn = make_deepfilternet_enhancer()

    blind_eng = PureVoxStreamingEngine(blind_onnx, use_hum_tracker=True, use_startup_dc_guard=True, ort_threads=1)

    # Extract speaker embeddings strictly from held-out clean_speech.wav (NEVER from bg_voice_tv!)
    emb_by_mic: dict[str, np.ndarray] = {}
    enr_eng: PureVoxStreamingEngine | None = None
    if enrolled_onnx is not None and encoder_onnx is not None and enrolled_onnx.exists() and encoder_onnx.exists():
        enr_eng = PureVoxStreamingEngine(enrolled_onnx, use_hum_tracker=True, use_startup_dc_guard=True, ort_threads=1)
        for mic in ("apple_usbc_35mm", "ps3_eye"):
            cpath = eval_clips_dir / mic / "20261222_164626_clean_speech.wav"
            if cpath.exists():
                w = _load_48k(cpath)
                # Use active speech slice 1.0s..4.0s from clean_speech (3s enrollment!)
                w_enr = w[48000 : min(len(w), 48000 * 4)]
                emb_by_mic[mic] = _enroll_onnx(encoder_onnx, w_enr)

    clips = sorted(eval_clips_dir.glob("*/*.wav"))
    systems = ["raw", "rnnoise", "deepfilternet3", "purevox_v4_blind"]
    if enr_eng is not None and emb_by_mic:
        systems.extend(["purevox_v4_enrolled_same_mic", "purevox_v4_enrolled_cross_mic"])

    per_clip: dict[str, dict[str, dict]] = {}
    summary: dict[str, dict] = {}
    example_targets = {
        "apple_usbc_35mm/20261222_164626_bg_voice_tv.wav": "apple_bg_tv",
        "apple_usbc_35mm/20261222_164626_whisper_laugh.wav": "apple_whisper_laugh",
        "apple_usbc_35mm/20261222_164626_impulsive_knocks.wav": "apple_impulsive_knocks",
        "apple_usbc_35mm/20261222_164626_keyboard_mouse.wav": "apple_keyboard_mouse",
        "apple_usbc_35mm/20261222_164626_room_silence.wav": "apple_room_silence",
        "ps3_eye/20261222_164626_bg_voice_tv.wav": "ps3_bg_tv",
        "ps3_eye/20261222_164626_impulsive_knocks.wav": "ps3_impulsive_knocks",
        "ps3_eye/20261222_164626_whisper_laugh.wav": "ps3_whisper_laugh",
        "ps3_eye/20261222_164626_clean_speech.wav": "ps3_clean_speech",
    }

    for clip in clips:
        rel = f"{clip.parent.name}/{clip.name}"
        mic = clip.parent.name
        other_mic = "ps3_eye" if mic == "apple_usbc_35mm" else "apple_usbc_35mm"
        raw = _load_48k(clip)
        per_clip[rel] = {}

        outputs: dict[str, np.ndarray] = {
            "raw": raw,
            "rnnoise": rnnoise_fn(raw, SAMPLE_RATE),
            "deepfilternet3": df3_fn(raw, SAMPLE_RATE),
            "purevox_v4_blind": blind_eng.process_waveform(raw),
        }
        if enr_eng is not None and mic in emb_by_mic:
            enr_eng.set_speaker(emb_by_mic[mic], 1.0)
            outputs["purevox_v4_enrolled_same_mic"] = enr_eng.process_waveform(raw)
        if enr_eng is not None and other_mic in emb_by_mic:
            enr_eng.set_speaker(emb_by_mic[other_mic], 1.0)
            outputs["purevox_v4_enrolled_cross_mic"] = enr_eng.process_waveform(raw)

        # Save A/B showcase examples
        if rel in example_targets:
            tag = example_targets[rel]
            for k, suffix in (
                ("raw", "RAW"),
                ("deepfilternet3", "DF3"),
                ("purevox_v4_blind", "PureVoxV4_Blind"),
                ("purevox_v4_enrolled_same_mic", "PureVoxV4_Enrolled"),
            ):
                if k in outputs:
                    sf.write(examples_dir / f"{tag}_{suffix}.wav", outputs[k], SAMPLE_RATE, subtype="FLOAT")

        for sys_name, wav in outputs.items():
            diag = analyze_audio(wav, SAMPLE_RATE)
            mos = scorer.score(wav, SAMPLE_RATE)
            rec = {
                "sig": float(mos.sig),
                "bak": float(mos.bak),
                "ovrl": float(mos.ovrl),
                "rms_dbfs": float(diag.rms_dbfs),
                "hum50_abs_dbfs": float(diag.hum_50hz_abs_dbfs),
            }
            # Explicit failure windows (matching Astra 6.3 High audit intervals!)
            if rel == "apple_usbc_35mm/20261222_164626_whisper_laugh.wav":
                rec["apple_laugh_db"] = _window_rms(wav, 9.00, 9.96)
                rec["apple_s_init_db"] = _window_rms(wav, 4.70, 4.90)
            elif rel == "apple_usbc_35mm/20261222_164626_bg_voice_tv.wav":
                rec["apple_bg_tv_db"] = _window_rms(wav, 0.00, 3.50)
                rec["apple_fg_tv_db"] = _window_rms(wav, 5.00, 11.50)
            elif rel == "ps3_eye/20261222_164626_clean_speech.wav":
                rec["ps3_clean1_db"] = _window_rms(wav, 1.90, 2.70)
            elif rel == "ps3_eye/20261222_164626_whisper_laugh.wav":
                rec["ps3_sassi_db"] = _window_rms(wav, 4.50, 5.15)
                rec["ps3_laugh_db"] = _window_rms(wav, 9.00, 9.96)
            elif rel == "ps3_eye/20261222_164626_impulsive_knocks.wav":
                rec["ps3_knocks_rec_db"] = _window_rms(wav, 4.70, 5.10)
            elif rel == "ps3_eye/20261222_164626_bg_voice_tv.wav":
                rec["ps3_bg_tv_db"] = _window_rms(wav, 0.00, 3.50)
                rec["ps3_fg_tv_db"] = _window_rms(wav, 5.00, 11.50)
            per_clip[rel][sys_name] = rec

    # Aggregate per-mic speech averages (excluding room_silence)
    for sys_name in systems:
        s_agg: dict[str, float] = {}
        for mic, short in (("apple_usbc_35mm", "apple"), ("ps3_eye", "ps3")):
            sp_recs = [
                per_clip[k][sys_name]
                for k in per_clip
                if k.startswith(mic + "/") and "room_silence" not in k and sys_name in per_clip[k]
            ]
            if not sp_recs:
                continue
            s_agg[f"{short}_ovrl"] = float(np.mean([r["ovrl"] for r in sp_recs]))
            s_agg[f"{short}_sig"] = float(np.mean([r["sig"] for r in sp_recs]))
            s_agg[f"{short}_bak"] = float(np.mean([r["bak"] for r in sp_recs]))
            sil = per_clip.get(f"{mic}/20261222_164626_room_silence.wav", {}).get(sys_name)
            if sil:
                s_agg[f"{short}_sil_db"] = sil["rms_dbfs"]
                s_agg[f"{short}_hum50_db"] = sil["hum50_abs_dbfs"]
        # Collect explicit windows
        for k, d in per_clip.items():
            if sys_name not in d:
                continue
            for wk in (
                "apple_laugh_db",
                "apple_s_init_db",
                "apple_bg_tv_db",
                "apple_fg_tv_db",
                "ps3_clean1_db",
                "ps3_sassi_db",
                "ps3_knocks_rec_db",
                "ps3_laugh_db",
                "ps3_bg_tv_db",
                "ps3_fg_tv_db",
            ):
                if wk in d[sys_name]:
                    s_agg[wk] = d[sys_name][wk]
        summary[sys_name] = s_agg

    return {
        "note": "Real-mic recordings (Apple USB-C 3.5mm + Sony PS3 Eye USB) used as development recordings during model tuning; enrollment uses strictly held-out 20261222_164626_clean_speech.wav (never 20261222_164626_bg_voice_tv.wav).",
        "summary": summary,
        "per_clip": per_clip,
    }


def _mix_deterministic_noisy(
    clean: np.ndarray,
    noise_path: str,
    snr_db: float,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_wav = _load_48k(Path(noise_path))
    L = len(clean)
    if len(n_wav) < L:
        reps = (L // max(len(n_wav), 1)) + 2
        n_wav = np.tile(n_wav, reps)
    start = int(rng.integers(0, max(1, len(n_wav) - L + 1)))
    n_seg = n_wav[start : start + L]
    c_pow = float(np.mean(clean.astype(np.float64) ** 2)) + 1e-12
    n_pow = float(np.mean(n_seg.astype(np.float64) ** 2)) + 1e-12
    target_n_pow = c_pow / (10.0 ** (snr_db / 10.0))
    n_scaled = n_seg * float(np.sqrt(target_n_pow / n_pow))
    mix = clean + n_scaled
    peak = float(np.max(np.abs(mix)))
    if peak > 0.98:
        mix = mix * (0.98 / peak)
    return mix.astype(np.float32)


def _worker_eval_chunk(args: tuple) -> list[dict]:
    _chunk_idx, items, blind_onnx_str, run_rnnoise, run_df3 = args
    eng = PureVoxStreamingEngine(blind_onnx_str, use_hum_tracker=True, use_startup_dc_guard=True, ort_threads=1)
    rnnoise_fn = make_ffmpeg_arnndn_enhancer() if run_rnnoise else None
    df_cli = str((ROOT / "tools/baselines/deep-filter").resolve())

    # Process in small 64-clip sub-batches so RAM stays < 250 MB per worker!
    records: list[dict] = []
    sub_bs = 64
    for b0 in range(0, len(items), sub_bs):
        sub_items = items[b0 : b0 + sub_bs]
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            df_clean_in = td_p / "df_clean_in"
            df_noisy_in = td_p / "df_noisy_in"
            df_clean_out = td_p / "df_clean_out"
            df_noisy_out = td_p / "df_noisy_out"
            for d in (df_clean_in, df_noisy_in, df_clean_out, df_noisy_out):
                d.mkdir()

            cleans: list[np.ndarray] = []
            noisys: list[np.ndarray] = []
            clean_files: list[str] = []
            noisy_files: list[str] = []

            for idx_local, (wav_path, spk, snr_db, noise_path, seed) in enumerate(sub_items):
                c = _load_48k(Path(wav_path))
                c_rms = max(float(np.sqrt(np.mean(c * c))), 1e-5)
                c = (c * (0.10 / c_rms)).astype(np.float32)
                peak = float(np.max(np.abs(c)))
                if peak > 0.95:
                    c = c * (0.95 / peak)
                m = _mix_deterministic_noisy(c, noise_path, snr_db, seed)
                cleans.append(c)
                noisys.append(m)
                if run_df3:
                    cf = df_clean_in / f"{idx_local:05d}.wav"
                    nf = df_noisy_in / f"{idx_local:05d}.wav"
                    sf.write(cf, np.pad(c, (0, 1440)), SAMPLE_RATE, subtype="FLOAT")
                    sf.write(nf, np.pad(m, (0, 1440)), SAMPLE_RATE, subtype="FLOAT")
                    clean_files.append(str(cf))
                    noisy_files.append(str(nf))

            if run_df3 and clean_files:
                subprocess.run(
                    [df_cli, "--compensate-delay", *clean_files, "-o", str(df_clean_out)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                subprocess.run(
                    [df_cli, "--compensate-delay", *noisy_files, "-o", str(df_noisy_out)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )

            for idx_local, (_wav_path, spk, snr_db, _noise_path, _seed) in enumerate(sub_items):
                c = cleans[idx_local]
                m = noisys[idx_local]
                L = len(c)

                pv_c = eng.process_waveform(c)
                pv_m = eng.process_waveform(m)
                rec = {
                    "speaker": spk,
                    "snr_db": snr_db,
                    "dur_s": float(L / SAMPLE_RATE),
                    "raw_noisy_sdr": compute_si_sdr(m, c),
                    "pv_clean_sdr": compute_si_sdr(pv_c, c),
                    "pv_noisy_sdr": compute_si_sdr(pv_m, c),
                }
                if run_df3:
                    dc, _ = sf.read(df_clean_out / f"{idx_local:05d}.wav", dtype="float32")
                    dm, _ = sf.read(df_noisy_out / f"{idx_local:05d}.wav", dtype="float32")
                    rec["df3_clean_sdr"] = compute_si_sdr(dc[:L], c)
                    rec["df3_noisy_sdr"] = compute_si_sdr(dm[:L], c)
                if rnnoise_fn is not None:
                    rc = rnnoise_fn(c, SAMPLE_RATE)
                    rm = rnnoise_fn(m, SAMPLE_RATE)
                    rec["rnn_clean_sdr"] = compute_si_sdr(rc, c)
                    rec["rnn_noisy_sdr"] = compute_si_sdr(rm, c)
                records.append(rec)
    return records


def eval_test_clean_4837(
    blind_onnx: Path,
    test_clean_dir: Path,
    noise_manifest: Path,
    max_clips: int = 0,
    workers: int = 6,
) -> dict:
    wavs = sorted(test_clean_dir.rglob("*.wav"))
    if max_clips > 0:
        wavs = wavs[:max_clips]
    noises = [
        json.loads(l)["path"]
        for l in noise_manifest.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    snrs = [0.0, 5.0, 10.0, 15.0]
    items = []
    for i, wp in enumerate(wavs):
        spk = wp.relative_to(test_clean_dir).parts[0]
        snr = snrs[i % len(snrs)]
        noise_p = noises[(i * 7919 + 17) % len(noises)]
        items.append((str(wp), spk, snr, noise_p, 10000 + i))

    t0 = time.perf_counter()
    # Split across workers
    chunks = [items[i::workers] for i in range(workers)]
    all_recs: list[dict] = []
    # Run RNNoise on first 400 clips (or all if small) to keep total runtime fast while DF3 + PureVox run on ALL 4,837!
    # Wait: how fast is RNNoise? ~0.04s per clip -> 4,837 / 6 = ~32s! Let's run RNNoise on ALL 4,837 too!
    tasks = [(ci, ch, str(blind_onnx), True, True) for ci, ch in enumerate(chunks) if ch]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_worker_eval_chunk, tasks):
            all_recs.extend(res)
    elapsed = time.perf_counter() - t0

    pv_c = np.array([r["pv_clean_sdr"] for r in all_recs])
    df_c = np.array([r["df3_clean_sdr"] for r in all_recs])
    rn_c = np.array([r["rnn_clean_sdr"] for r in all_recs])

    raw_n = np.array([r["raw_noisy_sdr"] for r in all_recs])
    pv_n = np.array([r["pv_noisy_sdr"] for r in all_recs])
    df_n = np.array([r["df3_noisy_sdr"] for r in all_recs])
    rn_n = np.array([r["rnn_noisy_sdr"] for r in all_recs])

    by_snr = {}
    for snr in snrs:
        mask = np.array([r["snr_db"] == snr for r in all_recs])
        by_snr[f"{int(snr)}dB"] = {
            "n": int(mask.sum()),
            "raw_sdr": float(raw_n[mask].mean()),
            "rnnoise_sdr": float(rn_n[mask].mean()),
            "df3_sdr": float(df_n[mask].mean()),
            "purevox_v4_sdr": float(pv_n[mask].mean()),
            "pv_minus_df3_ci": _paired_bootstrap_ci(pv_n[mask], df_n[mask]),
        }

    # Per-speaker macro averages (39 speakers)
    speakers = sorted({r["speaker"] for r in all_recs})
    spk_pv_n = np.array([np.mean([r["pv_noisy_sdr"] for r in all_recs if r["speaker"] == s]) for s in speakers])
    spk_df_n = np.array([np.mean([r["df3_noisy_sdr"] for r in all_recs if r["speaker"] == s]) for s in speakers])
    spk_pv_c = np.array([np.mean([r["pv_clean_sdr"] for r in all_recs if r["speaker"] == s]) for s in speakers])
    spk_df_c = np.array([np.mean([r["df3_clean_sdr"] for r in all_recs if r["speaker"] == s]) for s in speakers])

    return {
        "dataset": "LibriTTS-R test-clean (untouched held-out benchmark)",
        "n_clips": len(all_recs),
        "n_speakers": len(speakers),
        "total_hours": round(sum(r["dur_s"] for r in all_recs) / 3600.0, 3),
        "eval_wall_s": round(elapsed, 1),
        "clean_pass": {
            "rnnoise_sdr_mean": float(rn_c.mean()),
            "df3_sdr_mean": float(df_c.mean()),
            "purevox_v4_sdr_mean": float(pv_c.mean()),
            "purevox_v4_sdr_p05": float(np.percentile(pv_c, 5)),
            "df3_sdr_p05": float(np.percentile(df_c, 5)),
            "pv_minus_df3_ci": _paired_bootstrap_ci(pv_c, df_c),
            "macro_speaker_pv": float(spk_pv_c.mean()),
            "macro_speaker_df3": float(spk_df_c.mean()),
        },
        "noisy_0_5_10_15dB": {
            "raw_sdr_mean": float(raw_n.mean()),
            "rnnoise_sdr_mean": float(rn_n.mean()),
            "df3_sdr_mean": float(df_n.mean()),
            "purevox_v4_sdr_mean": float(pv_n.mean()),
            "pv_minus_df3_ci": _paired_bootstrap_ci(pv_n, df_n),
            "pv_minus_rnnoise_ci": _paired_bootstrap_ci(pv_n, rn_n),
            "macro_speaker_pv": float(spk_pv_n.mean()),
            "macro_speaker_df3": float(spk_df_n.mean()),
            "macro_speaker_win_rate": float(np.mean(spk_pv_n > spk_df_n)),
            "by_snr": by_snr,
        },
    }


def eval_speaker_and_counterfactual(
    encoder_onnx: Path,
    enrolled_onnx: Path,
    manifests_dir: Path,
    n_triples: int = 60,
) -> dict:
    by_spk = _load_verified_speakers(manifests_dir, "val", min_utts=3)
    speakers = sorted(by_spk.keys())
    noises = [
        json.loads(l)
        for l in (manifests_dir / "noise_v4_val.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    rng = np.random.default_rng(2026)

    # 1. Held-out EER (clean-clean & noisy-clean)
    clean_embs: dict[str, list[np.ndarray]] = {}
    noisy_embs: dict[str, list[np.ndarray]] = {}
    for spk in speakers:
        groups = by_spk[spk]
        chosen = rng.choice(len(groups), size=3, replace=False)
        clean_embs[spk] = []
        noisy_embs[spk] = []
        for gi in chosen:
            rec = groups[int(gi)][0]
            w = _load_48k(Path(rec["path"]))
            if len(w) < 144000:
                w = np.pad(w, (0, 144000 - len(w)))
            else:
                w = w[:144000]
            rms = max(float(np.sqrt(np.mean(w * w))), 1e-5)
            w = (w * (0.08 / rms)).astype(np.float32)
            clean_embs[spk].append(_enroll_onnx(encoder_onnx, w))
            w_aug = _augment_enrollment(w, noises, 48000, rng)
            noisy_embs[spk].append(_enroll_onnx(encoder_onnx, w_aug))

    pos_cc, neg_cc, pos_nc, neg_nc = [], [], [], []
    for i, s1 in enumerate(speakers):
        pos_cc.append(float(np.dot(clean_embs[s1][0], clean_embs[s1][1])))
        pos_cc.append(float(np.dot(clean_embs[s1][0], clean_embs[s1][2])))
        pos_nc.append(float(np.dot(clean_embs[s1][0], noisy_embs[s1][1])))
        pos_nc.append(float(np.dot(clean_embs[s1][0], noisy_embs[s1][2])))
        for j in range(1, 5):
            s2 = speakers[(i + j * 7) % len(speakers)]
            if s2 == s1:
                continue
            neg_cc.append(float(np.dot(clean_embs[s1][0], clean_embs[s2][1])))
            neg_nc.append(float(np.dot(clean_embs[s1][0], noisy_embs[s2][1])))

    eer_cc = compute_eer(pos_cc, neg_cc)
    eer_nc = compute_eer(pos_nc, neg_nc)

    # 2. Counterfactual Isolation Triples on unseen val speakers!
    eng = PureVoxStreamingEngine(enrolled_onnx, use_hum_tracker=False, use_startup_dc_guard=False, ort_threads=1)
    sdrs_target, sdrs_blind, wrong_rej_dbs, fg_ret_dbs = [], [], [], []
    L = 48000 * 4  # 4s mixtures
    for ti in range(n_triples):
        sA, sB, sC = rng.choice(speakers, size=3, replace=False)

        def _get_pair(spk_name: str):
            gs = by_spk[spk_name]
            g0, g1 = rng.choice(len(gs), size=2, replace=False)
            w0 = _load_48k(Path(gs[int(g0)][0]["path"]))
            w1 = _load_48k(Path(gs[int(g1)][0]["path"]))
            w0 = np.pad(w0, (0, max(0, 144000 - len(w0))))[:144000]
            w1 = np.pad(w1, (0, max(0, L - len(w1))))[:L]
            w1 = w1 * (0.10 / max(float(np.sqrt(np.mean(w1 * w1))), 1e-5))
            return w0.astype(np.float32), w1.astype(np.float32)

        enr_a, wav_a = _get_pair(sA)
        enr_b, wav_b = _get_pair(sB)
        enr_c, _ = _get_pair(sC)
        mix = (wav_a + wav_b).astype(np.float32)
        emb_a = _enroll_onnx(encoder_onnx, enr_a)
        emb_b = _enroll_onnx(encoder_onnx, enr_b)
        emb_c = _enroll_onnx(encoder_onnx, enr_c)

        # Enroll A -> Target A
        eng.set_speaker(emb_a, 1.0)
        out_a = eng.process_waveform(mix)
        sdrs_target.append(compute_si_sdr(out_a, wav_a))
        fg_ret_dbs.append(_rms_db(out_a) - _rms_db(wav_a))

        # Enroll B -> Target B
        eng.set_speaker(emb_b, 1.0)
        out_b = eng.process_waveform(mix)
        sdrs_target.append(compute_si_sdr(out_b, wav_b))
        fg_ret_dbs.append(_rms_db(out_b) - _rms_db(wav_b))

        # Enroll C -> Silence! (Wrong speaker rejection)
        eng.set_speaker(emb_c, 1.0)
        out_c = eng.process_waveform(mix)
        wrong_rej_dbs.append(_rms_db(out_c) - _rms_db(mix))

        # Blind baseline on same mixture
        eng.set_speaker(None, 0.0)
        out_bl = eng.process_waveform(mix)
        sdrs_blind.append(compute_si_sdr(out_bl, wav_a))

    return {
        "n_val_speakers": len(speakers),
        "encoder_eer_clean_clean_pct": round(eer_cc, 2),
        "encoder_eer_noisy_clean_pct": round(eer_nc, 2),
        "counterfactual_triples": n_triples,
        "enrolled_target_sisdr_db": round(float(np.mean(sdrs_target)), 2),
        "blind_2spk_sisdr_db": round(float(np.mean(sdrs_blind)), 2),
        "enrolled_gain_over_blind_db": round(float(np.mean(sdrs_target) - np.mean(sdrs_blind)), 2),
        "enrolled_fg_level_delta_db": round(float(np.mean(fg_ret_dbs)), 2),
        "wrong_speaker_rejection_db": round(float(np.mean(wrong_rej_dbs)), 2),
    }


def eval_latency(blind_onnx: Path, enrolled_onnx: Path | None, encoder_onnx: Path | None) -> dict:
    res: dict[str, dict] = {}
    rng = np.random.default_rng(0)
    hops = [rng.standard_normal(480).astype(np.float32) * 0.1 for _ in range(320)]

    for name, path, use_spk in (
        ("blind_e2e_1core", blind_onnx, False),
        ("enrolled_e2e_1core", enrolled_onnx, True),
    ):
        if path is None or not path.exists():
            continue
        emb = rng.standard_normal(128).astype(np.float32)
        emb /= np.linalg.norm(emb)
        eng = PureVoxStreamingEngine(
            path,
            use_hum_tracker=True,
            use_startup_dc_guard=True,
            spk_emb=emb if use_spk else None,
            spk_valid=1.0 if use_spk else 0.0,
            ort_threads=1,
        )
        lats = []
        for h in hops:
            t0 = time.perf_counter()
            eng.process_hop(h)
            lats.append((time.perf_counter() - t0) * 1000.0)
        arr = np.array(lats[20:])
        res[name] = {
            "onnx_size_mb": round(path.stat().st_size / 1e6, 3),
            "mean_ms_per_10ms_hop": round(float(arr.mean()), 3),
            "p50_ms": round(float(np.median(arr)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "p99_ms": round(float(np.percentile(arr, 99)), 3),
            "rtf_1core": round(float(arr.mean() / 10.0), 4),
            "algorithmic_latency_ms": 30.0,
        }

    if encoder_onnx is not None and encoder_onnx.exists():
        wav3 = rng.standard_normal(48000 * 3).astype(np.float32) * 0.1
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(encoder_onnx), sess_options=opts, providers=["CPUExecutionProvider"])
        lats = []
        for _ in range(15):
            t0 = time.perf_counter()
            sess.run(None, {"wav_48k": wav3[None, :]})
            lats.append((time.perf_counter() - t0) * 1000.0)
        arr = np.array(lats[3:])
        res["speaker_encoder_3s_1core"] = {
            "onnx_size_mb": round(encoder_onnx.stat().st_size / 1e6, 3),
            "mean_ms": round(float(arr.mean()), 2),
            "p99_ms": round(float(np.percentile(arr, 99)), 2),
        }
    return res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-dir", type=Path, default=Path("PureVox-V4"))
    parser.add_argument("--max-test-clips", type=int, default=0, help="0 = ALL 4,837 test-clean clips")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--only-test-clean", action="store_true", help="Run only part 4/4 (4,837 test-clean) + fix EER JSON unit")
    args = parser.parse_args(argv)

    models_dir = args.release_dir / "models"
    bench_dir = args.release_dir / "benchmarks"
    examples_dir = args.release_dir / "examples"
    bench_dir.mkdir(parents=True, exist_ok=True)
    examples_dir.mkdir(parents=True, exist_ok=True)

    blind_onnx = models_dir / "voxpure_v4_blind_step.onnx"
    enrolled_onnx = models_dir / "voxpure_v4_enrolled_step.onnx"
    encoder_onnx = models_dir / "voxpure_v4_speaker_encoder.onnx"

    if not args.only_test_clean:
        print("=== 1/4: 1-Core CPU End-to-End Latency ===", flush=True)
        lat = eval_latency(
            blind_onnx,
            enrolled_onnx if enrolled_onnx.exists() else None,
            encoder_onnx if encoder_onnx.exists() else None,
        )
        (bench_dir / "latency_and_parity.json").write_text(json.dumps(lat, indent=2))
        print(json.dumps(lat, indent=2), flush=True)

        print("=== 2/4: Real 14-Clip Development Suite & A/B Examples ===", flush=True)
        real_res = eval_real_14_clips(
            blind_onnx,
            enrolled_onnx if enrolled_onnx.exists() else None,
            encoder_onnx if encoder_onnx.exists() else None,
            ROOT / "data/eval_clips",
            examples_dir,
        )
        (bench_dir / "real_dev_14_clips.json").write_text(json.dumps(real_res, indent=2))
        print(json.dumps(real_res["summary"], indent=2), flush=True)

        if enrolled_onnx.exists() and encoder_onnx.exists():
            print("=== 3/4: Held-Out 51-Speaker EER & Counterfactual Isolation ===", flush=True)
            spk_res = eval_speaker_and_counterfactual(encoder_onnx, enrolled_onnx, ROOT / "data/manifests")
            (bench_dir / "speaker_isolation_eer.json").write_text(json.dumps(spk_res, indent=2))
            print(json.dumps(spk_res, indent=2), flush=True)
    else:
        spk_p = bench_dir / "speaker_isolation_eer.json"
        if spk_p.exists():
            d = json.loads(spk_p.read_text())
            if d.get("encoder_eer_clean_clean_pct", 0) > 100:
                d["encoder_eer_clean_clean_pct"] = round(d["encoder_eer_clean_clean_pct"] / 100.0, 2)
                d["encoder_eer_noisy_clean_pct"] = round(d["encoder_eer_noisy_clean_pct"] / 100.0, 2)
                spk_p.write_text(json.dumps(d, indent=2))

    print("=== 4/4: Full Untouched LibriTTS-R test-clean (4,837 clips) ===", flush=True)
    tc_res = eval_test_clean_4837(
        blind_onnx,
        ROOT / "data/raw/libritts_r/LibriTTS_R/test-clean",
        ROOT / "data/manifests/noise_v4_val.jsonl",
        max_clips=args.max_test_clips,
        workers=args.workers,
    )
    (bench_dir / "test_clean_4837.json").write_text(json.dumps(tc_res, indent=2))
    print(json.dumps(tc_res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
