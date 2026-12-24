"""Scrub all laughter/human-vocalization clips from noise/impulse manifests and build
curated uploader-disjoint positive manifests (`laughter_v4_*.jsonl`, `whisper_v4_*.jsonl`,
`vocalset_v4_*.jsonl`) for Phase 5C speech-preservation training!
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

FSD_ROOT = Path("data/raw/fsd50k")
MAN_DIR = Path("data/manifests")

LAUGH_LABELS = {
    "Laughter",
    "Giggle",
    "Snicker",
    "Chuckle_and_chortle",
    "Belly_laugh",
    "Cackle",
}
WHISPER_LABELS = {"Whispering"}

# Exclude noisy/crowd/music/mixed-speaker clips when curating clean single-person targets
BAD_CONTEXT_LABELS = {
    "Applause",
    "Cheering",
    "Crowd",
    "Chatter",
    "Music",
    "Musical_instrument",
    "Singing",
    "Traffic_noise_and_roadway_noise",
    "Motor_vehicle_(road)",
    "Vehicle",
    "Television",
    "Radio",
    "Telephone",
    "Speech_synthesizer",
    "Wind",
    "Rain",
    "Water",
    "Thunder",
    "Siren",
    "Alarm",
    "Explosion",
    "Gunshot_and_gunfire",
    "Bark",
    "Animal",
    "Clapping",
    "Bell",
    "Screaming",
    "Crying_and_sobbing",
}

ALLOWED_LIC = (
    "creativecommons.org/publicdomain/zero/",
    "creativecommons.org/licenses/by/",
)


def _is_permissive(lic: str) -> bool:
    low = str(lic).lower()
    if "by-nc" in low or "by-sa" in low or "sampling" in low:
        return False
    return any(s in low for s in ALLOWED_LIC)


def _load_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _write_jsonl(p: Path, rows: list[dict]) -> None:
    with p.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def main() -> int:
    # 1. Collect ALL FSD50K laughter/whisper file paths so we can scrub them from noise/impulses
    laugh_paths_all: set[str] = set()
    curated_laugh: list[dict] = []
    curated_whisper: list[dict] = []

    for split in ("dev", "eval"):
        info = json.loads((FSD_ROOT / f"FSD50K.metadata/{split}_clips_info_FSD50K.json").read_text(encoding="utf-8"))
        csv_p = FSD_ROOT / f"FSD50K.ground_truth/{split}.csv"
        audio_dir = FSD_ROOT / f"FSD50K.{split}_audio"
        with csv_p.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                fid = str(row["fname"]).strip()
                labs = {s.strip() for s in row["labels"].split(",") if s.strip()}
                wav = audio_dir / f"{fid}.wav"
                if not wav.exists():
                    continue
                res_path = str(wav.resolve())
                if labs & (LAUGH_LABELS | WHISPER_LABELS):
                    laugh_paths_all.add(res_path)

                meta = info.get(fid, {})
                lic = meta.get("license", "")
                if not _is_permissive(lic):
                    continue
                if labs & BAD_CONTEXT_LABELS:
                    continue

                is_laugh = bool(labs & LAUGH_LABELS)
                is_whisp = bool(labs & WHISPER_LABELS)
                if not (is_laugh or is_whisp):
                    continue

                # Quick audio sanity check (duration 0.4..12s, not clipped, non-silent)
                try:
                    x, sr = sf.read(res_path, dtype="float32")
                    if x.ndim > 1:
                        x = x[:, 0]
                    dur = len(x) / max(sr, 1)
                    if dur < 0.35 or dur > 15.0:
                        continue
                    peak = float(np.max(np.abs(x)))
                    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
                    if rms < 1e-4 or peak > 0.995 and float(np.mean(np.abs(x) > 0.99)) > 0.01:
                        continue
                except Exception:
                    continue

                uploader = str(meta.get("uploader", f"u_{fid}"))
                rec = {
                    "path": res_path,
                    "corpus": "fsd50k_laughter" if is_laugh else "fsd50k_whisper",
                    "uploader": uploader,
                    "license": lic,
                    "labels": sorted(labs),
                    "sr": int(sr),
                    "duration_s": round(float(dur), 3),
                    "max_valid_hz": min(20000.0, float(sr) * 0.48),
                    "orig_split": split,
                }
                if is_laugh:
                    curated_laugh.append(rec)
                if is_whisp:
                    curated_whisper.append(rec)

    # 2. Scrub ALL laughter/whisper clips from noise_v4_* and impulses_v4_*!
    for fname in ("noise_v4_train.jsonl", "noise_v4_val.jsonl", "impulses_v4_train.jsonl", "impulses_v4_val.jsonl"):
        p = MAN_DIR / fname
        if not p.exists():
            continue
        rows = _load_jsonl(p)
        kept = [r for r in rows if str(Path(r["path"]).resolve()) not in laugh_paths_all]
        removed = len(rows) - len(kept)
        if removed > 0:
            _write_jsonl(p, kept)
        print(f"[SCRUB] {fname}: removed {removed} laughter/whisper clips (kept {len(kept)})")

    # 3. Split curated laughter & whisper uploader-disjointly (and cap per-uploader clips <= 15 for whisper!)
    def _split_uploader_disjoint(items: list[dict], max_per_uploader: int) -> tuple[list[dict], list[dict]]:
        by_u: dict[str, list[dict]] = defaultdict(list)
        for r in items:
            by_u[r["uploader"]].append(r)
        uploaders = sorted(by_u.keys())
        val_u = set(uploaders[::6])  # ~16% uploaders strictly held out for val
        tr, va = [], []
        for u, recs in by_u.items():
            capped = recs[:max_per_uploader]
            if u in val_u:
                va.extend(capped)
            else:
                tr.extend(capped)
        return tr, va

    l_tr, l_va = _split_uploader_disjoint(curated_laugh, max_per_uploader=20)
    w_tr, w_va = _split_uploader_disjoint(curated_whisper, max_per_uploader=15)

    _write_jsonl(MAN_DIR / "laughter_v4_train.jsonl", l_tr)
    _write_jsonl(MAN_DIR / "laughter_v4_val.jsonl", l_va)
    _write_jsonl(MAN_DIR / "whisper_v4_train.jsonl", w_tr)
    _write_jsonl(MAN_DIR / "whisper_v4_val.jsonl", w_va)

    # 4. Also extract VocalSet expressive vocalizations from speech_v4_train.jsonl into vocalset_v4_train.jsonl
    sp_tr = _load_jsonl(MAN_DIR / "speech_v4_train.jsonl")
    vs_tr = [r for r in sp_tr if "vocalset" in str(r.get("corpus", "")).lower()]
    _write_jsonl(MAN_DIR / "vocalset_v4_train.jsonl", vs_tr)

    print(
        f"[CURATED POSITIVES]\n"
        f"  Laughter: train={len(l_tr)}, val={len(l_va)} (uploader-disjoint)\n"
        f"  Whisper : train={len(w_tr)}, val={len(w_va)} (uploader-disjoint, capped <=15/uploader)\n"
        f"  VocalSet: train={len(vs_tr)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
