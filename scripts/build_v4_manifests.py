"""Build strictly speaker-disjoint V4 manifests & 256-mixture multi-speaker dev bank.

Combines existing permissive corpora (VCTK, Italian M-AILABS, VocalSet, ACE, DNS5 Freesound,
DNS5 RIRs) with new V4 P0 corpora (LibriTTS-R CC BY 4.0, MUSAN CC BY 4.0, FSD50K CC0/CC-BY).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import soundfile as sf

RAW_DIR = Path("data/raw")
MAN_DIR = Path("data/manifests")


def _load_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(json.loads(line))
    return out


def _write_jsonl(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def _scan_libritts_split(split_dir: Path, corpus_tag: str) -> list[dict]:
    if not split_dir.exists():
        return []
    rows = []
    for wav in sorted(split_dir.rglob("*.wav")):
        # LibriTTS-R path: <split>/<speaker_id>/<chapter_id>/<utt>.wav
        rel = wav.relative_to(split_dir)
        spk = f"libritts_{rel.parts[0]}" if len(rel.parts) >= 2 else f"libritts_{wav.stem.split('_')[0]}"
        try:
            info = sf.info(str(wav))
            dur = info.frames / max(info.samplerate, 1)
            if dur < 1.2:
                continue
        except Exception:
            continue
        rows.append(
            {
                "path": str(wav.resolve()),
                "corpus": corpus_tag,
                "speaker": spk,
                "sr": int(info.samplerate),
                "duration_s": round(float(dur), 3),
                "max_valid_hz": 11500.0,  # 24 kHz native LibriTTS-R -> safe 11.5 kHz cap
            }
        )
    return rows


def _scan_musan(musan_dir: Path) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Return (noise_train, noise_val, speech_bg_train, speech_bg_val) from MUSAN (CC BY 4.0)."""
    if not musan_dir.exists():
        return [], [], [], []
    n_tr, n_va, s_tr, s_va = [], [], [], []
    for sub in ("noise", "music"):
        base = musan_dir / sub
        if not base.exists():
            continue
        wavs = sorted(base.rglob("*.wav"))
        for idx, wav in enumerate(wavs):
            try:
                info = sf.info(str(wav))
                dur = info.frames / max(info.samplerate, 1)
                if dur < 1.0:
                    continue
            except Exception:
                continue
            rec = {
                "path": str(wav.resolve()),
                "corpus": f"musan_{sub}",
                "sr": int(info.samplerate),
                "duration_s": round(float(dur), 3),
            }
            (n_va if idx % 10 == 0 else n_tr).append(rec)

    sp_base = musan_dir / "speech"
    if sp_base.exists():
        wavs = sorted(sp_base.rglob("*.wav"))
        for idx, wav in enumerate(wavs):
            try:
                info = sf.info(str(wav))
                dur = info.frames / max(info.samplerate, 1)
                if dur < 2.0:
                    continue
            except Exception:
                continue
            rec = {
                "path": str(wav.resolve()),
                "corpus": "musan_speech",
                "speaker": f"musan_{wav.stem}",
                "sr": int(info.samplerate),
                "duration_s": round(float(dur), 3),
                "max_valid_hz": 7800.0,
            }
            (s_va if idx % 10 == 0 else s_tr).append(rec)
    return n_tr, n_va, s_tr, s_va


def main() -> int:
    # Start from existing v3 manifests (VCTK, Italian, VocalSet, DNS5 Freesound, ACE)
    base_sp_tr = [r for r in _load_jsonl(MAN_DIR / "speech_train.jsonl") if not str(r.get("corpus", "")).startswith("libritts")]
    base_sp_va = [r for r in _load_jsonl(MAN_DIR / "speech_val.jsonl") if not str(r.get("corpus", "")).startswith("libritts")]
    base_nz_tr = [r for r in _load_jsonl(MAN_DIR / "noise_train.jsonl") if not str(r.get("corpus", "")).startswith(("musan", "fsd50k"))]
    base_nz_va = [r for r in _load_jsonl(MAN_DIR / "noise_val.jsonl") if not str(r.get("corpus", "")).startswith(("musan", "fsd50k"))]

    # 1. LibriTTS-R (strictly speaker-disjoint train / val / test!)
    lt_root = RAW_DIR / "libritts_r" / "LibriTTS_R"
    lt_tr = _scan_libritts_split(lt_root / "train-clean-100", "libritts_r_100")
    lt_tr += _scan_libritts_split(lt_root / "train-clean-360", "libritts_r_360")
    lt_va = _scan_libritts_split(lt_root / "dev-clean", "libritts_r_dev")
    lt_te = _scan_libritts_split(lt_root / "test-clean", "libritts_r_test")
    print(f"LibriTTS-R: train={len(lt_tr)}, val={len(lt_va)}, test={len(lt_te)}")

    # 2. MUSAN
    musan_root = RAW_DIR / "musan" / "musan"
    m_nz_tr, m_nz_va, m_sp_tr, m_sp_va = _scan_musan(musan_root)
    print(f"MUSAN: noise_tr={len(m_nz_tr)}, noise_va={len(m_nz_va)}, bg_sp_tr={len(m_sp_tr)}, bg_sp_va={len(m_sp_va)}")

    # 3. FSD50K (re-audit permissiveness & split impulses vs ambient noises)
    fsd_root = RAW_DIR / "fsd50k"
    imp_tr, imp_va, f_nz_tr, f_nz_va = [], [], [], []
    if fsd_root.exists():
        from download_v4_datasets import audit_and_prune_fsd50k  # type: ignore

        imp_tr, imp_va, f_nz_tr, f_nz_va = audit_and_prune_fsd50k(fsd_root)

    sp_train = base_sp_tr + lt_tr
    sp_val = base_sp_va + lt_va
    sp_test = lt_te

    nz_train = base_nz_tr + m_nz_tr + f_nz_tr
    nz_val = base_nz_va + m_nz_va + f_nz_va

    # Enforce strict zero speaker overlap across train / val / test!
    tr_spks = {r["speaker"] for r in sp_train}
    leaked_va = tr_spks & {r["speaker"] for r in sp_val}
    if leaked_va:
        print(f"[CLEAN] Removing {len(leaked_va)} leaked speaker(s) from val -> {sorted(leaked_va)}")
        sp_val = [r for r in sp_val if r["speaker"] not in leaked_va]
    va_spks = {r["speaker"] for r in sp_val}
    te_spks = {r["speaker"] for r in sp_test}
    assert not (tr_spks & va_spks), f"Speaker leak train/val: {len(tr_spks & va_spks)}"
    assert not (tr_spks & te_spks), f"Speaker leak train/test: {len(tr_spks & te_spks)}"
    assert not (va_spks & te_spks), f"Speaker leak val/test: {len(va_spks & te_spks)}"

    _write_jsonl(MAN_DIR / "speech_v4_train.jsonl", sp_train)
    _write_jsonl(MAN_DIR / "speech_v4_val.jsonl", sp_val)
    _write_jsonl(MAN_DIR / "speech_v4_test.jsonl", sp_test)
    _write_jsonl(MAN_DIR / "noise_v4_train.jsonl", nz_train)
    _write_jsonl(MAN_DIR / "noise_v4_val.jsonl", nz_val)
    _write_jsonl(MAN_DIR / "impulses_v4_train.jsonl", imp_tr)
    _write_jsonl(MAN_DIR / "impulses_v4_val.jsonl", imp_va)
    _write_jsonl(MAN_DIR / "bg_speech_v4_train.jsonl", m_sp_tr)
    _write_jsonl(MAN_DIR / "bg_speech_v4_val.jsonl", m_sp_va)

    print(
        f"V4 Manifests built!\n"
        f"  Speech:   train={len(sp_train)} ({len(tr_spks)} spks), val={len(sp_val)} ({len(va_spks)} spks), test={len(sp_test)} ({len(te_spks)} spks)\n"
        f"  Noise:    train={len(nz_train)}, val={len(nz_val)}\n"
        f"  Impulses: train={len(imp_tr)}, val={len(imp_va)}"
    )

    # 4. Build deterministic 256-mixture multi-speaker development bank (zero repeated noise files!)
    by_spk: dict[str, list[dict]] = defaultdict(list)
    for r in sp_val:
        if float(r.get("duration_s", 0.0)) >= 2.2:
            by_spk[r["speaker"]].append(r)
    spks = sorted(by_spk.keys())
    dev_items = []
    snrs = [0.0, 2.5, 5.0, 7.5, 10.0, 15.0]
    for i in range(256):
        spk = spks[i % len(spks)]
        utts = by_spk[spk]
        sp_rec = utts[(i // len(spks)) % len(utts)]
        nz_rec = nz_val[i % len(nz_val)]
        imp_rec = imp_va[i % len(imp_va)] if imp_va else None
        bg_spk = spks[(i + 13) % len(spks)]
        bg_rec = by_spk[bg_spk][0]
        dev_items.append(
            {
                "idx": i,
                "speech": sp_rec,
                "noise": nz_rec,
                "impulse": imp_rec,
                "bg_speech": bg_rec,
                "snr_db": snrs[i % len(snrs)],
            }
        )
    (MAN_DIR / "dev_bank_256.json").write_text(json.dumps(dev_items, indent=1), encoding="utf-8")
    print(f"Saved 256-clip multi-speaker dev bank ({len(spks)} unique val speakers) -> {MAN_DIR / 'dev_bank_256.json'}")
    return 0


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    raise SystemExit(main())
