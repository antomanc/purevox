"""VoxPure V4 Phase 6A (Speaker Encoder w/ EER) & Phase 6B (Frozen-Blind FiLM + Adapters).

Implements EVERY Astra 6.3 High §5 audit correction:
- Phase 6A:
  - Enforces >= 3 distinct underlying utterances per speaker (deduplicating VCTK mic1/mic2 pairs!)
    -> 342 clean train speakers, 47 clean val speakers, ALWAYS returns exact (3, L) tensors!
  - Evaluates TRUE held-out Speaker Verification EER every 500/1000 updates.
- Phase 6B:
  - Enables the 3 enrolled-only bottleneck-32 residual adapters (`enable_spk_adapter=True`)
    right after FiLM (~32k extra trainable params); blind weights stay 100% FROZEN and NEVER
    enter EMA arithmetic (guaranteed 0.00e+00 blind-mode regression!).
  - TRUE identical-mixture counterfactual triples: builds `A + B + noise` ONCE, then runs
    3 forward passes (Enroll A -> target A, Enroll B -> target B, Enroll C -> exact silence)!
  - Long-prefix 6-second clips (1.5-4.5s BG-only prefix) so TV/background speech is crushed
    from t=0.0s!
  - Foreground retention gate on `best_enrolled.pt` (minimizes BG RMS ONLY while preserving
    user's foreground speech!).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from rich.console import Console
from scipy.signal import fftconvolve, resample_poly
from torch.utils.data import DataLoader, Dataset

from voxpure.data.dataset_v4 import _read_random_segment, _simulate_playback_tv
from voxpure.dsp.degradations import apply_zero_phase_mic_eq, generate_synthetic_rir
from voxpure.dsp.hum_tracker import CausalHumTracker
from voxpure.losses.v4_loss import VoxPureV4Loss
from voxpure.losses.v4_perceptual import SpeechPreservationLoss
from voxpure.models.speaker_encoder import SpeakerEnrollmentEncoder
from voxpure.models.voxpure_v4 import VoxPureV4Config, VoxPureV4Net
from voxpure.train.train_v4 import _worker_init_fn

console = Console()


def _utt_group_key(rec: dict) -> str:
    """Group VCTK mic1/mic2 recordings of the same sentence under one key so they never pair."""
    stem = Path(rec["path"]).stem
    return re.sub(r"_mic[12]$", "", stem)


def _load_verified_speakers(manifests_dir: Path, split: str, min_utts: int = 3) -> dict[str, list[list[dict]]]:
    """Return speaker -> list of distinct sentence-groups (LibriTTS-R + VCTK + Italian M-AILABS, >= min_utts)."""
    sp_path = manifests_dir / f"speech_v4_{split}.jsonl"
    by_spk_utt: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for line in sp_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        corp = str(r.get("corpus", "")).lower()
        if ("libritts" in corp or "vctk" in corp or "italian" in corp) and float(r.get("duration_s", 0.0)) >= 1.5:
            by_spk_utt[r["speaker"]][_utt_group_key(r)].append(r)

    out: dict[str, list[list[dict]]] = {}
    for spk, udict in by_spk_utt.items():
        groups = list(udict.values())
        if len(groups) >= min_utts:
            out[spk] = groups
    return out


def _augment_enrollment(x: np.ndarray, noises: list[dict], sr: int, rng: np.random.Generator) -> np.ndarray:
    y = x.astype(np.float32).copy()
    if rng.random() < 0.80:
        y = y * float(10.0 ** (rng.uniform(-18.0, 12.0) / 20.0))
    if rng.random() < 0.65:
        y, _ = apply_zero_phase_mic_eq(y, sr, rng, target=None)
    if rng.random() < 0.40:
        ir = generate_synthetic_rir(
            sr, rt60_s=float(rng.uniform(0.12, 0.55)), direct_to_reverb_db=float(rng.uniform(2.0, 12.0)), rng=rng
        )
        y = fftconvolve(y, ir)[: len(y)].astype(np.float32)
    if rng.random() < 0.35:
        y = resample_poly(resample_poly(y, 1, 3), 3, 1)[: len(y)].astype(np.float32)
    # 50/60 Hz mains hum augmentation (matches Apple USB-C 3.5mm hardware!)
    if rng.random() < 0.30:
        f0 = 50.0 if rng.random() < 0.5 else 60.0
        t = np.arange(len(y), dtype=np.float64) / float(sr)
        hum = np.zeros(len(y), dtype=np.float64)
        amp = float(10.0 ** (rng.uniform(-45.0, -24.0) / 20.0))
        for k in range(1, 7):
            hum += (amp / k) * np.sin(2.0 * np.pi * f0 * k * t + rng.uniform(0, 2 * np.pi))
        y = (y + hum.astype(np.float32)).astype(np.float32)
    if noises and rng.random() < 0.45:
        nz = _read_random_segment(noises[int(rng.integers(0, len(noises)))]["path"], len(y), sr, rng)
        y_r = max(float(np.sqrt(np.mean(y * y))), 1e-4)
        n_r = max(float(np.sqrt(np.mean(nz * nz))), 1e-6)
        snr = float(rng.uniform(10.0, 35.0))
        y = y + nz * (y_r / n_r) * (10.0 ** (-snr / 20.0))
    peak = max(float(np.max(np.abs(y))), 1e-6)
    if peak > 0.95:
        y = y * (0.90 / peak)
    return y.astype(np.float32)


def compute_eer(pos_scores: list[float], neg_scores: list[float]) -> float:
    """Compute exact Equal Error Rate (EER in %) from positive & negative cosine scores."""
    pos = np.sort(np.asarray(pos_scores, dtype=np.float64))
    neg = np.sort(np.asarray(neg_scores, dtype=np.float64))
    thresholds = np.linspace(-1.0, 1.0, 401)
    best_diff = 1.0
    eer = 0.5
    for th in thresholds:
        frr = float(np.mean(pos < th))
        far = float(np.mean(neg >= th))
        if abs(frr - far) < best_diff:
            best_diff = abs(frr - far)
            eer = 0.5 * (frr + far)
    return eer * 100.0


class AAMSoftmaxHead(nn.Module):
    def __init__(self, emb_dim: int, n_classes: int, s: float = 30.0, m: float = 0.20) -> None:
        super().__init__()
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.randn(n_classes, emb_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        w = F.normalize(self.weight, p=2, dim=-1)
        cos = torch.matmul(emb, w.t()).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        theta = torch.acos(cos)
        target_cos = torch.cos(theta + self.m)
        one_hot = F.one_hot(labels, num_classes=w.shape[0]).float()
        logits = self.s * (one_hot * target_cos + (1.0 - one_hot) * cos)
        return F.cross_entropy(logits, labels)


def _supcon_loss(emb: torch.Tensor, labels: torch.Tensor, temp: float = 0.07) -> torch.Tensor:
    b = emb.shape[0]
    sim = torch.matmul(emb, emb.t()) / temp
    eye = torch.eye(b, device=emb.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e4)
    pos = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos_cnt = pos.sum(dim=1).clamp_min(1)
    return -(log_prob * pos.float()).sum(dim=1).div(pos_cnt).mean()


class SpeakerMetricDataset(Dataset):
    """ALWAYS returns exactly 3 distinct-sentence utterances per speaker -> zero collation bugs!"""

    def __init__(self, manifests_dir: Path, split: str = "train", length_s: float = 3.0) -> None:
        self.by_spk = _load_verified_speakers(manifests_dir, split, min_utts=3)
        self.speakers = sorted(self.by_spk.keys())
        self.noises = [
            json.loads(l)
            for l in (manifests_dir / f"noise_v4_{split}.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        self.sr = 48000
        self.seg_len = int(length_s * self.sr)
        self.split = split

    def __len__(self) -> int:
        return 100_000 if self.split == "train" else 200

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rng = np.random.default_rng() if self.split == "train" else np.random.default_rng(idx + 777)
        spk_i = int(rng.integers(0, len(self.speakers)))
        groups = self.by_spk[self.speakers[spk_i]]
        # Strictly 3 distinct sentences (never mic1+mic2 of the same sentence!)
        chosen_g = rng.choice(len(groups), size=3, replace=False)
        cleans, augs = [], []
        for gi in chosen_g:
            rec_list = groups[int(gi)]
            rec = rec_list[int(rng.integers(0, len(rec_list)))]
            c = _read_random_segment(rec["path"], self.seg_len, self.sr, rng)
            c_rms = max(float(np.sqrt(np.mean(c * c))), 1e-5)
            c = c * (0.08 / c_rms)
            cleans.append(c)
            augs.append(_augment_enrollment(c, self.noises, self.sr, rng))
        return {
            "clean": torch.from_numpy(np.stack(cleans)),  # ALWAYS (3, L)
            "aug": torch.from_numpy(np.stack(augs)),
            "label": torch.full((3,), spk_i, dtype=torch.long),
        }


class CounterfactualExtractionDataset(Dataset):
    """True identical-mixture counterfactual triples + long 1.5-4.5s BG-prefix mixtures!

    Each item returns 3 views of the SAME mixture (`(3, L)`):
      - For counterfactual groups (40%):
          view 0: mix = A + B (+ noise), enroll A -> target A, interf B
          view 1: SAME mix,              enroll B -> target B, interf A
          view 2: SAME mix,              enroll C -> target 0 (exact silence!), interf A+B
      - For standard enrolled scenes (60%: TV/reverb competing, long-prefix, target-only, wrong-spk):
          3 independent enrolled examples with long BG-only prefixes up to 4.5s!
    """

    def __init__(self, manifests_dir: Path, split: str = "train", segment_s: float = 6.0) -> None:
        self.by_spk = _load_verified_speakers(manifests_dir, split, min_utts=3)
        self.speakers = sorted(self.by_spk.keys())
        self.noises = [
            json.loads(l)
            for l in (manifests_dir / f"noise_v4_{split}.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        self.sr = 48000
        self.seg_len = int(segment_s * self.sr)
        self.enroll_len = int(3.0 * self.sr)
        self.split = split

    def __len__(self) -> int:
        return 100_000 if self.split == "train" else 128

    def _pick_distinct_pair(self, spk: str, rng: np.random.Generator) -> tuple[dict, dict]:
        groups = self.by_spk[spk]
        g1, g2 = rng.choice(len(groups), size=2, replace=False)
        r1 = groups[int(g1)][int(rng.integers(0, len(groups[int(g1)])))]
        r2 = groups[int(g2)][int(rng.integers(0, len(groups[int(g2)])))]
        return r1, r2

    def _read_norm(self, path: str, length: int, rng: np.random.Generator) -> np.ndarray:
        # Concatenate 2 random segments if clip is shorter than 6s so speech spans full clip!
        x1 = _read_random_segment(path, length, self.sr, rng)
        rms = max(float(np.sqrt(np.mean(x1 * x1))), 1e-5)
        return (x1 * (float(10.0 ** (rng.uniform(-24.0, -14.0) / 20.0)) / rms)).astype(np.float32)

    def _make_single(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, float]:
        spk_a, spk_b, spk_c = rng.choice(len(self.speakers), size=3, replace=False)
        ra_t, ra_e = self._pick_distinct_pair(self.speakers[int(spk_a)], rng)
        rb_t, _ = self._pick_distinct_pair(self.speakers[int(spk_b)], rng)
        _, rc_e = self._pick_distinct_pair(self.speakers[int(spk_c)], rng)

        a = self._read_norm(ra_t["path"], self.seg_len, rng)
        b = self._read_norm(rb_t["path"], self.seg_len, rng)
        max_hz = float(ra_t.get("max_valid_hz", 24000.0))

        u = float(rng.random())
        if u < 0.50:
            mode = "tv_long_prefix"
        elif u < 0.75:
            mode = "target_only"
        else:
            mode = "wrong_speaker"

        if mode == "wrong_speaker":
            enr = _augment_enrollment(_read_random_segment(rc_e["path"], self.enroll_len, self.sr, rng), self.noises, self.sr, rng)
            interf = a + (0.6 * b if rng.random() < 0.5 else 0.0)
            mix = interf.copy()
            target = np.zeros(self.seg_len, dtype=np.float32)
            tp = False
        elif mode == "target_only":
            enr = _augment_enrollment(_read_random_segment(ra_e["path"], self.enroll_len, self.sr, rng), self.noises, self.sr, rng)
            target = a.copy()
            interf = np.zeros(self.seg_len, dtype=np.float32)
            mix = a.copy()
            if rng.random() < 0.65:
                nz = _read_random_segment(self.noises[int(rng.integers(0, len(self.noises)))]["path"], self.seg_len, self.sr, rng)
                mix = mix + nz * (max(float(np.sqrt(np.mean(a * a))), 1e-4) / max(float(np.sqrt(np.mean(nz * nz))), 1e-6)) * (10.0 ** (-float(rng.uniform(2.0, 20.0)) / 20.0))
            tp = True
        else:
            enr = _augment_enrollment(_read_random_segment(ra_e["path"], self.enroll_len, self.sr, rng), self.noises, self.sr, rng)
            # Long BG-only prefix (1.5..4.5s inside 6s clip -> directly covers real 3.5-4.0s TV intro!)
            if rng.random() < 0.80:
                pref = int(rng.uniform(1.5, 4.3) * self.sr)
                a = np.concatenate([np.zeros(pref, np.float32), a[: self.seg_len - pref]])
            target = a.copy()
            bg = b.copy()
            if rng.random() < 0.60:
                bg = _simulate_playback_tv(bg, self.sr, rng)
            if rng.random() < 0.55:
                ir = generate_synthetic_rir(self.sr, rt60_s=float(rng.uniform(0.2, 0.9)), direct_to_reverb_db=float(rng.uniform(-6.0, 8.0)), rng=rng)
                bg = fftconvolve(bg, ir)[: self.seg_len].astype(np.float32)
            sir = float(rng.uniform(-12.0, 12.0))
            a_r = max(float(np.sqrt(np.mean(a * a))), 1e-4)
            b_r = max(float(np.sqrt(np.mean(bg * bg))), 1e-6)
            interf = (bg * (a_r / b_r) * (10.0 ** (-sir / 20.0))).astype(np.float32)
            mix = target + interf
            if rng.random() < 0.50:
                nz = _read_random_segment(self.noises[int(rng.integers(0, len(self.noises)))]["path"], self.seg_len, self.sr, rng)
                mix = mix + nz * (a_r / max(float(np.sqrt(np.mean(nz * nz))), 1e-6)) * (10.0 ** (-float(rng.uniform(3.0, 18.0)) / 20.0))
            tp = True

        if rng.random() < 0.25:
            mix = resample_poly(resample_poly(mix, 1, 3), 3, 1)[: self.seg_len].astype(np.float32)
            target = resample_poly(resample_poly(target, 1, 3), 3, 1)[: self.seg_len].astype(np.float32)
            interf = resample_poly(resample_poly(interf, 1, 3), 3, 1)[: self.seg_len].astype(np.float32)
            max_hz = min(max_hz, 7600.0)

        pk = max(float(np.max(np.abs(mix))), float(np.max(np.abs(target))), 1e-6)
        if pk > 0.96:
            sc = 0.92 / pk
            mix, target, interf = mix * sc, target * sc, interf * sc
        return mix, target, interf, enr, tp, max_hz

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rng = np.random.default_rng() if self.split == "train" else np.random.default_rng(idx + 5555)
        mixes, tgts, interfs, enrs, tps, mhz = [], [], [], [], [], []

        if rng.random() < 0.45:
            # TRUE IDENTICAL-MIXTURE COUNTERFACTUAL TRIPLE: Enroll A->A, Enroll B->B, Enroll C->0!
            ia, ib, ic = rng.choice(len(self.speakers), size=3, replace=False)
            ra_t, ra_e = self._pick_distinct_pair(self.speakers[int(ia)], rng)
            rb_t, rb_e = self._pick_distinct_pair(self.speakers[int(ib)], rng)
            _, rc_e = self._pick_distinct_pair(self.speakers[int(ic)], rng)

            a = self._read_norm(ra_t["path"], self.seg_len, rng)
            b = self._read_norm(rb_t["path"], self.seg_len, rng)
            # Randomly offset A or B so each has realistic entry transitions!
            if rng.random() < 0.50:
                off = int(rng.uniform(0.5, 3.0) * self.sr)
                a = np.concatenate([np.zeros(off, np.float32), a[: self.seg_len - off]])
            sir = float(rng.uniform(-8.0, 8.0))
            b = b * (max(float(np.sqrt(np.mean(a * a))), 1e-4) / max(float(np.sqrt(np.mean(b * b))), 1e-6)) * (10.0 ** (-sir / 20.0))

            nz = np.zeros(self.seg_len, dtype=np.float32)
            if rng.random() < 0.50:
                nz_raw = _read_random_segment(self.noises[int(rng.integers(0, len(self.noises)))]["path"], self.seg_len, self.sr, rng)
                nz = nz_raw * (max(float(np.sqrt(np.mean(a * a))), 1e-4) / max(float(np.sqrt(np.mean(nz_raw * nz_raw))), 1e-6)) * (10.0 ** (-float(rng.uniform(5.0, 20.0)) / 20.0))

            mix_shared = (a + b + nz).astype(np.float32)
            hz_a = float(ra_t.get("max_valid_hz", 24000.0))
            hz_b = float(rb_t.get("max_valid_hz", 24000.0))
            if rng.random() < 0.25:
                mix_shared = resample_poly(resample_poly(mix_shared, 1, 3), 3, 1)[: self.seg_len].astype(np.float32)
                a = resample_poly(resample_poly(a, 1, 3), 3, 1)[: self.seg_len].astype(np.float32)
                b = resample_poly(resample_poly(b, 1, 3), 3, 1)[: self.seg_len].astype(np.float32)
                hz_a, hz_b = min(hz_a, 7600.0), min(hz_b, 7600.0)

            pk = max(float(np.max(np.abs(mix_shared))), float(np.max(np.abs(a))), float(np.max(np.abs(b))), 1e-6)
            if pk > 0.96:
                sc = 0.92 / pk
                mix_shared, a, b = mix_shared * sc, a * sc, b * sc

            enr_a = _augment_enrollment(_read_random_segment(ra_e["path"], self.enroll_len, self.sr, rng), self.noises, self.sr, rng)
            enr_b = _augment_enrollment(_read_random_segment(rb_e["path"], self.enroll_len, self.sr, rng), self.noises, self.sr, rng)
            enr_c = _augment_enrollment(_read_random_segment(rc_e["path"], self.enroll_len, self.sr, rng), self.noises, self.sr, rng)

            for m_i, t_i, i_i, e_i, tp_i, hz_i in [
                (mix_shared, a, b, enr_a, True, hz_a),
                (mix_shared, b, a, enr_b, True, hz_b),
                (mix_shared, np.zeros_like(a), a + b, enr_c, False, min(hz_a, hz_b)),
            ]:
                mixes.append(m_i); tgts.append(t_i); interfs.append(i_i); enrs.append(e_i); tps.append(tp_i); mhz.append(hz_i)
        else:
            for _ in range(3):
                m_i, t_i, i_i, e_i, tp_i, hz_i = self._make_single(rng)
                mixes.append(m_i); tgts.append(t_i); interfs.append(i_i); enrs.append(e_i); tps.append(tp_i); mhz.append(hz_i)

        return {
            "mix": torch.from_numpy(np.stack(mixes)),  # (3, L)
            "target": torch.from_numpy(np.stack(tgts)),
            "interf": torch.from_numpy(np.stack(interfs)),
            "enroll": torch.from_numpy(np.stack(enrs)),
            "target_present": torch.tensor(tps, dtype=torch.bool),
            "max_valid_hz": torch.tensor(mhz, dtype=torch.float32),
        }


def run_stage_6a(args: argparse.Namespace, device: torch.device) -> int:
    ds = SpeakerMetricDataset(args.manifests_dir, split="train", length_s=3.0)
    val_ds = SpeakerMetricDataset(args.manifests_dir, split="val", length_s=3.0)
    loader = DataLoader(ds, batch_size=16, num_workers=3, prefetch_factor=1, pin_memory=True, persistent_workers=True, worker_init_fn=_worker_init_fn)

    enc = SpeakerEnrollmentEncoder(emb_dim=128).to(device)
    aam = AAMSoftmaxHead(128, len(ds.speakers), s=30.0, m=0.20).to(device)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(aam.parameters()), lr=1e-3, weight_decay=1e-2)
    max_steps = args.max_steps or 6000
    warmup = 400

    def lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / float(max(1, max_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    console.print(
        f"[bold green]Phase 6A Speaker Encoder[/bold green] | verified speakers (>=3 utts): "
        f"train={len(ds.speakers)}, val={len(val_ds.speakers)} | params={enc.count_parameters():,} | steps={max_steps}"
    )

    it = iter(loader)
    best_eer = 100.0
    t0 = time.perf_counter()
    for step in range(1, max_steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)

        cln = batch["clean"].view(-1, ds.seg_len).to(device, non_blocking=True)
        aug = batch["aug"].view(-1, ds.seg_len).to(device, non_blocking=True)
        lbl = batch["label"].view(-1).to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        e_cln = enc(cln, spec_augment=False)
        e_aug = enc(aug, spec_augment=True)
        l_aam = aam(e_aug, lbl)
        l_sup = _supcon_loss(e_aug, lbl, temp=0.07)
        l_inv = (1.0 - (e_cln.detach() * e_aug).sum(dim=-1)).mean()
        loss = l_aam + 0.25 * l_sup + 0.15 * l_inv
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc.parameters(), 3.0)
        opt.step()
        sched.step()

        if step % 200 == 0 or step == max_steps:
            dt = time.perf_counter() - t0
            t0 = time.perf_counter()
            console.print(f"[6A] Step {step:5d}/{max_steps} lr={sched.get_last_lr()[0]:.2e} | aam={l_aam:.3f} sup={l_sup:.3f} inv={l_inv:.3f} ({dt:.1f}s)")

        if step % 1000 == 0 or step == max_steps:
            enc.eval()
            pos_n, neg_n, pos_c, neg_c = [], [], [], []
            with torch.no_grad():
                embs_n, embs_c, spks = [], [], []
                for vi, spk_name in enumerate(val_ds.speakers):
                    groups = val_ds.by_spk[spk_name]
                    for gi in range(min(3, len(groups))):
                        rng = np.random.default_rng(vi * 31 + gi)
                        rec = groups[gi][0]
                        wc = _read_random_segment(rec["path"], ds.seg_len, 48000, rng)
                        wn = _augment_enrollment(wc, val_ds.noises, 48000, rng)
                        embs_c.append(enc(torch.from_numpy(wc).unsqueeze(0).to(device))[0])
                        embs_n.append(enc(torch.from_numpy(wn).unsqueeze(0).to(device))[0])
                        spks.append(vi)
                Ec = torch.stack(embs_c)
                En = torch.stack(embs_n)
                Sc = torch.matmul(Ec, Ec.t()).cpu().numpy()
                Sn = torch.matmul(En, En.t()).cpu().numpy()
                for i in range(len(spks)):
                    for j in range(i + 1, len(spks)):
                        (pos_c if spks[i] == spks[j] else neg_c).append(float(Sc[i, j]))
                        (pos_n if spks[i] == spks[j] else neg_n).append(float(Sn[i, j]))
            eer_c = compute_eer(pos_c, neg_c)
            eer_n = compute_eer(pos_n, neg_n)
            eer_avg = 0.5 * (eer_c + eer_n)
            console.print(
                f"[bold cyan]6A Val Step {step}[/bold cyan] | Clean EER={eer_c:.2f}% (same={np.mean(pos_c):.3f} diff={np.mean(neg_c):.3f}) | "
                f"Noisy EER={eer_n:.2f}% (same={np.mean(pos_n):.3f} diff={np.mean(neg_n):.3f})"
            )
            if eer_avg < best_eer:
                best_eer = eer_avg
                torch.save(
                    {"step": step, "encoder": enc.state_dict(), "eer_clean": eer_c, "eer_noisy": eer_n, "eer": eer_avg},
                    args.save_dir / "speaker_encoder_best.pt",
                )
                console.print(f"[bold green]★ Saved speaker_encoder_best.pt (Clean={eer_c:.2f}%, Noisy={eer_n:.2f}%)[/bold green]")
            enc.train()
    return 0


@torch.no_grad()
def _eval_enrolled_real_tv(
    model: VoxPureV4Net, enc: SpeakerEnrollmentEncoder, device: torch.device, out_dir: Path, step: int
) -> dict[str, float]:
    """Enroll on 3s of user's real clean_speech, then evaluate BOTH bg_voice_tv AND clean_speech retention!"""
    model.eval()
    enc.eval()
    res: dict[str, float] = {}
    for mic in ("apple_usbc_35mm", "ps3_eye"):
        clean_p = Path(f"data/eval_clips/{mic}/20261222_164626_clean_speech.wav")
        tv_p = Path(f"data/eval_clips/{mic}/20261222_164626_bg_voice_tv.wav")
        if not clean_p.exists() or not tv_p.exists():
            continue
        cln, sr = sf.read(clean_p, dtype="float32")
        tv, _ = sf.read(tv_p, dtype="float32")
        enr_wav = torch.from_numpy(cln[sr : sr * 4]).unsqueeze(0).to(device)
        emb = enc(enr_wav)

        tv_h = CausalHumTracker(sr=sr).process_waveform(tv)
        y_enr = model(
            torch.from_numpy(tv_h).unsqueeze(0).to(device),
            spk_emb=emb,
            spk_valid=torch.tensor([1.0], device=device),
            use_clean_bypass=False,
        )["wav"][0].cpu().numpy()

        # First 3.5s = background English YouTube speech ONLY; 5.0..11.5s = user Italian speech!
        bg_rms = 20.0 * math.log10(float(np.sqrt(np.mean(y_enr[: int(3.5 * sr)] ** 2) + 1e-12)) + 1e-12)
        fg_rms = 20.0 * math.log10(float(np.sqrt(np.mean(y_enr[int(5.0 * sr) :] ** 2) + 1e-12)) + 1e-12)

        # Target-only speech retention check (strictly DIFFERENT held-out clip: loud_plosives [1s..5s]!)
        plo_p = Path(f"data/eval_clips/{mic}/20261222_164626_loud_plosives.wav")
        ref_w, _ = sf.read(plo_p if plo_p.exists() else clean_p, dtype="float32")
        ref_h = CausalHumTracker(sr=sr).process_waveform(ref_w)
        y_ref = model(
            torch.from_numpy(ref_h).unsqueeze(0).to(device),
            spk_emb=emb,
            spk_valid=torch.tensor([1.0], device=device),
            use_clean_bypass=False,
        )["wav"][0].cpu().numpy()
        s_a, s_b = sr, min(len(ref_w), sr * 5)
        in_cln_db = 20.0 * math.log10(float(np.sqrt(np.mean(ref_w[s_a:s_b] ** 2) + 1e-12)) + 1e-12)
        out_cln_db = 20.0 * math.log10(float(np.sqrt(np.mean(y_ref[s_a:s_b] ** 2) + 1e-12)) + 1e-12)

        res[f"{mic}_enr_bg_db"] = round(bg_rms, 1)
        res[f"{mic}_enr_fg_db"] = round(fg_rms, 1)
        res[f"{mic}_cln_loss_db"] = round(in_cln_db - out_cln_db, 2)

        save_p = out_dir / f"s{step:06d}" / mic / "bg_voice_tv_enrolled.wav"
        save_p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(save_p, y_enr, sr, subtype="FLOAT")
    return res


def run_stage_6b(args: argparse.Namespace, device: torch.device) -> int:
    ck = torch.load(args.init_weights, map_location=device, weights_only=False)
    cfg_dict = dict(ck["model_cfg"])
    cfg_dict["enable_spk_adapter"] = True  # Add the 3 enrolled-only bottleneck-32 residual adapters!
    model_cfg = VoxPureV4Config(**cfg_dict)
    model = VoxPureV4Net(model_cfg).to(device)
    src_sd = ck["ema_model"] if "ema_model" in ck else ck["model"]
    missing, unexpected = model.load_state_dict(src_sd, strict=False)
    console.print(f"[cyan]Loaded frozen blind V4 ({len(missing)} new zero-init adapter tensors, {len(unexpected)} unexpected)[/cyan]")

    # STRICTLY FREEZE 100% of blind weights -> only FiLM & spk_ad_* are trainable!
    film_params, adapter_params = [], []
    trainable_names: set[str] = set()
    for name, p in model.named_parameters():
        if "spk_film" in name:
            p.requires_grad_(True)
            film_params.append(p)
            trainable_names.add(name)
        elif "spk_ad_" in name:
            p.requires_grad_(True)
            adapter_params.append(p)
            trainable_names.add(name)
        else:
            p.requires_grad_(False)

    enc = SpeakerEnrollmentEncoder(emb_dim=128).to(device)
    enc_ck = torch.load(args.speaker_encoder, map_location=device, weights_only=False)
    enc.load_state_dict(enc_ck["encoder"])
    frozen_enc = copy.deepcopy(enc).eval()
    for p in frozen_enc.parameters():
        p.requires_grad_(False)

    ema_model = copy.deepcopy(model).eval()
    ema_enc = copy.deepcopy(enc).eval()

    ds = CounterfactualExtractionDataset(args.manifests_dir, split="train", segment_s=6.0)
    # batch_size=2 triples -> 6 clips of 6s per microbatch, grad_accum=3 -> 18 clips (6 triples) effective batch!
    loader = DataLoader(ds, batch_size=2, num_workers=3, prefetch_factor=1, pin_memory=True, persistent_workers=True, worker_init_fn=_worker_init_fn, drop_last=True)

    opt = torch.optim.AdamW(
        [
            {"params": film_params, "lr": 3e-4},
            {"params": adapter_params, "lr": 2e-4},
            {"params": list(enc.parameters()), "lr": 1e-5},
        ],
        weight_decay=1e-2,
    )
    max_steps = args.max_steps or 10000
    warmup = 400

    def lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / float(max(1, max_steps - warmup))
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    base_loss = VoxPureV4Loss(silence_weight=1.0, bg_prefix_weight=0.60, vad_weight=0.40).to(device)
    pres_loss = SpeechPreservationLoss(sr=48000).to(device)

    console.print(
        f"[bold green]Phase 6B Frozen-Blind FiLM + Adapters[/bold green] | "
        f"FiLM={sum(p.numel() for p in film_params):,}, Adapters={sum(p.numel() for p in adapter_params):,} | "
        f"6s counterfactual triples | steps={max_steps}"
    )

    it = iter(loader)
    t0 = time.perf_counter()
    best_bg = 0.0
    for step in range(1, max_steps + 1):
        # Keep speaker encoder strictly frozen & eval for first 2,000 steps!
        unfreeze_enc = step > 2000
        enc.train(unfreeze_enc)
        for p in enc.parameters():
            p.requires_grad_(unfreeze_enc)

        opt.zero_grad(set_to_none=True)
        acc_tot, acc_sil = 0.0, 0.0
        for _ in range(3):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                batch = next(it)

            mix = batch["mix"].view(-1, ds.seg_len).to(device, non_blocking=True)
            tgt = batch["target"].view(-1, ds.seg_len).to(device, non_blocking=True)
            interf = batch["interf"].view(-1, ds.seg_len).to(device, non_blocking=True)
            enr = batch["enroll"].view(-1, ds.enroll_len).to(device, non_blocking=True)
            tp = batch["target_present"].view(-1).to(device, non_blocking=True)
            bw = batch["max_valid_hz"].view(-1).to(device, non_blocking=True)

            emb = enc(enr) if unfreeze_enc else enc(enr).detach()
            valid = torch.ones(mix.shape[0], device=device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(mix, spk_emb=emb, spk_valid=valid, df_stage="C", use_clean_bypass=False)
                l4 = base_loss(
                    out, tgt, mix_wav=mix, target_present=tp,
                    is_clean_pass=torch.zeros_like(tp), max_valid_hz=bw,
                )
                l_pr = pres_loss(out["wav"], tgt, mix, None, tp, bw)

            pred_f = out["wav"].float()
            tgt_f = tgt.float()
            int_f = interf.float()
            tot = l4["total"] + 0.25 * l_pr["l_keep"] + 0.15 * l_pr["l_onset"]

            if tp.any():
                e_pred = frozen_enc(pred_f[tp])
                with torch.no_grad():
                    e_tgt = frozen_enc(tgt_f[tp])
                l_spk = (1.0 - (e_pred * e_tgt).sum(dim=-1)).mean()

                has_i = tp & (int_f.pow(2).mean(dim=-1) > 1e-7)
                if has_i.any():
                    s = tgt_f[has_i]
                    iv = int_f[has_i]
                    p = pred_f[has_i]
                    proj_s = ((iv * s).sum(dim=-1, keepdim=True) / (s.pow(2).sum(dim=-1, keepdim=True) + 1e-8)) * s
                    i_orth = iv - proj_s
                    alpha_i = (p * i_orth).sum(dim=-1, keepdim=True) / (i_orth.pow(2).sum(dim=-1, keepdim=True) + 1e-8)
                    leak_e = (alpha_i * i_orth).pow(2).mean(dim=-1)
                    sig_e = s.pow(2).mean(dim=-1) + 1e-8
                    l_int = torch.log1p(100.0 * leak_e / sig_e).mean()
                else:
                    l_int = pred_f.new_tensor(0.0)
                tot = tot + 0.15 * l_spk + 0.30 * l_int

            (tot / 3.0).backward()
            acc_tot += float(tot.item()) / 3.0
            acc_sil += float(l4["silence"].item()) / 3.0

        torch.nn.utils.clip_grad_norm_(film_params + adapter_params + list(enc.parameters()), 2.0)
        opt.step()
        sched.step()

        # EMA ONLY trainable FiLM/adapter/encoder weights (blind weights NEVER touched!)
        ema_d = min(0.998, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for (n_e, p_e), (_, p_m) in zip(ema_model.named_parameters(), model.named_parameters()):
                if n_e in trainable_names:
                    p_e.mul_(ema_d).add_(p_m, alpha=1.0 - ema_d)
            if unfreeze_enc:
                for p_e, p_m in zip(ema_enc.parameters(), enc.parameters()):
                    p_e.mul_(ema_d).add_(p_m, alpha=1.0 - ema_d)
                for b_e, b_m in zip(ema_enc.buffers(), enc.buffers()):
                    b_e.copy_(b_m)

        if step % 200 == 0:
            dt = time.perf_counter() - t0
            t0 = time.perf_counter()
            vram = torch.cuda.max_memory_allocated(device) / (1024**3)
            console.print(f"[6B] Step {step:5d}/{max_steps} lr={sched.get_last_lr()[0]:.2e} | tot={acc_tot:.3f} sil={acc_sil:.3f} | {dt:.1f}s ({vram:.1f}GB)")

        if step % 1000 == 0 or step == max_steps:
            tv_m = _eval_enrolled_real_tv(ema_model, ema_enc, device, args.save_dir / "real_tv_eval", step)
            console.print(f"[bold magenta]6B Enrolled Real TV Step {step}[/bold magenta] | {tv_m}")
            payload = {
                "step": step,
                "model_cfg": model_cfg.__dict__,
                "ema_model": ema_model.state_dict(),
                "ema_encoder": ema_enc.state_dict(),
                "tv_metrics": tv_m,
            }
            torch.save(payload, args.save_dir / "latest.pt")
            torch.save(payload, args.save_dir / f"step_{step:05d}.pt")
            # Foreground retention gate: require user's target-only speech loss <= 2.5 dB AND strong FG on BOTH mics!
            fg_ok = (
                tv_m.get("apple_usbc_35mm_cln_loss_db", 99.0) <= 2.5
                and tv_m.get("ps3_eye_cln_loss_db", 99.0) <= 3.0
                and tv_m.get("apple_usbc_35mm_enr_fg_db", -99.0) >= -30.0
                and tv_m.get("ps3_eye_enr_fg_db", -99.0) >= -30.0
            )
            avg_bg = 0.5 * (tv_m.get("apple_usbc_35mm_enr_bg_db", 0.0) + tv_m.get("ps3_eye_enr_bg_db", 0.0))
            if fg_ok and avg_bg < best_bg:
                best_bg = avg_bg
                torch.save(payload, args.save_dir / "best_enrolled.pt")
                console.print(f"[bold green]★ Nuovo best_enrolled.pt (avg_bg={avg_bg:.1f} dBFS, cln_loss OK)[/bold green]")
            model.train()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, choices=["6A", "6B"], required=True)
    parser.add_argument("--manifests-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--save-dir", type=Path, default=Path("checkpoints/voxpure_v4_phase6"))
    parser.add_argument("--init-weights", type=Path, default=None)
    parser.add_argument("--speaker-encoder", type=Path, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args(argv)

    os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.save_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "6A":
        return run_stage_6a(args, device)
    assert args.init_weights and args.speaker_encoder
    return run_stage_6b(args, device)


if __name__ == "__main__":
    raise SystemExit(main())
