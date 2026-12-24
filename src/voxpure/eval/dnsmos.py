"""Microsoft DNSMOS P.835 (SIG / BAK / OVRL) perceptual scorer via ONNX Runtime.

Follows the official Microsoft DNS-Challenge DNSMOS P.835 preprocessing:
- Resample to 16 kHz mono
- 9.01-second sliding windows (144,160 samples, hop 1s), zero-padded/looped if shorter
- Polynomial calibration maps raw network outputs to [1.0, 5.0] MOS scale:
  SIG (speech distortion), BAK (background cleanliness), OVRL (overall quality).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly

INPUT_LENGTH_S = 9.01
TARGET_SR = 16000
INPUT_SAMPLES = int(INPUT_LENGTH_S * TARGET_SR)  # 144160

# Official P.835 polynomial calibration coefficients from Microsoft DNS-Challenge
POLY_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
POLY_SIG = np.poly1d([-0.08397278, 1.22083953, 0.00524390])
POLY_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546])


@dataclass
class DnsmosScores:
    sig: float
    bak: float
    ovrl: float


class DnsmosScorer:
    """Thread-safe ONNX wrapper for DNSMOS P.835."""

    def __init__(self, model_path: Path = Path("tools/baselines/sig_bak_ovr.onnx")) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"DNSMOS model not found: {model_path}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def score(self, audio: np.ndarray, sr: int = 48000) -> DnsmosScores:
        x = np.asarray(audio, dtype=np.float32)
        if x.ndim > 1:
            x = x[:, 0]
        if sr != TARGET_SR:
            # 48000 -> 16000 is exact 1/3 decimation
            if sr == 48000:
                x = resample_poly(x, 1, 3).astype(np.float32)
            else:
                g = int(np.gcd(sr, TARGET_SR))
                x = resample_poly(x, TARGET_SR // g, sr // g).astype(np.float32)

        if len(x) < INPUT_SAMPLES:
            reps = int(np.ceil(INPUT_SAMPLES / max(len(x), 1)))
            x = np.tile(x, reps)[:INPUT_SAMPLES]

        hop = TARGET_SR  # 1 second stride
        n_hops = max(1, (len(x) - INPUT_SAMPLES) // hop + 1)
        sigs, baks, ovrls = [], [], []
        for idx in range(n_hops):
            seg = x[idx * hop : idx * hop + INPUT_SAMPLES]
            if len(seg) < INPUT_SAMPLES:
                seg = np.pad(seg, (0, INPUT_SAMPLES - len(seg)))
            raw = self.session.run(None, {self.input_name: seg[None, :]})[0][0]
            sig_raw, bak_raw, ovr_raw = float(raw[0]), float(raw[1]), float(raw[2])
            sigs.append(float(np.clip(POLY_SIG(sig_raw), 1.0, 5.0)))
            baks.append(float(np.clip(POLY_BAK(bak_raw), 1.0, 5.0)))
            ovrls.append(float(np.clip(POLY_OVR(ovr_raw), 1.0, 5.0)))

        return DnsmosScores(
            sig=round(float(np.mean(sigs)), 2),
            bak=round(float(np.mean(baks)), 2),
            ovrl=round(float(np.mean(ovrls)), 2),
        )
