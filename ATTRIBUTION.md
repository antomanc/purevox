# PureVox V4 — Dataset & Third-Party Attribution

PureVox V4 (weights, ONNX exports, and PipeWire runtime) is released under the **Apache-2.0 License**.
Every training and evaluation dataset was audited to ensure strictly permissive licensing (`CC0`, `CC BY 3.0/4.0`, `Apache-2.0`, `MIT`). Non-commercial (`CC BY-NC`), share-alike (`CC BY-SA`), and `Sampling+` clips were explicitly excluded and deleted prior to training.

## Training & Evaluation Corpora

| Corpus | License | Native SR | Usage in PureVox V4 | Source / Citation |
|---|---|---|---|---|
| **VCTK Corpus 0.92** | CC BY 4.0 | 48 kHz | Full-band clean speech, clean-pass preservation, speaker enrollment | Yamagishi et al., Edinburgh DataShare (`10.7488/ds/2645`) |
| **LibriTTS-R (`train-clean-100`, `dev-clean`, `test-clean`)** | CC BY 4.0 | 24 kHz | Multi-speaker speech, speaker enrollment, untouched 4,837-clip test benchmark | Koizumi et al., OpenSLR 141 |
| **Multilingual LibriSpeech — Italian** | CC BY 4.0 | 16 kHz | Italian speech, accents, competing voices | Pratap et al., OpenSLR 94 |
| **ACE Challenge Corpus** | CC BY 4.0 | 48 kHz | Measured 48 kHz room impulse responses & real ambient noise | Eaton et al., Zenodo `6257551` |
| **OpenSLR 28 (`rirs_noises`)** | Apache-2.0 | 16 kHz | Additional room impulse responses & point-source noises | Ko et al., OpenSLR 28 |
| **DNS-Challenge CC0 Freesound Noise** | CC0 1.0 | 48 kHz | Broadband environmental noise & domestic transients | Microsoft DNS-Challenge CC0 subset |
| **MUSAN** | CC BY 4.0 | 16 kHz | Ambient noise, music, and background speech mixtures | Snyder et al., OpenSLR 17 |
| **FSD50K (Permissive CC0 / CC BY 3.0 & 4.0 subset ONLY)** | CC0 / CC BY 3.0 & 4.0 | 44.1 kHz | Labeled domestic impulses, ambient noise, and curated positive laughter (542 train / 95 val) & whisper (105 train / 37 val) targets. **7,818 NC/SA/Sampling+ clips permanently excluded; 692 laughter clips scrubbed from noise/impulse pools.** | Fonseca et al., Zenodo `4060432` |
| **VocalSet** | CC BY 4.0 | 44.1 kHz | Expressive vocalizations & breathy voice preservation (99 curated train clips) | Wilkins et al., Zenodo `1193957` |

## Teacher / Evaluation Tools (Not Redistributed)
- **WavLM-Base+** (Microsoft, MIT License) — used optionally as a frozen perceptual feature loss during fine-tuning; not shipped in runtime models.
- **DNSMOS P.835** (Microsoft, CC BY 4.0 / MIT) — used exclusively for perceptual scoring during evaluation.
- **DeepFilterNet3** (MIT/Apache-2.0) and **RNNoise** (BSD-3-Clause) — evaluated locally as baselines with exact delay alignment (`--compensate-delay` + 1,440-sample tail flush for DF3; 480-sample delay trim for RNNoise).
