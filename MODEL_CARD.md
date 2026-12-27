---
language:
- pt
license: apache-2.0
tags:
- automatic-speech-recognition
- speech-to-text
- portuguese
- pt-br
- onnx
- onnxruntime
- fastconformer
- rnnt
- edge-ai
- on-device
- w4a8
- mckp
- quantization
- truecase
- punctuation
datasets:
- google/fleurs
- espnet/yodas-granary
- nvidia/Granary
- freds0/BRSpeech
- fsicoli/common_voice_17_0
- fsicoli/common_voice_22_0
- facebook/multilingual_librispeech
- ylacombe/cml-tts
metrics:
- wer
- cer
model-index:
- name: bemtevi-v2-mckp75
  results:
  - task:
      type: automatic-speech-recognition
    dataset:
      name: FLEURS pt_br (test, 909 clips)
      type: google/fleurs
      config: pt_br
      split: test
    metrics:
    - type: wer
      value: 9.32
      name: Normalized WER (MCKP75 43.35 MiB, Greedy, Zero LM)
    - type: cer
      value: 4.67
      name: Normalized CER (MCKP75 43.35 MiB, Greedy, Zero LM)
  - task:
      type: automatic-speech-recognition
    dataset:
      name: Common Voice 17 pt (test, 300 clips)
      type: fsicoli/common_voice_17_0
      config: pt
      split: test
    metrics:
    - type: wer
      value: 11.40
      name: Normalized WER (MCKP75 43.35 MiB, Greedy, Zero LM)
    - type: cer
      value: 4.13
      name: Normalized CER (MCKP75 43.35 MiB, Greedy, Zero LM)
- name: bemtevi-v2-w4a8
  results:
  - task:
      type: automatic-speech-recognition
    dataset:
      name: FLEURS pt_br (test, 909 clips)
      type: google/fleurs
      config: pt_br
      split: test
    metrics:
    - type: wer
      value: 9.22
      name: Normalized WER (W4A8 55.23 MiB, Greedy, Zero LM)
    - type: cer
      value: 4.58
      name: Normalized CER (W4A8 55.23 MiB, Greedy, Zero LM)
  - task:
      type: automatic-speech-recognition
    dataset:
      name: Common Voice 17 pt (test, 300 clips)
      type: fsicoli/common_voice_17_0
      config: pt
      split: test
    metrics:
    - type: wer
      value: 11.71
      name: Normalized WER (W4A8 55.23 MiB, Greedy, Zero LM)
    - type: cer
      value: 4.30
      name: Normalized CER (W4A8 55.23 MiB, Greedy, Zero LM)
---

# Bem-te-vi (`marcelolx/bemtevi`)

**Bem-te-vi v2.0** is a from-scratch **97.9M-parameter Brazilian Portuguese (`pt-BR`) on-device ASR model** (G6-Gated FastConformer RNN-T + CTC) with **native true-casing, punctuation (`. , ? !`), and digits**, trained on **8,236.88 clean hours** (`4.87M` clips) of strictly commercial-safe Portuguese speech (`CC0` / `CC-BY` / `Apache-2.0`).

- **Code, CLI, Web Mic Demo & Audited Reports:** [github.com/marcelolx/bemtevi](https://github.com/marcelolx/bemtevi)
- **Champion v2.0 Deployed Footprint (`v2/mckp75/`):** **`43.35 MiB`** ONNX Runtime `{2,4,8}`-bit Exact DP MCKP QAT (`{2: 93, 4: 106, 8: 11}`, zero 3-bit, zero external LM, zero PyTorch!).
- **Flagship v2.0 Uniform W4A8 (`v2/w4a8/`):** **`55.23 MiB`** ONNX Runtime uniform W4A8 QAT.
- **CPU Speed (Windows x86-64, 6 threads, ORT `1.32.0`):** **34.2–38.5× RT** (`v2_mckp75`) / **29.2–33.3× RT** (`v2_w4a8`).
- **Backwards Compatibility:** All `v1.0` (`81.1M`, `46.11 MiB` + `3.23 MiB` LM) artifacts remain intact at the repository root (`onnx/`, `tokenizer/`, `lm/`, `checkpoints/`).

## Files in This Repository

### Bem-te-vi v2.0 (97.9M, True-Case + Punctuation + Digits, Commercial-Safe)
| File | Size | Description |
|---|---:|---|
| `v2/mckp75/encoder_mckp248.onnx` | 41.21 MiB | **Champion** 16L G6 FastConformer encoder, folded `k=63` STU, `{2,4,8}`-bit Exact DP MCKP `MatMulNBits` |
| `v2/mckp75/decoder_step_w4a8.onnx` | 1.82 MiB | Unrolled 1-step RNN-T LSTM prediction network (`384d`, W4A8 + FP16 embedding) |
| `v2/mckp75/joint_out_w4a8.onnx` | 0.31 MiB | RNN-T joint output projection (`384d → 1,536`, W4A8) |
| `v2/w4a8/encoder_w4a8.onnx` | 53.10 MiB | **Flagship** uniform W4A8 `MatMulNBits` encoder (`{4: 210}`) |
| `v2/w4a8/decoder_step_w4a8.onnx` | 1.82 MiB | Unrolled 1-step RNN-T LSTM prediction network (W4A8 + FP16 embedding) |
| `v2/w4a8/joint_out_w4a8.onnx` | 0.31 MiB | RNN-T joint output projection (W4A8) |
| `v2/tokenizer/ptbr_truecase_1536.model` | 0.03 MiB | 1,536-token PT-BR true-case + punctuation + digits SentencePiece Unigram tokenizer (`<blk>=0`) |
| `v2/checkpoints/bemtevi_v2_98m_qat_mckp75.pt` | 373.45 MiB | Full PyTorch Stage 2B MCKP QAT checkpoint for fine-tuning or custom export |

### Bem-te-vi v1.0 Legacy (81.1M, Lowercase)
| File | Size | Description |
|---|---:|---|
| `onnx/encoder_w4a8.onnx`, `decoder_step_w4a8.onnx`, `joint_out_w4a8.onnx` | 46.11 MiB | Original `v1.0` 13L W4A8 ONNX bundle |
| `tokenizer/ptbr_unigram_1024.model` | 0.02 MiB | Original `v1.0` 1,024-token lowercase tokenizer |
| `lm/ptbr_subword_4gram_lm.bin.gz` | 3.23 MiB | Original `v1.0` 4-gram subword LM |
| `checkpoints/bemtevi_81m_folded_k63_qat_ema.pt` | 309.46 MiB | Original `v1.0` PyTorch checkpoint |
| `SHA256SUMS.txt` | — | SHA-256 integrity checksums for all v1.0 & v2.0 artifacts |

## Audited 2,418-Clip PT-BR Benchmarks (Native CPU, 6 Threads)

| System | Size (MiB) | FLEURS Clean (909) | FLEURS-Spk (909) | CV17 Clean (300) | CV17-Spk (300) | **4-Mean Norm WER** | **4-Mean TC WER** | **Punct F1** | **Case Acc** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bemtevi v1.0` Greedy | 46.11 | 12.80% (5.87% CER) | 15.88% | 14.84% (5.33% CER) | 19.89% | 15.85% | 36.49% | 0.00% | 91.22% |
| `bemtevi v1.0` Beam4+LM | 49.34 | 12.31% (5.71% CER) | 14.74% | 12.44% (4.65% CER) | 18.17% | 14.42% | 35.71% | 0.00% | 91.22% |
| **`bemtevi v2.0` W4A8** (0 LM) | 55.23 | **9.22%** (4.58% CER) | **10.41%** | 11.71% (4.30% CER) | 15.20% | 11.64% | 16.89% | 66.96% | 97.99% |
| **`bemtevi v2.0` MCKP75** (0 LM) | **43.35** | **9.32%** (4.67% CER) | **10.65%** | **11.40%** (4.13% CER) | **14.84%** | **11.55%** | **16.40%** | **68.87%** | **98.02%** |

*All 10,000-resample paired cluster bootstraps confirm both `v2.0` models significantly beat both `v1.0` decoders across all 4 splits (`p < 2e-4`), independently reproduced 2,418/2,418 bit-exact in `phase4/REVIEW_42.md`. `v2_mckp75` is statistically tied with `v2_w4a8` on pooled norm WER (`+0.13 pp`, `p = 0.257`) while beating `v2_w4a8` on `cv_test_clean` true-case WER (`-1.47 pp`, `p = 0.0316`) at 21.5% smaller size and +17% higher CPU speed.*

## Quick Usage

```bash
pip install git+https://github.com/marcelolx/bemtevi.git
```

```python
from bemtevi import BemTeVi

asr = BemTeVi()  # auto-downloads v2.0 MCKP75 champion (43.35 MiB, zero PyTorch required)
out = asr.transcribe("audio.wav")
print(out["text"])
```

## Data Hygiene & Commercial Safety (v2.0)

- **100% commercial-safe training corpora:** `FLEURS pt_br` train, `Common Voice 22 pt`, `BRSpeech`, `MLS Portuguese` (re-punctuated with Parakeet), `CML-TTS` (re-punctuated with Parakeet), `YTC-Granary`, and `espnet/yodas-granary` (`data/pt*/ast/`, 2,084/2,084 shards). Zero `CORAA`, `NURC-SP`, `CETUC`, `TEDx`, or `Emilia` core data.
- **Cross-family verification & dedup:** Every clip passed `nvidia/parakeet-tdt-0.6b-v3` cross-family agreement (`CER <= 0.15`) and exact `HeldoutDedupGuard` filtering against all 793 unique held-out texts (`val`, `fleurs_test`, `cv_test`).

## License

Apache 2.0.
