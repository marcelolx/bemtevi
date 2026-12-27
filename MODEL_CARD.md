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
      value: 8.83
      name: Normalized WER (MCKP75 48.48 MiB, Beam4 + True-Case LM + ILM)
    - type: cer
      value: 4.56
      name: Normalized CER (MCKP75 48.48 MiB, Beam4 + True-Case LM + ILM)
    - type: wer
      value: 9.32
      name: Normalized WER (MCKP75 43.35 MiB, Greedy, Zero LM)
  - task:
      type: automatic-speech-recognition
    dataset:
      name: Common Voice 17 pt (test, 300 clips)
      type: fsicoli/common_voice_17_0
      config: pt
      split: test
    metrics:
    - type: wer
      value: 10.15
      name: Normalized WER (MCKP75 48.48 MiB, Beam4 + True-Case LM + ILM)
    - type: cer
      value: 4.13
      name: Normalized CER (MCKP75 48.48 MiB, Beam4 + True-Case LM + ILM)
    - type: wer
      value: 11.40
      name: Normalized WER (MCKP75 43.35 MiB, Greedy, Zero LM)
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
      value: 8.77
      name: Normalized WER (W4A8 60.36 MiB, Beam4 + True-Case LM + ILM)
    - type: cer
      value: 4.48
      name: Normalized CER (W4A8 60.36 MiB, Beam4 + True-Case LM + ILM)
    - type: wer
      value: 9.22
      name: Normalized WER (W4A8 55.23 MiB, Greedy, Zero LM)
  - task:
      type: automatic-speech-recognition
    dataset:
      name: Common Voice 17 pt (test, 300 clips)
      type: fsicoli/common_voice_17_0
      config: pt
      split: test
    metrics:
    - type: wer
      value: 10.83
      name: Normalized WER (W4A8 60.36 MiB, Beam4 + True-Case LM + ILM)
    - type: cer
      value: 4.23
      name: Normalized CER (W4A8 60.36 MiB, Beam4 + True-Case LM + ILM)
    - type: wer
      value: 11.71
      name: Normalized WER (W4A8 55.23 MiB, Greedy, Zero LM)
---

# Bem-te-vi (`marcelolx/bemtevi`)

**Bem-te-vi v2.0** is a from-scratch **97.9M-parameter Brazilian Portuguese (`pt-BR`) on-device ASR model** (G6-Gated FastConformer RNN-T + CTC) with **native true-casing, punctuation (`. , ? !`), and digits**, trained on **8,236.88 clean hours** (`4.87M` clips) of strictly commercial-safe Portuguese speech (`CC0` / `CC-BY` / `Apache-2.0`).

- **Code, CLI, Web Mic Demo & Audited Reports:** [github.com/marcelolx/bemtevi](https://github.com/marcelolx/bemtevi)
- **Champion v2.0 Deployed Footprint (`v2/mckp75/`):** **`43.35 MiB`** ONNX Runtime `{2,4,8}`-bit Exact DP MCKP QAT (`{2: 93, 4: 106, 8: 11}`, zero 3-bit, zero PyTorch!) + optional **`5.13 MiB`** true-case PT-BR 4-gram subword LM = **`48.48 MiB` total**.
- **Flagship v2.0 Uniform W4A8 (`v2/w4a8/`):** **`55.23 MiB`** ONNX Runtime uniform W4A8 QAT (`60.36 MiB` with LM).
- **CPU Speed (Windows x86-64, 6 threads, ORT `1.32.0`):** **17.2–22.5× RT** (Beam4+LM) / **24.3–36.2× RT** (Greedy).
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
| `v2/lm/ptbr_truecase_4gram_lm.bin.gz` | 5.13 MiB | Commercial-safe, leak-free PT-BR true-case interpolated Kneser-Ney 4-gram subword LM (`vocab=1536`, 0 held-out overlap) |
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
| `bemtevi v2.0` W4A8 Greedy | 55.23 | 9.22% (4.58% CER) | 10.41% | 11.71% (4.30% CER) | 15.20% | 11.64% | 16.89% | 66.96% | 97.99% |
| `bemtevi v2.0` MCKP75 Greedy | **43.35** | 9.32% (4.67% CER) | 10.65% | 11.40% (4.37% CER) | 14.84% | 11.55% | 16.40% | 68.87% | 98.02% |
| `bemtevi v2.0` MCKP75 Beam4 (No LM) | **43.35** | 9.02% (4.57% CER) | 10.20% | 10.57% (4.13% CER) | 14.21% | 11.00% | 15.78% | **69.85%** | 98.03% |
| **`bemtevi v2.0` MCKP75 Beam4+LM+ILM** | **48.48** | **8.83%** (4.56% CER) | **9.95%** | **10.15%** (4.13% CER) | **13.59%** | **10.63%** | **15.73%** | 69.18% | **98.02%** |
| **`bemtevi v2.0` W4A8 Beam4+LM+ILM** | 60.36 | **8.77%** (4.48% CER) | **9.71%** | 10.83% (4.23% CER) | 14.21% | 10.88% | 16.22% | 67.71% | 97.95% |

*All 10,000-resample paired cluster bootstraps confirm `v2.0` MCKP75 Beam4+LM+ILM (`lm=0.15, ilm=0.10`, tuned strictly on `val.jsonl`) significantly improves over `v2.0` MCKP75 Greedy on all 4 blind splits (`-0.48 pp` FLEURS Clean `p < 2e-4`, `-0.70 pp` FLEURS-Spk `p < 2e-4`, `-1.25 pp` CV17 Clean `p = 0.0058`, `-1.25 pp` CV17-Spk `p = 0.0126`; pooled `-0.65 pp` norm `p < 2e-4`, `-0.42 pp` tc `p = 0.0006`) and improves over pure `Beam4` No-LM on FLEURS Clean (`-0.18 pp, p = 0.0332`), FLEURS-Spk (`-0.24 pp, p = 0.0128`), and pooled 2,418 clips (`-0.24 pp, p = 0.0008`; pooled tc `-0.12 pp, p = 0.241` ns).*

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
