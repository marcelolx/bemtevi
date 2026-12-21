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
- quantization
datasets:
- google/fleurs
- espnet/yodas-granary
- freds0/BRSpeech
- fsicoli/common_voice_17_0
- fsicoli/common_voice_22_0
- facebook/multilingual_librispeech
- falabrasil/cetuc
metrics:
- wer
- cer
model-index:
- name: bemtevi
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
      value: 12.10
      name: WER (Beam4 + PT-BR 4-gram LM + ILM)
    - type: cer
      value: 5.81
      name: CER (Beam4 + PT-BR 4-gram LM + ILM)
    - type: wer
      value: 12.78
      name: WER (Greedy W4A8)
  - task:
      type: automatic-speech-recognition
    dataset:
      name: Common Voice 17 pt (test, 300 clips)
      type: fsicoli/common_voice_17_0
      config: pt
      split: test
    metrics:
    - type: wer
      value: 13.01
      name: WER (Beam4 + PT-BR 4-gram LM + ILM)
    - type: cer
      value: 5.00
      name: CER (Beam4 + PT-BR 4-gram LM + ILM)
    - type: wer
      value: 14.68
      name: WER (Greedy W4A8)
---

# Bem-te-vi (`marcelolx/bemtevi`)

**Bem-te-vi** is a from-scratch **81.1M-parameter Brazilian Portuguese (`pt-BR`) on-device ASR model** (Hybrid FastConformer RNN-T + CTC) trained on a single **4 GB NVIDIA GTX 1650** over 600 hours of commercial-safe Portuguese speech.

- **Code, CLI, Web Mic Demo & Training Scripts:** [github.com/marcelolx/bemtevi](https://github.com/marcelolx/bemtevi)
- **Compact Deployed Footprint:** **`46.11 MiB`** ONNX Runtime W4A8 (`encoder` + `decoder_step` + `joint_out`) + **`3.23 MiB`** PT-BR 4-gram subword LM = **`49.34 MiB` total** (zero PyTorch needed for inference!).
- **CPU Speed (Intel i7-7700K, 4 threads):** **29.5× RT** (Beam4+LM) / **39.1× RT** (Greedy).

## Files in This Repository

| File | Size | Description |
|---|---:|---|
| `onnx/encoder_w4a8.onnx` | 43.61 MiB | Folded `k=63` FastConformer encoder, dynamic RoPE, `MatMulNBits` W4A8 (`block_size=128, accuracy_level=4`) |
| `onnx/decoder_step_w4a8.onnx` | 2.23 MiB | Unrolled 1-step RNN-T LSTM prediction network (W4A8 + FP16 embedding) |
| `onnx/joint_out_w4a8.onnx` | 0.28 MiB | RNN-T joint output projection (W4A8) |
| `tokenizer/ptbr_unigram_1024.model` | 0.02 MiB | 1,024-token PT-BR SentencePiece Unigram tokenizer (`<blk>=0`) |
| `lm/ptbr_subword_4gram_lm.bin.gz` | 3.23 MiB | Train-only PT-BR interpolated absolute-discounting 4-gram subword LM (gzipped uint16/fp16) |
| `checkpoints/bemtevi_81m_folded_k63_qat_ema.pt` | 309.46 MiB | Full FP32/QAT Stage 2 EMA PyTorch checkpoint for fine-tuning or custom export |
| `SHA256SUMS.txt` | — | SHA-256 integrity checksums for all artifacts |

## Audited 2,418-Clip PT-BR Benchmarks (Native CPU)

| Decoder | Size (MiB) | FLEURS Clean (909) | CV17 Clean (300) | FLEURS-Spk (909) | CV17-Spk (300) | **4-Bench Mean** |
|---|---:|---:|---:|---:|---:|---:|
| `faster-whisper-base-int8`\* | 138.5 | 18.30% | 24.80% | 25.80% | 36.34% | 26.31% |
| `whistle-ptbr v10.0` (Phase 1, 55M) | 28.1 | 16.26% | 20.67% | 20.92% | 27.64% | 21.37% |
| **Bem-te-vi Greedy W4A8** | 46.1† | 12.78% (5.87% CER) | 14.68% (5.36% CER) | 16.02% | 20.35% | 15.96% |
| **Bem-te-vi Beam4 (No LM)** | 46.1† | 12.28% (5.69% CER) | 14.21% (5.31% CER) | 15.38% | 18.95% | 15.21% |
| **Bem-te-vi Beam4 + LM + ILM** | 49.3† | **12.10%** (5.81% CER) | **13.01%** (**5.00%** CER) | **14.92%** | **17.75%** | **14.45%** |

*All 12 paired cluster bootstrap comparisons vs `v10.0` achieve `p < 2e-4` (0/10,000 resamples ≥ 0), independently reproduced 2,418/2,418 bit-exact. Note that `v10.0` is smaller (`55M / 28.1 MiB`, 1 ep) so the comparison is not size/compute-matched; the 3.23 MiB LM gain over Beam4 No-LM is significant on CV17 (`-1.20 pp`) and FLEURS-Spk (`-0.46 pp`) and statistically neutral on FLEURS Clean (`-0.19 pp`, ns). †Compact `46.11 MiB` export verified on `val.jsonl` (`12.64%` Clean / `15.58%` Spk vs `12.60%` / `15.60%` for the `57.37 MiB` bundle).*

## Quick Usage

```bash
pip install git+https://github.com/marcelolx/bemtevi.git
```

```python
from bemtevi import BemTeVi

asr = BemTeVi()  # auto-downloads from marcelolx/bemtevi (49.3 MiB, zero PyTorch required)
out = asr.transcribe("audio.wav", mode="beam_lm")
print(out["text"])
```

## Data Hygiene & Caveats

- **Zero audio leakage:** Verified 0 path overlap and 0 audio MD5 duplicates between training (`train_v5_clean`, 600.35h) and all evaluation splits (`val`, `fleurs_test`, `cv_test`). Zero text overlap on `val` (0/147) and `FLEURS` (0/346); 3 short generic conversational phrases in `cv_test` (`"eu deveria dizer não"`, `"bem eu não sei"`, `"você viu"`) appear once in training.
- **Pseudo-label provenance:** ~220k denoised YODAS training clips were relabeled via `faster-whisper large-v3-turbo` Seq-KD.
- **Formatting & streaming:** Outputs lowercase unpunctuated Portuguese text (trained on `BasicTextNormalizer`). Non-streaming offline/chunked architecture (`bemtevi` automatically chunks multi-minute audio into `8–16 s` pause-aligned segments).
- **Portability:** Trained with a single seed; RTF/parity were verified on x86-64 AVX2 (i7-7700K) — verify `accuracy_level=4` kernels on ARM64 targets before mobile deployment.

## License

Apache 2.0.
