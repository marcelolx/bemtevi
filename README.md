# Bem-te-vi (`bemtevi`)

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-marcelolx%2Fbemtevi-yellow)](https://huggingface.co/marcelolx/bemtevi)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

**Offline, from-scratch Brazilian Portuguese (`pt-BR`) speech recognition in 48 MB — no PyTorch required.**

Bem-te-vi v2.0 is a 97.9M-parameter FastConformer + RNN-T model trained from scratch on **8,237 hours** of strictly commercial-safe Portuguese audio (`CC0` / `CC-BY` / `Apache-2.0`). It outputs **native capitalization, punctuation (`. , ? !`), and digits** directly, runs **17–38× faster than real-time on CPU** via ONNX Runtime, and avoids Whisper-style repetition loops by design.

- **Weights & Model Card:** [huggingface.co/marcelolx/bemtevi](https://huggingface.co/marcelolx/bemtevi)
- **Technical Report & Audit:** [phase4/PHASE4_42_REPORT.md](phase4/PHASE4_42_REPORT.md) · [phase4/REVIEW_42.md](phase4/REVIEW_42.md)
- **Phase 5 Architecture & Rescoring Audits:** [phase5/GATE5D_REPORT.md](phase5/GATE5D_REPORT.md) · [phase5/GATE5W_REPORT.md](phase5/GATE5W_REPORT.md)

---

## Quick Start

### 1. Install (Zero PyTorch)

```bash
pip install git+https://github.com/marcelolx/bemtevi.git
```

### 2. Transcribe in Python

Weights (`48.48 MiB` total: `43.35 MiB` acoustic model + `5.13 MiB` PT-BR 4-gram LM) download automatically from Hugging Face on first run:

```python
from bemtevi import BemTeVi

asr = BemTeVi()
res = asr.transcribe("meu_audio.wav")

print(res["text"])
print(f"{res['duration_sec']:.1f}s transcribed in {res['wall_sec']*1000:.0f} ms ({res['xrt']:.1f}x RT)")
```

Need maximum speed or a smaller footprint?

```python
asr_fast = BemTeVi(load_lm=False)   # 43.35 MiB, greedy decoding (~36x RT on CPU)
asr_w4   = BemTeVi(variant="w4a8")  # 55.23 + 5.13 MiB uniform 4-bit variant
asr_v1   = BemTeVi(variant="v1")    # legacy v1.0 81M lowercase model
```

### 3. Command Line & Live Browser Demo

```bash
# Transcribe short or multi-minute audio (.wav, .flac, .ogg, .mp3)
bemtevi transcribe audio.wav

# Pick a specific variant or decoding mode
bemtevi transcribe audio.wav --variant w4a8 --mode beam

# Open the local browser mic & file tester (http://127.0.0.1:8765)
bemtevi web

# Interactive terminal microphone mode (Windows)
bemtevi mic

# Pre-download weights without transcribing
bemtevi download --variant mckp75
```

---

## Benchmarks (Locked Blind 2,418-Clip PT-BR Suite, CPU)

All models were evaluated on the exact same held-out waveforms on x86-64 CPU (`6` threads, ONNX Runtime `1.32.0`):
- **FLEURS Clean / Speaker-Sim:** 909 clips each (346 unique sentences)
- **Common Voice 17 Clean / Speaker-Sim:** 300 clips each

| Model | Size | FLEURS Clean | FLEURS Spk-Sim | CV17 Clean | CV17 Spk-Sim | **4-Split Mean WER** | Punct F1 | CPU Speed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1.0` Greedy (81M, lowercase) | 46.1 MiB | 12.80% | 15.88% | 14.84% | 19.89% | 15.85% | 0.0% | 34–37× RT |
| `v1.0` Beam4 + LM | 49.3 MiB | 12.31% | 14.74% | 12.44% | 18.17% | 14.42% | 0.0% | 21–23× RT |
| `v2.0` MCKP75 Greedy | **43.4 MiB** | 9.32% | 10.65% | 11.40% | 14.84% | 11.55% | 68.9% | **24–36× RT** |
| `v2.0` MCKP75 Beam4 (no LM) | **43.4 MiB** | 9.02% | 10.20% | 10.57% | 14.21% | 11.00% | **69.9%** | 18–24× RT |
| **`v2.0` MCKP75 Beam4 + LM** *(default)* | **48.5 MiB** | **8.83%** | **9.95%** | **10.15%** | **13.59%** | **10.63%** | 69.2% | 17–23× RT |
| `v2.0` W4A8 Beam4 + LM | 60.4 MiB | **8.77%** | **9.71%** | 10.83% | 14.21% | 10.88% | 67.7% | 20–25× RT |

*Note: Standard FLEURS normalization strips parenthetical annotations, adding `+2.01 pp` artifactual edits; keeping spoken parentheticals puts default `v2.0` at **`6.83%` FLEURS Clean WER** (and `98.0%` case accuracy across all splits). See [phase5/GATE5B_REPORT.md](phase5/GATE5B_REPORT.md).*

<details>
<summary>Statistical significance, CER, true-case WER, and audit notes (10,000-resample paired cluster bootstraps)</summary>

- **Full audit & per-utterance logs:** [phase4/REVIEW_42.md](phase4/REVIEW_42.md) and [phase4/results_42/blind_2418_beam_lm.json](phase4/results_42/blind_2418_beam_lm.json).
- `v2.0` significantly beats `v1.0` (both greedy and beam+LM) on every split (**`p < 2e-4`**).
- `Beam4 + 4-gram LM + Zero-Encoder ILM` (`lm=0.15, ilm=0.10`, tuned strictly on `val.jsonl`) significantly improves `v2.0 MCKP75` over Greedy on all 4 splits (`-0.48 pp` FLEURS Clean `p < 2e-4`, `-0.70 pp` FLEURS-Spk `p < 2e-4`, `-1.25 pp` CV17 Clean `p = 0.0058`, `-1.25 pp` CV17-Spk `p = 0.0126`).
- `43.35 MiB` `mckp75` is statistically lossless vs the `373 MiB` FP32 model across blind splits (`p >= 0.18`), and statistically tied with `60.36 MiB` `w4a8` on pooled norm WER (`-0.09 pp`, `p = 0.438`) while winning CV17 Clean true-case WER (`-1.52 pp`, `p = 0.0082`).
- **4-Split Mean True-Case WER:** `15.73%` (`v2.0 MCKP75 Beam4+LM`) vs `35.71%` (`v1.0 Beam4+LM`). **FLEURS Clean CER:** `4.56%` (`mckp75`) / `4.48%` (`w4a8`).
- Blind CV17 punctuation F1 (`59–69%`) is lower than FLEURS (`75–77%`) because short Common Voice clips omit trailing periods more often than FLEURS prose.

</details>

---

## Built-In Variants

| Variant | Footprint | Best For |
|---|---:|---|
| `mckp75` *(default)* | `43.35 MiB` (`+ 5.13 MiB` LM) | Best 4-split WER, smallest disk size, fastest greedy CPU speed |
| `w4a8` | `55.23 MiB` (`+ 5.13 MiB` LM) | Uniform 4-bit weights (slightly lower FLEURS WER) |
| `v1` | `46.11 MiB` (`+ 3.23 MiB` LM) | Backwards compatibility with legacy `v1.0` lowercase output |

---

## How It's Built

- **Model (`97.9M` params):** 8× FastConformer stem (`80 ms` frames), 16 encoder blocks (`d=512`, `8` heads, SwiGLU, all-layer `g6` post-SDPA attention gating, dynamic RoPE + QK-Norm, and Bidirectional Unit-Norm Hankel STU folded offline into standard `Conv1d(groups=512, k=63)`), 1-layer LSTM prediction network (`384d`), and a 1,536-token PT-BR SentencePiece Unigram vocabulary.
- **Training (`8,237h` commercial-safe PT-BR):** Cleaned via cross-family consensus (`nvidia/parakeet-tdt-0.6b-v3` `CER <= 0.15`) + held-out deduplication across `FLEURS`, `Common Voice 22`, `BRSpeech`, `MLS`, `CML-TTS`, `YTC-Granary`, and `YODAS-Granary`. Trained 2 full epochs with Hybrid Muon + AdamW, followed by singular-value-preserving `ISOMuon` WER-RL polish.
- **Quantization:** ORT-matched `{2, 4, 8}`-bit Exact DP Multiple-Choice Knapsack QAT (`{2: 93, 4: 106, 8: 11}`, zero 3-bit) exported directly to native ONNX Runtime `MatMulNBits`.
- **Long-Form Audio:** Automatically splits multi-minute recordings at low-energy pauses and returns chunk timestamps alongside the full transcript.

---

## What's Next (`v2.1` & `v3` Research)

Our completed Phase 5 local R&D gates (audited in [phase5/GATE5D_REPORT.md](phase5/GATE5D_REPORT.md) and [phase5/GATE5W_REPORT.md](phase5/GATE5W_REPORT.md)) established two major upgrades:

1. **`bemtevi v2.1` (Zero Retraining):** Swapping the 4-gram LM for our audited `11.35 MiB` zero-PyTorch ONNX neural rescorer (`5p_ptbr_15m_100mtok`) drops blind 4-split mean WER from **`10.63% -> 9.45%`** (`8.25%` FLEURS / **`6.24%`** Spoken, `8.54%` CV17 Clean, `+12.65 ms/clip` CPU), and an opt-in rollback-safe hotword trie (`+0 B` neural weights) cuts domain proper-noun WER by **`-23` to `-43 pp`**.
2. **`bemtevi v3.0` (Next Cloud Training Run):** Moving to a **`4× 40ms` stem + clean-room TDT (`D={0..4}`)** delivered **`-13.33 pp` FP32 / `-12.84 pp` W4A8** over `v2`'s architecture in 2-seed 40h controlled ablations (`p < 2e-4`) while skipping **52.6%** of `40ms` frames during decoding.

---

## Known Limitations

- **Offline / chunked (not word-by-word streaming):** Bidirectional self-attention and `k=63` conv are built for voice notes, push-to-talk, dictation, and chunked long-form audio rather than sub-second live streaming.
- **ARM64 mixed-bit throughput:** CPU speed (`17–38× RT`) was benchmarked on Windows x86-64 AVX2; verify ONNX `MatMulNBits` 2-bit/4-bit latency on target ARM64 devices before shipping.
- **Single-seed production run:** Architecture ablations were multi-seed, while the full 8,237h `v2.0` run used a single seed (`s42`).

## License

Apache License 2.0 — see [LICENSE](LICENSE).
