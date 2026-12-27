# Bem-te-vi (`bemtevi`)

**Bem-te-vi v2.0** is a **from-scratch 97.9M-parameter Brazilian Portuguese (`pt-BR`) on-device ASR model** with **native true-casing, punctuation (`. , ? !`), and digits**, trained on **8,237 clean hours** (`4.87M` clips) of strictly commercial-safe Portuguese speech (`CC0` / `CC-BY` / `Apache-2.0`).

It ships by default as a **`43.35 MiB` ONNX Runtime `{2,4,8}`-bit Exact DP MCKP QAT bundle** (+ optional **`5.13 MiB`** true-case PT-BR 4-gram subword LM = **`48.48 MiB` total** — still smaller than `v1.0`'s `49.34 MiB`!), runs **zero-PyTorch on CPU at 17–38× real-time**, eliminates Whisper/AED repetition loops by design (RNN-T decoder), and achieves **`8.83%` blind `FLEURS pt_br` Clean WER**, **`9.95%` noisy `FLEURS-Spk` WER**, and **`10.63%` 4-split mean norm WER** across 2,418 clean and noisy Brazilian Portuguese clips (`-3.79 pp` vs `v1.0 beam+LM`, `-5.22 pp` vs `v1.0 greedy`, all `p < 2e-4`).

- **Model Weights & Model Card:** [huggingface.co/marcelolx/bemtevi](https://huggingface.co/marcelolx/bemtevi)
- **Full Audited Technical Report:** [phase4/PHASE4_42_REPORT.md](phase4/PHASE4_42_REPORT.md) | **Independent Audit:** [phase4/REVIEW_42.md](phase4/REVIEW_42.md)
- **License:** Apache 2.0 (code & weights; trained exclusively on commercial-safe corpora)

---

## Highlights (v2.0)

- **Native True-Case, Punctuation & Digits (Zero Post-Processor):** Custom 1,536-token PT-BR SentencePiece Unigram tokenizer preserves Brazilian Portuguese diacritics, capitalization, `. , ? !`, and Arabic digits directly inside RNN-T (`75.9–76.3%` blind FLEURS Punct F1, `98.0%` Case Accuracy).
- **Smaller & Faster Than v1.0 via `{2,4,8}`-Bit Exact DP MCKP QAT:** 16-layer G6-gated FastConformer (`97.9M` params, `d=512`, `pred=384`) with folded `k=63` Hankel STU + Exact Dynamic-Programming MCKP bit allocation (`{2: 93, 4: 106, 8: 11}`, zero 3-bit) quantized into native ONNX Runtime `MatMulNBits` (**`43.35 MiB`**, **34.2–38.5× RT** on CPU, zero PyTorch).
- **100% Commercial-Safe 8,237h Corpus:** Cleaned and cross-family verified (`nvidia/parakeet-tdt-0.6b-v3` `CER <= 0.15` + 793-text held-out dedup guard) across 7 permissive corpora (`FLEURS`, `Common Voice 22`, `BRSpeech`, `MLS`, `CML-TTS`, `YTC-Granary`, `YODAS-Granary`).
- **Three Built-In Variants:**
  - `mckp75` *(default, `43.35 MiB`)* — Best 4-split mean WER, smallest footprint, fastest CPU speed.
  - `w4a8` *(`55.23 MiB`)* — Uniform W4A8 flagship (`9.22%` FLEURS Clean, `10.41%` FLEURS-Spk).
  - `v1` *(`46.11 MiB` + `3.23 MiB` LM)* — Legacy `v1.0` 81.1M lowercase model preserved for 100% backwards compatibility.
- **Pause-Aware Long-Form Chunking:** Automatically splits multi-minute audio at natural low-energy pauses and returns chunk timestamps alongside the full transcript.

---

## Audited Benchmarks (Locked Blind 2,418-Clip PT-BR Suite, Native CPU)

Evaluated on Windows x86-64 CPU (`6` threads, real binary ONNX Runtime `1.32.0`, identical waveforms across all systems) across:
- **FLEURS `pt_br` test** (909 clips, 346 unique sentences)
- **FLEURS Speaker-Sim** (909 clips, unseen `speaker_eval` room/speaker/mic DSP corruption, seed `12345`)
- **Common Voice 17 `pt` test** (300 clips)
- **Common Voice 17 Speaker-Sim** (300 clips, unseen `speaker_eval` corruption, seed `12345`)

| Model | Params | Size (MiB) | FLEURS Clean (Norm / CER) | FLEURS-Spk | CV17 Clean | CV17-Spk | **4-Mean Norm WER** | **4-Mean True-Case WER** | **Punct F1** | **Case Acc** | CPU Speed (`6 thr`, FL / CV) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bemtevi v1.0` Greedy | 81.1M | 46.11 | 12.80% / 5.87% | 15.88% | 14.84% | 19.89% | 15.85% | 36.49% | 0.00% | 91.22% | 33.6× / 37.3× RT |
| `bemtevi v1.0` Beam4+LM | 81.1M | 49.34 | 12.31% / 5.71% | 14.74% | 12.44% | 18.17% | 14.42% | 35.71% | 0.00% | 91.22% | 21.4× / 22.9× RT |
| `bemtevi v2.0` W4A8 Greedy | 97.9M | 55.23 | 9.22% / 4.58% | 10.41% | 11.71% | 15.20% | 11.64% | 16.89% | 66.96% | 97.99% | 29.2× / 33.3× RT |
| `bemtevi v2.0` MCKP75 Greedy | 97.9M | **43.35** | 9.32% / 4.67% | 10.65% | 11.40% | 14.84% | 11.55% | 16.40% | 68.87% | 98.02% | **36.2× / 24.3× RT** |
| `bemtevi v2.0` MCKP75 Beam4 (No LM) | 97.9M | **43.35** | 9.02% / 4.57% | 10.20% | 10.57% | 14.21% | 11.00% | 15.78% | **69.85%** | 98.03% | 23.7× / 18.3× RT |
| **`bemtevi v2.0` MCKP75 Beam4+LM+ILM** | 97.9M | **48.48** | **8.83%** / 4.56% | **9.95%** | **10.15%** | **13.59%** | **10.63%** | **15.73%** | 69.18% | **98.02%** | 22.5× / 17.2× RT |
| **`bemtevi v2.0` W4A8 Beam4+LM+ILM** | 97.9M | 60.36 | **8.77%** / **4.48%** | **9.71%** | 10.83% | 14.21% | 10.88% | 16.22% | 67.71% | 97.95% | 25.3× / 20.0× RT |

> **Statistical rigor & honest caveats ([REVIEW_42.md](phase4/REVIEW_42.md), [blind_2418_beam_lm.json](phase4/results_42/blind_2418_beam_lm.json)):**
> - All 10,000-resample paired cluster bootstraps (clustered by normalized reference text, independently reproduced bit-for-bit across all 2,418 clips) confirm `v2` significantly beats `v1_greedy` and `v1_beam_lm` on every split (**`p < 2e-4`**).
> - Adding `Beam4` + the `5.13 MiB` commercial-safe true-case 4-gram LM + Zero-Encoder ILM (`lm=0.15, ilm=0.10`, tuned strictly on `val.jsonl`) significantly improves `v2_mckp75` over Greedy on **all 4 blind splits** (`-0.48 pp` FLEURS Clean `p < 2e-4`, `-0.70 pp` FLEURS-Spk `p < 2e-4`, `-1.25 pp` CV17 Clean `p = 0.0058`, `-1.25 pp` CV17-Spk `p = 0.0126`; pooled `-0.65 pp` norm `p < 2e-4` and `-0.42 pp` tc WER `p = 0.0006`).
> - Over pure `Beam4` (No LM), the `5.13 MiB` LM adds a significant norm WER gain on FLEURS Clean (`-0.18 pp`, `p = 0.0332`), FLEURS-Spk (`-0.24 pp`, `p = 0.0128`), and pooled 2,418 clips (`-0.24 pp`, `p = 0.0008`; pooled tc WER `-0.12 pp`, `p = 0.241` ns).
> - `v2_mckp75` Beam4+LM (`48.48 MiB`) is statistically tied with `v2_w4a8` Beam4+LM (`60.36 MiB`) on pooled norm WER (`-0.09 pp`, `p = 0.438`) while beating `v2_w4a8` on `cv_test_clean` true-case WER (`-1.52 pp`, `p = 0.0082`) at `11.88 MiB` smaller size.
> - Blind CV17 punctuation F1 (`59–69%`) is lower than FLEURS (`75–77%`) because Common Voice short fragments omit trailing periods more frequently than FLEURS news sentences.

---

## Quick Start

### Install (Zero PyTorch Needed!)

```bash
pip install git+https://github.com/marcelolx/bemtevi.git
```

### Python API (Auto-Downloads `48.48 MiB` Champion + LM from Hugging Face)

```python
from bemtevi import BemTeVi

# Default: v2.0 MCKP75 champion + 5.13 MiB true-case 4-gram LM (48.48 MiB total, best WER)
asr = BemTeVi()
res = asr.transcribe("meu_audio.wav")  # mode="auto" -> beam_lm (or pass mode="greedy" for 36x RT)

print(res["text"])
print(f"{res['duration_sec']}s audio transcribed in {res['wall_sec']*1000:.0f} ms ({res['xrt']}x RT)")

# Zero-LM ultra-compact mode (43.35 MiB only) or alternative variants:
asr_fast = BemTeVi(load_lm=False)          # 43.35 MiB, greedy 36x RT
asr_w4 = BemTeVi(variant="w4a8")           # 55.23 + 5.13 MiB flagship W4A8
asr_v1 = BemTeVi(variant="v1")             # legacy v1.0 lowercase + LM
```

### Command-Line Interface

```bash
# Transcribe any short or multi-minute audio file (.wav, .flac, .ogg, .mp3)
bemtevi transcribe audio.wav

# Choose variant or decode mode explicitly
bemtevi transcribe audio.wav --variant w4a8 --mode beam

# Launch the local browser microphone & long-form file tester (http://127.0.0.1:8765)
bemtevi web

# Interactive Windows microphone mode right in the terminal
bemtevi mic

# Pre-download weights from Hugging Face
bemtevi download --variant mckp75
```

---

## Architecture & Training Recipe (v2.0)

1. **Architecture (`FastConformerV2ASR`, 97.90M params):** 8× FastConformer stem (`256ch`, `80 ms` frame rate), 16 encoder blocks (`d=512`, `8` heads, SwiGLU `ffn=1280`, **G6 elementwise post-SDPA attention gating** validated at `-6.2 to -9.0 pp` WER in Gate 4.1A, dynamic RoPE + QK-Norm, Bidirectional Unit-Norm Hankel STU folded to `Conv1d(groups=512, k=63)`), 1-layer LSTM prediction network (`384d`) + SiLU joint (`384d → 1,536`).
2. **Stage 1 (`101k` steps, 2 full epochs, `16,673h` seen on 1× RTX 5090):** Hybrid Muon + AdamW, Hybrid RNN-T + `0.3` CTC, online disjoint DSP augmentation, Epoch-2 self-loss outlier guard (`62,820` noisy clips filtered) → `8.00%` best `val_clean` norm WER.
3. **Stage 3 (`ISOMuon + MAPO + MaxRL` WER-RL polish):** Exact singular-value-preserving retraction (`max |S - S_0| = 6.02e-9` in FP64 across all 192 moved matrices) → `8.09% → 8.06%` `val_clean` norm WER.
4. **Stage 2 (`10k` steps ORT-Matched QAT):**
   - **Stage 2B (`mckp75` Champion):** Fisher-sensitivity Exact DP Multiple-Choice Knapsack allocation over ORT `1.32.0`-native `{2, 4, 8}`-bit (`{2: 93, 4: 106, 8: 11}`, 0 3-bit) with `MatMulNBits` STE → `43.35 MiB`.
   - **Stage 2A (`w4a8` Flagship):** Uniform symmetric group-128 W4A8 (`{4: 210}`) → `55.23 MiB`.

---

## Known Limitations

- **Offline / chunked (non-streaming):** Bidirectional self-attention + `k=63` conv is ideal for voice notes, push-to-talk, dictation, and batch/chunked long-form transcription, not sub-second word-by-word live streaming.
- **Mixed-bit ARM64 RTF:** x86-64 AVX2 CPU speeds (`34.2–38.5× RT`) and parity were verified on Windows; verify `MatMulNBits` 2-bit/4-bit throughput on target ARM64 mobile devices before deployment.
- **Single-seed production run:** Architecture/gating ablations were multi-seed (`Gate 4.1A`), while the 97.9M 8,237h production run used a single seed (`s42`).

## License

Apache License 2.0 — see [LICENSE](LICENSE).
