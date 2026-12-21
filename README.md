# Bem-te-vi (`bemtevi`)

**Bem-te-vi** is a **from-scratch 81.1M-parameter Brazilian Portuguese (`pt-BR`) on-device ASR model** trained on a single **4 GB NVIDIA GTX 1650** using 600 hours of permissively licensed, commercial-safe Portuguese speech.

It ships as a **46.1 MiB ONNX Runtime W4A8 bundle** (+ optional **3.2 MiB** PT-BR 4-gram subword LM = **49.3 MiB total**), runs **zero-PyTorch on CPU at 24–39× real-time** (tested on a 2017 Intel i7-7700K), avoids Whisper/AED repetition hallucination loops by design (RNN-T decoder), and beats `faster-whisper-base-int8` (`138.5 MiB`) by **-11.9 pp mean WER** across 2,418 clean and noisy Brazilian Portuguese clips.

- **Model Weights & Model Card:** [huggingface.co/marcelolx/bemtevi](https://huggingface.co/marcelolx/bemtevi)
- **License:** Apache 2.0 (code & weights; trained exclusively on commercial-safe corpora)

---

## Highlights

- **100% From-Scratch PT-BR-Native Stack:** Custom 1,024-token PT-BR SentencePiece Unigram tokenizer (preserves all Brazilian Portuguese diacritics), 8× FastConformer stem (`80 ms` frame rate), 13 encoder blocks with SwiGLU macaron FFNs, dynamic RoPE + QK-Norm MHSA, and a Bidirectional Unit-Norm Hankel STU trained in Stage 1 → truncated-`k=63` depthwise `Conv1d` fold + exact ONNX Runtime `MatMulNBits` W4A8 QAT in Stage 2.
- **Zero Repetition Loops:** Hybrid RNN-T (1-layer LSTM prediction network + SiLU joint network) + auxiliary CTC eliminates encoder-decoder hallucination loops on noisy or multi-minute audio.
- **Tiny & Fast on CPU (No PyTorch Needed for Inference):** Pure NumPy Slaney 80-bin Log-Mel frontend (`6.1e-5` max diff vs PyTorch) + standard ONNX Runtime `MatMulNBits` W4A8 (`46.11 MiB` model, `49.34 MiB` with 4-gram LM).
- **Built-in Pause-Aware Long-Form Chunking:** Automatically splits multi-minute audio into `8–16 s` segments at natural low-energy pauses and returns chunk timestamps alongside the full transcript.

---

## Audited Benchmarks (Full 2,418-Clip PT-BR Suite, Native CPU)

Evaluated on an Intel Core i7-7700K (4 threads, CPU-only) across:
- **FLEURS `pt_br` test** (909 clips, 346 unique sentences)
- **Common Voice 17 `pt` test** (300 clips)
- **FLEURS Speaker-Sim** (909 clips, unseen `speaker_eval` room/speaker/mic DSP corruption, seed `12345`)
- **Common Voice 17 Speaker-Sim** (300 clips, unseen `speaker_eval` corruption, seed `12345`)

| Model | Size (MiB) | FLEURS Clean WER / CER | CV17 Clean WER / CER | FLEURS-Spk WER | CV17-Spk WER | **4-Bench Mean WER** | CPU Speed |
|---|---:|---:|---:|---:|---:|---:|---:|
| `faster-whisper-base-int8`\* | 138.5 | 18.30% / — | 24.80% / — | 25.80% | 36.34% | 26.31% | ~6–23× RT |
| `whistle-ptbr v10.0` (Phase 1 `.cact`, 55M) | 28.1 | 16.26% / 6.99% | 20.67% / 7.70% | 20.92% | 27.64% | 21.37% | ~7–15× RT |
| **Bem-te-vi W4A8 Greedy** (81M) | **46.1**† | 12.78% / 5.87% | 14.68% / 5.36% | 16.02% | 20.35% | 15.96% | **39.1× RT** |
| **Bem-te-vi W4A8 Beam4 (No LM)** | **46.1**† | 12.28% / 5.69% | 14.21% / 5.31% | 15.38% | 18.95% | 15.21% | **31.0× RT** |
| **Bem-te-vi W4A8 Beam4 + LM + ILM** | **49.3**† | **12.10%** / 5.81% | **13.01%** / **5.00%** | **14.92%** | **17.75%** | **14.45%** | **29.5× RT** |

> **Statistical rigor & honest caveats:**
> - All 12 paired cluster bootstrap comparisons vs `whistle-ptbr v10.0` (10,000 resamples, 100% row alignment across 2,418 clips, independently reproduced bit-for-bit) are statistically significant at **`p < 2e-4` (0/10,000 resamples ≥ 0)**; note that `v10.0` is smaller (`55M / 28.1 MiB`, 1 epoch) so this comparison is not parameter- or compute-matched.
> - Compared to Beam4 without LM, the `3.23 MiB` PT-BR 4-gram LM + Zero-Encoder ILM (`lm=0.20, ilm=0.15`, tuned strictly on `val.jsonl`) improves CV17 Clean (`-1.20 pp`, significant) and FLEURS-Spk (`-0.46 pp`, significant), is borderline on CV17-Spk (`-1.20 pp`), and is statistically neutral on FLEURS Clean (`-0.19 pp`, ns, with slight CER increase `5.69% → 5.81%`).
> - † Full 2,418-clip table was audited on the `57.37 MiB` W4A8 export; the shipped compact `46.11 MiB` bundle (`49.34 MiB` with LM) deduplicates RoPE tables (`0.00e+00` diff) and quantizes the 1-step LSTM/embedding with verified `val.jsonl` parity (`12.64%` Clean / `15.58%` Spk vs `12.60%` / `15.60%`).
> - \* `faster-whisper-base-int8` numbers come from the `whistle-ptbr` benchmark subset evaluation.

---

## Quick Start

### Install (Zero PyTorch Needed!)

```bash
pip install git+https://github.com/marcelolx/bemtevi.git
```

### Python API (Auto-Downloads 49.3 MiB from Hugging Face)

```python
from bemtevi import BemTeVi

asr = BemTeVi()  # auto-downloads ONNX W4A8 + tokenizer + PT-BR 4-gram LM from marcelolx/bemtevi
res = asr.transcribe("meu_audio.wav", mode="beam_lm")  # or "beam", "greedy"

print(res["text"])
print(f"{res['duration_sec']}s audio transcribed in {res['wall_sec']*1000:.0f} ms ({res['xrt']}x RT)")
```

### Command-Line Interface

```bash
# Transcribe any short or multi-minute audio file (.wav, .flac, .ogg, .mp3)
bemtevi transcribe audio.wav

# Launch the local browser microphone & long-form file tester (http://127.0.0.1:8765)
bemtevi web

# Interactive Windows microphone mode right in the terminal
bemtevi mic

# Pre-download weights from Hugging Face
bemtevi download
```

---

## Architecture & Training Recipe

Every design choice was validated through paired ablations (all logged in [results.tsv](results.tsv)):

1. **Tokenizer:** 1,024-token PT-BR SentencePiece Unigram trained strictly on `train_v5_clean` (`4.58 tok/s` vs `12.50 frames/s` at 8× subsampling, zero `T < U` violations).
2. **Spectral Token Mixer (`C1` → Folded `Conv1d k=63`):** In 40h controlled ablations, replacing Conformer's `dwconv(k=31)` with a Bidirectional Padding-Masked Unit-Norm Hankel STU (`K=16` float64 eigenvectors + `k=3` local conv) beat both `dwconv(k=31)` (`-1.04 pp` CER, `p < 1e-4`) and RF-matched `dwconv(k=63)` (`-1.39 pp` CER, `p < 1e-4`). Before Stage 2 QAT, each STU is folded (truncated to ±31 taps) into a standard `Conv1d(groups=512, k=63)` and trained end-to-end inside the exact quantization grid — zero FFTs at deployment.
3. **Stage 1 (FP32, 3 epochs / 24,329 steps on 600h):** Hybrid Muon (`lr=3e-3` on 2D hidden encoder matrices) + AdamW (`lr=5e-4`), Hybrid RNN-T + `0.3` CTC, online disjoint DSP noise (`augment.py`, strictly separate from `speaker_eval`), peak VRAM `3,132 MiB` on GTX 1650 (4 GB).
4. **Stage 2 (Truncated-`k=63` Fold + Exact ORT-Matched W4A8 QAT, 2 epochs / 16,217 steps):** Symmetric group-128 INT4 weights (`scale = signed_absmax / -8.0`, clamped `[-8, 7]`) + per-128-block INT8 activation STE matching ONNX Runtime `MatMulNBits(block_size=128, is_symmetric=True, accuracy_level=4)` to `< 4e-5`. Deployed W4A8 matches FP32 ONNX cleanly (`12.60%` vs `12.88%` on `val.jsonl`).
5. **Compact ONNX Export (`46.11 MiB`):** Dynamic RoPE removes 13 duplicated position tables (`-3.31 MiB`) and eliminates any hard sequence-length crash; unrolled 1-step W4A8 LSTM + FP16 embedding cuts `decoder_step` from `10.18 MiB → 2.23 MiB`.

---

## Known Limitations & Roadmap

- **Lowercase, unpunctuated output:** Trained on normalized text (`BasicTextNormalizer`); punctuation and true-casing are planned for v1.1/v2.
- **Offline / chunked (non-streaming):** Bidirectional self-attention + `k=63` conv works great for voice notes, push-to-talk, and batch/chunked long-form audio, not word-by-word live streaming.
- **Rare proper nouns & OOV words:** With 600h of training audio, unseen proper nouns/foreign names are the primary remaining error mode (scaling to 2k–5k+ hours and/or hotword biasing is the biggest next lever).
- **Single-seed training & x86-benchmarked RTF:** Phase 2 was trained with one seed; `accuracy_level=4` ARM64 mobile parity/RTF should be benchmarked on target mobile hardware.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
