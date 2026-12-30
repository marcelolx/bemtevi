# Bem-te-vi v2.1 & v3 Research Roadmap

**Status:** All Phase 5 & Wave 3 Phase 5.5 local de-risking gates (`5B`, `5C`, `5D`, `5N–5S`, `5W`) are **100% complete, SHA-256 pre-registered, and independently CPU-audited** at **`$0.00` cloud spend**.  
**Baseline:** `bemtevi v2.0.1` (`43.35 MiB` `mckp75` + `5.13 MiB` 4-gram LM = `48.48 MiB`, `10.63%` blind 2,418-clip 4-mean norm WER, `8.83%` FLEURS Clean / `6.83%` FLEURS Keep-Parens Spoken, `9.95%` FLEURS-Spk, `10.15%` CV17 Clean, `13.59%` CV17-Spk).

---

## 1. Audited Evidence Ledger (What Survived vs. What We Dropped)

| Gate | Component Tested | Audited Result (`10k` Paired Cluster Bootstrap) | Decision |
|---|---|---|---|
| **5B** | Full `v2.0.1` Error Autopsy & `mckp75` vs FP32 Audit | Found `+2.01 pp` FLEURS parenthetical normalizer artifact (true `v2.0.1` Spoken FLEURS = **`6.83%`**, common words `3.63%`). Real headroom: OOV/proper nouns (`1.90–2.81 pp`), noise gap (`+1.12/+3.44 pp`), ITN (`0.55 pp`). `K=8` beam Oracle = **`7.39%`**. `43.35 MiB` `mckp75` is **statistically lossless** vs `373 MiB` FP32 (`p >= 0.18`). | **DIAGNOSIS LOCKED** |
| **5N / 5P / 5Q** | Zero-PyTorch ONNX W4A8 PT-BR Neural Rescorer (`5p_ptbr_15m_100mtok` + `rel_fkl`) | **`11.351 MiB`** zero-PyTorch bundle (`6.849 MiB` ONNX `MatMulNBits` W4A8 + `4.500 MiB` pure-NumPy INT4 Engram) cuts blind 2,418-clip 4-mean WER **`10.63% -> 9.447%` pure-neural** (`-1.18 pp`, `p < 2e-4`, **`12.65 ms`** CPU `t=6`; FLEURS Clean **`8.25%` / `6.24%` Spoken KP**, FLEURS-Spk **`9.34%`**, CV17 Clean **`8.54%`**, CV17-Spk **`11.66%`**). | **`PROMOTE` (`v2.1` + `v3`)** |
| **5R / 5S** | Spoken `WiSE-FT` + Discriminative MWER + Zero-Byte MBR | Best single-model `11.35 MiB` ONNX blind WER hit **`9.357%`** Hybrid MBR (`cv_s 11.50%`, `p = 0.242` ns vs `9.447%`; spoken `WiSE-FT` `9.48–9.52%`, ns). Proves **`~9.36–9.45%`** is the **text-only rescoring floor** of `v2`'s `K=8` beams — further gains require a stronger acoustic encoder/decoder (`v3`) or domain hotwords. | **`KEEP 5P/5Q` (Text ceiling proved)** |
| **5D + 5W.1** | **`4× 40ms` 2-Stage Stem + Clean-Room `TDT (D={0,1,2,3,4})`** (2-seed `42, 43`, 40h PT-BR) | Beats 2-seed `v2` anchor (`8× 80ms` + RNN-T) by **`-13.33 pp` FP32** (`70.15% -> 56.82%`) / **`-12.84 pp` W4A8** (`72.40% -> 59.56%`, `p < 2e-4`, **`-15.85/-16.28 pp` CER**, `+10.76 pp` Punct F1) and beats `4× 40ms` alone by **`-4.77 / -3.99 pp`** (`p < 2e-4`). Skips **`52.6%`** of `40ms` frames (`fEval = 0.4745`), keeping CPU speed at **`83.0× RT`** (`dec = 38.2 ms/clip`). | **`PROMOTE` (Locked `v3` core!)** |
| **5W.2 (Arm A)** | Rollback-Safe Decoder Subword Prefix Trie (`+0 B` neural weights) | Cuts blind `M=200` (`75%` distractors) proper-noun WER by **`-27.74 pp`** (`74.70% -> 46.95%`, `p < 2e-4`; `-42.73 pp` at `M=50`; `-26.22 pp` at `M=500` `90%` distractors) and cuts `cv_test_clean` overall WER `-0.83 pp` (`p = 0.0098`). Aggressive `bw=2.0` caused `+0.194 pp` noisy drift & `+10.3 ms/clip`; ship opt-in with conservative **`bw=1.2`** (`-0.030 pp` val drift, `-23.2 pp` val PN WER) and disable root injection for `M > 100`. | **`CONDITIONAL_PROMOTE` (Opt-in `--hotwords`)** |
| **5C.2** | 3-Step Episodic `tta_ctc_ent_div` (`52k` norm/G6 params) | Cuts blind noisy 1,209-clip WER **`-0.361 pp`** (`10.99% -> 10.63%`, `p < 2e-4`, `0%` collapse); requires PyTorch runtime (best suited for server/GPU batch or future optional adapter). | **`CONDITIONAL` (Optional noisy mode)** |
| **5C.1 & 5W.1** | Unlabeled Speech-JEPA Pretraining (`LeVJEPA`, `E2EWAM`, `SpidR 2.0`, Wave 3 `LeT vMF`) | `5C.1` suffered `100%` blank collapse. Wave 3 causal `LeT vMF` cured collapse (`59.72%` macro WER, `bc_eRank = 20.08`) yet still trailed 2-seed scratch by **`+2.24 pp` FP32 / `+3.25 pp` W4A8** (`p < 2e-4`). | **`DROP`** |
| **5D** | `2:1 Local-SWA64 + Global-NoPE` Audio Encoder & Predictor Engram | Both regressed vs `v2` anchor (`+0.56/+0.84 pp` for SWA+NoPE; `+3.37/+2.79 pp` for Predictor Engram, causal On-Off `+1.32 pp`). Full-RoPE bidirectional attention remains king for offline/chunked ASR. | **`DROP`** |
| **5W.2 (Arm B)** | Clean-Room `Bochner RFF + Null-Space BetaEdit + Rayleigh Gate` | Solved in `39.69 ms` with `+0.004 pp` blind drift, but achieved **`+0.00 pp`** unseen-speaker / noisy-retest recovery (vs Trie's `-0.71 / -0.99 pp`). Proper-noun ASR fixes belong in subword decoding space, not frame-level encoder weights. | **`DROP`** |

---

## 2. Release 1: `bemtevi v2.1` — Immediate `$0.00` Cloud Upgrade

Zero cloud GPU training required — every weight artifact is already trained and audited!

1. **Swap the `5.13 MiB` 4-gram LM for our audited `11.351 MiB` zero-PyTorch ONNX Neural Rescorer (`5p_ptbr_15m_100mtok`):**
   - **Total Bundle Size:** `43.35 MiB` (`mckp75`) + `11.35 MiB` (ONNX `MatMulNBits` W4A8 + NumPy INT4 Engram) = **`54.70 MiB`** (still zero PyTorch!).
   - **Verified Blind 2,418-Clip Accuracy:**
     - **FLEURS Clean:** `8.83% -> 8.25%` (**`6.24%`** Spoken Keep-Parens!)
     - **FLEURS Speaker-Sim:** `9.95% -> 9.34%`
     - **Common Voice 17 Clean:** `10.15% -> 8.54%` (**`-1.61 pp`**!)
     - **Common Voice 17 Speaker-Sim:** `13.59% -> 11.66%` (**`-1.93 pp`**!)
     - **4-Split Mean WER:** **`10.63% -> 9.45%`** (`-1.18 pp`, `p < 2e-4`), adding only **`12.65 ms/clip`** on CPU (`t=6`).
2. **Add Opt-In `--hotwords` Rollback-Safe Decoder Trie (`+0 B` neural weights):**
   - Default `bias_weight = 1.2`, `min_subword_len = 2`, root-candidate injection disabled for `M > 100`.
   - Cuts domain-specific names, products, medical/legal terms, and regional places by **`-23` to `-43 pp`** with negligible latency and zero drift on general speech when off (and `< 0.05 pp` when on).
3. **Preserve 100% Backwards Compatibility:** Keep `v2.0` (`48.48 MiB` 4-gram LM) and `v1.0` variants intact; ship `v2.1` as a clean additive default or `lm="neural"` option.

---

## 3. Release 2: `bemtevi v3.0` — Cloud-Scale `4× 40ms + TDT` Architecture

**Target:** Push offline/chunked commercial-safe PT-BR ASR to **`~5.0–5.5%` FLEURS Spoken KP (`~7.0%` Std) / `~6.5–7.5%` CV17 Clean / `~7.5–8.0%` 4-Split Mean** inside **`~55 MiB`** total zero-PyTorch ONNX!

### Locked `bemtevi v3.0` Architecture & Recipe
- **Encoder (`~98M` params):**
  - **`4× 40ms` 2-stage depthwise-separable Conv stem** (`256ch`, stride `2×2` twice — `2×` finer temporal resolution than `v2`'s `80ms` stem)
  - 16 encoder blocks (`d=512`, `8` heads, SwiGLU `ffn=1280`, **all-layer `g6` post-SDPA gating**, dynamic **Full-RoPE + QK-Norm**, Bidirectional Unit-Norm Hankel STU folded to **`Conv1d(groups=512, k=125)`** to match `v2`'s exact 5-second receptive field at `40ms` frame rate)
- **Decoder (`TDT` + `0.3` Aux CTC):**
  - 1-layer LSTM prediction network (`384d`) + SiLU joint emitting `1,536` true-case/punct/digit tokens + **`5` TDT durations `D = {0, 1, 2, 3, 4}`** (`sigma = 0.05` fast-emit / `omega = 0.10` duration regularization)
  - Trained with our exact memory-chunked batched TDT kernel (`phase5_5w_tdt_fast.py`), skipping `> 50%` of `40ms` frames during inference so CPU decoding stays fast (`~20–30× RT` at `98M` scale!)
- **Training Corpus:** Same strictly verified, 100% commercial-safe **8,237-hour** (`4.87M` clips) PT-BR corpus (`FLEURS`, `CV22`, `BRSpeech`, `MLS`, `CML-TTS`, `YTC-Granary`, `YODAS-Granary`) with Epoch-2 self-loss outlier guard and zero held-out leakage.
- **Post-Training & Export Pipeline:**
  1. **Stage 1 (Supervised FP32/BF16, 2 full epochs, `~101k` steps):** Hybrid Muon + AdamW, `TDT + 0.3 CTC`, online disjoint DSP augmentation (`augment.py`).
  2. **Stage 2 (Fold `k=125` + `{2,4,8}`-bit Exact DP MCKP QAT, `10k` steps):** Native ORT `MatMulNBits` export targeting **`~44 MiB`** lossless acoustic bundle (`+ 11.35 MiB` `5p_ptbr_15m_100mtok` ONNX neural rescorer = **`~55 MiB`** total!).
  3. **Optional Stage 2.5:** Retrain or fine-tune a fresh `K=8` beam rescorer on `v3`'s sharper TDT `K=8` hypotheses (and pair with `--hotwords` rollback-safe Trie!).

### Estimated Cloud Budget (1× RTX 5090 on Runpod, ~$0.89–$1.10/hr)
| Stage | Estimated Wall-Time (1× RTX 5090, BF16) | Est. Cost |
|---|---:|---:|
| Data staging (`8,237h` OGG shards from HF/backup) | `~1.0 h` | `~$1.00` |
| Stage 1 (`2` epochs `4× 40ms + TDT`, ~`1.35×` `v2` encoder cost due to `2×` T) | `~18–22 h` | `~$18–$22` |
| Stage 2 (`10k` steps Folded `k=125` MCKP QAT + ONNX export + backup) | `~2.5 h` | `~$2.50` |
| **Total `bemtevi v3.0` Cloud Run** *(fits inside our untouched `$25.58` Runpod balance!)* | **`~22–25 h`** | **`~$22–$25`** |

*(Zero-idle discipline: attach auto-sync to Hugging Face + auto-shutdown upon completion/crash, and immediately terminate the Pod and temporary Network Volume to confirm `$0.00/hr` ongoing cost.)*
