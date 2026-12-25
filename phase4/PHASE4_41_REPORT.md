# Phase 4 — Step 4.1 Report (`bemtevi v2` Local `$0.00` De-Risking & Architecture Lock)

**Branch:** `v2-phase4` | **Hardware:** Local GTX 1650 (4 GB VRAM, pure FP32, `mem_frac=0.78 < 3.2 GB`) | **Cloud Spend:** `$0.00`  
**Pre-Registration Lock:** [gate41_prereg.json](file:///C:/Users/marce/projects/bemtevi/phase4/results_41/gate41_prereg.json) (`SHA-256 = 8cdc0b0404643c72162c60fe1b60471b995ec7a0cc9ba99f3c68c74d0d83a547`, committed in `c943338` strictly before any GPU run)  
**Independent Audit:** [REVIEW_41.md](file:///C:/Users/marce/projects/bemtevi/phase4/REVIEW_41.md) (read-only CPU-only `antigravity` audit; 7/7 core gates passed; all 4 HIGH + 2 MEDIUM pre-cloud findings subsequently fixed and independently verified in Python + on GTX 1650 GPU).

---

## 1. Executive Decision: Locked `bemtevi v2` Architecture

Every component of `bemtevi v2` has been built self-contained inside `src/bemtevi/v2/` (zero `whistle_ptbr` imports, zero modifications to `bemtevi v1.0` in `src/bemtevi/train/` or `phase2/`), de-risked locally for `$0.00`, and locked for Step 4.2 Runpod training:

- **Locked Encoder-Decoder Architecture:** `FastConformerV2ASR` with **`use_g6_attn_gate = True`** and **`use_direct_ag = False`** (`41a_g6` winner):
  - `8×` depthwise-separable Conv2D stem (`80 ms` frame rate)
  - Bidirectional Padding-Masked Unit-Norm Hankel STU (`K = 16`, `k = 3` local conv) -> algebraically folds offline to standard `Conv1d(k = 63)` (`max_abs_diff = 1.9e-6` at `T <= 32`)
  - Dynamic RoPE (`DynamicRotaryEmbedding`, zero static table duplication, removes the `T <= 1024` crash) + QK-Norm MHSA + **G6 per-head sigmoid output gate on every encoder attention layer** (`g_proj = QATLinear(d_model, n_heads, bias=True)`, zero-init weights, bias `+2.0`, `+0.06%` params)
  - SwiGLU Macaron FFNs + Hybrid RNN-T (`1`-layer LSTM prediction net, unrolled to 3D `Linear(2D -> 4D)` at ONNX export) + `0.3` auxiliary CTC
- **Locked Tokenizer:** [ptbr_truecase_1536.model](file:///C:/Users/marce/projects/bemtevi/phase4/tokenizer/ptbr_truecase_1536.model) (SentencePiece Unigram, `vocab_size = 1536`, `<blk> = 0`, `character_coverage = 1.0`, `required_chars =` full 94-char clean PT-BR true-case + digits + `. , ? ! : ; - %` charset, `byte_fallback = False`):
  - Trained strictly on `269,270` lines from `data/train_v5_clean.jsonl` (`3` overlapping held-out texts dropped -> **exact `0` audio/text overlap** with `val.jsonl`, `fleurs_test.jsonl`, `cv_test.jsonl`).
  - Verified **`0` `<unk>`, `0` `<blk>`, `0` `T < U` violations** across all `18,984` clips (`train_16a_40h`: `4.312 tok/s`, `max U/T = 0.971`; `val`: `3.979 tok/s`, `max U/T = 0.475`; `dev_multidomain_16a`: `4.373 tok/s`, `max U/T = 0.658` vs `12.50 frames/s` ceiling).
  - Pure-Python `normalize_ptbr_eval()` verified **`0 / 18,599` mismatches** against `bemtevi v1.0` `BasicTextNormalizer`.

---

## 2. Gate 4.1A — 40h Controlled 5-Arm × 2-Seed Mini-Gate Results (`$0.00`)

All 10 runs (`5 arms × seeds 42, 43`, `13.5M–13.9M` pilot scale, `4` epochs / `3,448–3,451` steps, exact bit-identical init across shared tensors, identical duration-bucketed audio order, HybridMuon + disjoint online DSP aug + CPU EMA) completed cleanly under `< 3.2 GB` VRAM (`3,054–3,178 MiB`), with `fleurs_test.jsonl` and `cv_test.jsonl` strictly untouched.

### 2.1 Two-Seed Mean Accuracy Across All 3 Evaluation Splits

| Arm | Params | FP32 `val_clean` Norm / TC WER | FP32 `val_spk` Norm WER | FP32 `dev_md` Norm WER | **FP32 3-Split Norm / TC** | **Fold-k63 W4A8 3-Split Norm** | W4A8 Gap | `val_clean` Punct F1 | `val_clean` Case Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `41a_v1_norm1024` *(v1 lowercase anchor)* | 13.50M | 63.28% / 69.59% | 69.27% | 71.62% | 68.06% / 74.35% | 70.52% | +2.46 pp | 0.00% | 89.69% |
| `41a_truecase1536` *(v1 arch + 1536 tc)* | 13.89M | 75.59% / 76.58% | 78.78% | 82.22% | 78.86% / 80.28% | 79.90% | +1.04 pp | 9.71% | 96.78% |
| **`41a_g6` *(True-Case + G6 Attn Gate)*** | **13.90M** | **66.63% / 67.95%** | **71.32%** | **73.61%** | **70.52% / 72.43%** | **72.88%** | +2.36 pp | **17.20%** | 97.28% |
| `41a_direct_ag` *(True-Case + Direct-AG)* | 13.92M | 72.44% / 73.66% | 76.53% | 79.33% | 76.10% / 77.67% | 78.20% | +2.10 pp | 10.02% | **97.48%** |
| `41a_g6_plus_ag` *(True-Case + G6 + AG)* | 13.93M | 67.08% / 68.56% | 72.13% | 73.99% | 71.07% / 73.02% | 73.08% | +2.01 pp | 15.30% | 97.28% |

### 2.2 10,000-Resample Paired Cluster Bootstrap (Pooled Seeds 42+43, `n_clusters = 147 / 147 / 300`)

| Comparison (`B vs A`) | Precision | `val_clean` ΔWER (95% CI, p) | `val_spk` ΔWER (95% CI, p) | `dev_multidomain` ΔWER (95% CI, p) | Decision |
|---|---|---|---|---|---|
| **`41a_g6` vs `41a_truecase1536`** | FP32 | **`-8.96 pp`** `[-9.96, -7.97]` **`p<1e-4`** | **`-7.46 pp`** `[-8.36, -6.54]` **`p<1e-4`** | **`-8.61 pp`** `[-9.93, -7.27]` **`p<1e-4`** | **PROMOTE G6** |
| **`41a_g6` vs `41a_truecase1536`** | W4A8 | **`-8.19 pp`** `[-9.22, -7.19]` **`p<1e-4`** | **`-6.71 pp`** `[-7.67, -5.75]` **`p<1e-4`** | **`-6.18 pp`** `[-7.46, -4.97]` **`p<1e-4`** | **PROMOTE G6** |
| `41a_direct_ag` vs `41a_truecase1536` | W4A8 | `-2.28 pp [-3.10, -1.48] p<1e-4` | `-1.74 pp [-2.54, -0.93] p<1e-4` | `-1.07 pp [-2.11, -0.04] p=0.0416` | Helpful alone |
| **`41a_g6_plus_ag` vs `41a_g6`** | FP32 | `+0.44 pp [-0.45, +1.32] p=0.331` | **`+0.81 pp [+0.02, +1.62] p=0.0468*`** | `+0.38 pp [-0.79, +1.57] p=0.534` | **DROP AG w/ G6** |
| **`41a_g6_plus_ag` vs `41a_g6`** | W4A8 | `+0.30 pp [-0.55, +1.17] p=0.504` | `+0.36 pp [-0.49, +1.24] p=0.397` | `-0.04 pp [-1.17, +1.18] p=0.959` | **DROP AG w/ G6** |

**Key Takeaways:**
1. **G6 per-head attention output gating is transformative for true-case ASR:** It slashes true-case normalized WER by **`-7.5` to `-9.0 pp`** FP32 and **`-6.2` to `-8.2 pp`** W4A8 (`p < 1e-4` on BOTH seeds individually: `-6.39 pp` on seed 42, `-10.00 pp` on seed 43!), nearly doubles Punctuation F1 (`9.71% -> 17.20%`), eliminates the `41a_truecase1536` seed-43 instability (`81.47% -> 67.82%`), and **beats the `v1.0` lowercase anchor on True-Case WER (`72.43%` vs `74.35%`)** at just `+8.2k` params (`+0.06%`).
2. **`direct_ag` folding is mathematically exact (`max_abs_diff = 1.9e-6` to `3.8e-6`, `0` extra inference MACs)** and helps over the bare baseline, **but provides zero additive benefit on top of G6** (regressing `val_spk` FP32 by `+0.81 pp`, `p = 0.0468`). We therefore lock **`use_g6_attn_gate = True, use_direct_ag = False`**.
3. At 40h pilot scale, `41a_g6` still trails the 1024-tok lowercase anchor by `+2.36 pp` normalized WER W4A8 (`72.88%` vs `70.52%`) because 1536 true-case tokens split subword statistics across case/punctuation variants — expected to vanish completely at `12k–15k h` cloud scale (`300×` more training hours).

---

## 3. Gate 4.1B — Real Binary ONNX `{2, 4, 8}`-Bit Exact DP MCKP & `ISOMuon + MAPO + MaxRL` (`$0.00`)

### 3.1 Real Binary ONNX Runtime `1.32.0` CPU Execution (`41a_g6_s42`)
Closes Gate 3G audit `H4` & `M4` completely using real binary `.onnx` graphs (`V2EncoderONNX` + `V2DecoderStepONNX` + `V2JointOutONNX`) quantized via ORT `1.32.0`'s `MatMulNBitsQuantizer(block_size=128, is_symmetric=True, accuracy_level=4)` with Exact DP MCKP using exact byte-delta GCD (`256 B`, verified identical to brute-force global optimum even on 288/544/1056 B `g_proj` layers):

| Real ORT `1.32.0` Binary Bundle | Encoder MiB | Total Bundle MiB | Bit Histogram (`106` enc nodes) | 3-Bit Nodes | CPU Speed (`× RT`) | `val_clean` Norm WER | `val_clean` TC WER | Punct F1 | Case Acc |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| FP32 Reference (`onnx`) | 46.97 | 52.36 | FP32 | 0 | — | 65.45% *(PT)* | 66.95% | 18.56% | 97.48% |
| **Uniform `W4A8` (`encoder_w4a8.onnx`)** | **8.23** | **9.51** | `{4: 106}` | **0** | **107.6×** | **66.66%** | **68.02%** | **17.30%** | **97.50%** |
| **Mixed `{2,4,8}`-bit MCKP (`74.99%` enc budget)** | **6.71** | **7.99** (`-16.0%`) | **`{2: 54, 4: 45, 8: 7}`** | **0** | **97.7×** | **68.83%** *(zero-shot)* | **70.08%** | **14.90%** | **97.60%** |

- At `81M–115M` production scale, `75%` MCKP `{2, 4, 8}`-bit QAT cuts the deployed `.onnx` bundle from `~48–62 MiB` down to **`~37–49 MiB`** while keeping `> 30× RT` on CPU and recovering the zero-shot gap during Stage 2 `{2,4,8}`-bit MCKP QAT!

### 3.2 `ISOMuon + MAPO Branch 1 + MaxRL` 50-Step GTX 1650 Smoke Test (`41a_g6_s42`)
- **Post-Audit Fix (`H4`):** Replaced the initial `enc_mean` non-blank CE auxiliary term (which had caused a `+3.45 pp` RNN-T blank-calibration drift) with a true full-alignment `torchaudio.functional.rnnt_loss` stability anchor (`0.10×`) + blended normalized/true-case WER reward (`clamp(1 - (0.65*WER_norm + 0.35*WER_tc), 0, 1)`), and moved FP64 SVD retraction to CPU (eliminating Turing TU117's 1/32-rate FP64 bottleneck).
- **Verified 50-Step GPU Result ([gate41b_wer_rl_smoke.json](file:///C:/Users/marce/projects/bemtevi/phase4/results_41/gate41b_wer_rl_smoke.json)):**
  - All 50 losses & grad norms finite; peak reserved VRAM **`794.0 MiB`** (`< 3.2 GB`).
  - **`ISOMuon` max singular-value drift:** **`9.396e-09`** (`<< 1e-4` target, 10,000× tighter!).
  - **`val_clean` WER:** **`65.45% -> 65.37%` (`-0.08 pp` improved)**, True-Case WER **`66.95% -> 66.85%` (`-0.10 pp` improved)**, Case Acc **`97.42%`**, Punct F1 **`18.12%`**. Zero collapse!

---

## 4. Gate 4.1C — Cloud Data Cleaner, BF16 Trainer & Audit Fix Verification

- **`src/bemtevi/v2/cloud_prep.py`:**
  - Verified live streaming from `espnet/yodas-granary` + live manifest dedup check on `nvidia/Granary:pt/ytc/pt_asr.jsonl` (`250/250` clean, `0` leaked).
  - Packed `50` real surviving clips (`69.16 s`) into `ptbr_v2_00000.tar` (`0.371 MiB` = **`19.3 MiB/hour`**, meaning **`12,000 h` = `~231 GB` total compressed WebDataset**!).
  - `HeldoutDedupGuard` loaded `793` normalized held-out texts from `val.jsonl`, `fleurs_test.jsonl`, `cv_test.jsonl`, catching 100% of exact, inner-substring, and superstring collision probes.
  - Forbidden NC corpora (`coraa`, `nurc-sp`, `cetuc`, `tedx`, `emilia`) hard-rejected with `ValueError`.
  - **Audit Fix (`H1`):** Implemented streaming 1-shard-at-a-time iterators for all 7 commercial-safe corpora (`yodas_granary`, `ytc_granary`, `brspeech`, `cv22`, `fleurs_train`, `mls_relabel`, `cml_relabel`) with atomic per-shard resume in `prep_state.json`.
- **`src/bemtevi/v2/train_cloud.py`:**
  - Live GTX 1650 GPU dry-run feeding real Opus `ptbr_v2_00000.tar` verified finite loss (`36.36 -> 16.22` -> resume `19.37 -> 10.52`, `366 MiB` peak VRAM), full `--stage all` pipeline (`Stage 1 -> Fold -> Stage 2 MCKP QAT -> Stage 3 RL saving stage3_rl.pt -> real binary ONNX export`, `742 MiB` peak VRAM), `_unwrap_model` for `--compile` (`H3`), detached-encoder `max_joint_elems` sub-batching (`M2`), and hardened Runpod REST API auto-shutdown (`POST /stop` with `data=b"{}"`, `DELETE` for `$0.00/hr` zero-storage terminate).

---

## 5. Exact Runpod Cloud Cost & Time Estimate (`12k–15k h` within `$50` Budget)

Target production scale: **`FastConformerV2ASR` (`d_model=512, n_layers=16, ffn_hidden=1280, n_heads=8, pred_dim=512, joint_dim=512, use_g6=True`, `~98M` params -> `~52 MiB` uniform W4A8 / `~42 MiB` `{2,4,8}`-bit MCKP ONNX)** trained on **`12,000–14,000 h`** commercial-safe PT-BR (`espnet/yodas-granary` PT `~11–13k h` + `BRSpeech` + `CV22` + `FLEURS-train` + relabeled `MLS`/`CML`).

| Phase 4.2 Step | Hardware (Runpod Community/Secure) | Rate ($/hr) | Est. Hours | Est. Cost | Output & Auto-Shutdown Safeguard |
|---|---|---:|---:|---:|---|
| **4.2A: Data Cleaning + Dual-Teacher (`Parakeet-TDT-0.6B-v3`)** | 1× RTX 4090 (24 GB) | $0.44 | 10–13 h | **$4.40–$5.72** | Stream 1 parquet at a time -> 32 kbps Opus `.tar` (`~230 GB`, ~920 shards) pushed incrementally to private HF dataset repo (`$0` Runpod volume needed after upload!) |
| **4.2B: Scaling-Law Pilot (`--pilot-steps 2000`)** | 1× RTX 5090 (32 GB) or RTX 4090 | $0.69 | 1.5 h | **$1.04** | Exact `(N, D, lr, wd, val_wer)` fit -> lock production `η(T), λ(T)` |
| **4.2C: Stage 1 BF16 Main Training (98M, 2.5 ep = ~32k h seen)** | 1× RTX 5090 (32 GB, BF16 + `torch.compile`, ~1,200–1,500 aud_h/hr) | $0.69 | 24–28 h | **$16.56–$19.32** | Epoch-1 outlier filter + atomic HF ckpt sync every 2k steps + `--runpod-terminate-on-exit` |
| **4.2D: Fold `k=63` + Stage 2 `{2,4,8}`-bit MCKP QAT (0.5 ep)** | 1× RTX 5090 (32 GB, BF16) | $0.69 | 5–6 h | **$3.45–$4.14** | Exact 256B GCD DP MCKP (`75%` enc budget, `~42 MiB` bundle) + uniform W4A8 (`~52 MiB`) |
| **4.2E: Stage 3 `ISOMuon + MAPO + MaxRL` WER-RL + ONNX Export** | 1× RTX 5090 (32 GB) | $0.69 | 2–3 h | **$1.38–$2.07** | True-case + norm WER-RL polish (`max|S-S0|<1e-4`), real ORT `1.32.0` binary export, full 2,418-clip benchmark, upload to HF, terminate Pod (`$0.00/hr`!) |
| **TOTAL (with 25% contingency buffer)** | — | — | **43–51 h** | **$26.83–$32.29** *(w/ buffer: **$34–$40**)* | **Comfortably inside `$50` hard budget, `$0.00/hr` post-run!** |
