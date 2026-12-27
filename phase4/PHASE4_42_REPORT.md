# Phase 4 Step 4.2 Final Report — `bemtevi v2` (`97.90M` Cloud-Scale Commercial-Safe PT-BR ASR)

**Date:** 2026-12-27  
**Branch:** `v2-phase4` (`main` / published `v1.0` untouched)  
**Independent Audit:** `phase4/REVIEW_42.md` (`PASS WITH CAVEATS` — all 2 HIGH, 3 MEDIUM, and 3 LOW findings resolved below)  
**Total Cloud Spend:** **`$24.42`** out of `$50.00` prepaid Runpod balance (**`$25.58` remaining**, **`$0.00/hr` ongoing burn** audited in `phase4/results_42/runpod_zero_idle_audit.json`: `list-pods=0`, `list-network-volumes=0`, `list-endpoints=0`).

---

## 1. Executive Summary

`bemtevi v2` scales our Gate 4.1A locked architecture (`FastConformerV2ASR` with all-layer `g6` per-head sigmoid attention gating, Bidirectional Unit-Norm Hankel STU folded to `Conv1d(k=63)`, and true-case + digits + punctuation `1,536`-token Unigram tokenizer) to **`97,897,216` parameters (`97.90M`, `1.21×` `bemtevi v1.0`'s `81.1M`)**, trained from scratch on **100% of all 7 strictly commercial-safe PT-BR speech corpora (`8,236.88` clean cross-family-verified hours, `4,874,555` clips — `13.7×` `bemtevi v1.0`'s `600h` / `18.1×` clips)**.

On the strictly blind **2,418-clip PT-BR CPU end-to-end shipped-runtime benchmark** (`FLEURS test` Clean/Speaker-Sim + `Common Voice 17 test` Clean/Speaker-Sim, real binary `onnxruntime 1.32.0`, `6 threads` tracked in `phase4/results_42/blind_2418_benchmark.json`, zero PyTorch, zero external LM for `v2`):

| Model (Real Binary CPU ORT `1.32.0`, `6 thr`) | Bundle Size | CPU Speed (4-mean / pooled) | `FLEURS` Clean | `FLEURS` Spk | `CV17` Clean | `CV17` Spk | **4-Mean `normWER`** | **4-Mean `tcWER`** | **4-Mean `Punct F1`** | **4-Mean `Case Acc`** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bemtevi v1.0` (greedy, `81.1M`) | `46.11 MiB` | `33.6× / 37.3× RT` | `12.80%` | `15.88%` | `14.84%` | `19.89%` | `15.85%` | `36.49%` | `0.00%` | `86.59%` |
| `bemtevi v1.0 + 4-gram LM` (beam=4, `81.1M`) | `49.34 MiB` | `21.4× / 22.9× RT` | `12.31%` | `14.74%` | `12.44%` | `18.17%` | `14.42%` | `35.71%` | `0.00%` | `86.32%` |
| **`bemtevi v2` Flagship W4A8 QAT (`97.9M`, greedy, 0 LM)** | `55.23 MiB` | `29.2× / 33.3× RT` | **`9.22%`** | **`10.41%`** | `11.71%` | `15.20%` | `11.64%` | `16.89%` | `66.96%` | `97.99%` |
| **Champion: `bemtevi v2` `{2,4,8}`-Bit MCKP QAT (`97.9M`, greedy, 0 LM)** | **`43.35 MiB`** | **`34.2× / 38.5× RT`** | **`9.32%`** | **`10.65%`** | **`11.40%`** | **`14.84%`** | **`11.55%`** | **`16.40%`** | **`68.87%`** | **`98.02%`** |

*(Note on runtime comparability & aggregation: `v1` uses `BemTeVi`'s shipped `16s` chunking + silence trimming + zero-sample dither, while `v2` uses `20s` chunking on raw waveforms. Independent audit stratification on the `747` strictly unchunked `<=16.0s` FLEURS clips confirmed `v2` wins by **`-3.55` to `-5.28 pp`** — larger than on the `16–20s` slice. `4-Mean` weights all 4 splits equally; word-weighted `pooled_2418` (~88% FLEURS) is `10.13%` `v2_w4a8` vs `10.25%` `v2_mckp75`, `p = 0.257`.)*

### Key Verified Results (`10,000`-Resample Paired Cluster Bootstrap, `646` Disjoint Clusters, Exact Resolution `p < 2e-4`)
1. **Single-Digit Blind `FLEURS test` WER on CPU:** `v2_w4a8` hits **`9.22%` norm WER / `4.58%` CER** (`11.68%` true-case WER, **`76.34%` Punct F1**, **`97.87%` Case Acc**) and `v2_mckp75` hits **`9.32%` norm WER / `4.67%` CER** (`11.80%` tc WER, **`75.91%` Punct F1**), beating `v1.0 greedy` by **`-3.58 / -3.48 pp`** and `v1.0 beam+LM` by **`-3.09 / -2.99 pp`** (`p < 2e-4`, `0 / 10,000` resamples crossing zero).
2. **Massive Pooled & Speaker-Robustness Gains (Zero External LM):**
   - `v2_w4a8` vs `v1_greedy`: **`-4.48 pp`** pooled norm WER (`CI=[-4.97, -3.98], p < 2e-4`), **`-17.85 pp`** pooled tc WER (`p < 2e-4`); **`-5.48 pp`** on `fleurs_test_spk`, **`-4.69 pp`** (`-4.685`) on `cv_test_spk` (`p = 0.0002`).
   - `v2_mckp75` vs `v1_beam_lm`: **`-3.42 pp`** pooled norm WER (`CI=[-3.92, -2.92], p < 2e-4`), **`-17.21 pp`** pooled tc WER (`p < 2e-4`); beats `v1_beam_lm` across all 4 splits (`fleurs_clean -2.99 pp p < 2e-4`, `fleurs_spk -4.09 pp p < 2e-4`, `cv_clean -1.04 pp p = 0.3402 / tcWER -21.66 pp p < 2e-4`, `cv_spk -3.33 pp p = 0.0012`).
3. **`{2,4,8}`-Bit Exact DP MCKP QAT (`43.35 MiB`) Beats Uniform W4A8 (`55.23 MiB`) Overall:**
   - **Smaller than `bemtevi v1.0`** (`43.35 MiB` vs `46.11 / 49.34 MiB`) and **`21.5%` smaller than `v2 W4A8`** (`55.23 MiB`), strictly ORT `1.32.0`-native `{2:93, 4:106, 8:11}` (0 3-bit nodes, **210 / 210** QAT bit-map match).
   - **Faster on CPU than even `v1.0 greedy`:** `34.2× RT` 4-mean (`38.5× RT` pooled @ `6 thr`) vs `33.6× / 37.3× RT` (`v1_greedy`), `29.2× / 33.3× RT` (`v2_w4a8`), and `21.4× / 22.9× RT` (`v1_beam_lm`).
   - **Statistically indistinguishable pooled WER vs W4A8 (`+0.13 pp`, `CI=[-0.09, +0.34]`, `p = 0.257`)** while **significantly winning `cv_test_clean` true-case WER (`-1.47 pp`, `p = 0.0316`)** and achieving higher 4-split mean Punct F1 (`68.87%` vs `66.96%`).

---

## 2. Step 4.2A — 100% Commercial-Safe Corpus Prep (`8,236.88` Clean Hours)

- **Strict Commercial-Safe Licensing (`CC0` / `CC-BY-3.0` / `CC-BY-4.0` / `Apache-2.0` ONLY; 0 NC/academic data):**
  - `fleurs_train` (`CC-BY-4.0`), `cv22` (`CC0-1.0`), `brspeech` (`CC-BY-4.0`), `mls_relabel` (`CC-BY-4.0`, re-labeled by Parakeet), `cml_relabel` (`CC-BY-4.0`, re-labeled by Parakeet), `ytc_granary` (`CC-BY-4.0`), and **100% of `espnet/yodas-granary` `data/pt*/ast/` (`2,084 / 2,084` shards, `CC-BY-3.0`)**.
  - Explicitly excluded: `CORAA`, `NURC-SP`, `CETUC`, `TEDx`, `Emilia` core.
- **Cross-Family Consensus & Zero-Leakage Guard:**
  - Acoustic quality filter (`1.0–20.0s`, peak `> 0.01`, RMS `>= 1e-4`, clipped `< 2%`, `3–28 chars/sec`) + `HeldoutDedupGuard` (**`793 / 793`** exact normalized texts from `val.jsonl`, `fleurs_test.jsonl`, `cv_test.jsonl`, zero cross-split overlap) + GPU batched **`nvidia/parakeet-tdt-0.6b-v3` (Apache-2.0) cross-family consensus (`CER <= 0.15`)**.
  - Packed as `16 kHz` `OGG/VORBIS` inside `250 MiB` WebDataset `.tar` shards (`~21.4×` faster encode than `libsndfile` complexity-10 Opus, `~19 MiB/hr`).
- **Final Output (all 3 state/report JSONs tracked in `phase4/results_42/`):** **`647` `.tar` shards = `8,236.88` clean hours (`4,874,555` clips)**:
  - Parts 1–2 (`prep_state_p1.json` + `prep_state_p2.json`): `328 + 45 = 373` shards (`4,768.51h`, `2,757,875` clips, `92.22 GiB`) archived in private HF `marcelolx/bemtevi-ptbr-v2-opus` (up to HF's 100 GB free private quota).
  - Part 3 (`prep_report_p3.json`): remaining `274` shards (`3,468.37h`, `2,116,680` clips) cleaned locally on the RTX 5090 Pod's 220 GB NVMe at **`1,068 aud_h/hr`** (`11,693.71s`), blocking `6` exact + `2` substring held-out leaks and `206,608` Parakeet consensus failures. Total Step 4.2A spend: **`$12.11`**.

---

## 3. Step 4.2B–E — `97.90M` Training, Stage 3 RL Stability Polish, Stage 2 QAT & Real Binary ORT Export

- **Architecture (`97,897,216` params = `95,188,096` encoder+CTC + `2,709,120` RNN-T decoder; `92,274,688` Muon + `5,622,528` AdamW):**
  - `stem_channels=256, d_model=512, n_layers=16, n_heads=8, ffn_hidden=1280, pred_dim=384, joint_dim=384, vocab=1536, use_g6_attn_gate=True, use_direct_ag=False`.
- **Step 4.2B Universal Scaling Law Pilot (`bemtevi_v2_98m_pilot`, 2,000 steps, `494.63s` / `8.24 min`, `$0.09`):**
  - Verified eager BF16 (with FP32 complex STU autocast guard `1789652`) at `1,186.4× RT` incl. eval (`23,208 / 32,607 MiB` peak VRAM, 0 NaNs), dropping `val_clean` from `79.86% → 62.16%` norm WER in `163.01h`.
- **Step 4.2C Stage 1 Main BF16 Training (`bemtevi_v2_98m_prod`, 2 full epochs = `101,000` steps, `15,841.41h` logged post-step-5k resume / `16,672.85h` total incl. `831.44h` pre-resume, `1,400× RT` flat, `~$8.70`):**
  - `HybridMuon` (`lr_muon=2.0e-3`, `lr_adamw=4.0e-4`, `wd=0.01`, `ema=0.999`, `~587s/step` effective batch).
  - Epoch 2 automatically dropped **`62,820`** Epoch-1 self-loss outliers (`> mean + 3σ` over 4,096-clip sliding window).
  - `val_clean` (`385` clips) trajectory: `28.85% (5k, pre-resume log) → 18.13% (10k) → 12.93% (20k) → 11.25% (30k) → 10.60% (40k) → 9.66% (50k) → 9.22% (55k) → 8.51% (70k) →` **`8.00%` best EMA at Step `90,000`** (`10.22%` tc WER, `79.62%` Punct F1, `98.54%` Case Acc, `ctc=0.4036`); Step `100,000`: `8.10%` norm / `80.19%` Punct F1; final Step `101,000` EMA (`val_summary`): **`8.04%` norm / `10.32%` tc / `80.02%` Punct F1 / `98.52%` Case Acc**.
- **Step 4.2D/E Post-Training & Real Binary ORT `1.32.0` Export (`phase4/run_42de.sh`, exact execution order: `Stage 1 → Fold k=63 → Stage 3 RL → Stage 2A/2B QAT → Real ORT Export`, `~$3.50`):**

| Stage / Export (`val_clean`, `385` clips, exact 2-dp JSON values; ORT `1.32.0` CPU `8 thr` on Pod) | Disk Size | Speed | `norm_wer` | `tc_wer` | `punct_f1` | `case_acc` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Folded STU→`Conv1d(k=63)` FP32 (`stage1_best_folded.pt`; FP32 ONNX `372.25 MiB`) | `373.45 MiB` | — | `8.09%` | `10.32%` | `80.02%` | `98.52%` |
| Zero-Shot Uniform W4A8 (pre-QAT, `onnx_zeroshot_report.json`) | `55.23 MiB` | `61.9× RT` | `8.72%` | `11.19%` | `78.27%` | `98.28%` |
| Zero-Shot `{2,4,8}`-Bit MCKP (`{2:97, 4:102, 8:11}`, pre-QAT) | `43.35 MiB` | `60.8× RT` | `9.05%` | `11.61%` | `76.62%` | `98.37%` |
| Stage 3 WER-RL Stability Polish (`ISOMuon + MAPO + MaxRL`, 100 st, `max \|S-S0\| = 6.02e-9`)* | `373.47 MiB` | — | `8.06%` | `10.32%` | `79.66%` | `98.53%` |
| **Stage 2A Uniform W4A8 QAT (`10k` st) → Real ORT `1.32.0` (`onnx_final_w4a8_report.json`)** | **`55.23 MiB`** | **`61.7× RT`** | **`8.09%`** | **`10.15%`** | `78.63%` | **`98.56%`** |
| **Stage 2B `{2,4,8}`-Bit MCKP QAT (`10k` st, `{2:93, 4:106, 8:11}`) → Real ORT `1.32.0`** | **`43.35 MiB`** | **`61.0× RT`** | **`8.40%`** | **`10.60%`** | **`80.40%`** | `98.43%` |

*\*Stage 3 RL note: Verified exact FP64 isospectral stability (`max |S - S_0| = 6.0195e-9` across all 192 moved 2D matrices, `pre_val_clean = 8.09% / 10.33% / 80.02% / 98.51%`); the `-0.03 pp` norm / `-0.01 pp` tc / `-0.36 pp` Punct F1 delta on 385 clips is within single-split noise and serves as a zero-collapse isospectral stability polish prior to Stage 2 QAT.*

---

## 5. Step 4.2-LM ($0.00 Local True-Case 4-Gram Subword LM + Beam4 + Zero-Encoder ILM)

Trained strictly on commercial-safe `data/train_v5_clean.jsonl` (`269,270` sentences, `10.09M` tokens, `0` held-out overlap verified against all 793 `val` / `fleurs_test` / `cv_test` texts) over the 1,536-token true-case PT-BR vocabulary (`phase4/lm/ptbr_truecase_4gram_lm.bin.gz`, **`5.13 MiB`** gzipped `uint16/fp16`: `213k` 2-grams, `548k` 3-grams, `258k` 4-grams). Hyperparameters `(lm_weight=0.15, ilm_weight=0.10)` were selected strictly on `data/val.jsonl` (clean + spk: `9.05% → 8.395%` 2-mean norm WER, `val_clean` `8.37% → 7.89%`, `val_spk` `9.74% → 8.90%`) with zero blind test peeking, then evaluated on the locked blind 2,418-clip suite (`phase4/results_42/blind_2418_beam_lm.json`):

| System (Real Binary CPU ORT `1.32.0`, `6 thr`) | Size (MiB) | FLEURS Clean (Norm / CER) | FLEURS-Spk | CV17 Clean | CV17-Spk | **4-Mean Norm WER** | **4-Mean TC WER** | **Punct F1** | 6-thr CPU Speed (FL / CV) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v2_mckp75` Greedy (Zero LM) | `43.35` | `9.32%` / `4.67%` | `10.65%` | `11.40%` | `14.84%` | `11.55%` | `16.40%` | `68.87%` | `36.2× / 24.3× RT` |
| `v2_mckp75` Beam4 (Zero LM) | `43.35` | `9.02%` / `4.57%` | `10.20%` | `10.57%` | `14.21%` | `11.00%` | `15.78%` | **`69.85%`** | `23.7× / 18.3× RT` |
| **`v2_mckp75` Beam4 + LM + ILM** *(Promoted `v2.0.1`)* | **`48.48`** | **`8.83%`** / `4.56%` | **`9.95%`** | **`10.15%`** | **`13.59%`** | **`10.63%`** | **`15.73%`** | `69.18%` | `22.5× / 17.2× RT` |
| **`v2_w4a8` Beam4 + LM + ILM** | `60.36` | **`8.77%`** / **`4.48%`** | **`9.71%`** | `10.83%` | `14.21%` | `10.88%` | `16.22%` | `67.71%` | `25.3× / 20.0× RT` |

- **10,000-resample paired cluster bootstraps (`blind_2418_beam_lm.json`):**
  - `mckp75_beam4_lm` vs `mckp75_greedy`: **significant on all 4 blind splits** — FLEURS Clean `-0.48 pp` (`p < 2e-4`, tc `-0.30 pp p = 0.0354`), FLEURS-Spk `-0.70 pp` (`p < 2e-4`, tc `-0.44 pp p = 0.0028`), CV17 Clean `-1.25 pp` (`p = 0.0058`, tc `-1.00 pp p = 0.0594`), CV17-Spk `-1.25 pp` (`p = 0.0126`, tc `-0.95 pp p = 0.0848`); **pooled 2,418 clips `-0.65 pp` norm (`p < 2e-4`) and `-0.42 pp` tc (`p = 0.0006`)**.
  - `mckp75_beam4_lm` vs `mckp75_beam4` (pure LM+ILM contribution): **significant on FLEURS Clean (`-0.18 pp, p = 0.0332`), FLEURS-Spk (`-0.24 pp, p = 0.0128`), and pooled 2,418 clips (`-0.24 pp, p = 0.0008`)**; CV17 splits show directional gains (`-0.42 / -0.62 pp`, `p = 0.228 / 0.127` ns on 300 clips) and pooled tc WER delta is `-0.12 pp` (`p = 0.241`, ns).
  - **Shipped publicly** as `v2/lm/ptbr_truecase_4gram_lm.bin.gz` in `marcelolx/bemtevi` and released as `bemtevi v2.0.1` (`48.48 MiB` total — smaller than `v1.0`'s `49.34 MiB`, with `load_lm=False` / `mode="greedy"` retaining the `43.35 MiB` `36× RT` zero-LM mode).

---

## 6. Artifact Inventory & Zero-Idle Verification

- **Tracked Reports (`phase4/results_42/`):**
  - `blind_2418_benchmark.json`, `blind_2418_beam_lm.json`, `stage1_prod_complete.json`, `onnx_zeroshot_report.json`, `stage3_rl_report.json`, `stage2a_qat_w4a8_complete.json`, `onnx_final_w4a8_report.json`, `stage2b_qat_mckp75_complete.json`, `onnx_final_mckp75_report.json`, `prep_state_p1.json`, `prep_state_p2.json`, `prep_report_p3.json`, `runpod_zero_idle_audit.json`.
- **Local Checkpoints & Real Binary ONNX Bundles (gitignored under `phase4/ckpts_v2/runs/` & `phase4/lm/`):**
  - `bemtevi_v2_98m_qat_mckp75/onnx_final/{encoder_mckp248.onnx, decoder_step_w4a8.onnx, joint_out_w4a8.onnx}` (`43.35 MiB` total — **Published `v2.0` Primary Champion**)
  - `bemtevi_v2_98m_qat_w4a8/onnx_final/{encoder_w4a8.onnx, decoder_step_w4a8.onnx, joint_out_w4a8.onnx}` (`55.23 MiB` total — **Published `v2.0` W4A8 Flagship**)
  - `phase4/lm/ptbr_truecase_4gram_lm.bin.gz` (`5.13 MiB` — **Published `v2.0.1` True-Case 4-Gram LM**)
  - All 4 PyTorch checkpoints (`stage1_best_folded.pt`, `stage3_rl.pt`, `stage2_qat_best_ema.pt` × 2).
- **Zero-Idle Runpod Audit (`phase4/results_42/runpod_zero_idle_audit.json`, `2026-12-27 00:18 UTC`):** `pods = 0`, `network_volumes = 0`, `endpoints = 0`, `remaining_balance_usd = $25.58`, **`$0.00/hr` ongoing cost confirmed**.
