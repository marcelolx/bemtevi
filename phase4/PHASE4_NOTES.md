# Phase 4 Step 4.1 -> Step 4.2 Handoff Notes

## 1. Locked `bemtevi v2` Architecture & Tokenizer
- **Model:** `FastConformerV2ASR` (`src/bemtevi/v2/model_v2.py`) with **`use_g6_attn_gate=True, use_direct_ag=False`** (`41a_g6` winner).
  - Pre-reg SHA-256: `8cdc0b0404643c72162c60fe1b60471b995ec7a0cc9ba99f3c68c74d0d83a547` (committed `c943338` before all GPU runs).
  - Gate 4.1A (40h, 5 arms x 2 seeds, 10k cluster bootstrap): `41a_g6` beats `41a_truecase1536` by **`-8.96 / -7.46 / -8.61 pp` FP32** and **`-8.19 / -6.71 / -6.18 pp` W4A8** (`p < 1e-4` all 3 splits, both seeds), nearly doubles Punct F1 (`9.71% -> 17.20%`), and beats v1.0 anchor on TC WER (`72.43%` vs `74.35%`) at `+0.06%` params.
  - `direct_ag` folds cleanly (`1.9e-6` diff, 0 extra MACs) but adds no gain over `g6` (`+0.81 pp` worse on `val_spk` FP32, `p=0.0468`) -> **dropped**.
- **Tokenizer:** `phase4/tokenizer/ptbr_truecase_1536.model` (1,536-tok Unigram, `<blk>=0`, 94-char clean PT-BR true-case + digits + `. , ? ! : ; - %`, `byte_fallback=False`, **0** held-out overlap, **0** `<unk>`, **0** `T < U` across 18,984 clips; `4.31 tok/s` vs `12.50 frames/s`).
- **Production Scale Target (Step 4.2):** `d_model=512, n_layers=16, ffn_hidden=1280, n_heads=8, stem_channels=256, pred_dim=384, joint_dim=384, use_g6=True` (`97.90M` params -> `55.23 MiB` W4A8 / `43.35 MiB` `{2,4,8}`-bit MCKP).

## 2. Verified Gate 4.1B & 4.1C Modules (All Self-Contained, 0 `whistle_ptbr` Imports)
- **`mckp_onnx.py`:** Exact 256B-GCD DP MCKP strictly over ORT `1.32.0`-native `{2, 4, 8}` bits (0 3-bit nodes). Verified real CPU `InferenceSession` on `41a_g6_s42`:
  - Uniform W4A8: `9.51 MiB` (`enc=8.23`), `107.6x RT`, `val_clean = 66.66%` norm / `68.02%` tc.
  - Mixed `{2,4,8}` MCKP (`{2:54, 4:45, 8:7}`): `7.99 MiB` (`enc=6.71`, `-16%`), `97.7x RT`, `val_clean = 68.83%` zero-shot pre-QAT.
- **`wer_rl.py`:** `ISOMuon` (CPU FP64 SVD retraction, `max |S-S0| = 9.40e-9 < 1e-4`), `maxrl_advantages` (strict `r >= 0`), `mapo_branch1_weights`, + true RNN-T stability anchor. 50-step smoke test on `41a_g6_s42`: `794 MiB` VRAM, `val_clean` `65.45% -> 65.37%` norm / `66.95% -> 66.85%` tc.
- **`cloud_prep.py`:** All 7 commercial-safe corpora (`yodas_granary`, `ytc_granary`, `brspeech`, `cv22`, `fleurs_train`, `mls_relabel`, `cml_relabel`), forbidden NC blocklist (`coraa/nurc/cetuc/tedx/emilia`), `HeldoutDedupGuard` (793 exact/substring), atomic per-shard resume, native Opus `.tar` (`19.3 MiB/h` -> `~231 GB` for 12k h), pluggable `--teacher2 parakeet|whisper`.
- **`train_cloud.py`:** Streams `.tar` shards & `.jsonl`, BF16 AMP, `--compile` with `_unwrap_model`, `max_joint_elems` sub-batching, `--pilot-steps` scaling law, full `--stage 1|2|3|all`, HF checkpoint upload, and hardened Runpod REST API `--runpod-terminate-on-exit`.

## 3. Audit Closure (`phase4/REVIEW_41.md`)
- All 7 core gates passed independent read-only CPU audit; all 4 HIGH + 2 MEDIUM findings (`H1` 7-corpus iterators & per-shard resume, `H2` `--stage 3/all` & zero hardcoded `phase2/` paths, `H3` `--compile` `_orig_mod` unwrap, `H4` true RNN-T RL anchor eliminating `+3.45 pp` drift, `M1` exact 256B-GCD DP MCKP, `M2` Runpod POST body + `max_joint_elems`) are **fixed and verified**.

## 4. Step 4.2 Cloud Execution & Blind 2,418-Clip Final Results (DONE & Independently Audited `REVIEW_42.md` — `$24.42` Spend, `$0.00/hr`)
- **Step 4.2A (`$12.11`):** Cleaned **100% of all 7 strictly commercial-safe PT-BR corpora** (`8,236.88` clean hours, `4,874,555` clips across `647` OGG/Vorbis `.tar` shards — `13.7×` `v1.0`'s `600h`; `373` shards / `4,768.51h` archived in private HF `marcelolx/bemtevi-ptbr-v2-opus` + remaining `274` shards / `3,468.37h` cleaned locally on RTX 5090 NVMe at `1,068 aud_h/hr`; all 3 prep state/report JSONs tracked in `phase4/results_42/`).
- **Step 4.2B–E (`$12.31`, 1× RTX 5090 `$0.69/hr`, `$25.58` remaining of `$50.00`):**
  - `97.90M` `FastConformerV2ASR` (`d=512, 16L, ffn=1280, 8 heads, pred=384, joint=384, use_g6=True`, `vocab=1536`) trained 2 full epochs (`101k` steps, `16,672.85h` total seen, `1,400× RT`, Epoch-2 dropped `62,820` outliers) -> **`8.00%`** best `val_clean` norm WER @ `90k` (`10.22%` tc, `79.62%` Punct F1, `98.54%` Case; final `101k` `8.04%` / `80.02%` Punct F1).
  - Exact `run_42de.sh` order: Fold `k=63` (`8.09%`) -> Stage 3 `ISOMuon+MAPO+MaxRL` stability polish (100 steps, exact FP64 `max |S-S0|=6.02e-9`, `8.06%` norm / `10.32%` tc) -> Stage 2A Uniform W4A8 QAT (`10k` st, **`8.09%` norm / `10.15%` tc in real ORT `55.23 MiB`**) & Stage 2B `{2,4,8}`-Bit Exact DP MCKP QAT (`10k` st, `{2:93, 4:106, 8:11}`, 0 3-bit, **`8.40%` norm / `80.40%` Punct F1 in real ORT `43.35 MiB`**).
- **Blind 2,418-Clip CPU Benchmark (`phase4/results_42/blind_2418_benchmark.json`, ORT `1.32.0`, `6 thr`, 10k cluster bootstrap `p < 2e-4`, zero LM for `v2`):**
  - **`v2_mckp75` (`43.35 MiB` — smaller than `v1.0`'s `46.11 MiB`!, `34.2× / 38.5× RT` @ 6 thr):** **`9.32%`** FLEURS Clean / **`10.65%`** FLEURS-Spk / **`11.40%`** CV17 Clean / **`14.84%`** CV17-Spk (**`11.55%` 4-mean norm WER**, **`16.40%` tc WER**, **`68.87%` Punct F1**, **`98.02%` Case Acc**; pooled vs `v1_greedy`: `-4.35 pp p < 2e-4`, vs `v1_beam_lm`: `-3.42 pp p < 2e-4`; beats `v2_w4a8` on `cv_test_clean` tc WER `-1.47 pp p = 0.0316`).
  - **`v2_w4a8` (`55.23 MiB`, `29.2× / 33.3× RT` @ 6 thr):** **`9.22%`** FLEURS Clean (`4.58%` CER, `76.34%` Punct F1) / **`10.41%`** FLEURS-Spk / **`11.71%`** CV17 Clean / **`15.20%`** CV17-Spk (**`11.64%` 4-mean norm WER**, **`16.89%` tc WER**, **`66.96%` Punct F1**; pooled vs `v1_greedy`: `-4.48 pp p < 2e-4`, vs `v1_beam_lm`: `-3.55 pp p < 2e-4`).
  - **Zero-Idle Audit (`runpod_zero_idle_audit.json`):** All Runpod Pods terminated (`0` Pods, `0` Volumes, `0` Endpoints = **`$0.00/hr`**). Full report in `phase4/PHASE4_42_REPORT.md` & `phase4/REVIEW_42.md`.
