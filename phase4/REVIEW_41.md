# Independent Read-Only CPU-Only Audit — `bemtevi` Phase 4 Step 4.1

- **Repository / Branch:** `C:\Users\marce\projects\bemtevi` (`v2-phase4`, HEAD `c943338c5b075ce87e2e93978339cc9dbc8681f8` + working tree edits)
- **Audit Mode:** Strictly read-only, CPU-only (`CUDA_VISIBLE_DEVICES=-1`, `torch.cuda.is_available() == False`), verified via `C:\Users\marce\projects\bemtevi\.venv\Scripts\python.exe` (`onnx 1.24.0`, `onnxruntime 1.32.0`)
- **Overall Verdict:** **PASS WITH BLOCKING CLOUD-LAUNCH FIXES REQUIRED (`0 CRITICAL`, `4 HIGH`, `3 MEDIUM`, `3 LOW`, `7/7 CORE GATES VERIFIED`)**
  - All Gate 4.1A architecture mini-gate results, pre-registration integrity, tokenizer hygiene, algebraic folding, `ISOMuon`/`MaxRL`/`MAPO` math primitives, real binary ORT `1.32.0` `{2,4,8}`-bit ONNX execution, and 10,000-resample cluster bootstraps **PASS** independent CPU verification.
  - However, **4 HIGH-severity bugs** in `cloud_prep.py`, `train_cloud.py`, and `wer_rl.py` must be fixed before spending paid Runpod GPU budget in Step 4.2.

---

## Executive Severity Summary

| ID | Severity | Component | Finding |
|---|---|---|---|
| **H1** | **HIGH** | [cloud_prep.py](file:///C:/Users/marce/projects/bemtevi/src/bemtevi/v2/cloud_prep.py#L480-L532) | Only 1 of 7 registered commercial-safe corpora (`yodas_granary`) packs audio; `ytc_granary` checks text only (0 clips packed), 5 corpora silently yield 0 clips, and upstream-shard resume state only records the final shard after the full loop. |
| **H2** | **HIGH** | [train_cloud.py](file:///C:/Users/marce/projects/bemtevi/src/bemtevi/v2/train_cloud.py#L194-L390) | `--stage 3` is unimplemented (silently runs Stage 1); `--stage all` skips Stage 2 MCKP QAT, discards RL weights (never saves RL ckpt), and calls helpers hardcoded to gitignored `phase2/subsets/train_16a_40h.jsonl`. |
| **H3** | **HIGH** | [train_cloud.py](file:///C:/Users/marce/projects/bemtevi/src/bemtevi/v2/train_cloud.py#L228-L270) | `--compile` wraps `model` in `OptimizedModule` (`_orig_mod.` prefix): Stage-2 Fisher sensitivity matches **0** layers (proven on CPU), and saved `final_ema.pt` / `last.pt` keys carry `_orig_mod.` which breaks strict loading in `mckp_onnx.py` / `wer_rl.py`. |
| **H4** | **HIGH** | [wer_rl.py](file:///C:/Users/marce/projects/bemtevi/src/bemtevi/v2/wer_rl.py#L351-L355) | Auxiliary `mapo_ce` trains `joint_net(enc_mean, pred_live)` with 100% non-blank CE on time-averaged `enc_mean`, corrupting RNN-T blank calibration and degrading `val_clean` RNN-T WER by **`+3.45 pp`** (`65.45% -> 68.90%`) in 50 steps; `wer_to_reward` also ignores true-case/punctuation. |
| **M1** | **MEDIUM** | [mckp_onnx.py](file:///C:/Users/marce/projects/bemtevi/src/bemtevi/v2/mckp_onnx.py#L218-L246) | `solve_exact_dp_mckp` rounds non-multiple byte deltas up to `eff_unit=1024 B`, making it suboptimal vs brute-force on `g_proj`-sized layers (`288/544/1056 B` -> 8 layers in `41a_g6`). Verified counterexample: DP loss `13.8708` vs brute-force `10.0989`. |
| **M2** | **MEDIUM** | [train_cloud.py](file:///C:/Users/marce/projects/bemtevi/src/bemtevi/v2/train_cloud.py#L140-L157) | Runpod auto-shutdown `POST /stop` sends `data=None` with `Content-Type: application/json` and default `Python-urllib` UA (risks 403/411), leaves storage billing unless `--runpod-terminate-on-exit` is used; `target_steps` hardcodes `100000` when `--max-steps 0`; `final_ep` unbound if `start_epoch >= epochs`; full unchunked `joint_net` risks OOM on long utterances. |
| **M3** | **MEDIUM** | [gate41a_summary.json](file:///C:/Users/marce/projects/bemtevi/phase4/results_41/gate41a_summary.json) | `41a_truecase1536` shows `+11.75 pp` seed swing (`69.72%` s42 vs `81.47%` s43 FP32), though `41a_g6` beats it cleanly on **both** seeds individually (`-6.39 pp` s42, `-10.00 pp` s43 W4A8, both `p=0.0000`). At 40h, `41a_g6` still trails 1024-tok lowercase `41a_v1_norm1024` by `+2.36 pp` W4A8 (`72.88%` vs `70.52%`) — must verify closure at cloud scale. |
| **L1** | **LOW** | Working tree | Uncommitted edits in `mckp_onnx.py` & `wer_rl.py` and untracked `cloud_prep.py`, `train_cloud.py`, and `phase4/results_41/gate41*.json` (zero changes to `src/bemtevi/train/` or `phase2/`). |
| **L2** | **LOW** | [model_v2.py](file:///C:/Users/marce/projects/bemtevi/src/bemtevi/v2/model_v2.py#L12) | Docstring claims `"0.00000 max_abs_diff"` vs ORT `MatMulNBits`; verified single-layer parity is `7.15e-7`–`3.87e-6`, while full 106-layer W4A8 encoder parity is `0.1137` (`mean_abs_diff=0.0174`) due to cascaded INT8 rounding-boundary flips (`val_clean` WER `66.66%` ORT vs `66.18%` PT fake-quant). |
| **L3** | **LOW** | [model_v2.py](file:///C:/Users/marce/projects/bemtevi/src/bemtevi/v2/model_v2.py#L465-L505) | `fold_parity_max_abs_diff_t30` is exact (`<5e-6`) only for `T <= 32` (`half_width+1`); longer sequences (`T=50`: `3.88e-2`, `T=100`: `0.545`–`0.618`) diverge by design due to `k=63` STU truncation (expected to be absorbed by Stage 2 post-fold QAT). |

---

## Detailed Findings & Independent Verification

### 1. Pre-Registration Integrity — **PASS**
- **SHA-256 Lock:** Independently hashed [gate41_prereg.json](file:///C:/Users/marce/projects/bemtevi/phase4/results_41/gate41_prereg.json):
  - Computed SHA-256: `8cdc0b0404643c72162c60fe1b60471b995ec7a0cc9ba99f3c68c74d0d83a547`
  - [gate41_prereg.sha256](file:///C:/Users/marce/projects/bemtevi/phase4/results_41/gate41_prereg.sha256): `8cdc0b0404643c72162c60fe1b60471b995ec7a0cc9ba99f3c68c74d0d83a547` (EXACT MATCH)
  - [gate41a_summary.json](file:///C:/Users/marce/projects/bemtevi/phase4/results_41/gate41a_summary.json) `prereg_sha256`: `8cdc0b0404643c72162c60fe1b60471b995ec7a0cc9ba99f3c68c74d0d83a547` (EXACT MATCH)
- **Commit Before GPU Runs:** `git log` confirms `c943338c` committed `gate41_prereg.json` + `gate41_prereg.sha256` at **`2026-12-24T16:23:02-03:00`**. All 10 Gate 4.1A checkpoints and `eval_results.json` files were produced strictly afterward, from `2026-12-24T17:03:24` (`41a_v1_norm1024_s42`) through `2026-12-25T00:32:21` (`41a_g6_plus_ag_s43`).
- **Zero Test-Set Peeking:** [run_gate41a.py](file:///C:/Users/marce/projects/bemtevi/src/bemtevi/v2/run_gate41a.py) references `fleurs_test.jsonl` / `cv_test.jsonl` only in its docstring prohibition (line 17); neither string appears anywhere in `gate41a_summary.json`. All 10 runs stayed under the 3.2 GB VRAM cap (`3054.0`–`3178.0 MiB`).

### 2. Self-Contained Hygiene, Tokenizer & Commercial-Safe Licensing — **PASS** (with **H1** noted on corpus coverage)
- **Zero `whistle_ptbr` Imports:** AST walk over every `.py` file in `src/bemtevi/v2/` found **0** `import` / `from ... import` references to `whistle_ptbr`. `git diff main...HEAD -- src/bemtevi/train/ phase2/` is empty (zero regressions to v1.0 or `phase2/`).
- **Tokenizer Verification (`phase4/tokenizer/ptbr_truecase_1536.model`):**
  - `vocab_size = 1536`, `pad_id = 0` (`<blk>`), `unk_id = 1` (`<unk>`).
  - Independent re-scan of `data/train_v5_clean.jsonl` (`269,273` raw lines) vs `val.jsonl`, `fleurs_test.jsonl`, `cv_test.jsonl` confirmed `0` audio overlaps and `3` normalized text overlaps removed -> `269,270` lines used (`0` overlap after filter), matching [tokenizer_verification.json](file:///C:/Users/marce/projects/bemtevi/phase4/tokenizer/tokenizer_verification.json).
  - Independent manifest verification:
    - `train_16a_40h.jsonl`: `18,299` clips, `4.312 tok/s`, `max(U/T) = 0.971`, **`0` `<unk>`, `0` `<blk>`, `0` `T < U`**.
    - `val.jsonl`: `385` clips, `3.979 tok/s`, `max(U/T) = 0.475`, **`0` `<unk>`, `0` `<blk>`, `0` `T < U`**.
    - `dev_multidomain_16a.jsonl`: `300` clips, `4.373 tok/s`, `max(U/T) = 0.658`, **`0` `<unk>`, `0` `<blk>`, `0` `T < U`**.
- **Licensing Allowlist & Blocklist:** `COMMERCIAL_SAFE_SOURCES` permits only `CC0-1.0`, `CC-BY-3.0`, and `CC-BY-4.0`. Independently tested `run_cloud_prep()` with `coraa`, `nurc-sp`, `cetuc`, `tedx`, `emilia`, `CORAA_v2`, and `NURC-SP`: all 7 raised `ValueError("FORBIDDEN non-commercial corpus requested...")`.

### 3. `FastConformerV2ASR` Algebraic Folding (`direct_ag` + STU -> `Conv1d k=63`) — **PASS** (note **L3**)
- Independently verified on CPU with randomized non-zero `ag_*` parameters (`std=0.25`) and on real trained checkpoints:
  - `direct_ag` only (synthetic): `ag_left=0`, `stu_left=0`, `max_abs_diff = 1.192e-6` (`T=30`), `9.537e-7` (`T=32`).
  - `g6 + direct_ag` (synthetic): `ag_left=0`, `stu_left=0`, `max_abs_diff = 1.192e-6` (`T=30`), `1.431e-6` (`T=32`).
  - Trained `41a_direct_ag_s42` (`max|ag|=0.2909`): `ag_left=0`, `stu_left=0`, `max_abs_diff = 3.815e-6` (`T=30`).
  - Trained `41a_g6_plus_ag_s42` (`max|ag|=0.3100`): `ag_left=0`, `stu_left=0`, `max_abs_diff = 4.888e-6` (`T=30`).
  - All 10 runs in `gate41a_summary.json` report `fold_parity_max_abs_diff_t30` in **`1.9e-6` to `3.8e-6`** (`<< 1e-4`).
- **L3 (Operational Note):** For sequences exceeding the `Conv1d(k=63)` half-width (`T > 32`), STU taps at lag `tau > 31` are truncated by design (`T=50`: `3.88e-2`–`4.12e-2`; trained `T=100`: `0.545`–`0.618`). Always run Stage 2 post-fold fine-tuning/QAT on long-utterance training data after folding.

### 4. `ISOMuon`, `MaxRL` & `MAPO` Branch 1 — **PASS ON PRIMITIVES**, **HIGH (H4) ON RL SMOKE OBJECTIVE**
- **Primitives Independently Verified on CPU:**
  - `ISOMuon`: 15 optimization steps on 2D matrices `(128, 64)` & `(64, 256)` moved weights (`max_weight_move = 0.0332`) while preserving base singular values to **`max |S - S_0| = 7.101e-8`** (`<< 1e-4`). Matches [gate41b_wer_rl_smoke.json](file:///C:/Users/marce/projects/bemtevi/phase4/results_41/gate41b_wer_rl_smoke.json) (`1.117e-8`, `596.0 MiB` peak VRAM, all losses/grads finite).
  - `maxrl_advantages`: Raises `AssertionError` on `r < 0` (`-0.01`) and `NaN`; returns exact `[0.0, 0.0, 0.0, 0.0]` when `mean == 0`; handles 2D `(B, G)` batches cleanly.
  - `wer_to_reward`: Returns `1.0` on normalized exact match, `0.0` on `WER > 100%` (strictly clamped to `[0, 1]`), `1.0` on empty/empty, `0.0` on empty ref / non-empty hyp.
  - `mapo_branch1_weights`: Respects `c_mask=2.0` (`max=1.9145 <= 2.0`), zeroes all `~valid_mask` positions (`0.0`), and produces finite zeros on all-masked rows.
- **H4 (HIGH) — `wer_rl.py` Auxiliary `mapo_ce` Breaks RNN-T Joint Calibration:**
  - `gate41b_wer_rl_smoke.json` shows `val_clean` RNN-T greedy WER regressed from `65.45%` to `68.90%` (**`+3.45 pp`**), `tc_wer` from `66.95%` to `70.32%` (`+3.37 pp`), and `punct_f1` from `18.56%` to `17.41%` (`-1.15 pp`) in just 50 steps.
  - Cause ([wer_rl.py:351-355](file:///C:/Users/marce/projects/bemtevi/src/bemtevi/v2/wer_rl.py#L351-L355)): `rl_loss` optimizes CTC rollouts, while the auxiliary term computes `F.cross_entropy(model.joint_net(enc_mean, pred_live)[:, 0, :-1, :], rnnt_tgt_d)` — forcing `joint_net` to predict non-blank tokens from a time-pooled encoder vector `enc_mean` with zero blank targets, destroying RNN-T emission calibration.
  - **Fix before Step 4.2 Stage 3:** Replace the `enc_mean` CE hack with true `torchaudio.functional.rnnt_loss` KL/SFT anchor (or true RNN-T rollout REINFORCE) and blend true-case WER into `wer_to_reward` so capitalization and punctuation do not drift. Also benchmark `ISOMuon` CPU FP64 SVD step time at 81M+ scale (consider GPU SVD or periodic retraction if bottlenecked).

### 5. Real Binary ONNX Runtime `1.32.0` `{2, 4, 8}`-Bit Exact DP MCKP — **PASS ON BINARY EXECUTION**, **MEDIUM (M1)** & **LOW (L2)**
- **Direct Binary ONNX & ORT `1.32.0` CPU Verification:**
  - [encoder_mckp248.onnx](file:///C:/Users/marce/projects/bemtevi/phase4/scratch/mckp_onnx/encoder_mckp248.onnx): **`6.706 MiB`** (`7,031,617 B`), **`106` `MatMulNBits` nodes** with exact bit histogram **`{2: 53, 4: 45, 8: 8}`** (**zero 3-bit nodes!**), all `block_size=128`, `accuracy_level=4`. Executes cleanly in `ort.InferenceSession(providers=['CPUExecutionProvider'])` -> `enc_proj=(1, 25, 256)`, `enc_lens=[25]`, all finite.
  - [encoder_w4a8.onnx](file:///C:/Users/marce/projects/bemtevi/phase4/scratch/mckp_onnx/encoder_w4a8.onnx): **`8.225 MiB`** (`8,624,953 B`), **`106` `MatMulNBits` nodes** (`{4: 106}`, `block_size=128`, `accuracy_level=4`). Executes cleanly on CPU -> finite `(1, 25, 256)`.
  - Companion `decoder_step_w4a8.onnx` (`1.073 MiB`, `{4: 2}`) + `joint_out_w4a8.onnx` (`0.210 MiB`, `{4: 1}`) -> total bundles **`7.99 MiB`** (MCKP `{2,4,8}`) vs **`9.51 MiB`** (uniform W4A8) vs `52.36 MiB` FP32 — exact match to [gate41b_mckp_onnx.json](file:///C:/Users/marce/projects/bemtevi/phase4/results_41/gate41b_mckp_onnx.json).
- **L2 (Parity Clarification):** Independent CPU tests confirmed FP32 ONNX vs FP32 PyTorch full-encoder `max_abs_diff = 3.10e-6`, and single-layer `QATLinear` vs ORT `MatMulNBits` `max_abs_diff = 7.15e-7` (2-bit), `8.34e-7` (4-bit), `9.54e-7` (8-bit), `3.87e-6` (shifted positive activations). The `0.1137` (`mean=0.0174`) full-encoder W4A8 diff reflects cascaded INT8 rounding-boundary flips across 106 quantized layers; update the `model_v2.py` docstring accordingly.
- **M1 (MEDIUM) — `solve_exact_dp_mckp` Suboptimal on Non-Multiple-of-1024 Layers:**
  - Verified against brute-force global optimum on 8-layer instances:
    - Costs divisible by `1024 B`: DP exact match (`31,744 B`, `loss = 9.873983`, `exact_match = True`).
    - Mixed `g_proj`-like costs (`288 / 544 / 1056 B`) with `unit_bytes=1024`: DP returns `7,040 B` (`loss = 13.870845`) vs brute-force optimum `8,064 B` (`loss = 10.098900`, **`exact_match = False`**) because `math.ceil(delta_b / 1024)` rounds both `+256 B` (4-bit) and `+768 B` (8-bit) up to `1024 B`.
  - In the real 106-layer `41a_g6` encoder, all 8 `blocks.*.attn.g_proj` layers have `(288, 544, 1056)` byte costs (not multiples of 1024). **Fix:** set `unit_bytes = math.gcd(*all_positive_deltas)` (e.g., `256 B`) when table size allows.

### 6. `cloud_prep.py` Dedup & `train_cloud.py` Dry-Run — **PASS ON DRY-RUN & DEDUP**, **HIGH (H1, H2, H3)** & **MEDIUM (M2)** ON CLOUD READINESS
- **Dedup & Tar Decode Verified on CPU:**
  - `HeldoutDedupGuard` loaded `793` exact normalized held-out texts (`705` with `len >= 25`) from `val.jsonl`, `fleurs_test.jsonl`, and `cv_test.jsonl`. Caught 100% of exact, inner-substring, and superstring collision probes across all 3 held-out sets while passing novel text (`None`).
  - `WebDatasetTarASR` cleanly decoded all **`50 / 50`** Opus clips from [ptbr_v2_00000.tar](file:///C:/Users/marce/projects/bemtevi/phase4/scratch/dryrun_shards/ptbr_v2_00000.tar) (`69.16 s`, durations `[1.00s, 3.38s]`, all finite, `0` `T < U`), matching [gate41c_prep_dryrun.json](file:///C:/Users/marce/projects/bemtevi/phase4/results_41/gate41c_prep_dryrun.json) (`0.371 MiB`) and [gate41c_train_dryrun.json](file:///C:/Users/marce/projects/bemtevi/phase4/results_41/gate41c_train_dryrun.json) (`10` steps, `all_losses_finite=true`, loss `19.3728 -> 10.5196`, `378.0 MiB` VRAM).
- **Blocking Bugs Found in Static + CPU Audit:**
  - **H1 (`cloud_prep.py`):** Implement iterators for `ytc_granary`, `brspeech`, `cv22`, `fleurs_train`, `mls_relabel`, and `cml_relabel` (currently only `yodas_granary` packs audio!), and record each completed upstream parquet shard in `prep_state.json` immediately as each shard finishes (not only `last_shard_key` at loop end).
  - **H2 (`train_cloud.py`):** Implement `--stage 3` branch, fix `--stage all` to run Stage 1 -> fold -> Stage 2 MCKP QAT -> Stage 3 WER-RL (saving RL ckpt!) -> ONNX export, and pass configurable `--calib-tar-dir` / `--val-jsonl` instead of hardcoded gitignored `phase2/subsets/train_16a_40h.jsonl`.
  - **H3 (`train_cloud.py` `--compile`):** Proven on CPU with `torch.compile(m, backend="eager")`: `m.named_modules()` and `m.state_dict()` prepend `_orig_mod.`, causing Stage-2 Fisher sensitivity to match **`0` layers** and writing incompatible `_orig_mod.*` checkpoints. Unwrap `_orig_mod` for Fisher, EMA, and checkpoint I/O.
  - **M2 (`train_cloud.py` Runpod safeguard & loop guards):** Pass `data=b"{}"` on POST and explicit `User-Agent` in `trigger_runpod_stop_on_exit()`; remember `/stop` still bills disk (use `--runpod-terminate-on-exit` after HF upload succeeds, never before syncing `last.pt`/`RUN_CRASHED.json`); fix hardcoded `100000` `target_steps` cap when `--max-steps 0`; initialize `ep = start_epoch` before the epoch loop; add `max_joint_elems` chunking to avoid long-utterance OOMs.

### 7. Gate 4.1A Statistical Audit — **PASS** (note **M3**)
Independently recomputed all 18 10,000-resample paired cluster bootstraps (`seed=2026`, clustered by `ref_norm`) from saved utterance JSONs in `phase4/runs/gate41a/`: **18 / 18 matched saved JSONs bit-for-bit** (`n_clusters = 147` on `val_clean` & `val_spk`, `300` on `dev_multidomain`).

| Comparison (`B vs A`) | Precision | `val_clean` (`n=147`) | `val_spk` (`n=147`) | `dev_multidomain` (`n=300`) | Match |
|---|---|---|---|---|---|
| `41a_g6` vs `41a_truecase1536` | FP32 | `-8.963 pp [-9.956, -7.972] p=0.0000` | `-7.460 pp [-8.357, -6.541] p=0.0000` | `-8.610 pp [-9.928, -7.272] p=0.0000` | EXACT |
| `41a_g6` vs `41a_truecase1536` | W4A8 | `-8.190 pp [-9.219, -7.194] p=0.0000` | `-6.706 pp [-7.668, -5.746] p=0.0000` | `-6.184 pp [-7.459, -4.971] p=0.0000` | EXACT |
| `41a_direct_ag` vs `41a_truecase1536` | FP32 | `-3.163 pp [-3.988, -2.373] p=0.0000` | `-2.257 pp [-3.087, -1.433] p=0.0000` | `-2.882 pp [-4.034, -1.708] p=0.0000` | EXACT |
| `41a_direct_ag` vs `41a_truecase1536` | W4A8 | `-2.282 pp [-3.095, -1.476] p=0.0000` | `-1.738 pp [-2.543, -0.932] p=0.0000` | `-1.069 pp [-2.110, -0.037] p=0.0416` | EXACT |
| `41a_g6_plus_ag` vs `41a_g6` | FP32 | `+0.441 pp [-0.450, +1.323] p=0.3310` | `+0.809 pp [+0.017, +1.618] p=0.0468` | `+0.384 pp [-0.792, +1.566] p=0.5338` | EXACT |
| `41a_g6_plus_ag` vs `41a_g6` | W4A8 | `+0.296 pp [-0.551, +1.172] p=0.5038` | `+0.362 pp [-0.488, +1.237] p=0.3968` | `-0.036 pp [-1.170, +1.175] p=0.9586` | EXACT |

- **Winner Lock Confirmed (`41a_g6`):** Recomputed 2-seed 3-split means across true-case arms:
  - **`41a_g6`:** W4A8 **`72.88%`** | FP32 **`70.52%`** (gap `+2.36 pp`) — **WINNER**
  - `41a_g6_plus_ag`: W4A8 `73.08%` | FP32 `71.06%` (gap `+2.02 pp`)
  - `41a_direct_ag`: W4A8 `78.20%` | FP32 `76.10%` (gap `+2.10 pp`)
  - `41a_truecase1536`: W4A8 `79.90%` | FP32 `78.86%` (gap `+1.04 pp`)
  - *(Lowercase anchor `41a_v1_norm1024`: W4A8 `70.52%` | FP32 `68.06%`, gap `+2.46 pp`.)*
- **M3 Robustness Check:** Even isolating seed 42 alone (excluding `41a_truecase1536_s43`'s `81.47%` spike), `41a_g6_s42` beats `41a_truecase1536_s42` on `val_clean` W4A8 by **`-6.386 pp`** (`[-7.654, -5.124]`, `p=0.0000`), and on seed 43 by **`-9.995 pp`** (`[-11.461, -8.582]`, `p=0.0000`), confirming the `41a_g6` architecture lock is genuine and not an artifact of baseline seed variance.

---

## Pre-Step-4.2 Action Checklist

1. **[H1]** Implement the remaining commercial-safe corpus iterators (`ytc_granary`, `brspeech`, `cv22`, `fleurs_train`, `mls_relabel`, `cml_relabel`) and per-shard atomic resume checkpointing in `cloud_prep.py`.
2. **[H2 + H3]** Wire `--stage 3` and `--stage all` properly in `train_cloud.py`, remove hardcoded `phase2/` paths, and unwrap `_orig_mod` whenever `--compile` is active.
3. **[H4]** Fix `wer_rl.py`'s `enc_mean` non-blank CE bug (use real RNN-T anchor/rollouts + true-case WER reward) before running Stage 3 RL on cloud checkpoints.
4. **[M1 + M2]** Set `solve_exact_dp_mckp` `unit_bytes` to exact byte-delta GCD (`256 B`), harden `trigger_runpod_stop_on_exit` HTTP request (`data=b"{}"`, `User-Agent`), remove the `100000` default step cap, and chunk `joint_net` in `train_cloud.py`.
5. **[L1]** Clean temporary `phase4/scratch/` artifacts and commit/push the clean `v2-phase4` tree after fixes are verified.
